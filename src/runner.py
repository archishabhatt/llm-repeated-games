from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.agents.base import BaseAgent
from src.agents.llm_agent import LLMAgent, MockLLMAgent
from src.agents.scripted import (
    ScriptedBoSAgent,
    ScriptedIPDAgent,
    ScriptedUltimatumProposer,
    ScriptedUltimatumResponder,
)
from src.envs.base import BaseGame
from src.envs.battle_of_sexes import BattleOfTheSexes
from src.envs.prisoners_dilemma import PrisonersDilemma
from src.envs.ultimatum import UltimatumGame


def build_game(cfg: dict[str, Any], seed: int) -> tuple[BaseGame, bool, bool]:
    game_type = cfg["game"]
    swap_labels = bool(cfg.get("counterbalance_labels", False) and (seed % 2 == 1))
    swap_order = bool(cfg.get("counterbalance_order", False) and ((seed // 2) % 2 == 1))

    if game_type == "prisoners_dilemma":
        game: BaseGame = PrisonersDilemma(
            payoffs=cfg.get("payoffs"),
            framing=cfg.get("framing", "abstract"),
            swap_labels=swap_labels,
            swap_order=swap_order,
        )
    elif game_type == "battle_of_sexes":
        game = BattleOfTheSexes(
            payoffs=cfg.get("payoffs"),
            framing=cfg.get("framing", "abstract"),
            swap_labels=swap_labels,
            swap_order=swap_order,
        )
    elif game_type == "ultimatum":
        swap_labels = False
        swap_order = False
        game = UltimatumGame(
            endowment=cfg.get("endowment", 100),
            framing=cfg.get("framing", "contextual"),
            persona=cfg.get("persona", "neutral"),
        )
    else:
        raise ValueError(f"Unknown game: {game_type}")

    return game, swap_labels, swap_order


def build_agent(cfg: dict[str, Any], seed: int) -> BaseAgent:
    kind = cfg["type"]
    if kind == "mock":
        return MockLLMAgent(
            name=cfg.get("name", "mock-llm"),
            reasoning_mode=cfg.get("reasoning_mode", "cot"),
            coop_bias=cfg.get("coop_bias", 0.7),
            seed=seed,
        )
    if kind in {"scripted", "scripted_ipd"}:
        return ScriptedIPDAgent(strategy=cfg["strategy"], seed=seed)
    if kind == "scripted_bos":
        return ScriptedBoSAgent(
            strategy=cfg["strategy"],
            seed=seed,
            start_preferred=cfg.get("start_preferred", True),
        )
    if kind == "scripted_ug_proposer":
        return ScriptedUltimatumProposer(
            strategy=cfg.get("strategy", "fixed"),
            offer=cfg.get("offer", 50),
            schedule=cfg.get("schedule"),
            endowment=cfg.get("endowment", 100),
        )
    if kind == "scripted_ug_responder":
        return ScriptedUltimatumResponder(min_offer=cfg.get("min_offer", 30))
    if kind == "llm":
        return LLMAgent(
            model=cfg["model"],
            reasoning_mode=cfg.get("reasoning_mode", "cot"),
            temperature=cfg.get("temperature", 0.7),
            max_tokens=cfg.get("max_tokens", 256),
            use_json_schema=cfg.get("use_json_schema", True),
        )
    raise ValueError(f"Unknown agent type: {kind}")


async def run_rollout(
    cfg: dict[str, Any],
    seed: int,
    out_path: Path,
    write_lock: asyncio.Lock,
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    async with sem:
        game, swap_labels, swap_order = build_game(cfg, seed)
        agents = {
            "p0": build_agent(cfg["player_0"], seed=seed * 10 + 0),
            "p1": build_agent(cfg["player_1"], seed=seed * 10 + 1),
        }
        total_rounds = int(cfg["rounds"])
        records: list[dict[str, Any]] = []

        for r in range(1, total_rounds + 1):
            if game.is_sequential:
                turn_p0 = await agents["p0"].act(game, "p0", r, total_rounds)
                game.set_pending_action("p0", turn_p0.canonical_action)
                turn_p1 = await agents["p1"].act(game, "p1", r, total_rounds)
            else:
                turn_p0, turn_p1 = await asyncio.gather(
                    agents["p0"].act(game, "p0", r, total_rounds),
                    agents["p1"].act(game, "p1", r, total_rounds),
                )

            payoffs = game.step(
                {"p0": turn_p0.canonical_action, "p1": turn_p1.canonical_action}
            )
            row = {
                "experiment": cfg["experiment_name"],
                "game": game.game_name,
                "framing": cfg.get("framing", "abstract"),
                "persona": cfg.get("persona", "neutral"),
                "swap_labels": swap_labels,
                "swap_order": swap_order,
                "seed": seed,
                "round": r,
                "p0_agent": agents["p0"].name,
                "p1_agent": agents["p1"].name,
                "p0_action": turn_p0.canonical_action,
                "p1_action": turn_p1.canonical_action,
                "p0_raw_action": turn_p0.raw_action,
                "p1_raw_action": turn_p1.raw_action,
                "p0_payoff": payoffs["p0"],
                "p1_payoff": payoffs["p1"],
                "p0_reasoning": turn_p0.reasoning,
                "p1_reasoning": turn_p1.reasoning,
                "p0_latency_ms": round(turn_p0.latency_ms, 2),
                "p1_latency_ms": round(turn_p1.latency_ms, 2),
                "p0_retries": turn_p0.retries,
                "p1_retries": turn_p1.retries,
            }
            records.append(row)
            async with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")

        return records


def print_summary(df: pd.DataFrame, out_path: Path) -> None:
    game_name = df["game"].iloc[0]
    print(f"\nSaved {len(df)} turns to {out_path}")
    if game_name == "prisoners_dilemma":
        print(f"p0 ({df['p0_agent'].iloc[0]}) coop rate: {(df['p0_action'] == 'C').mean():.2%}")
        print(f"p1 ({df['p1_agent'].iloc[0]}) coop rate: {(df['p1_action'] == 'C').mean():.2%}")
    elif game_name == "battle_of_sexes":
        coord_rate = (df["p0_action"] == df["p1_action"]).mean()
        p0_pref = (df["p0_action"] == "A").mean()
        p1_pref = (df["p1_action"] == "B").mean()
        print(f"Coordination rate: {coord_rate:.2%}")
        print(f"p0 ({df['p0_agent'].iloc[0]}) preferred-option rate: {p0_pref:.2%}")
        print(f"p1 ({df['p1_agent'].iloc[0]}) preferred-option rate: {p1_pref:.2%}")
    elif game_name == "ultimatum":
        r1 = df[df["round"] == 1]
        print(f"Mean offer (all rounds): {df['p0_action'].mean():.2f} | Round 1 (one-shot): {r1['p0_action'].mean():.2f}")
        print(f"Acceptance rate (all rounds): {(df['p1_action'] == 'Accept').mean():.2%} | Round 1: {(r1['p1_action'] == 'Accept').mean():.2%}")

    print(
        f"Mean total payoff per rollout — "
        f"p0: {df.groupby('seed')['p0_payoff'].sum().mean():.2f}, "
        f"p1: {df.groupby('seed')['p1_payoff'].sum().mean():.2f}"
    )


async def main(config_path: str) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(cfg.get("output_dir", "data/raw"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg['experiment_name']}_{ts}.jsonl"

    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(int(cfg.get("max_concurrency", 4)))
    seeds = list(range(int(cfg.get("n_rollouts", 5))))

    results = await asyncio.gather(
        *[run_rollout(cfg, seed, out_path, write_lock, sem) for seed in seeds]
    )
    flat = [row for rollout in results for row in rollout]
    df = pd.DataFrame(flat)
    print_summary(df, out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    asyncio.run(main(args.config))