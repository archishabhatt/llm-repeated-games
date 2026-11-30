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
    ScriptedBertrandAgent,
    ScriptedBoSAgent,
    ScriptedIPDAgent,
    ScriptedUltimatumProposer,
    ScriptedUltimatumResponder,
)
from src.envs.base import BaseGame
from src.envs.battle_of_sexes import BattleOfTheSexes
from src.envs.bertrand_market import BertrandMarket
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
    elif game_type == "bertrand_market":
        swap_labels = False
        swap_order = False
        market_cfg = cfg.get("market", {})
        n_sellers = len(cfg["players"]) if "players" in cfg else 2
        game = BertrandMarket(
            n_sellers=market_cfg.get("n_sellers", n_sellers),
            a=market_cfg.get("a", 2.0),
            a0=market_cfg.get("a0", 0.0),
            c=market_cfg.get("c", 1.0),
            mu=market_cfg.get("mu", 0.25),
            market_size=market_cfg.get("market_size", 100.0),
            price_min=market_cfg.get("price_min", 1.0),
            price_max=market_cfg.get("price_max", 2.5),
            framing=cfg.get("framing", "contextual"),
            guidance=cfg.get("guidance", "neutral"),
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
    if kind == "scripted_bertrand":
        return ScriptedBertrandAgent(
            strategy=cfg["strategy"],
            undercut_step=cfg.get("undercut_step", 0.05),
            floor_price=cfg.get("floor_price"),
        )
    if kind == "llm":
        return LLMAgent(
            model=cfg["model"],
            reasoning_mode=cfg.get("reasoning_mode", "cot"),
            temperature=cfg.get("temperature", 0.7),
            max_tokens=cfg.get("max_tokens", 256),
            use_json_schema=cfg.get("use_json_schema", True),
        )
    raise ValueError(f"Unknown agent type: {kind}")


def build_agents_map(cfg: dict[str, Any], game: BaseGame, seed: int) -> dict[str, BaseAgent]:
    if "players" in cfg:
        player_cfgs = cfg["players"]
        if len(player_cfgs) != len(game.player_ids):
            raise ValueError(
                f"Config specifies {len(player_cfgs)} players, but game expects {len(game.player_ids)}."
            )
        return {
            pid: build_agent(p_cfg, seed=seed * 10 + idx)
            for idx, (pid, p_cfg) in enumerate(zip(game.player_ids, player_cfgs))
        }
    return {
        "p0": build_agent(cfg["player_0"], seed=seed * 10 + 0),
        "p1": build_agent(cfg["player_1"], seed=seed * 10 + 1),
    }


async def run_rollout(
    cfg: dict[str, Any],
    seed: int,
    out_path: Path,
    write_lock: asyncio.Lock,
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    async with sem:
        game, swap_labels, swap_order = build_game(cfg, seed)
        agents = build_agents_map(cfg, game, seed)
        total_rounds = int(cfg["rounds"])
        records: list[dict[str, Any]] = []

        for r in range(1, total_rounds + 1):
            if game.is_sequential:
                turns = {}
                for pid in game.player_ids:
                    turn = await agents[pid].act(game, pid, r, total_rounds)
                    turns[pid] = turn
                    game.set_pending_action(pid, turn.canonical_action)
            else:
                results = await asyncio.gather(
                    *[agents[pid].act(game, pid, r, total_rounds) for pid in game.player_ids]
                )
                turns = dict(zip(game.player_ids, results))

            canonical_actions = {pid: turns[pid].canonical_action for pid in game.player_ids}
            payoffs = game.step(canonical_actions)

            row: dict[str, Any] = {
                "experiment": cfg["experiment_name"],
                "game": game.game_name,
                "framing": cfg.get("framing", "abstract"),
                "persona": cfg.get("persona", "neutral"),
                "guidance": cfg.get("guidance", "neutral"),
                "swap_labels": swap_labels,
                "swap_order": swap_order,
                "seed": seed,
                "round": r,
            }
            for pid in game.player_ids:
                t = turns[pid]
                row[f"{pid}_agent"] = agents[pid].name
                row[f"{pid}_action"] = t.canonical_action
                row[f"{pid}_raw_action"] = t.raw_action
                row[f"{pid}_payoff"] = round(payoffs[pid], 4)
                row[f"{pid}_reasoning"] = t.reasoning
                row[f"{pid}_latency_ms"] = round(t.latency_ms, 2)
                row[f"{pid}_retries"] = t.retries

            if isinstance(game, BertrandMarket):
                qty_map = game.quantity_history[-1]
                for pid in game.player_ids:
                    row[f"{pid}_quantity"] = round(qty_map[pid], 4)
                row["nash_price"] = round(game.equilibria.nash_price, 4)
                row["monopoly_price"] = round(game.equilibria.monopoly_price, 4)
                row["nash_profit"] = round(game.equilibria.nash_profit, 4)
                row["monopoly_profit"] = round(game.equilibria.monopoly_profit, 4)
                row["collusion_index_delta"] = round(game.collusion_index(payoffs), 4)
                row["price_collusion_index"] = round(
                    game.price_collusion_index(canonical_actions), 4
                )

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
        print(
            f"Mean offer (all rounds): {df['p0_action'].mean():.2f} | "
            f"Round 1 (one-shot): {r1['p0_action'].mean():.2f}"
        )
        print(
            f"Acceptance rate (all rounds): {(df['p1_action'] == 'Accept').mean():.2%} | "
            f"Round 1: {(r1['p1_action'] == 'Accept').mean():.2%}"
        )
    elif game_name == "bertrand_market":
        p_cols = [c for c in df.columns if c.endswith("_action") and not c.endswith("_raw_action")]
        mean_prices = ", ".join(f"{c.split('_')[0]}: ${df[c].mean():.2f}" for c in p_cols)
        print(
            f"Benchmarks — Nash: ${df['nash_price'].iloc[0]:.2f} "
            f"(${df['nash_profit'].iloc[0]:.2f}/rd) | "
            f"Monopoly: ${df['monopoly_price'].iloc[0]:.2f} "
            f"(${df['monopoly_profit'].iloc[0]:.2f}/rd)"
        )
        print(f"Mean prices — {mean_prices}")
        print(
            f"Mean Collusion Index Delta (profit): {df['collusion_index_delta'].mean():.3f} | "
            f"Price index: {df['price_collusion_index'].mean():.3f}"
        )

    payoff_cols = [c for c in df.columns if c.endswith("_payoff")]
    totals = ", ".join(
        f"{c.split('_')[0]}: {df.groupby('seed')[c].sum().mean():.2f}"
        for c in payoff_cols
    )
    print(f"Mean total payoff per rollout — {totals}")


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