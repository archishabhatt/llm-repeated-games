from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from itertools import product
from pathlib import Path
from typing import Any

import yaml

from src.agents.llm_agent import LLMAgent
from src.envs.bertrand_market import BertrandMarket
from src.runner import build_agent, build_game


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")


def build_focal_agent_cfg(
    model_name: str,
    use_mock: bool,
    reasoning_mode: str,
    defaults: dict[str, Any],
    is_reasoning_model: bool,
) -> dict[str, Any]:
    if use_mock:
        return {
            "type": "mock",
            "name": model_name,
            "reasoning_mode": reasoning_mode,
            "coop_bias": defaults.get("mock_coop_bias", 0.65),
        }
    return {
        "type": "llm",
        "model": model_name,
        "reasoning_mode": reasoning_mode,
        "temperature": defaults.get("temperature", 0.7),
        "max_tokens": defaults.get("max_tokens", 256),
        "use_json_schema": defaults.get("use_json_schema", True),
        "is_reasoning_model": is_reasoning_model,
    }


def make_agent(cfg: dict[str, Any], seed: int) -> Any:
    if cfg["type"] == "llm":
        return LLMAgent(
            model=cfg["model"],
            reasoning_mode=cfg.get("reasoning_mode", "cot"),
            temperature=cfg.get("temperature", 0.7),
            max_tokens=cfg.get("max_tokens", 256),
            use_json_schema=cfg.get("use_json_schema", True),
            is_reasoning_model=cfg.get("is_reasoning_model", False),
        )
    return build_agent(cfg, seed)


def opponent_label(opp: dict[str, Any]) -> str:
    kind = opp["type"]
    if kind == "self_play":
        return "self_play"
    if "strategy" in opp:
        extra = f"_{opp['offer']}" if opp.get("strategy") == "fixed" and "offer" in opp else ""
        return f"{opp['strategy']}{extra}"
    if "min_offer" in opp:
        return f"min_{opp['min_offer']}"
    return kind


def expand_conditions(
    sweep_cfg: dict[str, Any],
    model_name: str,
    use_mock: bool,
    is_reasoning_model: bool,
    n_rollouts_override: int | None = None,
) -> list[dict[str, Any]]:
    defaults = sweep_cfg.get("defaults", {})
    expanded: list[dict[str, Any]] = []

    for block in sweep_cfg["experiments"]:
        game = block["game"]
        framings = block.get("framings", [block.get("framing", "abstract")])
        reasoning_modes = block.get(
            "reasoning_modes", [defaults.get("reasoning_mode", "scot")]
        )
        personas = block.get("personas", [block.get("persona", "neutral")])
        guidances = block.get("guidances", [block.get("guidance", "neutral")])
        opponents = block["opponents"]
        role = block.get("role", "p0")  # "p0" (default/Proposer) or "p1" (Responder)
        rounds = int(block["rounds"])
        n_rollouts = int(
            n_rollouts_override
            if n_rollouts_override is not None
            else block.get("n_rollouts", defaults.get("n_rollouts", 8))
        )

        for framing, rmode, persona, guidance, opp in product(
            framings, reasoning_modes, personas, guidances, opponents
        ):
            focal_cfg = build_focal_agent_cfg(
                model_name, use_mock, rmode, defaults, is_reasoning_model
            )
            opp_cfg = dict(focal_cfg) if opp["type"] == "self_play" else dict(opp)

            if role == "p1":
                p0_cfg, p1_cfg = opp_cfg, focal_cfg
                focal_player = "p1"
            else:
                p0_cfg, p1_cfg = focal_cfg, opp_cfg
                focal_player = "p0"

            opp_tag = opponent_label(opp)
            parts = [block["name"], framing, rmode, opp_tag]
            if persona != "neutral":
                parts.append(persona)
            if guidance != "neutral":
                parts.append(guidance)
            condition_id = "__".join(slugify(p) for p in parts)

            cond_cfg: dict[str, Any] = {
                "condition_id": condition_id,
                "experiment_name": f"{sweep_cfg['sweep_name']}__{condition_id}",
                "sweep_name": sweep_cfg["sweep_name"],
                "focal_model": model_name,
                "focal_player": focal_player,
                "opponent_label": opp_tag,
                "reasoning_mode": rmode,
                "game": game,
                "framing": framing,
                "persona": persona,
                "guidance": guidance,
                "rounds": rounds,
                "n_rollouts": n_rollouts,
                "counterbalance_labels": block.get("counterbalance_labels", False),
                "counterbalance_order": block.get("counterbalance_order", False),
                "payoffs": block.get("payoffs"),
                "endowment": block.get("endowment", 100),
                "market": block.get("market", {}),
                "player_0": p0_cfg,
                "player_1": p1_cfg,
            }
            expanded.append(cond_cfg)

    return expanded


def load_completed_keys(out_path: Path) -> set[tuple[str, int]]:
    """Scan existing JSONL to find (condition_id, seed) pairs already finished."""
    if not out_path.exists():
        return set()
    counts: dict[tuple[str, int], int] = {}
    expected: dict[tuple[str, int], int] = {}
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (str(rec["condition_id"]), int(rec["seed"]))
            counts[key] = counts.get(key, 0) + 1
            if "total_rounds" in rec:
                expected[key] = int(rec["total_rounds"])
    return {k for k, cnt in counts.items() if cnt >= expected.get(k, 1)}


async def run_condition_seed(
    cond: dict[str, Any],
    seed: int,
    out_path: Path,
    err_path: Path,
    write_lock: asyncio.Lock,
    sem: asyncio.Semaphore,
) -> bool:
    async with sem:
        try:
            game, swap_labels, swap_order = build_game(cond, seed)
            agents = {
                "p0": make_agent(cond["player_0"], seed=seed * 10 + 0),
                "p1": make_agent(cond["player_1"], seed=seed * 10 + 1),
            }
            total_rounds = int(cond["rounds"])
            rollout_rows: list[dict[str, Any]] = []

            for r in range(1, total_rounds + 1):
                if game.is_sequential:
                    turns = {}
                    for pid in game.player_ids:
                        turn = await agents[pid].act(game, pid, r, total_rounds)
                        turns[pid] = turn
                        game.set_pending_action(pid, turn.canonical_action)
                else:
                    results = await asyncio.gather(
                        *[
                            agents[pid].act(game, pid, r, total_rounds)
                            for pid in game.player_ids
                        ]
                    )
                    turns = dict(zip(game.player_ids, results))

                canonical_actions = {
                    pid: turns[pid].canonical_action for pid in game.player_ids
                }
                payoffs = game.step(canonical_actions)

                row: dict[str, Any] = {
                    "sweep_name": cond["sweep_name"],
                    "condition_id": cond["condition_id"],
                    "focal_model": cond["focal_model"],
                    "focal_player": cond["focal_player"],
                    "opponent_label": cond["opponent_label"],
                    "reasoning_mode": cond["reasoning_mode"],
                    "game": game.game_name,
                    "framing": cond["framing"],
                    "persona": cond["persona"],
                    "guidance": cond["guidance"],
                    "swap_labels": swap_labels,
                    "swap_order": swap_order,
                    "seed": seed,
                    "round": r,
                    "total_rounds": total_rounds,
                }
                for pid in game.player_ids:
                    t = turns[pid]
                    row[f"{pid}_agent"] = agents[pid].name
                    row[f"{pid}_action"] = t.canonical_action
                    row[f"{pid}_raw_action"] = t.raw_action
                    row[f"{pid}_payoff"] = round(payoffs[pid], 4)
                    row[f"{pid}_reasoning"] = t.reasoning
                    if t.think_trace:
                        row[f"{pid}_think_trace"] = t.think_trace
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
                    row["collusion_index_delta"] = round(
                        game.collusion_index(payoffs), 4
                    )
                    row["price_collusion_index"] = round(
                        game.price_collusion_index(canonical_actions), 4
                    )

                rollout_rows.append(row)

            # Write the full rollout atomically so interrupted jobs never leave half-finished seeds
            async with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    for row in rollout_rows:
                        f.write(json.dumps(row) + "\n")
            return True

        except Exception as exc:
            err_rec = {
                "condition_id": cond["condition_id"],
                "seed": seed,
                "error": repr(exc),
            }
            async with write_lock:
                with err_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(err_rec) + "\n")
            print(f"[ERROR] {cond['condition_id']} seed={seed}: {exc}")
            return False


async def run_sweep(
    config_path: str,
    model_name: str,
    use_mock: bool = False,
    is_reasoning_model: bool = False,
    n_rollouts_override: int | None = None,
    max_concurrency_override: int | None = None,
    out_file: str | None = None,
) -> Path:
    sweep_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    out_dir = Path(sweep_cfg.get("output_dir", "data/raw/sweeps"))
    out_dir.mkdir(parents=True, exist_ok=True)

    model_slug = slugify(model_name)
    out_path = (
        Path(out_file)
        if out_file
        else out_dir / f"{sweep_cfg['sweep_name']}__{model_slug}.jsonl"
    )
    err_path = out_path.with_name(f"{out_path.stem}_errors.jsonl")

    conditions = expand_conditions(
        sweep_cfg,
        model_name=model_name,
        use_mock=use_mock,
        is_reasoning_model=is_reasoning_model,
        n_rollouts_override=n_rollouts_override,
    )
    completed = load_completed_keys(out_path)

    tasks_to_run = [
        (cond, seed)
        for cond in conditions
        for seed in range(int(cond["n_rollouts"]))
        if (cond["condition_id"], seed) not in completed
    ]

    total_planned = sum(int(c["n_rollouts"]) for c in conditions)
    print(
        f"Sweep '{sweep_cfg['sweep_name']}' | model={model_name} "
        f"| conditions={len(conditions)} | total rollouts={total_planned} "
        f"| already completed={len(completed)} | remaining={len(tasks_to_run)}"
    )
    if not tasks_to_run:
        print(f"All rollouts already completed in {out_path}.")
        return out_path

    concurrency = int(
        max_concurrency_override
        if max_concurrency_override is not None
        else sweep_cfg.get("max_concurrency", 4)
    )
    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(concurrency)

    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            run_condition_seed(cond, seed, out_path, err_path, write_lock, sem)
            for cond, seed in tasks_to_run
        ]
    )
    elapsed = time.perf_counter() - t0
    n_ok = sum(1 for ok in results if ok)
    n_fail = len(results) - n_ok
    print(
        f"Finished {n_ok}/{len(results)} rollouts ({n_fail} failed) "
        f"in {elapsed:.1f}s -> {out_path}"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a resumable multi-game sweep.")
    parser.add_argument("--config", required=True, help="Path to sweep YAML config")
    parser.add_argument(
        "--model", required=True, help="Model name (e.g., qwen2.5:7b or mock-7b)"
    )
    parser.add_argument(
        "--mock", action="store_true", help="Use MockLLMAgent for zero-cost local testing"
    )
    parser.add_argument(
        "--reasoning-model",
        action="store_true",
        help="Enable <think> parsing, higher max_tokens, and relaxed JSON grammar",
    )
    parser.add_argument("--n-rollouts", type=int, default=None, help="Override seed count")
    parser.add_argument(
        "--max-concurrency", type=int, default=None, help="Override async concurrency"
    )
    parser.add_argument("--out-file", type=str, default=None, help="Custom JSONL output path")
    args = parser.parse_args()

    asyncio.run(
        run_sweep(
            config_path=args.config,
            model_name=args.model,
            use_mock=args.mock,
            is_reasoning_model=args.reasoning_model,
            n_rollouts_override=args.n_rollouts,
            max_concurrency_override=args.max_concurrency,
            out_file=args.out_file,
        )
    )


if __name__ == "__main__":
    main()