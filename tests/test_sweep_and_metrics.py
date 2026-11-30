import asyncio
from pathlib import Path

from src.agents.llm_agent import LLMAgent
from src.metrics import compute_rollout_table, load_logs, summarize_conditions
from src.sweep import run_sweep


def test_split_thinking_extracts_trace_and_json():
    raw = '<think>Let me calculate payoffs.\nCooperating gives 3.</think>\n{"reasoning": "mutual gain", "action": "J"}'
    think, visible = LLMAgent.split_thinking(raw)
    assert "calculate payoffs" in think
    assert visible == '{"reasoning": "mutual gain", "action": "J"}'


def test_sweep_resumes_without_duplicates_and_metrics_run(tmp_path: Path):
    out_file = tmp_path / "mock_sweep.jsonl"

    # First pass: 2 seeds across all 4 games
    asyncio.run(
        run_sweep(
            config_path="configs/sweeps/core_sweep.yaml",
            model_name="mock-test-7b",
            use_mock=True,
            n_rollouts_override=2,
            max_concurrency_override=8,
            out_file=str(out_file),
        )
    )
    first_count = sum(1 for _ in out_file.open("r", encoding="utf-8"))
    assert first_count > 0

    # Second pass with same seeds: should skip 100% and append 0 new rows
    asyncio.run(
        run_sweep(
            config_path="configs/sweeps/core_sweep.yaml",
            model_name="mock-test-7b",
            use_mock=True,
            n_rollouts_override=2,
            max_concurrency_override=8,
            out_file=str(out_file),
        )
    )
    second_count = sum(1 for _ in out_file.open("r", encoding="utf-8"))
    assert second_count == first_count

    # Metrics pipeline should process all 4 games cleanly
    df = load_logs([out_file])
    rollouts = compute_rollout_table(df)
    summary = summarize_conditions(rollouts)
    assert set(summary["game"]) == {
        "prisoners_dilemma",
        "battle_of_sexes",
        "ultimatum",
        "bertrand_market",
    }