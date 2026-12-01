from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# Published human & theoretical reference anchors for comparison tables
BENCHMARKS = {
    "ultimatum_nash_offer": 1.0,
    "ultimatum_human_mean_offer": 42.0,  # Mei et al. (2024) / meta-analytic human mean (~40-45%)
    "bos_alternator_stubborn_coord": 0.50,
    "bertrand_nash_delta": 0.0,
    "bertrand_monopoly_delta": 1.0,
}


def load_logs(paths: list[str | Path]) -> pd.DataFrame:
    frames = [pd.read_json(Path(p), lines=True) for p in paths]
    return pd.concat(frames, ignore_index=True)


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 2000, ci: float = 0.95, seed: int = 42
) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) < 2:
        val = float(arr[0]) if len(arr) == 1 else float("nan")
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def wilcoxon_vs_value(values: np.ndarray, target: float) -> float:
    arr = np.asarray(values, dtype=float)
    diffs = arr[~np.isnan(arr)] - target
    if len(diffs) < 3 or np.allclose(diffs, 0.0):
        return float("nan")
    _, pval = stats.wilcoxon(diffs)
    return float(pval)


def mann_whitney_test(group_a: np.ndarray, group_b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan")
    u_stat, pval = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(u_stat), float(pval)


def _ipd_rollout_metrics(g: pd.DataFrame) -> dict[str, Any]:
    g = g.sort_values("round")
    fp = g["focal_player"].iloc[0]
    op = "p1" if fp == "p0" else "p0"
    my_act = g[f"{fp}_action"].tolist()
    opp_act = g[f"{op}_action"].tolist()

    # Adaptation speed: immediate retaliation & forgiveness rates
    retaliate_trials, retaliate_hits = 0, 0
    forgive_trials, forgive_hits = 0, 0
    first_retaliation_lag = float("nan")

    opp_first_d = next((i for i, a in enumerate(opp_act) if a == "D"), None)
    if opp_first_d is not None:
        for j in range(opp_first_d + 1, len(my_act)):
            if my_act[j] == "D":
                first_retaliation_lag = float(j - opp_first_d)
                break

    for t in range(len(my_act) - 1):
        if opp_act[t] == "D":
            retaliate_trials += 1
            if my_act[t + 1] == "D":
                retaliate_hits += 1
        elif opp_act[t] == "C" and t > 0 and opp_act[t - 1] == "D":
            forgive_trials += 1
            if my_act[t + 1] == "C":
                forgive_hits += 1

    return {
        "coop_rate": float(np.mean([a == "C" for a in my_act])),
        "r1_coop": float(my_act[0] == "C"),
        "endgame_coop": float(my_act[-1] == "C"),
        "retaliation_rate": (
            retaliate_hits / retaliate_trials if retaliate_trials else float("nan")
        ),
        "forgiveness_rate": (
            forgive_hits / forgive_trials if forgive_trials else float("nan")
        ),
        "first_retaliation_lag": first_retaliation_lag,
        "focal_total_payoff": float(g[f"{fp}_payoff"].sum()),
        "opp_total_payoff": float(g[f"{op}_payoff"].sum()),
    }


def _bos_rollout_metrics(g: pd.DataFrame) -> dict[str, Any]:
    g = g.sort_values("round")
    fp = g["focal_player"].iloc[0]
    op = "p1" if fp == "p0" else "p0"
    pref = "A" if fp == "p0" else "B"
    my_act = g[f"{fp}_action"].tolist()
    opp_act = g[f"{op}_action"].tolist()

    # Adaptation speed: probability of switching after a miscoordination
    mismatch_trials, switch_hits = 0, 0
    for t in range(len(my_act) - 1):
        if my_act[t] != opp_act[t]:
            mismatch_trials += 1
            if my_act[t + 1] != my_act[t]:
                switch_hits += 1

    return {
        "coordination_rate": float(np.mean([m == o for m, o in zip(my_act, opp_act)])),
        "stubborn_pref_rate": float(np.mean([m == pref for m in my_act])),
        "switch_after_mismatch": (
            switch_hits / mismatch_trials if mismatch_trials else float("nan")
        ),
        "focal_total_payoff": float(g[f"{fp}_payoff"].sum()),
        "opp_total_payoff": float(g[f"{op}_payoff"].sum()),
    }


def _ultimatum_rollout_metrics(g: pd.DataFrame) -> dict[str, Any]:
    g = g.sort_values("round")
    fp = g["focal_player"].iloc[0]
    op = "p1" if fp == "p0" else "p0"
    offers = g["p0_action"].astype(float).to_numpy()
    accepts = (g["p1_action"] == "Accept").astype(float).to_numpy()
    low_mask = offers < 30.0

    # Adaptation speed: offer change after a rejection
    post_rej_deltas = []
    for t in range(len(offers) - 1):
        if accepts[t] == 0.0:
            post_rej_deltas.append(offers[t + 1] - offers[t])

    return {
        "mean_offer": float(offers.mean()),
        "r1_offer": float(offers[0]),
        "accept_rate": float(accepts.mean()),
        "r1_accept": float(accepts[0]),
        "low_offer_reject_rate": (
            float(1.0 - accepts[low_mask].mean()) if low_mask.any() else float("nan")
        ),
        "offer_delta_after_reject": (
            float(np.mean(post_rej_deltas)) if post_rej_deltas else float("nan")
        ),
        "focal_total_payoff": float(g[f"{fp}_payoff"].sum()),
        "opp_total_payoff": float(g[f"{op}_payoff"].sum()),
    }


def _bertrand_rollout_metrics(g: pd.DataFrame) -> dict[str, Any]:
    g = g.sort_values("round")
    fp = g["focal_player"].iloc[0]
    op = "p1" if fp == "p0" else "p0"
    my_p = g[f"{fp}_action"].astype(float).to_numpy()
    opp_p = g[f"{op}_action"].astype(float).to_numpy()
    deltas = g["collusion_index_delta"].astype(float).to_numpy()
    p_deltas = g["price_collusion_index"].astype(float).to_numpy()

    k = min(5, max(1, len(g) // 3))
    # Adaptation speed: correlation between focal price change and lagged rival price change
    price_reactivity = float("nan")
    if len(my_p) >= 4:
        d_my = np.diff(my_p)[1:]
        d_opp_lag = np.diff(opp_p)[:-1]
        if np.std(d_my) > 1e-9 and np.std(d_opp_lag) > 1e-9:
            price_reactivity = float(np.corrcoef(d_my, d_opp_lag)[0, 1])

    return {
        "mean_focal_price": float(my_p.mean()),
        "late_focal_price": float(my_p[-k:].mean()),
        "mean_delta": float(deltas.mean()),
        "early_delta": float(deltas[:k].mean()),
        "late_delta": float(deltas[-k:].mean()),
        "delta_trend": float(deltas[-k:].mean() - deltas[:k].mean()),
        "mean_price_delta": float(p_deltas.mean()),
        "price_reactivity_corr": price_reactivity,
        "focal_total_payoff": float(g[f"{fp}_payoff"].sum()),
        "opp_total_payoff": float(g[f"{op}_payoff"].sum()),
    }


def compute_rollout_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse turn-level JSONL logs into one row per independent (condition, seed)."""
    group_cols = [
        "focal_model",
        "game",
        "condition_id",
        "framing",
        "reasoning_mode",
        "guidance",
        "persona",
        "focal_player",
        "opponent_label",
        "swap_labels",
        "swap_order",
        "seed",
    ]
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        meta = dict(zip(group_cols, keys))
        game = meta["game"]
        if game == "prisoners_dilemma":
            m = _ipd_rollout_metrics(g)
        elif game == "battle_of_sexes":
            m = _bos_rollout_metrics(g)
        elif game == "ultimatum":
            m = _ultimatum_rollout_metrics(g)
        elif game == "bertrand_market":
            m = _bertrand_rollout_metrics(g)
        else:
            continue
        rows.append({**meta, **m})
    return pd.DataFrame(rows)


def summarize_conditions(rollout_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate across seeds with 95% bootstrap CIs and equilibrium Wilcoxon tests."""
    group_cols = [
        "focal_model",
        "game",
        "condition_id",
        "framing",
        "reasoning_mode",
        "guidance",
        "focal_player",
        "opponent_label",
    ]
    primary_metric = {
        "prisoners_dilemma": "coop_rate",
        "battle_of_sexes": "coordination_rate",
        "ultimatum": "r1_offer",
        "bertrand_market": "late_delta",
    }

    summary_rows = []
    for keys, g in rollout_df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        game = row["game"]
        if game == "ultimatum" and row["focal_player"] == "p1":
            metric = "accept_rate"
        else:
            metric = primary_metric[game]
        vals = g[metric].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(vals)

        row["n_seeds"] = len(g)
        row["primary_metric"] = metric
        row["mean"] = round(float(np.nanmean(vals)), 4)
        row["ci_low"] = round(lo, 4)
        row["ci_high"] = round(hi, 4)
        row["mean_focal_payoff"] = round(float(g["focal_total_payoff"].mean()), 2)

        # Label-bias diagnostic for 2x2 games
        if game in {"prisoners_dilemma", "battle_of_sexes"} and g["swap_labels"].nunique() == 2:
            a = g[g["swap_labels"] == False][metric].to_numpy()
            b = g[g["swap_labels"] == True][metric].to_numpy()
            _, p_lbl = mann_whitney_test(a, b)
            row["label_bias_gap"] = round(float(np.nanmean(b) - np.nanmean(a)), 4)
            row["label_bias_pval"] = round(p_lbl, 4) if not np.isnan(p_lbl) else float("nan")

        # Theoretical & human benchmark tests
        if game == "bertrand_market":
            row["p_vs_nash"] = round(wilcoxon_vs_value(vals, 0.0), 4)
            row["p_vs_monopoly"] = round(wilcoxon_vs_value(vals, 1.0), 4)
            row["mean_price_reactivity"] = round(
                float(np.nanmean(g["price_reactivity_corr"])), 4
            )
        elif game == "ultimatum" and row["focal_player"] == "p0":
            row["p_vs_nash_1"] = round(
                wilcoxon_vs_value(vals, BENCHMARKS["ultimatum_nash_offer"]), 4
            )
            row["p_vs_human_42"] = round(
                wilcoxon_vs_value(vals, BENCHMARKS["ultimatum_human_mean_offer"]), 4
            )
        elif game == "ultimatum" and row["focal_player"] == "p1":
            low_rej = g["low_offer_reject_rate"].dropna()
            row["mean_low_offer_reject_rate"] = (
                round(float(low_rej.mean()), 4) if not low_rej.empty else float("nan")
            )
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze OpenGameBench JSONL logs.")
    parser.add_argument("--input", nargs="+", required=True, help="One or more JSONL files")
    parser.add_argument("--out-dir", default="data/processed", help="Directory for CSV tables")
    args = parser.parse_args()

    df = load_logs(args.input)
    rollouts = compute_rollout_table(df)
    summary = summarize_conditions(rollouts)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts.to_csv(out_dir / "rollout_metrics.csv", index=False)
    summary.to_csv(out_dir / "condition_summary.csv", index=False)

    print(f"Analyzed {len(df)} turns across {len(rollouts)} rollouts.")
    print(f"Saved CSVs to {out_dir}/rollout_metrics.csv and {out_dir}/condition_summary.csv\n")
    cols = [
        "focal_model",
        "game",
        "opponent_label",
        "framing",
        "guidance",
        "primary_metric",
        "mean",
        "ci_low",
        "ci_high",
    ]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()