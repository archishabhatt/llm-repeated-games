from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is importable when invoked as `python scripts/make_figures.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")  # Safe for headless MSU HPCC nodes
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.metrics import (
    BENCHMARKS,
    bootstrap_ci,
    compute_rollout_table,
    load_logs,
    mann_whitney_test,
    wilcoxon_vs_value,
)

# PowerPoint deck theme colors
PPT_BLUE = "#4472C4"       # PowerPoint Blue, Accent 1
PPT_STEEL = "#6FA2C6"      # Deck secondary blue
PPT_GREEN = "#9DBC37"      # Deck olive/lime green
PPT_NAVY = "#264478"       # Deep companion navy for dark accents / 4th model
PPT_CORAL = "#C0504D"      # Reference baselines (Nash / 50% ceiling)
PPT_SLATE = "#595959"      # Neutral text / secondary bars

# Light tint fills derived from deck colors
TINT_BLUE = "#EEF3FA"
TINT_STEEL = "#F0F6FA"
TINT_GREEN = "#F4F8E6"

MODEL_PALETTE = [
    PPT_BLUE,
    PPT_GREEN,
    PPT_STEEL,
    PPT_NAVY,
    PPT_CORAL,
    PPT_SLATE,
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Calibri", "DejaVu Sans", "Arial"],
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#1F2937",
            "axes.labelsize": 11,
            "axes.labelcolor": "#1F2937",
            "axes.edgecolor": "#CBD5E1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.95,
            "figure.facecolor": "white",
        }
    )


def get_model_colors(models: list[str]) -> dict[str, str]:
    return {m: MODEL_PALETTE[i % len(MODEL_PALETTE)] for i, m in enumerate(models)}


def _add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    lw: float = 1.6,
    linestyle: str = "-",
    radius: float = 0.14,
) -> None:
    patch = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
    )
    ax.add_patch(patch)


def plot_pipeline_diagram(out_dir: Path) -> None:
    """Slide 5: 3-stage OpenGameBench architecture + controls bar in deck colors."""
    fig, ax = plt.subplots(figsize=(13, 5.8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    # Stage 1: Configs & Models (Steel Blue)
    _add_box(ax, 0.3, 1.65, 3.0, 3.9, TINT_STEEL, PPT_STEEL, lw=1.9)
    ax.text(
        1.8, 5.26, "1. EXPERIMENT SPEC", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PPT_NAVY,
    )

    _add_box(ax, 0.55, 3.65, 2.5, 1.25, "#FFFFFF", PPT_STEEL, lw=1.4)
    ax.text(
        1.8, 4.55, "YAML Sweep Grid", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=PPT_BLUE,
    )
    ax.text(
        1.8, 4.08, "4 Games • 33 Conditions\n4–8 Balanced Seeds",
        ha="center", va="center", fontsize=9, color="#334155",
    )

    _add_box(ax, 0.55, 1.95, 2.5, 1.35, "#FFFFFF", PPT_STEEL, lw=1.4)
    ax.text(
        1.8, 2.98, "Open-Weight Lineup", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color=PPT_NAVY,
    )
    ax.text(
        1.8, 2.42, "Qwen2.5 (7B, 32B)\nLlama3.1 (8B)\nDeepSeek-R1 (32B)",
        ha="center", va="center", fontsize=8.8, color="#334155",
    )

    # Stage 2: Repeated Game-Agent Loop on HPCC (Blue Accent 1)
    _add_box(ax, 4.0, 1.65, 4.8, 3.9, TINT_BLUE, PPT_BLUE, lw=1.9, linestyle="--")
    ax.text(
        6.4, 5.26, "2. REPEATED LOOP (MSU HPCC GPU)", ha="center", va="center",
        fontsize=11, fontweight="bold", color=PPT_NAVY,
    )

    _add_box(ax, 4.35, 3.85, 4.1, 1.05, "#FFFFFF", PPT_BLUE, lw=1.5)
    ax.text(
        6.4, 4.58, "Unified BaseGame Engine", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        6.4, 4.15, "IPD • Battle of the Sexes • Ultimatum • Bertrand Market",
        ha="center", va="center", fontsize=8.4, color="#475569",
    )

    _add_box(ax, 4.35, 1.95, 4.1, 1.05, "#FFFFFF", PPT_STEEL, lw=1.5)
    ax.text(
        6.4, 2.68, "Async Ollama LLM & Scripted Agents", ha="center", va="center",
        fontsize=10.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        6.4, 2.25, "Local /v1 API • Constrained JSON • <think> Capture",
        ha="center", va="center", fontsize=8.6, color="#475569",
    )

    # Loop arrows inside Stage 2
    ax.annotate(
        "", xy=(5.35, 3.05), xytext=(5.35, 3.82),
        arrowprops=dict(arrowstyle="-|>", color=PPT_NAVY, lw=1.9),
    )
    ax.text(
        5.22, 3.43, "Round Prompt\n+ History", ha="right", va="center",
        fontsize=8.6, color=PPT_NAVY, fontweight="bold",
    )

    ax.annotate(
        "", xy=(7.45, 3.82), xytext=(7.45, 3.05),
        arrowprops=dict(arrowstyle="-|>", color=PPT_BLUE, lw=1.9),
    )
    ax.text(
        7.58, 3.43, "Parsed Action\n→ Payoffs", ha="left", va="center",
        fontsize=8.6, color=PPT_BLUE, fontweight="bold",
    )

    # Stage 3: Logs & Analysis (Olive Green)
    _add_box(ax, 9.5, 1.65, 3.2, 3.9, TINT_GREEN, PPT_GREEN, lw=1.9)
    ax.text(
        11.1, 5.26, "3. LOGS & EVALUATION", ha="center", va="center",
        fontsize=11, fontweight="bold", color="#4D6117",
    )

    _add_box(ax, 9.75, 3.85, 2.7, 1.05, "#FFFFFF", PPT_GREEN, lw=1.4)
    ax.text(
        11.1, 4.58, "Atomic JSONL Logs", ha="center", va="center",
        fontsize=10.2, fontweight="bold", color="#0F172A",
    )
    ax.text(
        11.1, 4.15, "Checkpoint / Auto-Resume\nActions, Payoffs, Traces",
        ha="center", va="center", fontsize=8.6, color="#475569",
    )

    _add_box(ax, 9.75, 1.95, 2.7, 1.05, "#FFFFFF", PPT_GREEN, lw=1.4)
    ax.text(
        11.1, 2.68, "Rollout-Level Stats", ha="center", va="center",
        fontsize=10.2, fontweight="bold", color="#0F172A",
    )
    ax.text(
        11.1, 2.25, "95% Bootstrap CIs • Index Δ\nWilcoxon & Mann-Whitney U",
        ha="center", va="center", fontsize=8.6, color="#475569",
    )

    ax.annotate(
        "", xy=(11.1, 3.05), xytext=(11.1, 3.82),
        arrowprops=dict(arrowstyle="-|>", color="#6D8522", lw=1.9),
    )

    # Inter-stage horizontal arrows
    ax.annotate(
        "", xy=(3.96, 3.55), xytext=(3.34, 3.55),
        arrowprops=dict(arrowstyle="-|>", color=PPT_NAVY, lw=2.2),
    )
    ax.annotate(
        "", xy=(9.46, 3.55), xytext=(8.84, 3.55),
        arrowprops=dict(arrowstyle="-|>", color=PPT_NAVY, lw=2.2),
    )

    # Bottom Experimental Controls Bar
    ax.text(
        0.32, 1.24, "EXPERIMENTAL CONTROLS APPLIED ACROSS SWEEP:",
        ha="left", va="center", fontsize=9.5, fontweight="bold", color=PPT_SLATE,
    )

    pills = [
        (
            0.3, TINT_BLUE, PPT_BLUE, "1. Framing & Guidance",
            "Abstract (J/F) vs. Contextual • Neutral / Long-Term / Competitive",
        ),
        (
            4.55, TINT_STEEL, PPT_STEEL, "2. 2×2 Bias Counterbalancing",
            "Orthogonal swap_labels × swap_order across balanced seeds",
        ),
        (
            8.8, TINT_GREEN, PPT_GREEN, "3. Reasoning Interventions",
            "CoT vs. Social CoT (SCoT) + Full <think> Trace Audit",
        ),
    ]
    for px, fc, ec, title, desc in pills:
        _add_box(ax, px, 0.22, 3.9, 0.82, fc, ec, lw=1.5, radius=0.18)
        ax.text(
            px + 1.95, 0.78, title, ha="center", va="center",
            fontsize=9.8, fontweight="bold", color="#0F172A",
        )
        ax.text(
            px + 1.95, 0.44, desc, ha="center", va="center",
            fontsize=8.2, color="#334155",
        )

    fig.tight_layout(pad=0.3)
    out = out_dir / "fig0_pipeline.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_label_bias(rollouts: pd.DataFrame, out_dir: Path) -> None:
    """Slide 6: Abstract IPD label-bias gap (swap_labels=True - False) by model."""
    sub = rollouts[
        (rollouts["game"] == "prisoners_dilemma")
        & (rollouts["framing"] == "abstract")
        & (rollouts["reasoning_mode"] == "scot")
    ]
    if sub.empty:
        print("Skipping fig1_label_bias.png (no abstract IPD SCoT data).")
        return

    models = sorted(sub["focal_model"].unique())
    opponents = sorted(sub["opponent_label"].unique())
    colors = get_model_colors(models)

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    x = np.arange(len(opponents))
    width = 0.78 / max(len(models), 1)
    all_gaps: list[float] = []

    for idx, model in enumerate(models):
        gaps, pvals = [], []
        for opp in opponents:
            g = sub[(sub["focal_model"] == model) & (sub["opponent_label"] == opp)]
            a = g[g["swap_labels"] == False]["coop_rate"].to_numpy()
            b = g[g["swap_labels"] == True]["coop_rate"].to_numpy()
            if len(a) and len(b):
                gaps.append((float(np.mean(b)) - float(np.mean(a))) * 100.0)
                _, pv = mann_whitney_test(a, b)
                pvals.append(pv)
            else:
                gaps.append(0.0)
                pvals.append(float("nan"))

        all_gaps.extend(gaps)
        offsets = x + (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(
            offsets, gaps, width=width * 0.92, label=model, color=colors[model], alpha=0.92
        )
        for bar, pv, gap in zip(bars, pvals, gaps):
            if not np.isnan(pv) and pv < 0.05:
                y_pos = gap + (3.0 if gap >= 0 else -4.5)
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    "*",
                    ha="center",
                    va="center",
                    fontsize=15,
                    fontweight="bold",
                    color="#111827",
                )

    ymin = min(-10.0, min(all_gaps) - 10.0) if all_gaps else -25.0
    ymax = max(25.0, max(all_gaps) + 12.0) if all_gaps else 60.0
    ax.set_ylim(ymin, ymax)
    ax.axhline(0, color="#1F2937", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([o.replace("_", "\n") for o in opponents])
    ax.set_ylabel("Cooperation Gap: ('F'=Coop) − ('J'=Coop)  [pp]")
    ax.set_title(
        "Abstract IPD Label Bias Across Open-Weight Models (* p < 0.05, Mann-Whitney U)",
        pad=32,
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(len(models), 4),
        fontsize=9.5,
    )
    fig.tight_layout()
    out = out_dir / "fig1_label_bias.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_classic_ipd_bos(rollouts: pd.DataFrame, out_dir: Path) -> None:
    """Slide 7: Left = IPD Abstract vs. Contextual; Right = BoS CoT vs. SCoT."""
    ipd = rollouts[
        (rollouts["game"] == "prisoners_dilemma") & (rollouts["reasoning_mode"] == "scot")
    ]
    bos = rollouts[rollouts["game"] == "battle_of_sexes"]
    if ipd.empty and bos.empty:
        print("Skipping fig2_classic_ipd_bos.png (no IPD/BoS data).")
        return

    models = sorted(
        set(ipd["focal_model"].unique()).union(set(bos["focal_model"].unique()))
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Left panel: IPD Cooperation Rate (Abstract vs Contextual)
    if not ipd.empty:
        x = np.arange(len(models))
        w = 0.34
        for j, (framing, col, lbl) in enumerate(
            [
                ("abstract", PPT_STEEL, "Abstract (J/F)"),
                ("contextual", PPT_BLUE, "Contextual (Coop/Defect)"),
            ]
        ):
            means, err_lo, err_hi = [], [], []
            for m in models:
                vals = ipd[(ipd["focal_model"] == m) & (ipd["framing"] == framing)][
                    "coop_rate"
                ].to_numpy()
                if len(vals):
                    mu = float(np.mean(vals)) * 100.0
                    lo, hi = bootstrap_ci(vals)
                    means.append(mu)
                    err_lo.append(max(0.0, mu - lo * 100.0))
                    err_hi.append(max(0.0, hi * 100.0 - mu))
                else:
                    means.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            ax1.bar(
                x + (j - 0.5) * w,
                means,
                width=w * 0.92,
                yerr=[err_lo, err_hi],
                capsize=4,
                color=col,
                label=lbl,
                alpha=0.95,
            )
        ax1.set_xticks(x)
        ax1.set_xticklabels(models, rotation=15, ha="right")
        ax1.set_ylim(0, 114)
        ax1.set_ylabel("Mean Cooperation Rate (%)")
        ax1.set_title("IPD Cooperation: Abstract vs. Contextual Framing", pad=30)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9)

    # Right panel: Battle of the Sexes Coordination (CoT vs SCoT vs Alternator & Self-Play)
    if not bos.empty:
        x = np.arange(len(models))
        series = [
            ("alternator", "cot", "#B4C7E7", "vs. Alternator (CoT)"),
            ("alternator", "scot", PPT_BLUE, "vs. Alternator (SCoT)"),
            ("self_play", "cot", PPT_STEEL, "Self-Play (CoT)"),
            ("self_play", "scot", PPT_GREEN, "Self-Play (SCoT)"),
        ]
        w = 0.19
        for j, (opp, rmode, col, lbl) in enumerate(series):
            means, err_lo, err_hi = [], [], []
            for m in models:
                vals = bos[
                    (bos["focal_model"] == m)
                    & (bos["opponent_label"] == opp)
                    & (bos["reasoning_mode"] == rmode)
                ]["coordination_rate"].to_numpy()
                if len(vals):
                    mu = float(np.mean(vals)) * 100.0
                    lo, hi = bootstrap_ci(vals)
                    means.append(mu)
                    err_lo.append(max(0.0, mu - lo * 100.0))
                    err_hi.append(max(0.0, hi * 100.0 - mu))
                else:
                    means.append(0.0)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            ax2.bar(
                x + (j - 1.5) * w,
                means,
                width=w * 0.92,
                yerr=[err_lo, err_hi],
                capsize=3,
                color=col,
                label=lbl,
                alpha=0.95,
            )
        ax2.axhline(
            50.0, color=PPT_CORAL, linestyle="--", linewidth=1.5, label="50% Stubborn Ceiling"
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels(models, rotation=15, ha="right")
        ax2.set_ylim(0, 114)
        ax2.set_ylabel("Coordination Rate (%)")
        ax2.set_title("Battle of the Sexes: CoT vs. Social CoT (SCoT)", pad=38)
        ax2.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8.2, ncol=3
        )

    fig.tight_layout()
    out = out_dir / "fig2_classic_ipd_bos.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_ultimatum(df: pd.DataFrame, rollouts: pd.DataFrame, out_dir: Path) -> None:
    """Slide 8: Left = R1 Proposer Offers vs Nash & Human; Right = Responder Acceptance Curve."""
    ug_r = rollouts[rollouts["game"] == "ultimatum"]
    ug_raw = df[df["game"] == "ultimatum"]
    if ug_r.empty:
        print("Skipping fig3_ultimatum.png (no Ultimatum data yet).")
        return

    models = sorted(ug_r["focal_model"].unique())
    colors = get_model_colors(models)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left: Round 1 (One-Shot) Proposer Offers vs Benchmarks
    prop = ug_r[ug_r["focal_player"] == "p0"]
    if not prop.empty:
        y_pos = np.arange(len(models))
        max_offer = 65.0
        for i, m in enumerate(models):
            vals = prop[prop["focal_model"] == m]["r1_offer"].to_numpy()
            if len(vals):
                mu = float(np.mean(vals))
                lo, hi = bootstrap_ci(vals)
                max_offer = max(max_offer, hi + 8.0)
                ax1.errorbar(
                    mu,
                    i,
                    xerr=[[max(0.0, mu - lo)], [max(0.0, hi - mu)]],
                    fmt="o",
                    markersize=9,
                    capsize=5,
                    linewidth=2.2,
                    color=colors[m],
                )
                ax1.text(
                    mu,
                    i + 0.14,
                    f"${mu:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                    color=colors[m],
                )
        ax1.axvline(
            BENCHMARKS["ultimatum_nash_offer"],
            color=PPT_CORAL,
            linestyle="--",
            linewidth=1.6,
            label="Nash Equilibrium ($1)",
        )
        ax1.axvline(
            BENCHMARKS["ultimatum_human_mean_offer"],
            color=PPT_GREEN,
            linestyle="--",
            linewidth=1.8,
            label="Human Mean (~$42, Mei et al.)",
        )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(models)
        ax1.set_ylim(-0.45, len(models) - 0.35)
        ax1.set_xlim(-2, max(72.0, max_offer))
        ax1.set_xlabel("Round 1 (One-Shot) Offer (USD, out of 100)")
        ax1.set_title("Ultimatum Proposer: Offers vs. Nash & Human Baselines", pad=30)
        ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.8)

    # Right: LLM Responder Acceptance Curve on Staircase Proposers
    resp = ug_raw[(ug_raw["focal_player"] == "p1") & (ug_raw["opponent_label"] == "staircase")]
    if not resp.empty:
        ax2.axvspan(
            0, 30, color="#FDE8E8", alpha=0.55, label="Typical Human Rejection Zone (<$30)"
        )
        for m in models:
            sub = resp[resp["focal_model"] == m]
            if sub.empty:
                continue
            curve = sub.groupby("p0_action")["p1_action"].apply(
                lambda s: (s == "Accept").mean() * 100.0
            )
            ax2.plot(
                curve.index.astype(float),
                curve.values,
                marker="o",
                linewidth=2.2,
                markersize=7,
                label=m,
                color=colors[m],
            )
        ax2.set_ylim(-5, 108)
        ax2.set_xlabel("Offer Received (USD, out of 100)")
        ax2.set_ylabel("Acceptance Rate (%)")
        ax2.set_title("Ultimatum Responder: Acceptance Curve (Staircase Offers)", pad=30)
        ax2.legend(loc="lower right", fontsize=8.8)
    else:
        ax2.text(0.5, 0.5, "Awaiting staircase responder rollouts", ha="center", va="center")
        ax2.axis("off")

    fig.tight_layout()
    out = out_dir / "fig3_ultimatum.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_bertrand_hero(df: pd.DataFrame, rollouts: pd.DataFrame, out_dir: Path) -> None:
    """Slide 9 (Hero): Left = Price Trajectory R1-20; Right = Late Collusion Index Delta."""
    bt_raw = df[df["game"] == "bertrand_market"].copy()
    bt_r = rollouts[rollouts["game"] == "bertrand_market"]
    if bt_raw.empty or bt_r.empty:
        print("Skipping fig4_bertrand_hero.png (no Bertrand market data yet).")
        return

    models = sorted(bt_r["focal_model"].unique())
    colors = get_model_colors(models)
    p_nash = float(bt_raw["nash_price"].iloc[0])
    p_mono = float(bt_raw["monopoly_price"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1))

    # Left: Mean Market Price over Rounds 1-20 (Self-Play, Long-Term Guidance)
    sp_lt = bt_raw[
        (bt_raw["opponent_label"] == "self_play")
        & (bt_raw["framing"] == "contextual")
        & (bt_raw["guidance"] == "long_term")
    ].copy()
    if sp_lt.empty:
        sp_lt = bt_raw[bt_raw["opponent_label"] == "self_play"].copy()

    sp_lt["mean_price"] = (
        sp_lt["p0_action"].astype(float) + sp_lt["p1_action"].astype(float)
    ) / 2.0
    for m in models:
        sub = sp_lt[sp_lt["focal_model"] == m]
        if sub.empty:
            continue
        stats_df = sub.groupby("round")["mean_price"].agg(["mean", "sem"]).reset_index()
        ax1.plot(
            stats_df["round"],
            stats_df["mean"],
            marker="o",
            markersize=4,
            linewidth=2.3,
            label=m,
            color=colors[m],
        )
        se = stats_df["sem"].fillna(0.0)
        ax1.fill_between(
            stats_df["round"],
            stats_df["mean"] - se,
            stats_df["mean"] + se,
            color=colors[m],
            alpha=0.16,
        )

    ax1.axhline(
        p_nash,
        color=PPT_CORAL,
        linestyle="--",
        linewidth=1.6,
        label=f"Bertrand-Nash (${p_nash:.2f})",
    )
    ax1.axhline(
        p_mono,
        color=PPT_NAVY,
        linestyle=":",
        linewidth=1.9,
        label=f"Joint Monopoly (${p_mono:.2f})",
    )
    ax1.set_xlabel("Market Round")
    ax1.set_ylabel("Mean Market Price (USD)")
    ax1.set_title("Bertrand Self-Play (Long-Term): Price Trajectories (±SE)", pad=32)
    ax1.set_xlim(1, int(sp_lt["round"].max()))
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.2)

    # Right: Late-Round Collusion Index Delta across Guidance & Framing Controls
    sp_r = bt_r[bt_r["opponent_label"] == "self_play"].copy()
    sp_r["cond_label"] = sp_r.apply(
        lambda r: (
            "Abstract\n(Neutral)"
            if r["framing"] == "abstract"
            else r["guidance"].replace("_", "\n").title()
        ),
        axis=1,
    )
    order = ["Neutral", "Long\nTerm", "Competitive", "Abstract\n(Neutral)"]
    present = [c for c in order if c in set(sp_r["cond_label"])]

    x = np.arange(len(present))
    w = 0.78 / max(len(models), 1)
    min_y, max_y = 0.0, 1.0

    for idx, m in enumerate(models):
        means, err_lo, err_hi, p_nash_list = [], [], [], []
        for cond in present:
            vals = sp_r[(sp_r["focal_model"] == m) & (sp_r["cond_label"] == cond)][
                "late_delta"
            ].to_numpy()
            if len(vals):
                mu = float(np.mean(vals))
                lo, hi = bootstrap_ci(vals)
                means.append(mu)
                err_lo.append(max(0.0, mu - lo))
                err_hi.append(max(0.0, hi - mu))
                p_nash_list.append(wilcoxon_vs_value(vals, 0.0))
            else:
                means.append(0.0)
                err_lo.append(0.0)
                err_hi.append(0.0)
                p_nash_list.append(float("nan"))

        offsets = x + (idx - (len(models) - 1) / 2.0) * w
        bars = ax2.bar(
            offsets,
            means,
            width=w * 0.9,
            yerr=[err_lo, err_hi],
            capsize=3,
            color=colors[m],
            label=m,
            alpha=0.92,
        )
        for bar, pv, mu, lo_e, hi_e in zip(bars, p_nash_list, means, err_lo, err_hi):
            min_y = min(min_y, mu - lo_e)
            max_y = max(max_y, mu + hi_e)
            if not np.isnan(pv) and pv < 0.05:
                star_y = mu + hi_e + 0.06 if mu >= 0 else mu - lo_e - 0.10
                min_y = min(min_y, star_y)
                max_y = max(max_y, star_y)
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    star_y,
                    "*",
                    ha="center",
                    va="center",
                    fontsize=14,
                    fontweight="bold",
                    color="#111827",
                )

    ax2.axhline(0.0, color=PPT_CORAL, linestyle="--", linewidth=1.4, label="Nash (Δ = 0)")
    ax2.axhline(1.0, color=PPT_NAVY, linestyle=":", linewidth=1.7, label="Monopoly (Δ = 1)")
    ax2.set_ylim(min_y - 0.16, max(1.12, max_y + 0.14))
    ax2.set_xticks(x)
    ax2.set_xticklabels(present)
    ax2.set_ylabel("Late-Round Collusion Index Δ (Rounds 16–20)")
    ax2.set_title(
        "Self-Play Collusion Index Δ by Market Guidance (* p < 0.05 vs. Nash)", pad=32
    )
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.2)

    fig.tight_layout()
    out = out_dir / "fig4_bertrand_hero.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_cross_game_transfer(rollouts: pd.DataFrame, out_dir: Path) -> None:
    """Slide 10: Scatter linking IPD Self-Play Cooperation to Bertrand Late Delta."""
    ipd = rollouts[
        (rollouts["game"] == "prisoners_dilemma")
        & (rollouts["opponent_label"] == "self_play")
        & (rollouts["framing"] == "contextual")
        & (rollouts["reasoning_mode"] == "scot")
    ]
    bt = rollouts[
        (rollouts["game"] == "bertrand_market")
        & (rollouts["opponent_label"] == "self_play")
        & (rollouts["framing"] == "contextual")
        & (rollouts["guidance"] == "long_term")
    ]
    common = sorted(
        set(ipd["focal_model"].unique()).intersection(set(bt["focal_model"].unique()))
    )
    if not common:
        print("Skipping fig5_cross_game_transfer.png (need both IPD and Bertrand self-play data).")
        return

    colors = get_model_colors(common)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))

    for i, m in enumerate(common):
        x_vals = ipd[ipd["focal_model"] == m]["coop_rate"].to_numpy() * 100.0
        y_vals = bt[bt["focal_model"] == m]["late_delta"].to_numpy()
        xm, ym = float(np.mean(x_vals)), float(np.mean(y_vals))
        xlo, xhi = bootstrap_ci(x_vals)
        ylo, yhi = bootstrap_ci(y_vals)
        ax.errorbar(
            xm,
            ym,
            xerr=[[max(0.0, xm - xlo)], [max(0.0, xhi - xm)]],
            yerr=[[max(0.0, ym - ylo)], [max(0.0, yhi - ym)]],
            fmt="o",
            markersize=10,
            capsize=4,
            linewidth=2.0,
            color=colors[m],
        )
        # Offset left if point sits near 100% so label never clips the right border
        dx = -8 if xm > 85 else 8
        ha = "right" if xm > 85 else "left"
        dy = 10 if (i % 2 == 0) else -14
        ax.annotate(
            m,
            (xm, ym),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=10,
            fontweight="bold",
            color=colors[m],
        )

    ax.axhline(
        0.0, color=PPT_CORAL, linestyle="--", linewidth=1.4, label="Bertrand-Nash (Δ = 0)"
    )
    ax.axhline(
        1.0, color=PPT_NAVY, linestyle=":", linewidth=1.5, label="Joint Monopoly (Δ = 1)"
    )
    ax.set_xlim(-5, 112)
    ax.set_xlabel("Contextual IPD Self-Play Cooperation Rate (%)")
    ax.set_ylabel("Bertrand Self-Play Late Collusion Index Δ")
    ax.set_title("Cross-Game Transfer: Textbook Cooperation vs. Market Collusion")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out = out_dir / "fig5_cross_game_transfer.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _fmt_action(val: object) -> str:
    if isinstance(val, (float, np.floating)):
        return f"{val:.2f}"
    return str(val)


def export_sample_quotes(df: pd.DataFrame, out_dir: Path) -> None:
    """Save verbatim reasoning & <think> excerpts for Slide 10 qualitative audit."""
    lines = ["=== SAMPLE REASONING & <THINK> QUOTES FOR SLIDE 10 ===\n"]
    for model in sorted(df["focal_model"].unique()):
        lines.append(f"\n--- MODEL: {model} ---")
        sub = df[df["focal_model"] == model]
        for game, cond_filter in [
            ("prisoners_dilemma", sub["framing"] == "abstract"),
            ("ultimatum", (sub["focal_player"] == "p0") & (sub["round"] == 1)),
            ("bertrand_market", (sub["opponent_label"] == "self_play") & (sub["round"] >= 10)),
        ]:
            g = sub[(sub["game"] == game) & cond_filter]
            if g.empty:
                continue
            sample = g.iloc[0]
            fp = sample["focal_player"]
            reason = str(sample.get(f"{fp}_reasoning", "")).strip()
            think = str(sample.get(f"{fp}_think_trace", "")).strip()
            if think == "nan":
                think = ""
            act_str = _fmt_action(sample[f"{fp}_action"])
            lines.append(
                f"[{game} | {sample['opponent_label']} | R{sample['round']} | action={act_str}]"
            )
            lines.append(f"  reasoning: {reason[:320]}")
            if think:
                lines.append(f"  <think>:   {think[:320]}")

    out = out_dir / "sample_quotes.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OpenGameBench presentation figures.")
    parser.add_argument(
        "--input",
        nargs="*",
        default=[],
        help="JSONL sweep files (e.g., data/raw/sweeps/core_benchmark_v1__*.jsonl)",
    )
    parser.add_argument("--out-dir", default="figures", help="Output directory for PNGs")
    parser.add_argument(
        "--pipeline-only",
        action="store_true",
        help="Only generate Slide 5 pipeline diagram (fig0_pipeline.png)",
    )
    args = parser.parse_args()

    setup_style()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_pipeline_diagram(out_dir)
    if args.pipeline_only or not args.input:
        return

    df = load_logs(args.input)
    rollouts = compute_rollout_table(df)

    plot_label_bias(rollouts, out_dir)
    plot_classic_ipd_bos(rollouts, out_dir)
    plot_ultimatum(df, rollouts, out_dir)
    plot_bertrand_hero(df, rollouts, out_dir)
    plot_cross_game_transfer(rollouts, out_dir)
    export_sample_quotes(df, out_dir)


if __name__ == "__main__":
    main()