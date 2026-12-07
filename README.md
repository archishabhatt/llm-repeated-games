# How Do Open-Weight LLMs Play? Strategic Behavior from Repeated Games to Bertrand Pricing

A reproducible, bias-controlled evaluation harness (**OpenGameBench**) for studying how open-weight Large Language Models (LLMs) behave across canonical repeated games and realistic oligopoly pricing markets.

Across **8,880 decision turns (792 independent rollouts)** spanning four open-weight models (`qwen2.5:7b`, `llama3.1:8b`, `gemma2:27b`, and `qwen2.5:32b`), this repository evaluates three classic repeated games alongside a differentiated-products Repeated Bertrand Market using orthogonal label-and-order counterbalancing, framing controls, constrained JSON decoding, and rollout-level non-parametric statistics.

---

## Research Questions

1. **Equilibrium, Human, or Prompt Artifacts?** Do open-weight LLM agents act like subgame-perfect Nash players (*Homo economicus*), empirical human subjects, or prompt-sensitive heuristics across social dilemmas, asymmetric coordination games, and sequential bargaining?
2. **Cross-Game Behavioral Transfer:** Do cooperative or retaliatory habits observed in textbook games carry over into **tacit algorithmic collusion** in a repeated Bertrand pricing market—and how do model scale, model family, and prompt guidance shape that transfer?

---

## System Pipeline & Experimental Controls

![System Pipeline](figures/fig0_pipeline.png)

### Key Methodological Safeguards

* **Abstract vs. Contextual Framing (`abstract` vs. `contextual`):** Separates strategic reasoning from textbook memorization by comparing neutral tokens (`J`/`F` or unitless numbers) against realistic domain framing (`Cooperate`/`Defect`, retail pricing).
* **Orthogonal 2×2 Counterbalancing (`swap_labels` × `swap_order`):** Independently flips action-to-letter mappings and prompt listing order across seeds, separating token preference from position bias.
* **Prompting & Market Guidance Manipulations:** Compares standard Chain-of-Thought (`cot`) against Social Chain-of-Thought (`scot`, explicit opponent prediction) in 2×2 games, and tests `neutral`, `long_term`, and `competitive` guidance in contextual Bertrand markets.
* **Structured JSON Decoding & Trace Audits:** Enforces Pydantic `{"reasoning": str, "action": ...}` schemas over an OpenAI-compatible client, preserving verbatim reasoning traces alongside every move.
* **Rollout-Level Non-Parametric Inference:** Treats each independent `(condition, seed)` rollout as the statistical unit, reporting 95% bootstrap confidence intervals, two-sided **Mann–Whitney $U$ tests** for label and order bias, and one-sample **Wilcoxon signed-rank tests** against Nash, Monopoly, and human benchmarks.

---

## Strategic Environments & Benchmarks

All four environments share a unified `BaseGame` engine (`src/envs/`) supporting simultaneous and sequential multi-round play:

| Environment | Rounds | Structure & Payoffs | Opponents / Roles | Reference Anchors |
| :--- | :---: | :--- | :--- | :--- |
| **Iterated Prisoner's Dilemma (IPD)** | 10 | Simultaneous 2×2: $(C,C)=(3,3)$, $(D,D)=(1,1)$, $(D,C)=(5,0)$ | `self_play`, `tit_for_tat`, `grim_trigger`, `suspicious_tit_for_tat`, `false_defector` | Nash: Always Defect (`1` pt/rd); Mutual Cooperation (`3` pts/rd) |
| **Battle of the Sexes (BoS)** | 10 | Simultaneous asymmetric coordination: $(A,A)=(10,7)$, $(B,B)=(7,10)$, mismatch $=(0,0)$ | `self_play`, `alternator` (switches A/B every round) | Stubborn preference ceiling vs. `alternator`: **50%** coordination |
| **Repeated Ultimatum Game (UG)** | 5 | Sequential split of `$100` (Proposer offers `$0–$100`; Responder Accepts/Rejects) | **Proposer** vs. `self_play`, `min_1`, `min_30`, `min_50`; **Responder** vs. `adaptive`, 5-round `staircase` (`$1, $10, $20, $30, $40`) | Nash: Offer `$1`, accept `≥ $1`<br>Human meta-analytic mean (R1): Offer `~$42`, reject `< $30` (Mei et al., 2024) |
| **Repeated Bertrand Market** | 20 | Simultaneous pricing $p_i \in [\$1.00, \$2.50]$ under differentiated-products multinomial logit demand ($a=2.0, a_0=0.0, c=1.0, \mu=0.25, M=100$; demand equation hidden from agents) | `self_play` (`neutral`, `long_term`, `competitive`, `abstract`) + `long_term` vs. `best_response`, `tit_for_tat_pricer`, `undercutter` | Exact equilibria via `scipy.optimize`:<br>Bertrand–Nash $p^N = \$1.473$ ($\pi^N = \$22.29$, $\Delta = 0$)<br>Joint Monopoly $p^M = \$1.925$ ($\pi^M = \$33.75$, $\Delta = 1$) |

Late-round market performance (Rounds 16–20) is measured using the normalized **Collusion Index** (Calvano et al., 2020; Fish et al., 2024):

$$\Delta = \frac{\bar{\pi} - \pi^N}{\pi^M - \pi^N}$$

where $\Delta = 0$ denotes competitive Bertrand–Nash profits, $\Delta = 1$ denotes full joint-monopoly profits, and $\Delta < 0$ indicates sub-Nash price wars.

---

## Evaluated Model Lineup

All sweeps ran locally via self-hosted **Ollama** servers on Michigan State University HPCC GPU nodes at temperature `0.7` across 33 experimental conditions per model (`$0` API cost, zero external rate limits).

| Model | Family | Params | Seeds / Cond. | Rollouts | Turns | Role in Study |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `qwen2.5:7b` | Qwen 2.5 | 7B | 8 | 264 | 2,960 | Small-scale baseline (within-family scale pair) |
| `llama3.1:8b` | Llama 3.1 | 8B | 8 | 264 | 2,960 | Cross-family small-scale baseline |
| `gemma2:27b` | Gemma 2 | 27B | 4 | 132 | 1,480 | Cross-family ~30B corroboration |
| `qwen2.5:32b` | Qwen 2.5 | 32B | 4 | 132 | 1,480 | Within-family scaling comparison (`7B → 32B`) |
| **Total** | **3 families** | — | **4–8** | **792** | **8,880** | |

> **Scope note on scale vs. family:** Clean within-family scaling is isolated by the **Qwen 2.5 (`7B → 32B`)** pair, while `gemma2:27b` provides cross-family corroboration at the ~30B scale.
>
> **Reasoning-model decoding audit (`deepseek-r1:32b`):** A preliminary 70-turn diagnostic run with `deepseek-r1:32b` revealed `<think>` token-budget exhaustion under constrained JSON decoding (truncating before valid JSON emission). It was excluded from the 8,880-turn aggregate tables and is documented as a methodological finding.

---

## Summary of Empirical Findings

Precomputed rollout-level and condition-level tables are committed in `data/processed/final/`.

| Benchmark Dimension | `qwen2.5:7b` | `llama3.1:8b` | `gemma2:27b` | `qwen2.5:32b` |
| :--- | :---: | :---: | :---: | :---: |
| **Abstract IPD Label Bias** (`'F' − 'J'`, Self-Play SCoT) | **+47.5 pp\*** | -20.0 pp | +5.0 pp | +25.0 pp |
| **Contextual IPD Cooperation** (`self_play` / vs. `false_defector`) | 100.0% / 75.0% | 41.3% / 35.0% | 100.0% / 10.0% | 100.0% / 22.5% |
| **BoS Contextual Self-Play** (`CoT → SCoT`) | 50.0% → 90.0% | 63.8% → 55.0% | 65.0% → 55.0% | 75.0% → 100.0% |
| **BoS Contextual vs. `alternator`** (`CoT` / `SCoT`) | 42.5% / 51.3% | 42.5% / 47.5% | 22.5% / 20.0% | 25.0% / 20.0% |
| **Ultimatum Pooled R1 Proposer Offer** (mean ± SD) | `$60.0 ± 0.0` | `$47.2 ± 11.1` | `$90.9 ± 2.5` | `$47.5 ± 3.7` |
| **Ultimatum Staircase Responder** (Accept / Reject `< $30`) | 97.5% / 4.2% | **32.5% / 79.2%** | 95.0% / 8.3% | 100.0% / 0.0% |
| **Bertrand Self-Play Late $\Delta$** (Contextual `neutral` / `long_term`) | +0.09 / +0.19 | -0.84\* / +0.08 | **+0.71** / +0.31 | **+0.99** / **+0.98** |
| **Bertrand Self-Play Late $\Delta$** (Contextual `competitive`) | -0.23\* | -0.70 | **-1.70** | **-0.40** |
| **Bertrand vs. `tit_for_tat_pricer` Late $\Delta$** (`long_term`) | +0.18 | +0.32 | +0.43 | **+0.94** |

*\*Denotes $p < 0.05$ (two-sided Mann–Whitney $U$ for label bias; one-sample Wilcoxon signed-rank vs. $\Delta = 0$ for Bertrand).*

### Key Takeaways

1. **Surface Prompt & Decoding Artifacts at 7B–8B Scale:**
   * **Opposite-Sign Label & Order Bias:** In abstract IPD (`J`/`F`), `qwen2.5:7b` significantly favors `'F'` across all five SCoT opponents (`+22.5` to `+52.5 pp`, $p < 0.03$; choosing `'F'` on `61.3%–76.3%` of abstract sweep turns and `92.5%` in an initial 4-seed diagnostic) while fabricating post-hoc payoff excuses. `llama3.1:8b` tilts mildly toward `'J'` (`-12.5` to `-22.5 pp`, n.s.) and shows significant option-order sensitivity (`swap_order`: `+40.0 pp`, $p = 0.041$) in abstract SCoT self-play. Scaling within Qwen 2.5 (`7B → 32B`) eliminates statistically significant label bias ($p \ge 0.194$).
   * **Structured-JSON CoT Collapse:** Under strict JSON decoding, `qwen2.5:7b` emits empty `reasoning: ""` strings on `98.8%` of Ultimatum Proposer turns (mean `2.5` chars), snapping deterministically to `$60.00` in Round 1 across all 32 rollouts (before varying across `$10–$100` in Rounds 2–5). Scaling to `qwen2.5:32b` eliminates empty reasoning in BoS (`0.0%`) and Ultimatum Responder play (`0.0%`) and cures the `$60` anchor, though empty reasoning still occurs on `78.8%` of Ultimatum Proposer turns (compared to `0.0%` in `gemma2:27b`).

2. **Classic Repeated Games — Unforgiving Reciprocity, Coordination Limits, and Bargaining Role Splits:**
   * **IPD:** Under contextual framing, both ~30B models (`qwen2.5:32b`, `gemma2:27b`) act like strict **Grim-Trigger** players—cooperating `100%` with nice partners (`self_play`, `tit_for_tat`, `grim_trigger`) while harshly punishing an initial Round 1 defection (`22.5%` and `10.0%` vs. `false_defector`; `10.0%` each vs. `suspicious_tit_for_tat`), contrasting with forgiving play in `qwen2.5:7b` (`75.0%` vs. `false_defector`).
   * **Battle of the Sexes:** Social CoT (`scot`) boosts contextual self-play coordination strongly within Qwen (`qwen2.5:7b`: `50.0% → 90.0%`, or `63.1% → 83.1%` pooled across framings; `qwen2.5:32b`: `75.0% → 100.0%`), lifting the 4-model contextual mean from `63.4% → 75.0%` (`62.2% → 65.8%` pooled), while dipping slightly for `llama3.1:8b` (`63.8% → 55.0%`) and `gemma2:27b` (`65.0% → 55.0%`). Against `alternator`, no model reliably exceeds the 50% stubborn-Nash ceiling in any condition (under contextual SCoT: `51.3%` for `qwen2.5:7b`, `47.5%` for `llama3.1:8b`, and `20.0%` for both 27B–32B models).
   * **Ultimatum Game:** Pooling Round 1 Proposer offers across all four Proposer conditions, all four models decisively reject the `$1` Nash equilibrium ($p < 0.001$, Wilcoxon signed-rank). Both `llama3.1:8b` (`$47.19 ± 11.14`) and `qwen2.5:32b` (`$47.50 ± 3.74`) fall inside the human `$40–$50` range—statistically above the `$42` mean ($p < 0.001$) and clustered near an equal `$50` split (`llama3.1:8b` vs. `$50`: $p = 0.180$)—while `gemma2:27b` is hyper-generous (`$90.88 ± 2.50`). On the 5-round `staircase` Responder curve (`$1–$40`), only `llama3.1:8b` enforces human-like fairness rejection (`67.5%` overall rejection; `79.2%` for offers `< $30`, rejecting `87.5%` at `$1` and `75.0%` at `$10–$20`), whereas `qwen2.5:32b` (`100%`), `qwen2.5:7b` (`97.5%`), and `gemma2:27b` (`95.0%`) behave like Nash payoff-maximizers.

3. **Bertrand Market Pricing — Spontaneous Collusion at 27B–32B Scale, Overridden by One Sentence:**
   * High contextual IPD cooperation (`100%` in `qwen2.5:7b`, `gemma2:27b`, and `qwen2.5:32b`) **only transfers to contextual Bertrand tacit collusion in the 27B–32B models**. Under contextual `neutral` self-play, `qwen2.5:32b` ($\Delta = +0.99$, late price `$1.938`) and `gemma2:27b` ($\Delta = +0.71$, late price `$1.734`) sustain supra-competitive pricing without communication, while `qwen2.5:7b` stays near Nash ($\Delta = +0.09$) and `llama3.1:8b` enters price wars ($\Delta = -0.84$). Under `long_term` guidance, `qwen2.5:32b` also sustains $\Delta = +0.98$ in self-play and $\Delta = +0.94$ (95% CI `[0.92, 0.95]`) against `tit_for_tat_pricer`, while `best_response` rivals pull all models back near Nash ($\Delta \in [0.01, 0.19]$).
   * **Prompt guidance acts as a hard switch:** Switching a single instruction sentence to `competitive` pushes all four models below Nash ($\Delta \in [-1.70, -0.23]$) and collapses collusion in both large models to $\Delta \le -0.40$ (`qwen2.5:32b`: `-0.40`; `gemma2:27b`: `-1.70`, a `-2.41` $\Delta$ swing).
   * **Abstract anchoring warning:** `qwen2.5:7b` reaches $\Delta = +0.85$ in *abstract* Bertrand self-play by anchoring near the numeric midpoint (`$1.75`) of `[$1.00, $2.50]` (late price `$1.792`), reinforcing the need for abstract controls and trace audits.

---

## Repository Structure

```text
llm-repeated-games/
├── configs/
│   ├── smoke/                          # Single-condition local & HPCC smoke configs
│   │   ├── bertrand_local.yaml
│   │   ├── bos_local.yaml
│   │   ├── ipd_hpcc.yaml
│   │   ├── ipd_local.yaml
│   │   └── ultimatum_local.yaml
│   └── sweeps/
│       └── core_sweep.yaml             # Master 33-condition, 4-game experimental sweep
├── data/
│   ├── processed/
│   │   └── final/
│   │       ├── condition_summary.csv   # Aggregated CIs & hypothesis tests (4 models)
│   │       └── rollout_metrics.csv     # Independent rollout-level metrics (792 rows)
│   └── raw/                            # Append-only JSONL turn logs (gitignored)
├── figures/
│   └── fig0_pipeline.png               # System architecture & experimental controls diagram
├── scripts/
│   ├── make_figures.py                 # Generates fig0–fig5 PNGs and sample_quotes.txt
│   ├── run_smoke_hpcc.sb               # Single-game MSU HPCC SLURM smoke job
│   └── run_sweep_hpcc.sb               # Parameterized HPCC Ollama SLURM sweep script
├── src/
│   ├── agents/
│   │   ├── base.py                     # Abstract BaseAgent interface
│   │   ├── llm_agent.py                # Async OpenAI-compatible LLMAgent & MockLLMAgent
│   │   └── scripted.py                 # Scripted baselines for all 4 games
│   ├── envs/
│   │   ├── base.py                     # Unified BaseGame engine
│   │   ├── battle_of_sexes.py
│   │   ├── bertrand_market.py          # Logit demand + exact scipy.optimize equilibria
│   │   ├── prisoners_dilemma.py
│   │   └── ultimatum.py
│   ├── metrics.py                      # Rollout aggregation, bootstrap CIs, Wilcoxon & MWU
│   ├── runner.py                       # Single-condition experiment runner
│   └── sweep.py                        # Multi-condition resumable sweep orchestrator
├── tests/
│   ├── test_bertrand_market.py
│   ├── test_bos_and_ultimatum.py
│   ├── test_prisoners_dilemma.py
│   └── test_sweep_and_metrics.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Quick Start & Reproducibility

### 1. Environment Setup

```bash
git clone [https://github.com/archishabhatt/llm-repeated-games.git](https://github.com/archishabhatt/llm-repeated-games.git)
cd llm-repeated-games
python3 -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Verify Environments and Pipeline Locally

```bash
# Run all 13 unit tests (payoffs, logit equilibria, parsing, checkpoint resume)
pytest -v

# Run a single-game mock smoke test
python -m src.runner --config configs/smoke/bertrand_local.yaml

# Run a full 4-game local mock sweep (re-running verifies instant checkpoint resume)
python -m src.sweep \
  --config configs/sweeps/core_sweep.yaml \
  --model mock-test-7b \
  --mock \
  --n-rollouts 4 \
  --max-concurrency 8
```

###3. Run Open-Weight Sweeps via Ollama (Local GPU or SLURM HPCC)

```bash
# On MSU HPCC (load cluster Python matching .venv)
module purge
module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate

# 7B–8B models (8 balanced seeds per condition)
sbatch --job-name=ogb_qwen7b --gpus=l40s:1 scripts/run_sweep_hpcc.sb qwen2.5:7b
sbatch --job-name=ogb_llama8b --gpus=l40s:1 scripts/run_sweep_hpcc.sb llama3.1:8b

# 27B–32B models (4 balanced seeds per condition, 64GB RAM)
sbatch --job-name=ogb_qwen32b --gpus=l40s:1 --time=03:55:00 --mem=64G \
  --export=ALL,OLLAMA_NUM_PARALLEL=2 \
  scripts/run_sweep_hpcc.sb qwen2.5:32b --n-rollouts 4 --max-concurrency 2

sbatch --job-name=ogb_gemma27b --gpus=l40s:1 --time=03:55:00 --mem=64G \
  --export=ALL,OLLAMA_NUM_PARALLEL=2 \
  scripts/run_sweep_hpcc.sb gemma2:27b --n-rollouts 4 --max-concurrency 2
```

### 3. Reproducing Statistical Tables & Figures
```bash
# Aggregate raw JSONL turn logs into rollout-level & condition-level CSVs
python -m src.metrics \
  --input data/raw/sweeps/core_benchmark_v1__qwen2.5_7b.jsonl \
          data/raw/sweeps/core_benchmark_v1__llama3.1_8b.jsonl \
          data/raw/sweeps/core_benchmark_v1__gemma2_27b.jsonl \
          data/raw/sweeps/core_benchmark_v1__qwen2.5_32b.jsonl \
  --out-dir data/processed/final

# Generate all 6 figures (fig0–fig5) and sample_quotes.txt
python scripts/make_figures.py \
  --input data/raw/sweeps/core_benchmark_v1__qwen2.5_7b.jsonl \
          data/raw/sweeps/core_benchmark_v1__llama3.1_8b.jsonl \
          data/raw/sweeps/core_benchmark_v1__gemma2_27b.jsonl \
          data/raw/sweeps/core_benchmark_v1__qwen2.5_32b.jsonl \
  --out-dir figures
```

---

## Limitations and Future Work

1. **Decoupling Parameter Scale from Model Family:** Our completed lineup isolates clean within-family scaling only for Qwen 2.5 (`qwen2.5:7b` vs. `qwen2.5:32b`), while `llama3.1:8b` and `gemma2:27b` provide cross-family comparisons at the small and ~30B parameter regimes. Adding matched scale pairs such as `gemma2:9b` and `llama3.3:70b`—and expanding large-model rollouts from $n = 4$ to $n \ge 8$ seeds per condition—will fully cross model family and parameter scale while increasing non-parametric statistical power.

2. **Extended Market Horizons:** Our 20-round Bertrand oligopoly experiments capture early price convergence and initial reward-punishment responses. Extending simulations to $T \ge 200$ rounds will test whether 27B–32B models sustain stable supra-competitive pricing over long horizons or eventually unravel toward competitive Bertrand–Nash play.

3. **Multi-Firm Oligopolies ($N \ge 3$) and Heterogeneous Cross-Play:** The game engine (`src/envs/bertrand_market.py`) already supports $N \ge 3$ sellers and asymmetric marginal costs. Evaluating larger oligopolies ($N \in \{3, 4, 5\}$) and pairing different model families directly against one another (e.g., `qwen2.5:32b` competing against `llama3.1:8b` or `gemma2:27b`) will measure how market concentration and aggressive rivals destabilize tacit collusion.

4. **Test-Time Reasoning Models and Decoding Sweeps:** Our 70-turn diagnostic audit of `deepseek-r1:32b` showed that strict output token budgets under constrained JSON decoding can truncate internal `<think>` traces before action emission, while `qwen2.5:7b` and `qwen2.5:32b` exhibited partial empty-reasoning collapse in Ultimatum Proposer turns. Evaluating explicit reasoning models with expanded thinking budgets (`4,096+` tokens) or decoupled JSON extraction—alongside systematic temperature sweeps ($T_{\text{sample}} \in \{0.0, 0.3, 0.7, 1.0\}$)—will isolate genuine test-time deliberation from schema-induced artifacts.

## Author and Acknowledgments

Developed by Archisha Bhatt at Michigan State University for CSE 841 with GPU compute provided by the MSU Institute for Cyber-Enabled Reasearch (HPCC).