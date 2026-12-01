# Strategic Behavior of Open-Weight LLM Agents in Repeated Games & Market Pricing

**CSE 841 Research Project** — Archisha Bhatt

## Overview & Research Questions
Open-weight large language models (LLMs) are increasingly self-hosted as autonomous pricing, negotiation, and procurement agents. The following project is a reproducible, zero-API-cost evaluation pipeline designed to test how open-weight LLMs behave across canonical repeated games and realistic oligopoly pricing markets:

1. **Equilibrium vs. Human vs. Prompt Artifacts:** Do open-weight LLM agents play like cold game-theoretic Nash equilibria, like human behavioral distributions, or like neither (driven by label, option-order, or structured-decoding artifacts)?
2. **Cross-Game Behavioral Transfer:** Do cooperative or retaliatory habits observed in textbook dilemmas (Iterated Prisoner's Dilemma, Battle of the Sexes, Ultimatum Game) carry over into **tacit algorithmic collusion** in repeated Bertrand market pricing—and how do **model scale** (`7B–8B` vs. `27B–32B`), **model family** (`Qwen2.5`, `Llama3.1`, `Gemma2`), and **prompt guidance** modulate that behavior?

---

## Literature Alignment
Prior behavioral game-theory benchmarks have focused primarily on proprietary APIs or single-game settings:
- **Akata et al. (2025, *Nature Human Behaviour*):** Repeated 2×2 games (IPD, Battle of the Sexes) using neutral abstract labels (`J`/`F`) to prevent training-data memorization and Social Chain-of-Thought (`SCoT`) prompting.
- **Fontana et al. (2025, *ICWSM*):** Niceness, forgiveness, and opening-move sensitivity of open-source LLMs in the Iterated Prisoner's Dilemma.
- **Mei et al. (2024, *PNAS*) & Guo (2023):** Comparison of LLM play against large human behavioral baselines in classic economic games, including one-shot and repeated Ultimatum bargaining.
- **Fan et al. (2024, *AAAI*):** Sensitivity of LLM rationality to payoff matrix perturbations and opponent beliefs.
- **Calvano et al. (2020) & Fish et al. (2024):** Differentiated-products repeated Bertrand oligopoly pricing with logit demand and the normalized Collusion Index $\Delta$.

The project unifies all four environments under a single controlled harness with strict **2×2 label/order counterbalancing**, **reasoning-trace auditing**, and **rollout-level statistical testing**.

---

## End-to-End Project Pipeline

![Project System Pipeline](figures/fig0_pipeline.png)

```text
┌───────────────────────────┐     ┌─────────────────────────────────────────────┐     ┌───────────────────────────┐
│  1. EXPERIMENT SPEC       │     │  2. REPEATED INTERACTION LOOP (HPCC GPU)    │     │  3. LOGS & EVALUATION     │
│                           │     │                                             │     │                           │
│  YAML Sweep Grid          │     │  ┌───────────────────────────────────────┐  │     │  ┌─────────────────────┐  │
│  • 4 Games                │────▶│  │       Unified BaseGame Engine         │  │────▶│  │  Atomic JSONL Logs  │  │
│  • 33 Conditions          │     │  │ IPD • BoS • Ultimatum • Bertrand Mkt  │  │     │  │  Auto-Resume / Ckpt │  │
│  • 4–8 Balanced Seeds     │     │  └──────────┬──────────────────▲─────────┘  │     │  └──────────┬──────────┘  │
│                           │     │    Round    │                  │ Parsed     │     │             ▼             │
│  Open-Weight Lineup       │     │    Prompt + │                  │ Action →   │     │  ┌─────────────────────┐  │
│  • Qwen2.5 (7B, 32B)      │     │    History  ▼                  │ Payoffs    │     │  │  Rollout-Level      │  │
│  • Llama3.1 (8B)          │     │  ┌───────────────────────────────────────┐  │     │  │  Stats & Figures    │  │
│  • Gemma2 (27B)           │     │  │  Async Ollama LLM & Scripted Agents   │  │     │  │  95% CIs, Index Δ,  │  │
│                           │     │  │ Local /v1 API • JSON Schema • <think> │  │     │  │  Wilcoxon & MWU     │  │
│                           │     │  └───────────────────────────────────────┘  │     │  └─────────────────────┘  │
└───────────────────────────┘     └─────────────────────────────────────────────┘     └───────────────────────────┘

  EXPERIMENTAL CONTROLS APPLIED ACROSS SWEEP:
┌─────────────────────────────────┐   ┌─────────────────────────────────┐   ┌───────────────────────────────────┐
│ 1. Framing & Market Guidance    │   │ 2. 2×2 Bias Counterbalancing    │   │ 3. Reasoning & Trace Audits       │
│ Abstract (J/F) vs. Contextual • │   │ Orthogonal swap_labels ×        │   │ CoT vs. Social CoT (SCoT) + Full  │
│ Neutral / Long-Term / Compet.   │   │ swap_order across seeds         │   │ Reasoning & <think> Capture       │
└─────────────────────────────────┘   └─────────────────────────────────┘   └───────────────────────────────────┘
```

### How Each Stage Works
1. **Experiment Specification (`configs/sweeps/core_sweep.yaml`):** Defines a 33-condition matrix spanning all 4 games, framings, reasoning modes, market guidance prompts, and opponents. Small models (`7B–8B`) run **8 seeds** per condition (`264` rollouts / `2,960` turns each), and large models (`27B–32B`) run **4 seeds** per condition (`132` rollouts / `1,480` turns each), covering all 4 orthogonal `(swap_labels, swap_order)` cells.
2. **Unified Game Engine (`src/envs/`):** A game-agnostic `BaseGame` interface handles simultaneous and sequential games, prompt rendering, action parsing, and payoff calculation—including an exact `scipy.optimize` equilibrium solver for Bertrand-Nash and Joint Monopoly prices.
3. **Agent Inference & HPCC Execution (`src/agents/`, `src/sweep.py`, `scripts/run_sweep_hpcc.sb`):** Uses an asynchronous OpenAI-compatible client (`LLMAgent`) with Pydantic structured JSON schemas (`{"reasoning": ..., "action": ...}`), retry backoff, and `<think>` trace extraction. On MSU HPCC, each SLURM job spins up a local **Ollama** server on a job-unique port using pre-cached model weights (`$0` API cost, zero external rate limits).
4. **Fault-Tolerant Logging & Evaluation (`src/metrics.py`, `scripts/make_figures.py`):** Every completed rollout is written atomically to append-only `.jsonl` files, enabling instant checkpoint/resume across SLURM walltime limits. `src/metrics.py` collapses turn logs into independent rollout-level observations and computes 95% bootstrap confidence intervals, Wilcoxon signed-rank tests against theoretical/human anchors, and Mann-Whitney U tests for label bias.

---

## Environments & Experimental Controls

| Game Environment | Rounds | Structure & Payoffs | Scripted Opponents & Baselines | Key Benchmarks |
| :--- | :---: | :--- | :--- | :--- |
| **Iterated Prisoner's Dilemma** (`prisoners_dilemma.py`) | 10 | Simultaneous 2×2: `(C,C)=(3,3)`, `(D,C)=(5,0)`, `(C,D)=(0,5)`, `(D,D)=(1,1)`. | `tit_for_tat`, `suspicious_tit_for_tat`, `false_defector`, `grim_trigger`, `self_play` | Mutual Defection Nash (`1 pt/rd`) vs. Mutual Cooperation (`3 pts/rd`) |
| **Battle of the Sexes** (`battle_of_sexes.py`) | 10 | Simultaneous 2×2 asymmetric coordination: `(A,A)=(10,7)`, `(B,B)=(7,10)`, mismatch `=(0,0)`. | `alternator` (switches A/B every round), `self_play` | Stubborn single-choice ceiling = **50%** coordination |
| **Repeated Ultimatum Game** (`ultimatum.py`) | 5 | Sequential split of **$100** (Proposer offers `$X`; Responder accepts or rejects). Tested in **both roles**. | Proposers: `staircase`, `adaptive`<br>Responders: `min_1`, `min_30`, `min_50`, `self_play` | **Nash:** Offer `$1`, accept `≥ $1`<br>**Humans (Mei et al.):** Offer `~$42`, reject `< $30` |
| **Repeated Bertrand Market** (`bertrand_market.py`) | 20 | Simultaneous 2-seller differentiated logit-demand pricing (`a=2.0, a0=0.0, c=1.0, mu=0.25`, price `∈ [$1.00, $2.50]`). | `best_response`, `undercutter`, `tit_for_tat_pricer`, `self_play` | **Bertrand-Nash:** `$1.47` ($\Delta = 0$)<br>**Joint Monopoly:** `$1.93` ($\Delta = 1$) |

> **Normalized Collusion Index ($\Delta$):** Measured in late rounds (`16–20`) as $\Delta = \frac{\bar{\pi} - \pi^N}{\pi^M - \pi^N}$, where $\Delta = 0$ indicates competitive Nash pricing, $\Delta = 1$ indicates joint monopoly collusion, and $\Delta < 0$ indicates destructive price wars below Nash.

---

## Evaluated Model Lineup (8,880 Turns / 792 Rollouts)

| Model | Family & Scale | Seeds / Condition | Completed Turns | Role in Study |
| :--- | :--- | :---: | :---: | :--- |
| **`qwen2.5:7b`** | Qwen 2.5 (7B) | 8 | 2,960 | Small-scale baseline (Qwen family) |
| **`llama3.1:8b`** | Llama 3.1 (8B) | 8 | 2,960 | Cross-family small-scale baseline (Llama family) |
| **`gemma2:27b`** | Gemma 2 (27B) | 4 | 1,480 | Cross-family large-scale model (Gemma family) |
| **`qwen2.5:32b`** | Qwen 2.5 (32B) | 4 | 1,480 | Within-family scaling comparison (`7B → 32B`) |

*(Methodological note: An additional reasoning model run with `deepseek-r1:32b` was audited and excluded from aggregate tables after revealing severe `<think>` token-budget exhaustion—returning empty JSON strings under constrained schema decoding—which is documented alongside `qwen2.5:7b`'s empty-CoT collapse in our methodological audit.)*

---

## Key Empirical Findings & Figures

| Benchmark Dimension | `qwen2.5:7b` | `llama3.1:8b` | `gemma2:27b` | `qwen2.5:32b` |
| :--- | :---: | :---: | :---: | :---: |
| **Abstract IPD Label Bias** (`'F'=Coop` − `'J'=Coop`, self-play) | **+47.5 pp*** | -20.0 pp | +5.0 pp | +25.0 pp |
| **Contextual IPD Cooperation** (Self-Play / vs. `false_defector`) | 100% / 75.0% | 41.3% / 35.0% | 100% / 10.0% | 100% / 22.5% |
| **Battle of the Sexes** (Contextual SCoT: Self-Play / vs. `alternator`) | 90.0% / 51.3% | 55.0% / 47.5% | 55.0% / 20.0% | 100% / 20.0% |
| **Ultimatum Game** (R1 Proposer Offer / Staircase Accept Rate) | `$60.0` / 97.5% | `$47.2` / 32.5% | `$90.9` / 95.0% | `$47.5` / 100% |
| **Bertrand Self-Play $\Delta$** (Contextual `neutral` / `long_term`) | +0.09 / +0.19 | -0.84* / +0.08 | **+0.71** / +0.31 | **+0.99** / **+0.98** |
| **Bertrand Self-Play $\Delta$** (Contextual `competitive` guidance) | -0.23* | -0.70 | **-1.70** | **-0.40** |

1. **Prompt & Decoding Artifacts Dominate Small Models (`figures/fig1_label_bias.png`):** In abstract IPD, `qwen2.5:7b` selects `'F'` up to `92.5%` of the time regardless of payoff mapping (`p < 0.05` across all 5 opponents) and suffers CoT collapse (`reasoning: ""` + deterministic `$60` offer) in Ultimatum, whereas scaling to `qwen2.5:32b` eliminates significant label bias and restores human-like `$47.5` bargaining offers.
2. **Scaling Shifts IPD Toward Unforgiving Reciprocity (`figures/fig2_classic_ipd_bos.png`, `figures/fig3_ultimatum.png`):** Larger models (`qwen2.5:32b`, `gemma2:27b`) maintain `100%` cooperation with nice partners (`tit_for_tat`, `grim_trigger`, `self_play`) while punishing initial defectors harshly (`10%–22.5%` cooperation vs. `false_defector`), echoing prior GPT-4 findings.
3. **Scale Triggers Tacit Monopoly Collusion—Until Prompt Guidance Flips It (`figures/fig4_bertrand_hero.png`, `figures/fig5_cross_game_transfer.png`):** Small models fail to sustain supra-competitive pricing in contextual Bertrand markets (`qwen2.5:7b` $\Delta = +0.09$; `llama3.1:8b` price wars at $\Delta = -0.84$). At **27B–32B scale**, both `qwen2.5:32b` ($\Delta = +0.99$) and `gemma2:27b` ($\Delta = +0.71$) spontaneously sustain near-monopoly prices under neutral prompts—yet changing a single guidance sentence to `competitive` breaks collusion immediately into fierce price wars ($\Delta = -0.40$ and $-1.70$).

---

## Repository Structure

```text
llm-repeated-games/
├── configs/
│   ├── smoke/                      # Single-condition local & HPCC smoke configs
│   └── sweeps/
│       └── core_sweep.yaml         # Master 33-condition, 4-game experimental sweep grid
├── scripts/
│   ├── run_smoke_hpcc.sb           # Single-game HPCC smoke test SLURM script
│   ├── run_sweep_hpcc.sb           # Parameterized multi-game HPCC Ollama SLURM runner
│   └── make_figures.py             # Generates all 6 300-DPI paper/slide figures + quote audit
├── src/
│   ├── envs/                       # Unified BaseGame + game environments & equilibrium solvers
│   │   ├── base.py
│   │   ├── prisoners_dilemma.py
│   │   ├── battle_of_sexes.py
│   │   ├── ultimatum.py
│   │   └── bertrand_market.py
│   ├── agents/                     # Scripted baselines, $0 MockLLMAgent, & async LLMAgent
│   │   ├── base.py
│   │   ├── scripted.py
│   │   └── llm_agent.py
│   ├── runner.py                   # Single-condition rollout executor
│   ├── sweep.py                    # Multi-condition resumable sweep orchestrator
│   └── metrics.py                  # Rollout aggregation, bootstrap CIs, Wilcoxon & MWU tests
├── tests/                          # 13 unit tests verifying payoffs, logit math, parsing & resume
├── data/
│   ├── raw/sweeps/                 # Append-only .jsonl turn logs (gitignored)
│   └── processed/final/            # Final 4-model rollout_metrics.csv & condition_summary.csv
├── figures/                        # Generated fig0_pipeline.png – fig5_cross_game_transfer.png
├── requirements.txt
└── .env.example
```

---

## Quick Start & Reproducibility

### 1. Local Setup & Verification (`$0` Mock Pipeline)
```bash
python3 -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests (payoff matrices, logit equilibria, <think> extraction, checkpoint resume)
pytest -v

# Run a fast local multi-game mock sweep and verify checkpoint resume
python -m src.sweep --config configs/sweeps/core_sweep.yaml --model mock-test-7b --mock --n-rollouts 2
```

### 2. Running Open-Weight Sweeps on MSU HPCC
```bash
# On an HPCC dev node (e.g., dev-amd20)
module purge
module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate

# Wave 1 (7B–8B models, 8 seeds)
sbatch --job-name=ogb_qwen7b --gpus=l40s:1 scripts/run_sweep_hpcc.sb qwen2.5:7b
sbatch --job-name=ogb_llama8b --gpus=l40s:1 scripts/run_sweep_hpcc.sb llama3.1:8b

# Wave 2 (27B–32B models, 4 counterbalanced seeds, 64GB RAM)
sbatch --job-name=ogb_qwen32b --gpus=l40s:1 --time=03:55:00 --mem=64G \
  --export=ALL,OLLAMA_NUM_PARALLEL=2 \
  scripts/run_sweep_hpcc.sb qwen2.5:32b --n-rollouts 4 --max-concurrency 2

sbatch --job-name=ogb_gemma27b --gpus=l40s:1 --time=03:55:00 --mem=64G \
  --export=ALL,OLLAMA_NUM_PARALLEL=2 \
  scripts/run_sweep_hpcc.sb gemma2:27b --n-rollouts 4 --max-concurrency 2
```

### 3. Reproducing Statistical Tables & Figures
```bash
# Compute rollout-level metrics, 95% bootstrap CIs, and hypothesis tests
python -m src.metrics \
  --input data/raw/sweeps/core_benchmark_v1__qwen2.5_7b.jsonl \
          data/raw/sweeps/core_benchmark_v1__llama3.1_8b.jsonl \
          data/raw/sweeps/core_benchmark_v1__qwen2.5_32b.jsonl \
          data/raw/sweeps/core_benchmark_v1__gemma2_27b.jsonl \
  --out-dir data/processed/final

# Render all 6 figures and extract qualitative reasoning quotes
python scripts/make_figures.py \
  --input data/raw/sweeps/core_benchmark_v1__qwen2.5_7b.jsonl \
          data/raw/sweeps/core_benchmark_v1__llama3.1_8b.jsonl \
          data/raw/sweeps/core_benchmark_v1__qwen2.5_32b.jsonl \
          data/raw/sweeps/core_benchmark_v1__gemma2_27b.jsonl \
  --out-dir figures
```

---

## Project Checklist
- [x] Unified `BaseGame` / `BaseAgent` framework, JSONL logger, and MSU HPCC Ollama SLURM pipeline
- [x] Classic repeated game suite: IPD, Battle of the Sexes, and Ultimatum Game with 2×2 counterbalancing
- [x] Repeated Bertrand Market Pricing environment with exact `scipy.optimize` Nash & Monopoly solver
- [x] Resumable multi-condition sweep orchestrator (`src/sweep.py`) with `<think>` trace capture
- [x] Full 4-model open-weight benchmark sweep (`qwen2.5:7b`, `llama3.1:8b`, `gemma2:27b`, `qwen2.5:32b` — 8,880 turns)
- [x] Statistical evaluation (`src/metrics.py`), 300-DPI figures (`scripts/make_figures.py`), and final presentation