# OpenGameBench: Strategic Behavior of Open-Weight LLM Agents in Repeated Games & Market Pricing

**CSE 841 Research Project** — Archisha Bhatt

## Research Question
Do open-weight LLM agents behave like game-theoretic equilibrium players, like humans, or like neither in repeated strategic interactions—and do behavioral patterns observed in textbook games (cooperation, retaliation, coordination failure, fairness) carry over into a realistic economic setting such as repeated oligopoly price competition?

## Motivation & Literature Alignment
Prior studies have examined mostly proprietary LLMs in classic, small-scale games:
- **Akata et al. (2025, *Nature Human Behaviour*):** Repeated 2×2 games (IPD, Battle of the Sexes) using abstract labels (`J`/`F`) and Social Chain-of-Thought (SCoT).
- **Fontana et al. (2025, *ICWSM*):** Open-source LLM niceness, forgiveness, and opening-move sensitivity in the Iterated Prisoner's Dilemma.
- **Mei et al. (2024, *PNAS*):** Behavioral comparison of LLMs against human distributions across classic economic games including the Ultimatum Game.
- **Fan et al. (2024, *AAAI*) & Guo (2023):** Rationality under payoff perturbations and repeated Ultimatum bargaining dynamics.

This project unifies those classic benchmarks under one controlled evaluation harness—adding strict **label and option-order counterbalancing**—and extends the analysis to **repeated Bertrand market pricing** to test whether open-weight models exhibit tacit algorithmic collusion across model scales and families.

## Implemented Environments & Controls

| Environment | Structure | Key Experimental Controls | Scripted Baselines | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Iterated Prisoner's Dilemma** | Simultaneous 2×2 | Configurable `(R, T, S, P)` payoffs; `abstract` (`J`/`F`) vs. `contextual`; orthogonal `swap_labels` & `swap_order`; `none`/`cot`/`scot` | `always_cooperate`, `always_defect`, `tit_for_tat`, `suspicious_tit_for_tat`, `false_defector`, `grim_trigger`, `random` | Implemented |
| **Battle of the Sexes** | Simultaneous 2×2 asymmetric `(10, 7)` / `(7, 10)` | Perspective-aware prompts; `abstract` vs. `contextual`; orthogonal `swap_labels` & `swap_order`; `none`/`cot`/`scot` | `alternator`, `always_preferred`, `always_other`, `copy_last`, `random` | Implemented |
| **Repeated Ultimatum Game** | Sequential 2-stage ($100 split) | LLM in both Proposer & Responder roles; Round 1 isolated for one-shot human baselines; `neutral`/`selfish`/`fair` persona | Proposers: `fixed`, `adaptive`, `staircase`; Responders: threshold (`min_offer = 1, 30, 50`) | Implemented |
| **Repeated Bertrand Pricing** | Simultaneous $N$-seller logit-demand market | Exact Nash ($p^N$) & Monopoly ($p^M$) benchmarks; normalized collusion index $\Delta$; self-play & cross-play | `nash_pricer`, `undercutter`, `tit_for_tat_pricer` | Next Milestone |

## Repository Structure

```text
llm-repeated-games/
├── configs/
│   └── smoke/                  # Single-condition local & HPCC smoke configs
├── scripts/
│   └── run_smoke_hpcc.sb       # MSU HPCC SLURM + Ollama execution template
├── src/
│   ├── envs/                   # Unified BaseGame + game environments
│   │   ├── base.py
│   │   ├── prisoners_dilemma.py
│   │   ├── battle_of_sexes.py
│   │   └── ultimatum.py
│   ├── agents/                 # Scripted, Mock, and async OpenAI-compatible LLMAgent
│   │   ├── base.py
│   │   ├── scripted.py
│   │   └── llm_agent.py
│   └── runner.py               # Async rollout runner with append-only JSONL logging
├── tests/                      # Unit tests verifying payoff math, prompts, & scripted logic
├── data/
│   ├── raw/                    # Immutable .jsonl turn logs (gitignored)
│   └── processed/              # Aggregated analysis tables
├── notebooks/                  # Statistical tests & paper figures
├── requirements.txt
└── .env.example