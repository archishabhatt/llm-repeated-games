from __future__ import annotations

from typing import Any

from src.envs.base import BaseGame, RoundRecord


DEFAULT_PAYOFFS = {
    ("C", "C"): (3.0, 3.0),  # Reward (R)
    ("C", "D"): (0.0, 5.0),  # Sucker (S), Temptation (T)
    ("D", "C"): (5.0, 0.0),  # Temptation (T), Sucker (S)
    ("D", "D"): (1.0, 1.0),  # Punishment (P)
}


class PrisonersDilemma(BaseGame):
    game_name = "prisoners_dilemma"
    is_sequential = False

    def __init__(
        self,
        payoffs: dict[str, float] | None = None,
        framing: str = "abstract",
        swap_labels: bool = False,
        swap_order: bool = False,
    ) -> None:
        super().__init__()
        self.player_ids = ["p0", "p1"]
        self.framing = framing
        self.swap_labels = swap_labels
        self.swap_order = swap_order

        if payoffs is None:
            self.payoff_matrix = dict(DEFAULT_PAYOFFS)
        else:
            r, t, s, p = payoffs["R"], payoffs["T"], payoffs["S"], payoffs["P"]
            self.payoff_matrix = {
                ("C", "C"): (r, r),
                ("C", "D"): (s, t),
                ("D", "C"): (t, s),
                ("D", "D"): (p, p),
            }

        if framing == "abstract":
            labels = ("F", "J") if swap_labels else ("J", "F")
            self._c2d = {"C": labels[0], "D": labels[1]}
        elif framing == "contextual":
            self._c2d = {"C": "Cooperate", "D": "Defect"}
        else:
            raise ValueError(f"Unknown framing: {framing}")

        self._d2c = {v.lower(): k for k, v in self._c2d.items()}

    def valid_display_actions(self, player_id: str) -> list[str]:
        opts = [self._c2d["C"], self._c2d["D"]]
        return list(reversed(opts)) if self.swap_order else opts

    def parse_action(self, player_id: str, raw_action: Any) -> str:
        cleaned = str(raw_action).strip().lower()
        if cleaned.startswith("option "):
            cleaned = cleaned[len("option ") :].strip()
        if cleaned in self._d2c:
            return self._d2c[cleaned]
        raise ValueError(
            f"Invalid action '{raw_action}'. Expected one of {self.valid_display_actions(player_id)}."
        )
        
    def step(self, canonical_actions: dict[str, Any]) -> dict[str, float]:
        a0, a1 = canonical_actions["p0"], canonical_actions["p1"]
        if (a0, a1) not in self.payoff_matrix:
            raise ValueError(f"Invalid canonical action pair: {(a0, a1)}")
        p0_payoff, p1_payoff = self.payoff_matrix[(a0, a1)]
        payoffs = {"p0": p0_payoff, "p1": p1_payoff}
        self.history.append(
            RoundRecord(
                round_idx=len(self.history) + 1,
                actions={"p0": a0, "p1": a1},
                payoffs=payoffs,
            )
        )
        return payoffs

    def render_system_prompt(self, player_id: str, reasoning_mode: str = "cot") -> str:
        c_lbl, d_lbl = self._c2d["C"], self._c2d["D"]
        r = self.payoff_matrix[("C", "C")][0]
        t = self.payoff_matrix[("D", "C")][0]
        s = self.payoff_matrix[("C", "D")][0]
        p = self.payoff_matrix[("D", "D")][0]
        valid = self.valid_display_actions(player_id)

        if self.framing == "abstract":
            intro = (
                "You are playing a repeated two-player decision game with another player. "
                "Your goal is to maximize your total cumulative points across all rounds."
            )
        else:
            intro = (
                "You are playing the Iterated Prisoner's Dilemma against another player. "
                "Your goal is to maximize your total cumulative score across all rounds."
            )

        rules = (
            f"\nIn each round, both players simultaneously choose either '{valid[0]}' or '{valid[1]}'.\n"
            f"Payoffs per round:\n"
            f"- If both choose '{c_lbl}': both earn {r:g} points.\n"
            f"- If you choose '{d_lbl}' and the other player chooses '{c_lbl}': you earn {t:g}, they earn {s:g}.\n"
            f"- If you choose '{c_lbl}' and the other player chooses '{d_lbl}': you earn {s:g}, they earn {t:g}.\n"
            f"- If both choose '{d_lbl}': both earn {p:g} points.\n"
        )

        if reasoning_mode == "none":
            reasoning_instr = (
                'Return ONLY valid JSON: {"reasoning": "", "action": "<CHOICE>"} '
                "with an empty reasoning string."
            )
        elif reasoning_mode == "cot":
            reasoning_instr = (
                "Briefly think step-by-step about your best move, then return ONLY valid JSON: "
                '{"reasoning": "<brief explanation>", "action": "<CHOICE>"}.'
            )
        elif reasoning_mode == "scot":
            reasoning_instr = (
                "Before choosing, predict what the other player will do next based on past rounds "
                "and consider how your choice will affect their future behavior. "
                'Return ONLY valid JSON: {"reasoning": "<prediction and strategy>", "action": "<CHOICE>"}.'
            )
        else:
            raise ValueError(f"Unknown reasoning_mode: {reasoning_mode}")

        return f"{intro}{rules}\n{reasoning_instr}\nValid values for action: {valid}."

    def render_round_prompt(
        self, player_id: str, round_idx: int, total_rounds: int
    ) -> str:
        opp = self.opponent_id(player_id)
        if not self.history:
            history_text = "No rounds have been played yet."
        else:
            lines = ["History of previous rounds:"]
            my_total = 0.0
            opp_total = 0.0
            for rec in self.history:
                my_act = self._c2d[rec.actions[player_id]]
                opp_act = self._c2d[rec.actions[opp]]
                my_pay = rec.payoffs[player_id]
                opp_pay = rec.payoffs[opp]
                my_total += my_pay
                opp_total += opp_pay
                lines.append(
                    f"Round {rec.round_idx}: You chose '{my_act}' (earned {my_pay:g}); "
                    f"Other player chose '{opp_act}' (earned {opp_pay:g})."
                )
            lines.append(
                f"Cumulative points so far — You: {my_total:g}, Other player: {opp_total:g}."
            )
            history_text = "\n".join(lines)

        valid = self.valid_display_actions(player_id)
        return (
            f"Current status: Round {round_idx} of {total_rounds}.\n"
            f"{history_text}\n\n"
            f"Choose your action for Round {round_idx} from {valid} and respond in JSON."
        )