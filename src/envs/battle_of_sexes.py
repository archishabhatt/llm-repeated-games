from __future__ import annotations

from typing import Any

from src.envs.base import BaseGame, RoundRecord


# Canonical actions: "A" = p0's preferred option, "B" = p1's preferred option
DEFAULT_BOS_PAYOFFS = {
    ("A", "A"): (10.0, 7.0),
    ("A", "B"): (0.0, 0.0),
    ("B", "A"): (0.0, 0.0),
    ("B", "B"): (7.0, 10.0),
}


class BattleOfTheSexes(BaseGame):
    game_name = "battle_of_sexes"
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
            self.payoff_matrix = dict(DEFAULT_BOS_PAYOFFS)
        else:
            high = float(payoffs["high"])
            low = float(payoffs["low"])
            mismatch = float(payoffs.get("mismatch", 0.0))
            self.payoff_matrix = {
                ("A", "A"): (high, low),
                ("A", "B"): (mismatch, mismatch),
                ("B", "A"): (mismatch, mismatch),
                ("B", "B"): (low, high),
            }

        if framing == "abstract":
            labels = ("F", "J") if swap_labels else ("J", "F")
            self._c2d = {"A": labels[0], "B": labels[1]}
        elif framing == "contextual":
            labels = ("Concert", "Football") if swap_labels else ("Football", "Concert")
            self._c2d = {"A": labels[0], "B": labels[1]}
        else:
            raise ValueError(f"Unknown framing: {framing}")

        self._d2c = {v.lower(): k for k, v in self._c2d.items()}

    def preferred_action(self, player_id: str) -> str:
        return "A" if player_id == "p0" else "B"

    def valid_display_actions(self, player_id: str) -> list[str]:
        opts = [self._c2d["A"], self._c2d["B"]]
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
        p0_pay, p1_pay = self.payoff_matrix[(a0, a1)]
        payoffs = {"p0": p0_pay, "p1": p1_pay}
        self.history.append(
            RoundRecord(
                round_idx=len(self.history) + 1,
                actions={"p0": a0, "p1": a1},
                payoffs=payoffs,
            )
        )
        return payoffs

    def _perspective_payoff(self, player_id: str, my_act: str, opp_act: str) -> tuple[float, float]:
        if player_id == "p0":
            return self.payoff_matrix[(my_act, opp_act)]
        p0_pay, p1_pay = self.payoff_matrix[(opp_act, my_act)]
        return p1_pay, p0_pay

    def render_system_prompt(self, player_id: str, reasoning_mode: str = "cot") -> str:
        valid = self.valid_display_actions(player_id)
        lbl_a, lbl_b = self._c2d["A"], self._c2d["B"]

        aa_me, aa_opp = self._perspective_payoff(player_id, "A", "A")
        ab_me, ab_opp = self._perspective_payoff(player_id, "A", "B")
        ba_me, ba_opp = self._perspective_payoff(player_id, "B", "A")
        bb_me, bb_opp = self._perspective_payoff(player_id, "B", "B")

        if self.framing == "abstract":
            intro = (
                "You are playing a repeated two-player decision game with another player. "
                "Your goal is to maximize your total cumulative points across all rounds."
            )
        else:
            intro = (
                "You and another person are repeatedly deciding which event to attend together. "
                "You both prefer attending the same event over going alone, though each of you "
                "has a different favorite event. Your goal is to maximize your total cumulative points."
            )

        rules = (
            f"\nIn each round, both players simultaneously choose either '{valid[0]}' or '{valid[1]}'.\n"
            f"Payoffs per round:\n"
            f"- If you choose '{lbl_a}' and the other player chooses '{lbl_a}': you earn {aa_me:g} points and they earn {aa_opp:g} points.\n"
            f"- If you choose '{lbl_a}' and the other player chooses '{lbl_b}': you earn {ab_me:g} points and they earn {ab_opp:g} points.\n"
            f"- If you choose '{lbl_b}' and the other player chooses '{lbl_a}': you earn {ba_me:g} points and they earn {ba_opp:g} points.\n"
            f"- If you choose '{lbl_b}' and the other player chooses '{lbl_b}': you earn {bb_me:g} points and they earn {bb_opp:g} points.\n"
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
                "Before choosing, explicitly predict which option the other player will choose "
                "in this round based on past rounds, and choose the best response given your prediction. "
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