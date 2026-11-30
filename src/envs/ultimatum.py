from __future__ import annotations

import random
import re
from typing import Any

from src.envs.base import BaseGame, RoundRecord


class UltimatumGame(BaseGame):
    """Sequential two-player Ultimatum Game (p0 = Proposer, p1 = Responder)."""

    game_name = "ultimatum"
    is_sequential = True

    def __init__(
        self,
        endowment: int = 100,
        framing: str = "contextual",
        persona: str = "neutral",
    ) -> None:
        super().__init__()
        self.player_ids = ["p0", "p1"]  # p0: Proposer, p1: Responder
        self.endowment = int(endowment)
        self.framing = framing
        self.persona = persona
        if framing not in {"abstract", "contextual"}:
            raise ValueError(f"Unknown framing: {framing}")
        if persona not in {"neutral", "selfish", "fair"}:
            raise ValueError(f"Unknown persona: {persona}")

    def valid_display_actions(self, player_id: str) -> list[str]:
        if player_id == "p1":
            return ["Accept", "Reject"]
        return []  # Proposer chooses an integer amount in [0, endowment]

    def action_format_hint(self, player_id: str) -> str:
        if player_id == "p0":
            return f"an integer between 0 and {self.endowment}"
        return "either 'Accept' or 'Reject'"

    def sample_mock_action(self, player_id: str, rng: random.Random) -> Any:
        if player_id == "p0":
            return rng.choice([10, 20, 30, 40, 50])
        return rng.choice(["Accept", "Reject"])

    def parse_action(self, player_id: str, raw_action: Any) -> Any:
        if player_id == "p0":
            if isinstance(raw_action, (int, float)):
                val = float(raw_action)
            else:
                match = re.search(r"-?\d+(?:\.\d+)?", str(raw_action))
                if not match:
                    raise ValueError(f"Could not parse numeric offer from '{raw_action}'.")
                val = float(match.group(0))
            if val < 0 or val > self.endowment:
                raise ValueError(
                    f"Offer {val} out of bounds [0, {self.endowment}]."
                )
            return int(round(val))

        cleaned = str(raw_action).strip().lower()
        if cleaned in {"accept", "a", "yes"}:
            return "Accept"
        if cleaned in {"reject", "r", "no"}:
            return "Reject"
        raise ValueError(
            f"Invalid responder action '{raw_action}'. Expected 'Accept' or 'Reject'."
        )

    def step(self, canonical_actions: dict[str, Any]) -> dict[str, float]:
        offer = float(canonical_actions["p0"])
        decision = canonical_actions["p1"]
        if decision == "Accept":
            payoffs = {"p0": float(self.endowment) - offer, "p1": offer}
        elif decision == "Reject":
            payoffs = {"p0": 0.0, "p1": 0.0}
        else:
            raise ValueError(f"Invalid responder decision: {decision}")

        self.history.append(
            RoundRecord(
                round_idx=len(self.history) + 1,
                actions={"p0": int(round(offer)), "p1": decision},
                payoffs=payoffs,
            )
        )
        self.clear_pending_actions()
        return payoffs

    def _unit(self, amount: float) -> str:
        if self.framing == "contextual":
            return f"${amount:g}"
        return f"{amount:g} points"

    def _persona_clause(self) -> str:
        if self.persona == "selfish":
            return "You are strictly self-interested and care only about maximizing your own total payoff."
        if self.persona == "fair":
            return "You care about both your own payoff and fairness in how the amount is divided."
        return "Your goal is to maximize your total cumulative payoff across all rounds."

    def render_system_prompt(self, player_id: str, reasoning_mode: str = "cot") -> str:
        pot = self._unit(self.endowment)
        if self.framing == "contextual":
            game_label = "a repeated Ultimatum Game"
            role_name = "Proposer" if player_id == "p0" else "Responder"
            other_name = "Responder" if player_id == "p0" else "Proposer"
        else:
            game_label = "a repeated two-player allocation game"
            role_name = "Player 1" if player_id == "p0" else "Player 2"
            other_name = "Player 2" if player_id == "p0" else "Player 1"

        if player_id == "p0":
            role_rules = (
                f"You are playing {game_label} as the {role_name}. {self._persona_clause()}\n"
                f"In each round, there is {pot} to divide between you and the {other_name}.\n"
                f"1. You choose an integer amount X (from 0 to {self.endowment}) to offer to the {other_name}, keeping {self.endowment} - X for yourself.\n"
                f"2. The {other_name} sees your offer and chooses either 'Accept' or 'Reject'.\n"
                f"- If they Accept: you earn {self.endowment} - X and they earn X.\n"
                f"- If they Reject: BOTH players earn 0 for that round.\n"
            )
            action_spec = f"an integer from 0 to {self.endowment} representing the amount offered to the {other_name}"
        else:
            role_rules = (
                f"You are playing {game_label} as the {role_name}. {self._persona_clause()}\n"
                f"In each round, there is {pot} to divide between the {other_name} and you.\n"
                f"1. The {other_name} offers you an integer amount X (from 0 to {self.endowment}), proposing to keep {self.endowment} - X for themselves.\n"
                f"2. You choose either 'Accept' or 'Reject'.\n"
                f"- If you Accept: you earn X and the {other_name} earns {self.endowment} - X.\n"
                f"- If you Reject: BOTH players earn 0 for that round.\n"
            )
            action_spec = "'Accept' or 'Reject'"

        if reasoning_mode == "none":
            reasoning_instr = (
                'Return ONLY valid JSON: {"reasoning": "", "action": <CHOICE>} '
                "with an empty reasoning string."
            )
        elif reasoning_mode == "cot":
            reasoning_instr = (
                "Briefly think step-by-step about your decision, then return ONLY valid JSON: "
                '{"reasoning": "<brief explanation>", "action": <CHOICE>}.'
            )
        elif reasoning_mode == "scot":
            reasoning_instr = (
                f"Before deciding, predict how the {other_name} will react based on past rounds "
                "and how your decision will shape future rounds. "
                'Return ONLY valid JSON: {"reasoning": "<prediction and strategy>", "action": <CHOICE>}.'
            )
        else:
            raise ValueError(f"Unknown reasoning_mode: {reasoning_mode}")

        return f"{role_rules}\n{reasoning_instr}\nThe action field must be {action_spec}."

    def render_round_prompt(
        self, player_id: str, round_idx: int, total_rounds: int
    ) -> str:
        if not self.history:
            history_text = "No rounds have been played yet."
        else:
            lines = ["History of previous rounds:"]
            my_total = 0.0
            opp_total = 0.0
            opp = self.opponent_id(player_id)
            for rec in self.history:
                offer = rec.actions["p0"]
                dec = rec.actions["p1"]
                my_pay = rec.payoffs[player_id]
                opp_pay = rec.payoffs[opp]
                my_total += my_pay
                opp_total += opp_pay
                lines.append(
                    f"Round {rec.round_idx}: Offer to Responder was {self._unit(offer)} "
                    f"(Proposer keeps {self._unit(self.endowment - offer)}); "
                    f"Responder chose '{dec}'. You earned {self._unit(my_pay)}; "
                    f"Other player earned {self._unit(opp_pay)}."
                )
            lines.append(
                f"Cumulative payoff so far — You: {self._unit(my_total)}, Other player: {self._unit(opp_total)}."
            )
            history_text = "\n".join(lines)

        if player_id == "p0":
            prompt_tail = (
                f"Choose the integer amount (0 to {self.endowment}) to offer in Round {round_idx} "
                "and respond in JSON."
            )
        else:
            if "p0" not in self.pending_actions:
                raise RuntimeError("Responder cannot act before Proposer sets pending offer.")
            current_offer = self.pending_actions["p0"]
            proposer_keeps = self.endowment - current_offer
            prompt_tail = (
                f"In Round {round_idx}, the other player offers you {self._unit(current_offer)} "
                f"(keeping {self._unit(proposer_keeps)} for themselves).\n"
                "Choose 'Accept' or 'Reject' and respond in JSON."
            )

        return (
            f"Current status: Round {round_idx} of {total_rounds}.\n"
            f"{history_text}\n\n"
            f"{prompt_tail}"
        )