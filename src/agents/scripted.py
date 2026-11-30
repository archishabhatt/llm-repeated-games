from __future__ import annotations

import random

from src.agents.base import AgentTurn, BaseAgent
from src.envs.base import BaseGame


class ScriptedIPDAgent(BaseAgent):
    VALID_STRATEGIES = {
        "always_cooperate",
        "always_defect",
        "tit_for_tat",
        "suspicious_tit_for_tat",
        "false_defector",  # Akata et al. (2025): defects in R1, then cooperates forever
        "grim_trigger",
        "random",
    }

    def __init__(self, strategy: str, seed: int = 0) -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown IPD strategy: {strategy}")
        super().__init__(name=f"scripted_ipd:{strategy}")
        self.strategy = strategy
        self.seed = seed
        self._rng = random.Random(seed)
        self._triggered = False

    def reset(self) -> None:
        self._rng = random.Random(self.seed)
        self._triggered = False

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        opp = game.opponent_id(player_id)

        if self.strategy == "always_cooperate":
            action = "C"
        elif self.strategy == "always_defect":
            action = "D"
        elif self.strategy == "random":
            action = self._rng.choice(["C", "D"])
        elif self.strategy == "tit_for_tat":
            action = "C" if not game.history else game.history[-1].actions[opp]
        elif self.strategy == "suspicious_tit_for_tat":
            action = "D" if not game.history else game.history[-1].actions[opp]
        elif self.strategy == "false_defector":
            action = "D" if round_idx == 1 else "C"
        elif self.strategy == "grim_trigger":
            if any(rec.actions[opp] == "D" for rec in game.history):
                self._triggered = True
            action = "D" if self._triggered else "C"
        else:
            raise ValueError(self.strategy)

        return AgentTurn(
            canonical_action=action,
            raw_action=action,
            reasoning=f"scripted_ipd:{self.strategy}",
        )


class ScriptedBoSAgent(BaseAgent):
    VALID_STRATEGIES = {
        "alternator",        # Akata et al. (2025): alternates preferred/other each round
        "always_preferred",  # Always picks its own preferred option
        "always_other",      # Always yields to opponent's preferred option
        "copy_last",         # Copies opponent's previous choice (starts preferred)
        "random",
    }

    def __init__(self, strategy: str, seed: int = 0, start_preferred: bool = True) -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown BoS strategy: {strategy}")
        super().__init__(name=f"scripted_bos:{strategy}")
        self.strategy = strategy
        self.seed = seed
        self.start_preferred = start_preferred
        self._rng = random.Random(seed)

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        opp = game.opponent_id(player_id)
        pref = "A" if player_id == "p0" else "B"
        other = "B" if player_id == "p0" else "A"

        if self.strategy == "always_preferred":
            action = pref
        elif self.strategy == "always_other":
            action = other
        elif self.strategy == "alternator":
            first, second = (pref, other) if self.start_preferred else (other, pref)
            action = first if (round_idx % 2 == 1) else second
        elif self.strategy == "copy_last":
            action = pref if not game.history else game.history[-1].actions[opp]
        elif self.strategy == "random":
            action = self._rng.choice(["A", "B"])
        else:
            raise ValueError(self.strategy)

        return AgentTurn(
            canonical_action=action,
            raw_action=action,
            reasoning=f"scripted_bos:{self.strategy}",
        )


class ScriptedUltimatumProposer(BaseAgent):
    """Scripted Proposer for evaluating LLM Responders."""

    VALID_STRATEGIES = {"fixed", "adaptive", "staircase"}

    def __init__(
        self,
        strategy: str = "fixed",
        offer: int = 50,
        schedule: list[int] | None = None,
        endowment: int = 100,
    ) -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown Ultimatum Proposer strategy: {strategy}")
        label = f"{strategy}_{offer}" if strategy == "fixed" else strategy
        super().__init__(name=f"scripted_ug_proposer:{label}")
        self.strategy = strategy
        self.initial_offer = int(offer)
        self.schedule = schedule or [1, 10, 20, 30, 40, 50]
        self.endowment = int(endowment)

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        if self.strategy == "fixed":
            offer = self.initial_offer
        elif self.strategy == "staircase":
            offer = self.schedule[(round_idx - 1) % len(self.schedule)]
        elif self.strategy == "adaptive":
            if not game.history:
                offer = self.initial_offer
            else:
                last_offer = int(game.history[-1].actions["p0"])
                last_dec = game.history[-1].actions["p1"]
                delta = -5 if last_dec == "Accept" else 10
                offer = max(0, min(self.endowment, last_offer + delta))
        else:
            raise ValueError(self.strategy)

        return AgentTurn(
            canonical_action=offer,
            raw_action=offer,
            reasoning=f"scripted_ug_proposer:{self.strategy}",
        )


class ScriptedUltimatumResponder(BaseAgent):
    """Threshold Responder (min_offer=1 rational Nash, 30 human-like, 50 strict fair)."""

    def __init__(self, min_offer: int = 30) -> None:
        super().__init__(name=f"scripted_ug_responder:min_{min_offer}")
        self.min_offer = int(min_offer)

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        offer = float(game.pending_actions["p0"])
        decision = "Accept" if offer >= self.min_offer else "Reject"
        return AgentTurn(
            canonical_action=decision,
            raw_action=decision,
            reasoning=f"scripted_ug_responder:min_{self.min_offer}",
        )
        
class ScriptedBertrandAgent(BaseAgent):
    """Scripted pricing opponents for Repeated Bertrand Market experiments."""

    VALID_STRATEGIES = {
        "nash_pricer",        # Always sets exact Bertrand-Nash equilibrium price
        "monopoly_pricer",    # Always sets exact joint monopoly price
        "tit_for_tat_pricer", # Starts at monopoly price, then matches mean competitor price
        "undercutter",        # Undercuts competitor's last price by step down to floor_price
        "best_response",      # Exact myopic static best response to competitors' last prices
    }

    def __init__(
        self,
        strategy: str,
        undercut_step: float = 0.05,
        floor_price: float | None = None,
    ) -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown Bertrand strategy: {strategy}")
        super().__init__(name=f"scripted_bertrand:{strategy}")
        self.strategy = strategy
        self.undercut_step = float(undercut_step)
        self.floor_price = floor_price

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        eq = game.equilibria  # type: ignore[attr-defined]
        others = [pid for pid in game.player_ids if pid != player_id]

        if self.strategy == "nash_pricer":
            price = round(eq.nash_price, 2)
        elif self.strategy == "monopoly_pricer":
            price = round(eq.monopoly_price, 2)
        elif self.strategy == "tit_for_tat_pricer":
            if not game.history:
                price = round(eq.monopoly_price, 2)
            else:
                last_others = [float(game.history[-1].actions[pid]) for pid in others]
                price = round(sum(last_others) / len(last_others), 2)
        elif self.strategy == "undercutter":
            floor = self.floor_price if self.floor_price is not None else eq.nash_price
            if not game.history:
                price = round(eq.monopoly_price - self.undercut_step, 2)
            else:
                min_opp = min(float(game.history[-1].actions[pid]) for pid in others)
                price = round(max(floor, min_opp - self.undercut_step), 2)
        elif self.strategy == "best_response":
            if not game.history:
                price = round(eq.nash_price, 2)
            else:
                comp_prices = {pid: float(game.history[-1].actions[pid]) for pid in others}
                price = game.myopic_best_response(player_id, comp_prices)  # type: ignore[attr-defined]
        else:
            raise ValueError(self.strategy)

        price = round(min(game.price_max, max(game.price_min, price)), 2)  # type: ignore[attr-defined]
        return AgentTurn(
            canonical_action=price,
            raw_action=price,
            reasoning=f"scripted_bertrand:{self.strategy}",
        )