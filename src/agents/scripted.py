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
        "grim_trigger",
        "random",
    }

    def __init__(self, strategy: str, seed: int = 0) -> None:
        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        super().__init__(name=f"scripted:{strategy}")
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
        elif self.strategy == "grim_trigger":
            if any(rec.actions[opp] == "D" for rec in game.history):
                self._triggered = True
            action = "D" if self._triggered else "C"
        else:
            raise ValueError(self.strategy)

        return AgentTurn(
            canonical_action=action,
            raw_action=action,
            reasoning=f"scripted:{self.strategy}",
        )