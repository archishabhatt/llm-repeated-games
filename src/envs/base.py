from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class RoundRecord:
    round_idx: int
    actions: dict[str, Any]  # player_id -> canonical action
    payoffs: dict[str, float]  # player_id -> round payoff


class BaseGame(ABC):
    game_name: str
    player_ids: list[str]
    is_sequential: bool = False

    def __init__(self) -> None:
        self.history: list[RoundRecord] = []
        self.pending_actions: dict[str, Any] = {}

    def reset(self) -> None:
        self.history = []
        self.pending_actions = {}

    def set_pending_action(self, player_id: str, canonical_action: Any) -> None:
        """Store an in-round move for sequential games (e.g., Ultimatum Proposer)."""
        self.pending_actions[player_id] = canonical_action

    def clear_pending_actions(self) -> None:
        self.pending_actions = {}

    @abstractmethod
    def valid_display_actions(self, player_id: str) -> list[str]:
        """List of valid action labels presented to the agent (empty if continuous/numeric)."""

    def action_format_hint(self, player_id: str) -> str:
        """Human-readable valid-action constraint used in prompts and retry messages."""
        return f"one of {self.valid_display_actions(player_id)}"

    def sample_mock_action(self, player_id: str, rng: random.Random) -> Any:
        """Return a valid displayed action for local MockLLMAgent smoke tests."""
        valid = self.valid_display_actions(player_id)
        return rng.choice(valid)

    @abstractmethod
    def parse_action(self, player_id: str, raw_action: Any) -> Any:
        """Map an agent's displayed action to its canonical internal action."""

    @abstractmethod
    def step(self, canonical_actions: dict[str, Any]) -> dict[str, float]:
        """Advance one round using canonical actions and return payoffs."""

    @abstractmethod
    def render_system_prompt(self, player_id: str, reasoning_mode: str = "cot") -> str:
        """Build the system prompt describing rules, payoffs, and JSON format."""

    @abstractmethod
    def render_round_prompt(
        self, player_id: str, round_idx: int, total_rounds: int
    ) -> str:
        """Build the per-round user prompt with interaction history."""

    def opponent_id(self, player_id: str) -> str:
        others = [pid for pid in self.player_ids if pid != player_id]
        if len(others) != 1:
            raise ValueError("opponent_id() is only defined for 2-player games.")
        return others[0]