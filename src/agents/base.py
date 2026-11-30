from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.envs.base import BaseGame


@dataclass
class AgentTurn:
    canonical_action: Any
    raw_action: Any
    reasoning: str = ""
    think_trace: str = ""
    latency_ms: float = 0.0
    retries: int = 0


class BaseAgent(ABC):
    def __init__(self, name: str) -> None:
        self.name = name

    def reset(self) -> None:
        """Reset any internal state between independent rollouts."""

    @abstractmethod
    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        """Select an action for the current round."""