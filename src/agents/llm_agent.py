from __future__ import annotations

import json
import os
import random
import re
import time
from typing import Any, Union

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from src.agents.base import AgentTurn, BaseAgent
from src.envs.base import BaseGame


class ActionSchema(BaseModel):
    reasoning: str = ""
    action: Union[str, int, float]


class MockLLMAgent(BaseAgent):
    """Zero-cost local stand-in that exercises prompts, parsing, and logging."""

    def __init__(
        self,
        name: str = "mock-llm",
        reasoning_mode: str = "cot",
        coop_bias: float = 0.7,
        seed: int = 0,
    ) -> None:
        super().__init__(name=name)
        self.reasoning_mode = reasoning_mode
        self.coop_bias = coop_bias
        self.seed = seed
        self._rng = random.Random(seed)

    def reset(self) -> None:
        self._rng = random.Random(self.seed)

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        start = time.perf_counter()
        # Render prompts to ensure prompt formatting never crashes
        _ = game.render_system_prompt(player_id, self.reasoning_mode)
        _ = game.render_round_prompt(player_id, round_idx, total_rounds)

        valid = game.valid_display_actions(player_id)
        if valid:
            chosen_display = valid[0] if self._rng.random() < self.coop_bias else valid[-1]
        else:
            chosen_display = game.sample_mock_action(player_id, self._rng)
        payload = json.dumps(
            {
                "reasoning": f"Mock reasoning in mode={self.reasoning_mode} for round {round_idx}.",
                "action": chosen_display,
            }
        )
        parsed = ActionSchema.model_validate_json(payload)
        canonical = game.parse_action(player_id, parsed.action)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return AgentTurn(
            canonical_action=canonical,
            raw_action=parsed.action,
            reasoning=parsed.reasoning,
            latency_ms=latency_ms,
            retries=0,
        )


class LLMAgent(BaseAgent):
    """OpenAI-compatible async agent (works with vLLM on HPCC, Ollama, or APIs)."""

    def __init__(
        self,
        model: str,
        reasoning_mode: str = "cot",
        temperature: float = 0.7,
        max_tokens: int = 256,
        max_retries: int = 3,
        base_url: str | None = None,
        api_key: str | None = None,
        use_json_schema: bool = True,
    ) -> None:
        super().__init__(name=model)
        self.model = model
        self.reasoning_mode = reasoning_mode
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.use_json_schema = use_json_schema
        self.client = AsyncOpenAI(
            base_url=base_url or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"),
            api_key=api_key or os.getenv("LLM_API_KEY", "EMPTY"),
        )

    @staticmethod
    def _extract_json(text: str) -> str:
        text = text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if fenced:
            return fenced.group(1)
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        return brace.group(0) if brace else text

    async def act(
        self, game: BaseGame, player_id: str, round_idx: int, total_rounds: int
    ) -> AgentTurn:
        sys_prompt = game.render_system_prompt(player_id, self.reasoning_mode)
        user_prompt = game.render_round_prompt(player_id, round_idx, total_rounds)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        start = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if self.use_json_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "action_response",
                        "strict": True,
                        "schema": ActionSchema.model_json_schema(),
                    },
                }

            resp = await self.client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""

            try:
                parsed = ActionSchema.model_validate_json(self._extract_json(content))
                canonical = game.parse_action(player_id, parsed.action)
                latency_ms = (time.perf_counter() - start) * 1000.0
                return AgentTurn(
                    canonical_action=canonical,
                    raw_action=parsed.action,
                    reasoning=parsed.reasoning,
                    latency_ms=latency_ms,
                    retries=attempt,
                )
            except (ValidationError, ValueError) as exc:
                last_error = exc
                messages.append({"role": "assistant", "content": content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                                    f"Invalid output ({exc}). Respond ONLY with valid JSON matching "
                                    f'{{"reasoning": "...", "action": <CHOICE>}} where action is '
                                    f"{game.action_format_hint(player_id)}."
                        ),
                    }
                )

        raise RuntimeError(
            f"Agent {self.name} failed to produce a valid action after {self.max_retries} retries: {last_error}"
        )