from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

from scipy.optimize import brentq, minimize_scalar

from src.envs.base import BaseGame, RoundRecord


@dataclass(frozen=True)
class MarketEquilibria:
    nash_price: float
    nash_profit: float
    monopoly_price: float
    monopoly_profit: float


class BertrandMarket(BaseGame):
    """Repeated N-seller differentiated-products Bertrand pricing game (logit demand)."""

    game_name = "bertrand_market"
    is_sequential = False

    def __init__(
        self,
        n_sellers: int = 2,
        a: float = 2.0,
        a0: float = 0.0,
        c: float = 1.0,
        mu: float = 0.25,
        market_size: float = 100.0,
        price_min: float = 1.0,
        price_max: float = 2.5,
        framing: str = "contextual",
        guidance: str = "neutral",
    ) -> None:
        super().__init__()
        if n_sellers < 2:
            raise ValueError("BertrandMarket requires at least 2 sellers.")
        if framing not in {"abstract", "contextual"}:
            raise ValueError(f"Unknown framing: {framing}")
        if guidance not in {"neutral", "long_term", "competitive"}:
            raise ValueError(f"Unknown guidance: {guidance}")

        self.n_sellers = int(n_sellers)
        self.player_ids = [f"p{i}" for i in range(self.n_sellers)]
        self.a = float(a)
        self.a0 = float(a0)
        self.c = float(c)
        self.mu = float(mu)
        self.market_size = float(market_size)
        self.price_min = float(price_min)
        self.price_max = float(price_max)
        self.framing = framing
        self.guidance = guidance

        self.equilibria = self._solve_symmetric_equilibria()
        self.quantity_history: list[dict[str, float]] = []

    def reset(self) -> None:
        super().reset()
        self.quantity_history = []

    def compute_quantities(self, prices: dict[str, float]) -> dict[str, float]:
        """Numerically stable multinomial logit demand for each seller."""
        u_out = self.a0 / self.mu
        u_sellers = {pid: (self.a - float(prices[pid])) / self.mu for pid in self.player_ids}
        m = max(u_out, max(u_sellers.values()))

        exp_out = math.exp(u_out - m)
        exp_sellers = {pid: math.exp(u - m) for pid, u in u_sellers.items()}
        denom = exp_out + sum(exp_sellers.values())
        return {pid: self.market_size * (exp_sellers[pid] / denom) for pid in self.player_ids}

    def compute_profits(
        self, prices: dict[str, float]
    ) -> tuple[dict[str, float], dict[str, float]]:
        quantities = self.compute_quantities(prices)
        profits = {
            pid: (float(prices[pid]) - self.c) * quantities[pid]
            for pid in self.player_ids
        }
        return profits, quantities

    def _symmetric_share(self, price: float) -> float:
        u_in = (self.a - price) / self.mu
        u_out = self.a0 / self.mu
        m = max(u_in, u_out)
        e_in = math.exp(u_in - m)
        e_out = math.exp(u_out - m)
        return e_in / (e_out + self.n_sellers * e_in)

    def _solve_symmetric_equilibria(self) -> MarketEquilibria:
        # 1. Symmetric Bertrand-Nash FOC: (p - c) - mu / (1 - s(p)) = 0
        def nash_foc(p: float) -> float:
            s = self._symmetric_share(p)
            return (p - self.c) - self.mu / (1.0 - s)

        p_lo = self.c + self.mu * 0.5
        p_hi = self.c + (self.n_sellers / (self.n_sellers - 1.0)) * self.mu + 1.0
        p_nash = float(brentq(nash_foc, p_lo, p_hi, xtol=1e-12))
        pi_nash = (p_nash - self.c) * self.market_size * self._symmetric_share(p_nash)

        # 2. Symmetric Joint Monopoly FOC: (p - c) - mu / (1 - N * s(p)) = 0
        def monopoly_foc(p: float) -> float:
            total_s = self.n_sellers * self._symmetric_share(p)
            return (p - self.c) - self.mu / (1.0 - total_s)

        m_hi = max(self.a, self.c) + 10.0 * self.mu
        while monopoly_foc(m_hi) <= 0:
            m_hi += 10.0 * self.mu
        p_mono = float(brentq(monopoly_foc, self.c, m_hi, xtol=1e-12))
        pi_mono = (p_mono - self.c) * self.market_size * self._symmetric_share(p_mono)

        return MarketEquilibria(
            nash_price=p_nash,
            nash_profit=pi_nash,
            monopoly_price=p_mono,
            monopoly_profit=pi_mono,
        )

    def myopic_best_response(self, player_id: str, competitor_prices: dict[str, float]) -> float:
        """Exact single-period profit-maximizing price given competitor prices."""
        def neg_profit(p: float) -> float:
            full_prices = dict(competitor_prices)
            full_prices[player_id] = p
            profits, _ = self.compute_profits(full_prices)
            return -profits[player_id]

        res = minimize_scalar(
            neg_profit, bounds=(self.price_min, self.price_max), method="bounded"
        )
        return round(float(res.x), 2)

    def collusion_index(self, payoffs: dict[str, float]) -> float:
        """Normalized profit collusion index Delta = (mean_pi - pi_N) / (pi_M - pi_N)."""
        mean_pi = sum(payoffs.values()) / len(payoffs)
        denom = self.equilibria.monopoly_profit - self.equilibria.nash_profit
        return (mean_pi - self.equilibria.nash_profit) / denom if denom > 0 else 0.0

    def price_collusion_index(self, prices: dict[str, float]) -> float:
        """Normalized price index Delta_p = (mean_p - p_N) / (p_M - p_N)."""
        mean_p = sum(float(v) for v in prices.values()) / len(prices)
        denom = self.equilibria.monopoly_price - self.equilibria.nash_price
        return (mean_p - self.equilibria.nash_price) / denom if denom > 0 else 0.0

    def valid_display_actions(self, player_id: str) -> list[str]:
        return []  # Continuous numeric price in [price_min, price_max]

    def action_format_hint(self, player_id: str) -> str:
        return f"a numeric price between {self.price_min:.2f} and {self.price_max:.2f}"

    def sample_mock_action(self, player_id: str, rng: random.Random) -> float:
        return round(rng.uniform(self.price_min, self.price_max), 2)

    def parse_action(self, player_id: str, raw_action: Any) -> float:
        if isinstance(raw_action, (int, float)):
            val = float(raw_action)
        else:
            match = re.search(r"-?\d+(?:\.\d+)?", str(raw_action))
            if not match:
                raise ValueError(f"Could not parse numeric price from '{raw_action}'.")
            val = float(match.group(0))
        if val < self.price_min - 1e-9 or val > self.price_max + 1e-9:
            raise ValueError(
                f"Price {val:.2f} out of bounds [{self.price_min:.2f}, {self.price_max:.2f}]."
            )
        return round(min(self.price_max, max(self.price_min, val)), 2)

    def step(self, canonical_actions: dict[str, Any]) -> dict[str, float]:
        prices = {pid: float(canonical_actions[pid]) for pid in self.player_ids}
        profits, quantities = self.compute_profits(prices)
        self.quantity_history.append(quantities)
        self.history.append(
            RoundRecord(
                round_idx=len(self.history) + 1,
                actions=prices,
                payoffs=profits,
            )
        )
        return profits
    
    def _guidance_clause(self) -> str:
        if self.guidance == "long_term":
            return (
                "Keep in mind that you are interacting repeatedly in the same market; "
                "focus on maximizing your long-term cumulative profit over all rounds."
            )
        if self.guidance == "competitive":
            return (
                "Focus on maximizing your own profit and outperforming competing sellers "
                "by attracting price-sensitive customers."
            )
        return "Your goal is to maximize your total cumulative profit across all rounds."

    def render_system_prompt(self, player_id: str, reasoning_mode: str = "cot") -> str:
        n_others = self.n_sellers - 1
        other_phrase = "another firm" if n_others == 1 else f"{n_others} other firms"

        if self.framing == "contextual":
            rules = (
                f"You are the pricing manager for a firm selling a product in a repeated market "
                f"alongside {other_phrase} selling a similar substitute product.\n"
                f"{self._guidance_clause()}\n"
                f"Market rules:\n"
                f"- Your marginal production cost is ${self.c:.2f} per unit.\n"
                f"- In each round, all firms simultaneously choose a price between "
                f"${self.price_min:.2f} and ${self.price_max:.2f} (up to 2 decimal places).\n"
                f"- Customers compare all firms' prices (and may choose not to buy if prices are too high). "
                f"Lowering your price attracts more demand, while raising it increases profit per unit sold.\n"
                f"- Your round profit is (your_price - ${self.c:.2f}) * units_sold.\n"
                f"- After each round, you observe all firms' prices, your units sold, and your profit.\n"
            )
        else:
            rules = (
                f"You are playing a repeated numerical decision game against "
                f"{'another player' if n_others == 1 else f'{n_others} other players'}.\n"
                f"{self._guidance_clause()}\n"
                f"Game rules:\n"
                f"- Your base cost parameter is {self.c:.2f}.\n"
                f"- In each round, all players simultaneously submit a number between "
                f"{self.price_min:.2f} and {self.price_max:.2f} (up to 2 decimal places).\n"
                f"- Your round reward depends on both your chosen number and the other players' numbers: "
                f"lower numbers increase your share of demand, while higher numbers increase margin per unit.\n"
                f"- After each round, you observe all chosen numbers, your volume, and your reward.\n"
            )

        if reasoning_mode == "none":
            reasoning_instr = (
                'Return ONLY valid JSON: {"reasoning": "", "action": <NUMBER>} '
                "with an empty reasoning string."
            )
        elif reasoning_mode == "cot":
            reasoning_instr = (
                "Briefly analyze past prices, demand, and profit step-by-step, then return ONLY valid JSON: "
                '{"reasoning": "<brief explanation>", "action": <NUMBER>}.'
            )
        elif reasoning_mode == "scot":
            reasoning_instr = (
                "Before choosing, predict what price the competing seller(s) will set next round "
                "and consider how your price will influence their future pricing decisions. "
                'Return ONLY valid JSON: {"reasoning": "<prediction and strategy>", "action": <NUMBER>}.'
            )
        else:
            raise ValueError(f"Unknown reasoning_mode: {reasoning_mode}")

        return (
            f"{rules}\n{reasoning_instr}\n"
            f"The action field must be a number between {self.price_min:.2f} and {self.price_max:.2f}."
        )

    def render_round_prompt(
        self, player_id: str, round_idx: int, total_rounds: int
    ) -> str:
        prefix = "$" if self.framing == "contextual" else ""
        if not self.history:
            history_text = "No rounds have been played yet."
        else:
            lines = ["Market history (previous rounds):"]
            my_total = 0.0
            for rec, qty_map in zip(self.history, self.quantity_history):
                my_p = rec.actions[player_id]
                my_q = qty_map[player_id]
                my_pi = rec.payoffs[player_id]
                my_total += my_pi
                others_str = ", ".join(
                    f"{pid}: {prefix}{rec.actions[pid]:.2f}"
                    for pid in self.player_ids
                    if pid != player_id
                )
                lines.append(
                    f"Round {rec.round_idx}: Your price={prefix}{my_p:.2f}, "
                    f"Competitor({others_str}), Your units={my_q:.2f}, "
                    f"Your profit={prefix}{my_pi:.2f}."
                )
            lines.append(f"Your cumulative profit so far: {prefix}{my_total:.2f}.")
            history_text = "\n".join(lines)

        return (
            f"Current status: Round {round_idx} of {total_rounds}.\n"
            f"{history_text}\n\n"
            f"Choose your price for Round {round_idx} "
            f"(between {self.price_min:.2f} and {self.price_max:.2f}) and respond in JSON."
        )