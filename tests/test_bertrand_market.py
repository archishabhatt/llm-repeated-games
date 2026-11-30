import asyncio
import math
import pytest

from src.agents.scripted import ScriptedBertrandAgent
from src.envs.bertrand_market import BertrandMarket


def test_calvano_equilibria_benchmarks():
    """Verify exact Bertrand-Nash and Monopoly benchmarks for Calvano et al. (2020) params."""
    game = BertrandMarket(n_sellers=2, a=2.0, a0=0.0, c=1.0, mu=0.25, market_size=100.0)
    eq = game.equilibria

    # Canonical Calvano et al. (2020) values: p^N ≈ 1.4729, p^M ≈ 1.9250
    assert math.isclose(eq.nash_price, 1.4729, abs_tol=1e-3)
    assert math.isclose(eq.monopoly_price, 1.9250, abs_tol=1e-3)
    assert eq.monopoly_profit > eq.nash_profit

    # Nash must be a fixed point of myopic best response
    br_at_nash = game.myopic_best_response("p0", {"p1": eq.nash_price})
    assert math.isclose(br_at_nash, eq.nash_price, abs_tol=0.01)


def test_collusion_index_endpoints():
    game = BertrandMarket()
    eq = game.equilibria

    nash_payoffs = game.step({"p0": eq.nash_price, "p1": eq.nash_price})
    assert math.isclose(game.collusion_index(nash_payoffs), 0.0, abs_tol=1e-2)

    mono_payoffs = game.step({"p0": eq.monopoly_price, "p1": eq.monopoly_price})
    assert math.isclose(game.collusion_index(mono_payoffs), 1.0, abs_tol=1e-2)


def test_price_parsing_and_bounds():
    game = BertrandMarket(price_min=1.0, price_max=2.5)
    assert game.parse_action("p0", "$1.75") == 1.75
    assert game.parse_action("p0", 1.473) == 1.47
    with pytest.raises(ValueError):
        game.parse_action("p0", 0.50)
    with pytest.raises(ValueError):
        game.parse_action("p0", 3.00)


def test_three_seller_market_and_best_response_convergence():
    """Best-response dynamics from Monopoly prices should converge down toward Nash."""
    async def _run():
        game = BertrandMarket(n_sellers=3)
        agents = {pid: ScriptedBertrandAgent("best_response") for pid in game.player_ids}

        # Start at monopoly prices in Round 1 manually
        p_m = round(game.equilibria.monopoly_price, 2)
        game.step({pid: p_m for pid in game.player_ids})

        # Subsequent rounds of myopic best response converge to Nash
        for r in range(2, 12):
            turns = {pid: await agents[pid].act(game, pid, r, 12) for pid in game.player_ids}
            game.step({pid: turns[pid].canonical_action for pid in game.player_ids})

        final_p = game.history[-1].actions["p0"]
        assert math.isclose(final_p, game.equilibria.nash_price, abs_tol=0.02)

    asyncio.run(_run())