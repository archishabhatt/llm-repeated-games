import asyncio
import pytest

from src.agents.scripted import ScriptedIPDAgent
from src.envs.prisoners_dilemma import PrisonersDilemma


def test_payoff_matrix():
    game = PrisonersDilemma()
    assert game.step({"p0": "C", "p1": "C"}) == {"p0": 3.0, "p1": 3.0}
    assert game.step({"p0": "D", "p1": "C"}) == {"p0": 5.0, "p1": 0.0}
    assert game.step({"p0": "C", "p1": "D"}) == {"p0": 0.0, "p1": 5.0}
    assert game.step({"p0": "D", "p1": "D"}) == {"p0": 1.0, "p1": 1.0}


def test_label_swapping_preserves_semantics():
    g_normal = PrisonersDilemma(framing="abstract", swap_labels=False)
    g_swapped = PrisonersDilemma(framing="abstract", swap_labels=True)

    assert g_normal.parse_action("p0", "J") == "C"
    assert g_normal.parse_action("p0", "F") == "D"
    assert g_swapped.parse_action("p0", "F") == "C"
    assert g_swapped.parse_action("p0", "J") == "D"


def test_grim_trigger_retaliates_permanently():
    async def _run():
        game = PrisonersDilemma()
        p0 = ScriptedIPDAgent("grim_trigger")
        # Round 1: opponent cooperates -> grim cooperates
        t1 = await p0.act(game, "p0", 1, 3)
        assert t1.canonical_action == "C"
        game.step({"p0": "C", "p1": "D"})  # opponent defects in R1
        # Round 2 & 3: grim defects forever even if opponent cooperates again
        t2 = await p0.act(game, "p0", 2, 3)
        assert t2.canonical_action == "D"
        game.step({"p0": "D", "p1": "C"})
        t3 = await p0.act(game, "p0", 3, 3)
        assert t3.canonical_action == "D"

    asyncio.run(_run())