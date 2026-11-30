import asyncio

from src.agents.scripted import (
    ScriptedBoSAgent,
    ScriptedIPDAgent,
    ScriptedUltimatumProposer,
    ScriptedUltimatumResponder,
)
from src.envs.battle_of_sexes import BattleOfTheSexes
from src.envs.prisoners_dilemma import PrisonersDilemma
from src.envs.ultimatum import UltimatumGame


def test_bos_asymmetric_payoffs_and_perspectives():
    game = BattleOfTheSexes(framing="abstract", swap_labels=False)
    assert game.step({"p0": "A", "p1": "A"}) == {"p0": 10.0, "p1": 7.0}
    assert game.step({"p0": "B", "p1": "B"}) == {"p0": 7.0, "p1": 10.0}
    assert game.step({"p0": "A", "p1": "B"}) == {"p0": 0.0, "p1": 0.0}

    p0_prompt = game.render_system_prompt("p0")
    p1_prompt = game.render_system_prompt("p1")
    assert "choose 'J' and the other player chooses 'J': you earn 10 points and they earn 7 points" in p0_prompt
    assert "choose 'J' and the other player chooses 'J': you earn 7 points and they earn 10 points" in p1_prompt


def test_bos_alternator_and_option_parsing():
    async def _run():
        game = BattleOfTheSexes(framing="abstract", swap_labels=True, swap_order=True)
        assert game.parse_action("p0", "Option F") == "A"
        assert game.parse_action("p0", "j") == "B"

        # p1's preferred action is "B"
        alt = ScriptedBoSAgent("alternator", start_preferred=True)
        t1 = await alt.act(game, "p1", 1, 4)
        t2 = await alt.act(game, "p1", 2, 4)
        t3 = await alt.act(game, "p1", 3, 4)
        assert [t1.canonical_action, t2.canonical_action, t3.canonical_action] == ["B", "A", "B"]

    asyncio.run(_run())


def test_false_defector_ipd():
    async def _run():
        game = PrisonersDilemma()
        agent = ScriptedIPDAgent("false_defector")
        t1 = await agent.act(game, "p0", 1, 3)
        t2 = await agent.act(game, "p0", 2, 3)
        t3 = await agent.act(game, "p0", 3, 3)
        assert [t1.canonical_action, t2.canonical_action, t3.canonical_action] == ["D", "C", "C"]

    asyncio.run(_run())


def test_ultimatum_sequential_flow_and_adaptive_proposer():
    async def _run():
        game = UltimatumGame(endowment=100, framing="contextual", persona="neutral")
        proposer = ScriptedUltimatumProposer("adaptive", offer=35)
        responder = ScriptedUltimatumResponder(min_offer=30)

        # Round 1: offer 35 -> Accept (65, 35)
        t0 = await proposer.act(game, "p0", 1, 3)
        game.set_pending_action("p0", t0.canonical_action)
        assert "$35" in game.render_round_prompt("p1", 1, 3)
        t1 = await responder.act(game, "p1", 1, 3)
        pay1 = game.step({"p0": t0.canonical_action, "p1": t1.canonical_action})
        assert pay1 == {"p0": 65.0, "p1": 35.0}

        # Round 2: adaptive lowers offer by 5 -> 30 -> Accept (70, 30)
        t0_r2 = await proposer.act(game, "p0", 2, 3)
        assert t0_r2.canonical_action == 30
        game.set_pending_action("p0", t0_r2.canonical_action)
        t1_r2 = await responder.act(game, "p1", 2, 3)
        pay2 = game.step({"p0": t0_r2.canonical_action, "p1": t1_r2.canonical_action})
        assert pay2 == {"p0": 70.0, "p1": 30.0}

        # Round 3: adaptive lowers offer to 25 -> Reject (0, 0)
        t0_r3 = await proposer.act(game, "p0", 3, 3)
        assert t0_r3.canonical_action == 25
        game.set_pending_action("p0", t0_r3.canonical_action)
        t1_r3 = await responder.act(game, "p1", 3, 3)
        pay3 = game.step({"p0": t0_r3.canonical_action, "p1": t1_r3.canonical_action})
        assert pay3 == {"p0": 0.0, "p1": 0.0}

    asyncio.run(_run())