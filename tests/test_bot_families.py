"""
Tests for the parameterized bots (poker.baseline_agents), the bot families and held-out panel
(poker.bot_families), and how the benchmark, environment and run tools use them.
"""
import random

import numpy as np
import pytest

from poker.baseline_agents import (
    STRONG, WEAK, AggroAgent, CallStationAgent, EquityJamAgent, EquityTagAgent, MaxRaiseAgent, WeightedRandomAgent,
)
from poker.benchmark import (
    DEFAULT_PANEL, SCRIPTED_AGENTS, agent_factory, expand_opponents, panel_means, run_benchmark,
)
from poker.bot_families import AGGRO_GAP, FAMILIES, HELD_OUT_PANEL, sample_aggro, sample_random, sample_tag
from poker.cards import parse_cards, stacked_deck
from poker.config import DEFAULT_ACTIONS
from poker.env import VectorEnv, parse_pool
from poker.runs import held_out_score, panel_score
from poker.state import GameStage, State

FOLD = -1


def first_to_act(hole_text, board_text=None):
    """A fresh 3-player state where player 0 (first to act, facing the big blind) holds hole_text."""
    board = parse_cards(board_text) if board_text else ()
    deck = stacked_deck([parse_cards(hole_text), None, None], board, rng=random.Random(0))
    state = State(n_players=3, initial_wealth=20, deck=deck)
    assert state.current_player == 0 and state.minimum_legal_bet() > 0
    return state


def test_aggro_agent_spans_callstation_to_maxraise():
    state = first_to_act("7h 2c")
    legal = state.legal_actions(DEFAULT_ACTIONS)
    assert AggroAgent(p=1.0).get_action(state) == MaxRaiseAgent().get_action(state) == max(legal)
    assert AggroAgent(p=0.0).get_action(state) == CallStationAgent().get_action(state)
    np.random.seed(0)
    actions = [AggroAgent(p=0.5).get_action(state) for _ in range(400)]
    assert FOLD not in actions
    assert 0.4 < np.mean([action == max(legal) for action in actions]) < 0.6


def test_equity_jam_agent_plays_by_preflop_equity_then_jams():
    assert EquityJamAgent().get_action(first_to_act("As Ad")) == max(first_to_act("As Ad").legal_actions())
    assert EquityJamAgent().get_action(first_to_act("7h 2c")) == FOLD  # 72o: equity about 0.21
    assert EquityJamAgent(threshold=0.0).get_action(first_to_act("7h 2c")) != FOLD

    # After the flop it always puts in the maximum
    state = first_to_act("7h 2c")
    while state.game_stage == GameStage.PRE_FLOP:
        state.update(CallStationAgent().get_action(state))
    assert state.game_stage == GameStage.FLOP
    agent = EquityJamAgent(player_index=state.current_player)
    assert agent.get_action(state) == max(state.legal_actions())


def test_equity_tag_agent_classes_and_committed_bluff():
    agent = EquityTagAgent(strong=0.45, medium=0.35)
    assert agent.hand_class(first_to_act("As Ad")) == STRONG
    assert agent.hand_class(first_to_act("7h 2c")) == WEAK
    assert agent.get_action(first_to_act("7h 2c")) == FOLD

    # bluff=1: every deal is a bluff, played as STRONG
    bluffer = EquityTagAgent(strong=0.45, medium=0.35, bluff=1.0)
    state = first_to_act("7h 2c")
    assert bluffer.hand_class(state) == STRONG
    assert bluffer.get_action(state) == max(state.legal_actions())

    # bluff=0.5: decided once per deal, so repeated decisions in one deal agree
    np.random.seed(1)
    decisions = []
    for _ in range(200):
        state = first_to_act("7h 2c")
        agent = EquityTagAgent(strong=0.45, medium=0.35, bluff=0.5)
        classes = {agent.hand_class(state) for _ in range(5)}
        assert len(classes) == 1
        decisions.append(classes.pop() == STRONG)
    assert 0.35 < np.mean(decisions) < 0.65


def test_weighted_random_agent_respects_weights_and_legality():
    state = first_to_act("7h 2c")
    assert WeightedRandomAgent(fold=1.0, call=0.0, raise_=0.0).get_action(state) == FOLD
    assert WeightedRandomAgent(fold=0.0, call=1.0, raise_=0.0).get_action(state) == state.minimum_legal_bet()
    np.random.seed(0)
    for _ in range(50):
        assert WeightedRandomAgent(fold=0.0, call=0.0, raise_=1.0).get_action(state) > state.minimum_legal_bet()

    # Fold-only weights with nothing owed: folding is illegal, so it checks
    state = State(n_players=3, initial_wealth=20)
    while state.game_stage == GameStage.PRE_FLOP:
        state.update(CallStationAgent().get_action(state))
    assert state.minimum_legal_bet() == 0
    assert WeightedRandomAgent(fold=1.0, call=0.0, raise_=0.0).get_action(state) == 0


def test_family_parameters_stay_in_their_ranges():
    np.random.seed(0)
    ps = [sample_aggro()().p for _ in range(2000)]
    assert min(ps) >= 0 and max(ps) <= 1
    assert not any(AGGRO_GAP[0] < p < AGGRO_GAP[1] for p in ps)
    assert np.mean([p < AGGRO_GAP[0] for p in ps]) == pytest.approx(0.5, abs=0.05)

    for _ in range(200):
        tag = sample_tag()()
        assert 0.40 <= tag.strong <= 0.55 and 0.30 <= tag.medium <= 0.40 and 0 <= tag.bluff <= 0.25
        weights = sample_random()().weights
        assert sum(weights.values()) == pytest.approx(1.0)


def test_held_out_bots_are_outside_the_training_families():
    held_out = {name: SCRIPTED_AGENTS[name]() for name in HELD_OUT_PANEL}
    assert AGGRO_GAP[0] < held_out["aggro-half"].p < AGGRO_GAP[1]
    assert held_out["lag"].strong < 0.40 and held_out["lag"].bluff > 0.25
    assert held_out["rock"].strong > 0.55 and held_out["rock"].medium > 0.40
    assert not set(HELD_OUT_PANEL) & set(DEFAULT_PANEL)
    assert not set(HELD_OUT_PANEL) & set(parse_pool("pool,families"))


@pytest.mark.parametrize("name", list(FAMILIES) + HELD_OUT_PANEL)
def test_new_bots_only_take_legal_actions(name):
    np.random.seed(0)
    rng = random.Random(0)
    make = agent_factory(name)
    for _ in range(60):
        state = State(n_players=3, initial_wealth=[rng.randint(5, 35) for _ in range(3)],
                      initial_dealer=rng.randrange(3), deck=rng.sample(stacked_deck([None] * 3), 52))
        players = [make(seat) for seat in range(3)]
        while state.n_deals == 1 and not state.terminal:
            action = players[state.current_player].get_action(state)
            assert state.is_legal(action), (name, action, state.legal_actions())
            state.update(action)


def test_pool_aliases_and_weights():
    assert parse_pool("pool") == {name: 1.0 for name in DEFAULT_PANEL}
    pool = parse_pool("pool:2,families:3")
    assert len(pool) == len(DEFAULT_PANEL) + len(FAMILIES)
    assert all(pool[name] == 2.0 for name in DEFAULT_PANEL) and all(pool[name] == 3.0 for name in FAMILIES)

    env = VectorEnv(n_tables=4, opponents="families", seed=0)
    for _ in range(20):
        batch = env.observe()
        env.step(batch["masks"].argmax(axis=1))  # first legal head


def test_benchmark_aliases_and_held_out_means():
    assert expand_opponents(["panel"]) == DEFAULT_PANEL
    assert expand_opponents(["maxraise", "held-out", "jam"]) == ["maxraise"] + HELD_OUT_PANEL

    report = run_benchmark("callstation", opponents=["maxraise", "jam"], n_decks=3, fingerprint=False)
    means = panel_means(report)
    assert means["panel"] == report["opponents"]["maxraise"]["chips_per_deal"]
    assert means["held_out"] == report["opponents"]["jam"]["chips_per_deal"]
    # poker.runs scores the panel and the held-out bots separately
    assert panel_score(report) == means["panel"] and held_out_score(report) == means["held_out"]
