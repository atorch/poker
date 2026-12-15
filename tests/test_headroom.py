"""Tests for the postflop headroom test (poker/headroom.py)."""
import random

import torch

from poker.benchmark import SeatedAgent, chips_per_deal_duplicate, play_one_deal
from poker.baseline_agents import CallStationAgent, MaxRaiseAgent
from poker.cards import FULL_DECK
from poker.dqn import DQNAgent, QNetwork
from poker.headroom import MODES, PostflopOverride, headroom


def test_override_plays_legal_actions_and_scripted_lines_postflop():
    torch.manual_seed(0)
    agent = DQNAgent(QNetwork(hidden=(16,)))
    rng = random.Random(0)
    for mode in MODES:
        for _ in range(20):
            actions = []

            def on_decision(seat, state, action):
                if seat == 0:
                    assert action in state.legal_actions()
                    if mode == "max" and state.public_cards:
                        assert action == max(state.legal_actions())
                    actions.append(action)

            players = [SeatedAgent(PostflopOverride(agent, mode, 0), 0), MaxRaiseAgent(1), MaxRaiseAgent(2)]
            play_one_deal(players, rng.sample(FULL_DECK, 52), 20, rng.randrange(3), on_decision)


def test_none_mode_is_the_agent_itself():
    torch.manual_seed(1)
    agent = DQNAgent(QNetwork(hidden=(16,)))
    results = headroom(agent, "callstation", n_decks=5, modes=("none",))
    plain = chips_per_deal_duplicate(lambda seat: SeatedAgent(agent, seat), lambda seat: CallStationAgent(seat), 5,
                                     random.Random(0))
    assert results == {"none": plain}
