"""Tests for the Q-value check (poker/qcheck.py)."""
import random

import numpy as np

from poker.actions import Head, legal_mask
from poker.baseline_agents import MaxRaiseAgent
from poker.cards import FULL_DECK
from poker.dqn import DQNAgent, QNetwork
from poker.qcheck import card_key, check_report, clone, collect_spots, format_check, redeal_hidden, rollout_values
from poker.state import State


def small_agent(seed=0):
    import torch

    torch.manual_seed(seed)
    return DQNAgent(QNetwork(hidden=(16,)))


def test_redeal_keeps_the_seats_cards_and_the_board():
    state = State(n_players=3, initial_wealth=20, initial_dealer=0, deck=random.Random(1).sample(FULL_DECK, 52))
    state.public_cards = [state.shuffled_deck.pop() for _ in range(3)]
    mine, board = list(state.hole_cards[1]), list(state.public_cards)
    copied = clone(state)
    redeal_hidden(copied, 1, random.Random(2))
    assert copied.hole_cards[1] == mine and copied.public_cards == board
    cards = [card_key(c) for hand in copied.hole_cards for c in hand] + [card_key(c) for c in board + copied.shuffled_deck]
    assert len(cards) == len(set(cards)) == 52
    assert state.hole_cards[0] != copied.hole_cards[0] or state.hole_cards[2] != copied.hole_cards[2]


def test_fold_rollouts_equal_the_exact_fold_value_and_leave_the_spot_alone():
    agent = small_agent()
    state = State(n_players=3, initial_wealth=20, initial_dealer=2, deck=random.Random(3).sample(FULL_DECK, 52))
    # Dealer 2: seat 0 posts the small blind, seat 1 the big blind, seat 2 acts first and raises
    state.update(max(state.legal_actions()))
    seat = state.current_player
    agent.player_index = seat
    opponents = {s: MaxRaiseAgent(s) for s in range(3) if s != seat}
    before = (state.current_player, state.total_bets(), len(state.shuffled_deck), list(state.wealth))
    values = rollout_values(state, seat, agent, opponents, 6, random.Random(4))
    assert (state.current_player, state.total_bets(), len(state.shuffled_deck), list(state.wealth)) == before
    fold_value = -state.total_bet_by_player(seat) / state.big_blind
    assert np.allclose(values["agent"][:, Head.FOLD], fold_value)
    assert np.allclose(values["max"][:, Head.FOLD], fold_value)
    assert np.isnan(values["agent"][:, ~legal_mask(state)]).all()


def test_check_report_summarizes_streets_and_preflop_buckets():
    agent = small_agent()
    spots = collect_spots(agent, "maxraise", n_spots=12, n_rollouts=4, warmup_deals=3, seed=0)
    report = check_report(spots)
    assert report["n_spots"] == 12
    assert "pre_flop" in report["streets"]
    assert sum(row["n"] for row in report["streets"].values()) == 12
    assert all(np.isfinite(row["bias"]) and np.isfinite(row["regret"]) for row in report["streets"].values())
    assert format_check(report).startswith("Q check")
