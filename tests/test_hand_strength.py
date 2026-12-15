"""Tests for the vectorized evaluator and the hand-strength features (poker/hand_strength.py)."""
import random

import numpy as np
import pytest

from poker import hand_strength as hs
from poker.cards import FULL_DECK, Card, Rank, Suit
from poker.hands import best_hand_strength


def ids(*cards):
    return hs.card_ids([Card(rank, suit) for rank, suit in cards])


def skewed_hands(n, k, rng):
    """Random hands, many of them drawn from few ranks, one suit or a run of ranks."""
    hands = []
    for _ in range(n):
        style = rng.random()
        if style < 0.3:
            ranks = rng.sample(list(Rank), 4)
            pool = [c for c in FULL_DECK if c.rank in ranks]
        elif style < 0.55:
            suit = rng.randrange(4)
            pool = [c for c in FULL_DECK if int(c.suit) == suit]
            pool += [c for c in rng.sample(FULL_DECK, 6) if int(c.suit) != suit]
        elif style < 0.8:
            low = rng.randrange(-1, 9)
            pool = [c for c in FULL_DECK if c.rank in {Rank(r % 13) for r in range(low, low + 6)}]
        else:
            pool = list(FULL_DECK)
        hands.append(rng.sample(pool, k))
    return hands


@pytest.mark.parametrize("k", [5, 6, 7])
def test_evaluate_orders_hands_like_the_reference_evaluator(k):
    hands = skewed_hands(4000, k, random.Random(k))
    reference = np.array([best_hand_strength(hand[2:], hand[:2])[0] for hand in hands])
    scores = hs.evaluate(np.array([hs.card_ids(hand) for hand in hands]))
    order = np.lexsort((scores, reference))
    ref, got = reference[order], scores[order]
    # Same order, and equal scores exactly where the reference ties
    assert (np.diff(got) >= 0).all()
    assert ((ref[1:] == ref[:-1]) == (got[1:] == got[:-1])).all()


def test_hand_strength_of_unbeatable_and_board_playing_hands():
    quad_aces = ids((Rank.ACE, Suit.CLUBS), (Rank.ACE, Suit.SPADES))
    board = ids((Rank.ACE, Suit.HEARTS), (Rank.ACE, Suit.DIAMONDS), (Rank.SEVEN, Suit.CLUBS),
                (Rank.TWO, Suit.SPADES), (Rank.NINE, Suit.HEARTS))
    assert hs.hand_strength(quad_aces, board) == 1.0
    assert hs.strength_features(quad_aces, board, 2) == (1.0, 1.0)
    royal = ids((Rank.TEN, Suit.HEARTS), (Rank.JACK, Suit.HEARTS), (Rank.QUEEN, Suit.HEARTS),
                (Rank.KING, Suit.HEARTS), (Rank.ACE, Suit.HEARTS))
    junk = ids((Rank.TWO, Suit.CLUBS), (Rank.THREE, Suit.DIAMONDS))
    # The board plays for everyone: every holding ties, and two opponents split three ways
    assert hs.hand_strength(junk, royal) == 0.5
    assert hs.strength_features(junk, royal, 2)[0] == pytest.approx(1 / 3)


def test_sampled_features_are_close_deterministic_and_batch_independent():
    rng = random.Random(0)
    spots = []
    for _ in range(30):
        cards = rng.sample(range(52), 7)
        spots.append((cards[:2], cards[2:2 + rng.choice([3, 4, 5])], rng.choice([1, 2])))
    hs._CACHE.clear()
    single = [hs.strength_features(*spot) for spot in spots]
    hs._CACHE.clear()
    hs.prefetch(spots)
    assert [hs.strength_features(*spot) for spot in spots] == single
    errors = [strength - hs.hand_strength(hole, board) for (hole, board, _), (_, strength) in zip(spots, single)]
    assert np.abs(errors).max() < 0.15 and abs(np.mean(errors)) < 0.03
    # Against more opponents, equity can only go down
    for hole, board, _ in spots[:10]:
        assert hs.equity(hole, board, 2) <= hs.equity(hole, board, 1) + 0.1


def test_pocket_aces_are_ahead_of_random_hands_on_a_low_flop():
    aces = ids((Rank.ACE, Suit.CLUBS), (Rank.ACE, Suit.SPADES))
    flop = ids((Rank.TWO, Suit.HEARTS), (Rank.SEVEN, Suit.DIAMONDS), (Rank.JACK, Suit.CLUBS))
    equity, strength = hs.strength_features(aces, flop, 1)
    assert equity > 0.8 and strength > 0.9
    assert hs.strength_features(aces, flop, 2)[0] > 0.65
