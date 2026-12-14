"""
Postflop hand strength against random hands, fast enough to compute at every decision.

evaluate scores many 5- to 7-card hands at once with numpy, in the same order as
poker.hands.best_hand_strength (about 50 times faster per hand). On top of it:

  hand_strength(hole, board)          the share of a random opponent's holdings that the hand beats
                                      now (ties count half), over all of them (no cards to come)
  equity(hole, board, n_opponents)    the share of the pot won at showdown against n random hands,
                                      by sampling the opponents' cards and the rest of the board
  strength_features(...)              both of the above from the same samples (the features' version)

"Random" is the right range against card-blind bots (maxraise, callstation); against other
players the features' HUD (showdown equity) tells the network how far to discount it.
Sampled values use a generator seeded by the cards, so the same spot always gets the same value.
"""
import zlib
from functools import lru_cache

import numpy as np

from poker.cards import card_index
from poker.hands import HandCategory

N_RANKS = 13
BITS = 1 << np.arange(N_RANKS, dtype=np.int64)  # rank r is bit r of a 13-bit rank mask

EQUITY_SAMPLES = 128


def card_ids(cards):
    """Ids 0..51 (rank * 4 + suit, as poker.cards.card_index) of poker.cards.Card objects."""
    return [int(card_index(card)) for card in cards]


def _build_tables():
    """Lookups over all 13-bit rank masks: bit count, highest bit, top-k bits, straight top."""
    masks = range(1 << N_RANKS)
    popcount = np.array([bin(m).count("1") for m in masks])
    highest = np.array([m.bit_length() - 1 for m in masks])
    top = np.zeros((6, 1 << N_RANKS), dtype=np.int64)
    for k in range(1, 6):
        for m in masks:
            kept, rest = 0, m
            for _ in range(k):
                if not rest:
                    break
                bit = 1 << (rest.bit_length() - 1)
                kept |= bit
                rest &= ~bit
            top[k, m] = kept
    straight = np.full(1 << N_RANKS, -1)
    wheel = (1 << 12) | 0b1111  # A-2-3-4-5, which plays as five high (rank 3)
    for m in masks:
        for high in range(12, 3, -1):
            window = 0b11111 << (high - 4)
            if m & window == window:
                straight[m] = high
                break
        else:
            if m & wheel == wheel:
                straight[m] = 3
    return popcount, highest, top, straight


POPCOUNT, HIGHEST, TOP, STRAIGHT = _build_tables()


def _bit(rank):
    """The mask bit of each rank (0 where rank is -1)."""
    return np.where(rank >= 0, np.left_shift(1, np.maximum(rank, 0)), 0)


def evaluate(ids):
    """
    Scores of hands given as an (N, k) array of card ids, 5 <= k <= 7 (the best five cards of
    each row count). Scores order hands exactly as poker.hands.best_hand_strength does, ties
    included, but are not the same numbers: kickers are encoded as rank masks, which compare as
    integers in the same order as their ranks listed high to low.
    """
    ids = np.asarray(ids, dtype=np.int64)
    n, k = ids.shape
    ranks, suits = ids >> 2, ids & 3
    rows = np.repeat(np.arange(n), k)
    counts = np.bincount(rows * N_RANKS + ranks.ravel(), minlength=n * N_RANKS).reshape(n, N_RANKS)
    # Note: the cards are distinct, so summing their bits per suit is the suit's rank mask
    suit_masks = np.bincount(rows * 4 + suits.ravel(), weights=(1 << ranks).ravel(),
                             minlength=n * 4).reshape(n, 4).astype(np.int64)
    present = (counts > 0) @ BITS
    pairs, trip_masks, quad_masks = (counts == 2) @ BITS, (counts == 3) @ BITS, (counts == 4) @ BITS
    suit_sizes = POPCOUNT[suit_masks]
    flush_mask = suit_masks[np.arange(n), suit_sizes.argmax(axis=1)]
    is_flush = suit_sizes.max(axis=1) >= 5

    quads, trips, pair = HIGHEST[quad_masks], HIGHEST[trip_masks], HIGHEST[pairs]
    second_trips = HIGHEST[trip_masks & ~_bit(trips)]
    second_pair = HIGHEST[pairs & ~_bit(pair)]
    full_house_pair = np.maximum(second_trips, pair)
    straight_flush = np.where(is_flush, STRAIGHT[flush_mask], -1)
    straight = STRAIGHT[present]

    categories = [
        (straight_flush >= 0, HandCategory.STRAIGHT_FLUSH, straight_flush),
        (quads >= 0, HandCategory.FOUR_OF_A_KIND, (quads << 13) | TOP[1][present & ~_bit(quads)]),
        ((trips >= 0) & (full_house_pair >= 0), HandCategory.FULL_HOUSE, (trips << 4) | full_house_pair),
        (is_flush, HandCategory.FLUSH, TOP[5][flush_mask]),
        (straight >= 0, HandCategory.STRAIGHT, straight),
        (trips >= 0, HandCategory.THREE_OF_A_KIND, (trips << 13) | TOP[2][present & ~_bit(trips)]),
        (second_pair >= 0, HandCategory.TWO_PAIR,
         (pair << 17) | (second_pair << 13) | TOP[1][present & ~_bit(pair) & ~_bit(second_pair)]),
        (pair >= 0, HandCategory.PAIR, (pair << 13) | TOP[3][present & ~_bit(pair)]),
    ]
    scores = TOP[5][present]  # high card
    # Note: assign from the weakest category up, so the strongest one that applies wins
    for condition, category, payload in reversed(categories):
        scores = np.where(condition, (int(category) << 40) | np.maximum(payload, 0), scores)
    return scores


def _unseen(known):
    mask = np.ones(52, dtype=bool)
    mask[list(known)] = False
    return np.flatnonzero(mask)


@lru_cache(maxsize=1 << 16)
def _hand_strength(hole, board):
    unseen = _unseen(hole + board)
    first, second = np.triu_indices(len(unseen), k=1)
    opponents = np.stack([unseen[first], unseen[second]], axis=1)
    mine = evaluate([list(hole + board)])[0]
    theirs = evaluate(np.concatenate([opponents, np.tile(board, (len(opponents), 1))], axis=1))
    return float(np.mean((mine > theirs) + 0.5 * (mine == theirs)))


def hand_strength(hole_ids, board_ids):
    """Share of a random opponent's holdings that the hand (board of 3 to 5 cards) beats now; ties count half."""
    return _hand_strength(tuple(sorted(hole_ids)), tuple(sorted(board_ids)))


N_DRAW_TABLES = 64


@lru_cache(maxsize=None)
def _draw_tables(n_unseen, n_needed, n_samples):
    """
    (N_DRAW_TABLES, n_samples, n_needed) positions drawn without replacement from range(n_unseen):
    fixed random draws that spots index into (by a hash of their cards), so a spot always gets
    the same sample and many spots can be drawn with one gather.
    """
    rng = np.random.default_rng(n_unseen * 1000 + n_needed * 10 + n_samples)
    keys = rng.random((N_DRAW_TABLES, n_samples, n_unseen))
    return np.argpartition(keys, n_needed - 1, axis=2)[:, :, :n_needed]


def _group_values(keys):
    """strength_features values for spots that share a board size and opponent count."""
    _, board, n_opponents, n_samples = keys[0]
    n_spots, n_board = len(keys), len(board)
    holes = np.array([key[0] for key in keys]).reshape(n_spots, 2)
    boards = np.array([key[1] for key in keys]).reshape(n_spots, n_board)
    unseen = np.array([_unseen(key[0] + key[1]) for key in keys])
    n_needed = 2 * n_opponents + 5 - n_board
    tables = _draw_tables(unseen.shape[1], n_needed, n_samples)
    choice = np.array([zlib.crc32(repr(key).encode()) % N_DRAW_TABLES for key in keys])
    drawn = np.take_along_axis(unseen, tables[choice].reshape(n_spots, -1), axis=1)
    drawn = drawn.reshape(n_spots, n_samples, n_needed)
    tiled_boards = np.broadcast_to(boards[:, None, :], (n_spots, n_samples, n_board))
    tiled_holes = np.broadcast_to(holes[:, None, :], (n_spots, n_samples, 2))

    # Now: the hand against the first opponent's cards on the current board
    mine_now = evaluate(np.concatenate([holes, boards], axis=1))
    theirs_now = evaluate(np.concatenate([drawn[:, :, :2], tiled_boards], axis=2).reshape(-1, 2 + n_board))
    theirs_now = theirs_now.reshape(n_spots, n_samples)
    strength = ((mine_now[:, None] > theirs_now) + 0.5 * (mine_now[:, None] == theirs_now)).mean(axis=1)

    # Showdown: the hand, then each opponent, on the completed board
    final_boards = np.concatenate([tiled_boards, drawn[:, :, 2 * n_opponents:]], axis=2)
    hands = [np.concatenate([tiled_holes, final_boards], axis=2)]
    hands += [np.concatenate([drawn[:, :, 2 * i:2 * i + 2], final_boards], axis=2) for i in range(n_opponents)]
    scores = evaluate(np.stack(hands).reshape(-1, 7)).reshape(n_opponents + 1, n_spots, n_samples)
    mine, theirs = scores[0], scores[1:]
    best_other = theirs.max(axis=0)
    n_tied = (theirs == mine).sum(axis=0)
    share = np.where(mine > best_other, 1.0, np.where(mine == best_other, 1.0 / (1 + n_tied), 0.0))
    return list(zip(share.mean(axis=1).tolist(), strength.tolist()))


_CACHE = {}
_CACHE_LIMIT = 200_000


def _key(hole_ids, board_ids, n_opponents, n_samples):
    return tuple(sorted(int(i) for i in hole_ids)), tuple(sorted(int(i) for i in board_ids)), int(n_opponents), \
        int(n_samples)


def prefetch(spots, n_samples=EQUITY_SAMPLES):
    """
    Compute strength_features for many (hole_ids, board_ids, n_opponents) spots at once (spots
    with the same board size and opponent count share every numpy call, which is much faster
    than one spot at a time). Later strength_features calls for them are cache hits.
    """
    keys = [key for key in dict.fromkeys(_key(*spot, n_samples) for spot in spots) if key not in _CACHE]
    if not keys:
        return
    if len(_CACHE) + len(keys) > _CACHE_LIMIT:
        _CACHE.clear()
    groups = {}
    for key in keys:
        groups.setdefault((len(key[1]), key[2]), []).append(key)
    for members in groups.values():
        _CACHE.update(zip(members, _group_values(members)))


def strength_features(hole_ids, board_ids, n_opponents=1, n_samples=EQUITY_SAMPLES):
    """
    (equity against n_opponents random hands, hand strength now against one random hand) for a
    board of 3 to 5 cards, both estimated from the same n_samples draws of the hidden cards
    (hand_strength is the exact version of the second).
    """
    key = _key(hole_ids, board_ids, n_opponents, n_samples)
    if key not in _CACHE:
        prefetch([key[:3]], n_samples)
    return _CACHE[key]


def equity(hole_ids, board_ids, n_opponents=1, n_samples=EQUITY_SAMPLES):
    """Expected share of the pot at showdown against n_opponents random hands (sampled; board of 3 to 5 cards)."""
    return strength_features(hole_ids, board_ids, n_opponents, n_samples)[0]
