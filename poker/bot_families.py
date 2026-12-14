"""
Parameterized bot families for training, and held-out bots for evaluation
(TICKET_learner_redesign.md, "measure and improve generalization").

A family is a sampler: FAMILIES[name]() draws parameters and returns a constructor
(player_index -> agent) with those parameters fixed. The training environment draws a member for
each seat of each table (poker.env), so opponents come from a continuous population rather than
seven fixed bots; with several deals per table a member keeps its parameters, which is what a
HUD can learn about. As a plain agent spec (poker.benchmark.SCRIPTED_AGENTS), a family draws a
new member every time it builds an agent.

    aggro-family    AggroAgent(p): card-blind, raises the maximum with probability p, otherwise
                    checks or calls, never folds. p is uniform on [0, 0.35] or [0.65, 1].
    tag-family      EquityTagAgent: preflop thresholds strong ~ U[0.40, 0.55] and
                    medium ~ U[0.30, 0.40] (equity against two random hands), a committed bluff
                    in a fraction ~ U[0, 0.25] of deals, folds after the flop or not (50/50).
    random-family   WeightedRandomAgent with fold / call / raise weights ~ Dirichlet(1, 1, 1).

HELD_OUT_AGENTS are never used in training, and sit outside the families' parameter ranges:

    jam             EquityJamAgent(0.30): enters with the top 60% of hands, then always puts in the max
    aggro-half      AggroAgent(0.5), inside the gap in aggro-family's range of p
    lag             loose-aggressive EquityTagAgent: strong >= 0.36, medium >= 0.27, bluffs 40% of deals,
                    never folds after the flop
    rock            EquityTagAgent: strong >= 0.60, medium >= 0.48 (only premium hands), never bluffs

Both kinds draw from np.random, like the other scripted agents.
"""
from functools import partial

import numpy as np

from poker.baseline_agents import AggroAgent, EquityJamAgent, EquityTagAgent, WeightedRandomAgent

AGGRO_GAP = (0.35, 0.65)  # p in this range is held out (aggro-half sits in the middle)


def sample_aggro():
    low, high = AGGRO_GAP
    u = np.random.uniform(0.0, 1.0 - (high - low))
    return partial(AggroAgent, p=u if u < low else u + (high - low))


def sample_tag():
    return partial(
        EquityTagAgent,
        strong=np.random.uniform(0.40, 0.55),
        medium=np.random.uniform(0.30, 0.40),
        bluff=np.random.uniform(0.0, 0.25),
        fold_postflop=bool(np.random.random() < 0.5),
    )


def sample_random():
    fold, call, raise_ = np.random.dirichlet([1.0, 1.0, 1.0])
    return partial(WeightedRandomAgent, fold=fold, call=call, raise_=raise_)


FAMILIES = {
    "aggro-family": sample_aggro,
    "tag-family": sample_tag,
    "random-family": sample_random,
}

HELD_OUT_AGENTS = {
    "jam": lambda player_index=0: EquityJamAgent(player_index=player_index, threshold=0.30),
    "aggro-half": lambda player_index=0: AggroAgent(player_index=player_index, p=0.5),
    "lag": lambda player_index=0: EquityTagAgent(player_index=player_index, strong=0.36, medium=0.27, bluff=0.40,
                                                 fold_postflop=False),
    "rock": lambda player_index=0: EquityTagAgent(player_index=player_index, strong=0.60, medium=0.48, bluff=0.0,
                                                  fold_postflop=True),
}
HELD_OUT_PANEL = list(HELD_OUT_AGENTS)
