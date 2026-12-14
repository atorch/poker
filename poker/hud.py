"""
Poker style statistics, for benchmarking an agent (StyleStats) and as a HUD: running statistics
of each opponent across deals at the same table (OpponentStats, Hud), which learned agents can
read through their features (poker.features, "hud_*").

A harness that plays several deals with the same opponents keeps one Hud for the table, sets
`state.hud = hud.by_seat(...)` on each deal's State, calls hud.record_decision before applying
an opponent's action and hud.record_deal_end once the deal is over. Agents only ever see the
summary in OpponentStats.features(): rates shrunk toward population priors, plus how much has
been observed.
"""
import numpy as np

from poker.preflop_equity import preflop_equity
from poker.state import GameStage


class StyleStats:
    """
    Standard poker style statistics for one player, accumulated over deals:
    - vpip: fraction of deals where they voluntarily put chips in preflop (call or raise)
    - pfr: fraction of deals where they raised preflop
    - afq: postflop aggression frequency, (bets + raises) / (bets + raises + calls + folds)
    - fold_to_bet: fraction of decisions facing a bet (any street) where they folded
    - wtsd: fraction of deals where they saw the flop that they took to showdown
    - wsd: fraction of their showdowns where they won at least a share of the pot
    """

    KEYS = ["vpip", "pfr", "afq", "fold_to_bet", "wtsd", "wsd"]
    LABELS = ["VPIP", "PFR", "AFq", "F2B", "WTSD", "W$SD"]

    def __init__(self):
        self.counts = {name: 0 for name in [
            "deals", "vpip", "pfr", "postflop_aggressive", "postflop_passive", "faced_bet", "folded_to_bet",
            "saw_flop", "showdowns", "won_at_showdown",
        ]}
        self._start_deal()

    def _start_deal(self):
        self._vpip = self._pfr = self._folded_preflop = False

    def record_decision(self, state, action):
        """Call before the action is applied to `state`."""
        owed = state.minimum_legal_bet()
        if owed > 0:
            self.counts["faced_bet"] += 1
            self.counts["folded_to_bet"] += action < 0

        if state.game_stage == GameStage.PRE_FLOP:
            self._vpip |= action > 0
            self._pfr |= action > owed
            self._folded_preflop |= action < 0
        elif action > owed:
            self.counts["postflop_aggressive"] += 1
        elif action < 0 or (owed > 0 and action == owed):
            self.counts["postflop_passive"] += 1

    def record_deal_end(self, state, seat):
        """Call once the deal is over (State keeps the last deal's result in last_deal_*)."""
        counts = self.counts
        counts["deals"] += 1
        counts["vpip"] += self._vpip
        counts["pfr"] += self._pfr
        counts["saw_flop"] += len(state.last_deal_public_cards) >= 3 and not self._folded_preflop
        if not state.last_deal_won_by_fold and seat not in state.last_deal_folded_players:
            counts["showdowns"] += 1
            counts["won_at_showdown"] += seat in state.last_deal_winners
        self._start_deal()

    def summary(self):
        counts = self.counts

        def ratio(numerator, denominator):
            return numerator / denominator if denominator else None

        return {
            "vpip": ratio(counts["vpip"], counts["deals"]),
            "pfr": ratio(counts["pfr"], counts["deals"]),
            "afq": ratio(counts["postflop_aggressive"], counts["postflop_aggressive"] + counts["postflop_passive"]),
            "fold_to_bet": ratio(counts["folded_to_bet"], counts["faced_bet"]),
            "wtsd": ratio(counts["showdowns"], counts["saw_flop"]),
            "wsd": ratio(counts["won_at_showdown"], counts["showdowns"]),
        }


class OpponentStats(StyleStats):
    """
    StyleStats of one opponent, plus the average equity (against two random hands) of the hole
    cards they showed down, which tells whether their betting means strength.

    features() gives HUD_FIELDS: how much has been seen (deals / (deals + PRIOR_DEALS)) and each
    rate shrunk toward its prior with PRIOR_COUNT pseudo-observations, so a new opponent reads
    as the prior with confidence 0.
    """

    PRIOR_DEALS = 20
    PRIOR_COUNT = 5
    PRIORS = {"vpip": 0.6, "pfr": 0.3, "afq": 0.4, "fold_to_bet": 0.3, "showdown_equity": 0.4}

    def __init__(self):
        super().__init__()
        self.showdown_equity_total = 0.0

    def record_deal_end(self, state, seat):
        if not state.last_deal_won_by_fold and seat not in state.last_deal_folded_players:
            self.showdown_equity_total += preflop_equity(state.last_deal_hole_cards[seat], n_opponents=2)
        super().record_deal_end(state, seat)

    def features(self):
        counts = self.counts
        observed = {
            "vpip": (counts["vpip"], counts["deals"]),
            "pfr": (counts["pfr"], counts["deals"]),
            "afq": (counts["postflop_aggressive"], counts["postflop_aggressive"] + counts["postflop_passive"]),
            "fold_to_bet": (counts["folded_to_bet"], counts["faced_bet"]),
            "showdown_equity": (self.showdown_equity_total, counts["showdowns"]),
        }
        values = [counts["deals"] / (counts["deals"] + self.PRIOR_DEALS)]
        for name in HUD_RATES:
            total, n = observed[name]
            values.append((total + self.PRIOR_COUNT * self.PRIORS[name]) / (n + self.PRIOR_COUNT))
        return np.array(values, dtype=np.float32)


HUD_RATES = ["vpip", "pfr", "afq", "fold_to_bet", "showdown_equity"]
HUD_FIELDS = ["seen"] + HUD_RATES
EMPTY_HUD = OpponentStats().features()


class Hud:
    """OpponentStats for each opponent at a table, keyed by an opponent id (e.g. a table slot)."""

    def __init__(self, opponent_ids):
        self.stats = {opponent_id: OpponentStats() for opponent_id in opponent_ids}

    def by_seat(self, seat_of):
        """{seat: OpponentStats} for one deal, given {opponent id: seat} (attach as state.hud)."""
        return {seat: self.stats[opponent_id] for opponent_id, seat in seat_of.items()}

    @staticmethod
    def record_decision(state, action):
        """Record the action of the player to act, if the deal's HUD tracks them (call before applying it)."""
        if state.hud is not None and state.current_player in state.hud:
            state.hud[state.current_player].record_decision(state, action)

    @staticmethod
    def record_deal_end(state, hud_by_seat):
        """Record the end of the deal for every tracked seat (call once the deal is over)."""
        for seat, stats in hud_by_seat.items():
            stats.record_deal_end(state, seat)
