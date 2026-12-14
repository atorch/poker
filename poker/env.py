"""
A vectorized single-deal environment for training a learned agent against fixed opponents.

Each table plays one deal at a time: every player's stack is drawn uniformly from stack_range,
and the dealer and the learner's seat are random. The table's other seats hold opponents drawn
from the opponent pool (scripted agent names, bot families or saved model paths, as in
poker.benchmark). With table_deals=1 every deal gets new opponents; otherwise a table keeps its
opponents for a geometric number of deals with mean table_deals (they still change seats), and
keeps a HUD on them (poker.hud), which the learner reads through its features. Opponents are
drawn independently per seat, except that with probability same_opponents a table gets copies of
one member (as in the benchmark, which plays against two copies of each bot). The learner's
pending decisions are batched across tables:

    env = VectorEnv(n_tables=256, opponents={"callstation": 1.0}, seed=0)
    batch = env.observe()               # features, legal masks and fold values, one row per table
    rewards, done = env.step(heads)     # one head (poker.actions.Head) per table

A deal ends when the hand is over, and its reward is the learner's chip change in big blinds.
Finished tables start their next deal immediately, so observe() always has one pending decision
per table. Deals where the learner never gets to act (everyone folds to its big blind) are
skipped.
"""
import random

import numpy as np

from poker.actions import N_HEADS, game_action, legal_mask
from poker.benchmark import DEFAULT_PANEL, SeatedAgent, agent_factory
from poker.bot_families import FAMILIES
from poker.cards import FULL_DECK
from poker.config import MAX_INITIAL_WEALTH, MIN_INITIAL_WEALTH
from poker.features import N_FEATURES, encode, strength_spot
from poker.hand_strength import prefetch
from poker.hud import Hud
from poker.state import State


# Note: "pool" stands for the seven panel bots and "families" for the bot families
#  (poker.bot_families), each equally weighted
POOL_ALIASES = {"pool": list(DEFAULT_PANEL), "families": list(FAMILIES)}


def parse_pool(text):
    """'callstation', 'callstation:1,maxraise:2' or 'pool' -> {name: weight}."""
    pool = {}
    for item in text.split(","):
        name, _, weight = item.strip().partition(":")
        for member in POOL_ALIASES.get(name, [name]):
            pool[member] = pool.get(member, 0.0) + (float(weight) if weight else 1.0)
    return pool


def member_sampler(spec):
    """
    () -> make_agent(seat) for an opponent spec: a family draws a member with fixed parameters
    each time; any other spec is the same agent every time (a model is loaded once).
    """
    if spec in FAMILIES:
        sample = FAMILIES[spec]

        def draw():
            constructor = sample()
            return lambda seat: SeatedAgent(constructor(player_index=seat), seat)

        return draw
    make_agent = agent_factory(spec)
    return lambda: make_agent


class Table:
    """One table: a deal in progress, with the learner in `seat` and opponents that last table_deals deals on average."""

    def __init__(self, samplers, weights, stack_range, n_players, rng, table_deals=1, same_opponents=0.0):
        self.samplers = samplers
        self.weights = weights
        self.stack_range = stack_range
        self.n_players = n_players
        self.rng = rng
        self.table_deals = table_deals
        self.same_opponents = same_opponents
        self.deals_left = 0
        self.skipped_deals = 0

    def deal_is_over(self):
        return self.state.n_deals > 1 or self.state.terminal

    def _new_opponents(self):
        """Draw this table's opponents (one per slot) and start a fresh HUD on everyone at the table."""
        if self.rng.random() < self.same_opponents:
            # Note: every opponent is the same member (same bot, same family parameters), as in the benchmark
            self.slots = [self.rng.choices(self.samplers, self.weights)[0]()] * (self.n_players - 1)
        else:
            self.slots = [self.rng.choices(self.samplers, self.weights)[0]() for _ in range(self.n_players - 1)]
        # Note: ids 0..n-2 are the opponent slots and n-1 is the learner. The learner's features only
        #  read its opponents' stats, but opponents that are learned models read theirs on the learner
        self.hud = Hud(range(self.n_players))
        # Note: a geometric number of deals with mean table_deals (exactly 1 when table_deals <= 1)
        self.deals_left = 1
        if self.table_deals > 1:
            while self.rng.random() > 1 / self.table_deals:
                self.deals_left += 1

    def new_deal(self):
        """Start deals until the learner has a decision to make."""
        while True:
            if self.deals_left <= 0:
                self._new_opponents()
            self.deals_left -= 1
            self.stacks = [self.rng.randint(*self.stack_range) for _ in range(self.n_players)]
            self.seat = self.rng.randrange(self.n_players)
            opponent_seats = [seat for seat in range(self.n_players) if seat != self.seat]
            self.rng.shuffle(opponent_seats)
            self.players = [None] * self.n_players
            for slot, seat in enumerate(opponent_seats):
                self.players[seat] = self.slots[slot](seat)
            self.state = State(
                n_players=self.n_players, initial_wealth=self.stacks, initial_dealer=self.rng.randrange(self.n_players),
                deck=self.rng.sample(FULL_DECK, k=len(FULL_DECK)),
            )
            self.state.hud = self.hud.by_seat({**dict(enumerate(opponent_seats)), self.n_players - 1: self.seat})
            self._play_opponents()
            if not self.deal_is_over():
                return
            self._end_deal()
            self.skipped_deals += 1

    def _play_opponents(self):
        while not self.deal_is_over() and self.state.current_player != self.seat:
            action = self.players[self.state.current_player].get_action(self.state)
            Hud.record_decision(self.state, action)
            self.state.update(action)

    def _end_deal(self):
        Hud.record_deal_end(self.state, self.state.hud)

    def fold_value(self):
        """Q(fold) in big blinds: the chips the learner has already put in this deal are lost."""
        return -self.state.total_bet_by_player(self.seat) / self.state.big_blind

    def apply(self, head):
        """Apply the learner's head; returns the deal's reward (big blinds) if it ended, else None."""
        state = self.state
        assert legal_mask(state)[head], f"illegal head {head}"
        action = game_action(head, state.minimum_legal_bet())
        Hud.record_decision(state, action)
        state.update(action)
        self._play_opponents()
        if self.deal_is_over():
            self._end_deal()
            return (self.state.wealth[self.seat] - self.stacks[self.seat]) / self.state.big_blind
        return None


class VectorEnv:
    def __init__(self, n_tables, opponents, stack_range=(MIN_INITIAL_WEALTH, MAX_INITIAL_WEALTH), n_players=3,
                 seed=0, table_deals=1, same_opponents=0.0):
        self.rng = random.Random(seed)
        self.tables = [Table(None, None, stack_range, n_players, random.Random(self.rng.random()), table_deals,
                             same_opponents)
                       for _ in range(n_tables)]
        self.set_opponents(opponents)
        for table in self.tables:
            table.new_deal()
        self.deals_finished = 0

    def set_opponents(self, opponents):
        """
        Switch the opponent pool (a dict or a parse_pool string). Tables keep their current
        opponents until those leave (after the deal in progress when table_deals is 1).
        """
        if isinstance(opponents, str):
            opponents = parse_pool(opponents)
        self.opponents = dict(opponents)
        samplers = [member_sampler(spec) for spec in self.opponents]
        weights = list(self.opponents.values())
        for table in self.tables:
            table.samplers, table.weights = samplers, weights

    @property
    def n_tables(self):
        return len(self.tables)

    @property
    def skipped_deals(self):
        return sum(table.skipped_deals for table in self.tables)

    def observe(self):
        """{"features": (n, N_FEATURES) float32, "masks": (n, N_HEADS) bool, "fold_values": (n,) float32}."""
        features = np.zeros((self.n_tables, N_FEATURES), dtype=np.float32)
        masks = np.zeros((self.n_tables, N_HEADS), dtype=bool)
        fold_values = np.zeros(self.n_tables, dtype=np.float32)
        # Note: the hand-strength features of all tables in one batch (much faster than one by one)
        prefetch([spot for spot in (strength_spot(table.state, table.seat) for table in self.tables) if spot])
        for i, table in enumerate(self.tables):
            encode(table.state, table.seat, out=features[i])
            masks[i] = legal_mask(table.state)
            fold_values[i] = table.fold_value()
        return {"features": features, "masks": masks, "fold_values": fold_values}

    def step(self, heads):
        """Apply one head per table. Returns (rewards, done): rewards are 0 where the deal goes on."""
        rewards = np.zeros(self.n_tables, dtype=np.float32)
        done = np.zeros(self.n_tables, dtype=bool)
        for i, (table, head) in enumerate(zip(self.tables, heads)):
            reward = table.apply(int(head))
            if reward is not None:
                rewards[i], done[i] = reward, True
                self.deals_finished += 1
                table.new_deal()
        return rewards, done
