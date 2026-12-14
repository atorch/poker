"""
Q-value check: are a learned agent's action values right against bots that ignore their cards?

When the opponents' play does not depend on their cards (maxraise, callstation, random), all the
agent knows about their hole cards is "not mine and not on the board". The value of any action
in a spot can then be estimated without bias by rollouts that redeal the hidden cards (the
opponents' hole cards and the rest of the deck) and play the deal out. For every spot the agent
reaches, the check compares, per action head (values in big blinds: the deal's chip change, so
Q(fold) is minus what the agent has put in):

  net     the network's Q
  agent   rollouts that take the head, then follow the agent's own greedy play (what TD learning
          estimates, up to exploration)
  max     rollouts that take the head, then always put in the maximum (jam's line after the flop)

All heads of a spot share the same redealt cards in rollout i, so differences between heads are
much less noisy than the values. By street it reports the bias of the chosen head (net - agent)
and the regret: what the best head by the agent rollouts would have gained over the greedy one.
The best head is picked on half of the rollouts and scored on the other half, so the regret is
not inflated by picking the luckiest head. Preflop spots are also split by preflop equity.

    uv run python -m poker.qcheck --agent models/2026-12-14_td_hud/final.pt --opponent maxraise
"""
import argparse
import copy
import json
import random

import numpy as np

from poker.actions import HEAD_NAMES, N_HEADS, Head, game_action, legal_mask
from poker.benchmark import SCRIPTED_AGENTS, single_threaded_torch
from poker.cards import FULL_DECK
from poker.config import DEFAULT_ACTIONS, TYPICAL_INITIAL_WEALTH
from poker.hands import sort_hand
from poker.hud import Hud
from poker.preflop_equity import preflop_equity
from poker.state import GameStage, State

# Note: bots whose actions do not depend on their cards, so redealing the hidden cards in a spot
#  draws from exactly what the agent should believe about them
CARD_BLIND = ("maxraise", "callstation", "random")

CONTINUATIONS = ("agent", "max")

EQUITY_BUCKETS = (0.0, 0.25, 0.30, 0.35, 0.40, 0.50, 1.01)


def card_key(card):
    return int(card.rank), int(card.suit)


def redeal_hidden(state, seat, rng):
    """Give every other seat new hole cards and reshuffle the undealt deck (keeps `seat`'s cards and the board)."""
    known = {card_key(card) for card in list(state.hole_cards[seat]) + list(state.public_cards)}
    unseen = [card for card in FULL_DECK if card_key(card) not in known]
    rng.shuffle(unseen)
    for other in range(state.n_players):
        if other != seat:
            state.hole_cards[other] = sort_hand([unseen.pop(), unseen.pop()])
    state.shuffled_deck = unseen


def clone(state):
    """A copy of a mid-deal state that shares its (read-only) HUD."""
    hud, state.hud = state.hud, None
    try:
        copied = copy.deepcopy(state)
    finally:
        state.hud = hud
    copied.hud = hud
    return copied


def max_action(state):
    return max(state.legal_actions(DEFAULT_ACTIONS))


def play_out(state, seat, policy, opponents):
    """Play the deal to its end from `state` (modified); the seat's chip change in big blinds."""
    start_wealth = state.wealth[seat]
    deal = state.n_deals
    while state.n_deals == deal and not state.terminal:
        player = state.current_player
        state.update(policy(state) if player == seat else opponents[player].get_action(state))
    return (state.wealth[seat] - start_wealth) / state.big_blind


def rollout_values(state, seat, agent, opponents, n_rollouts, rng):
    """
    {continuation: array (n_rollouts, N_HEADS)} of rollout results for every legal head (nan where
    illegal), with the same redealt cards for every head and continuation in rollout i.
    """
    mask = legal_mask(state)
    owed = state.minimum_legal_bet()
    policies = {"agent": agent.get_action, "max": max_action}
    values = {name: np.full((n_rollouts, N_HEADS), np.nan) for name in CONTINUATIONS}
    for i in range(n_rollouts):
        deal_seed = rng.getrandbits(32)
        for head in np.flatnonzero(mask):
            for name in CONTINUATIONS:
                if head == Head.FOLD and name != "agent":
                    values[name][i, head] = values["agent"][i, head]
                    continue
                rollout = clone(state)
                redeal_hidden(rollout, seat, random.Random(deal_seed))
                rollout.update(game_action(head, owed))
                values[name][i, head] = play_out(rollout, seat, policies[name], opponents)
    return values


def collect_spots(agent, opponent, n_spots, n_rollouts, warmup_deals, seed, n_players=3,
                  initial_wealth=TYPICAL_INITIAL_WEALTH):
    """
    Play the agent against copies of `opponent` (a scripted name), keeping a HUD on them as in the
    benchmark: `warmup_deals` deals first, then every agent decision is a spot until there are
    `n_spots`. Returns a list of spot dicts (see check_report for how they are summarized).
    """
    rng = random.Random(seed)
    np.random.seed(seed)
    hud = Hud(range(n_players - 1))
    spots = []
    deal_index = 0
    while len(spots) < n_spots:
        seat = deal_index % n_players
        dealer = rng.randrange(n_players)
        opponents = {s: SCRIPTED_AGENTS[opponent](player_index=s) for s in range(n_players) if s != seat}
        state = State(n_players=n_players, initial_wealth=initial_wealth, initial_dealer=dealer,
                      deck=rng.sample(FULL_DECK, k=len(FULL_DECK)))
        state.hud = hud.by_seat({i: (seat + 1 + i) % n_players for i in range(n_players - 1)})
        agent.player_index = seat
        while state.n_deals == 1 and not state.terminal:
            player = state.current_player
            if player == seat:
                if deal_index >= warmup_deals and len(spots) < n_spots:
                    spots.append(evaluate_spot(state, seat, agent, opponents, n_rollouts, rng))
                agent.player_index = seat
                action = agent.get_action(state)
            else:
                action = opponents[player].get_action(state)
            Hud.record_decision(state, action)
            state.update(action)
        Hud.record_deal_end(state, state.hud)
        deal_index += 1
    return spots


def evaluate_spot(state, seat, agent, opponents, n_rollouts, rng):
    agent.player_index = seat
    net = agent.head_values(state)
    greedy = int(np.argmax(net))
    n_opponents = sum(1 for p in range(state.n_players) if p != seat and not state.has_folded[p])
    rollouts = rollout_values(state, seat, agent, opponents, n_rollouts, rng)
    agent.player_index = seat
    return {
        "street": state.game_stage.name.lower(),
        "equity": float(preflop_equity(state.hole_cards[seat], n_opponents=min(2, max(1, n_opponents)))),
        "legal": legal_mask(state).tolist(),
        "net": [float(v) if np.isfinite(v) else None for v in net],
        "greedy": greedy,
        "rollouts": {name: values.tolist() for name, values in rollouts.items()},
    }


def _nanmean(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.size == 0 or np.all(np.isnan(rows)):
        return float("nan")
    return float(np.nanmean(rows))


def spot_summary(spot):
    """Per-spot means and the split-half regret of the greedy head under the agent continuation."""
    legal = np.array(spot["legal"])
    agent_rollouts = np.array(spot["rollouts"]["agent"], dtype=float)
    max_rollouts = np.array(spot["rollouts"]["max"], dtype=float)
    half = len(agent_rollouts) // 2
    first, second = agent_rollouts[:half].mean(axis=0), agent_rollouts[half:].mean(axis=0)
    best_first = int(np.nanargmax(np.where(legal, first, np.nan)))
    best_second = int(np.nanargmax(np.where(legal, second, np.nan)))
    greedy = spot["greedy"]
    # Note: pick the best head on one half and score it on the other, both ways round
    regret = 0.5 * ((second[best_first] - second[greedy]) + (first[best_second] - first[greedy]))
    return {
        "net": np.array([np.nan if v is None else v for v in spot["net"]]),
        "agent": agent_rollouts.mean(axis=0),
        "max": max_rollouts.mean(axis=0),
        "regret": float(regret),
        "best": int(np.nanargmax(np.where(legal, agent_rollouts.mean(axis=0), np.nan))),
    }


def largest_raise(legal):
    raises = [head for head in (Head.RAISE_3, Head.RAISE_2, Head.RAISE_1) if legal[head]]
    return raises[0] if raises else None


def check_report(spots):
    """JSON-serializable summary: by street, and preflop by equity bucket."""
    summaries = [spot_summary(spot) for spot in spots]
    report = {"n_spots": len(spots), "streets": {}, "preflop_by_equity": []}
    for stage in GameStage:
        street = stage.name.lower()
        rows = [(spot, s) for spot, s in zip(spots, summaries) if spot["street"] == street]
        if not rows:
            continue
        report["streets"][street] = {
            "n": len(rows),
            "bias": _nanmean([s["net"][spot["greedy"]] - s["agent"][spot["greedy"]] for spot, s in rows]),
            "regret": _nanmean([s["regret"] for _, s in rows]),
            "not_best": float(np.mean([s["best"] != spot["greedy"] for spot, s in rows])),
            "fold": float(np.mean([spot["greedy"] == Head.FOLD for spot, _ in rows])),
        }
    preflop = [(spot, s) for spot, s in zip(spots, summaries) if spot["street"] == "pre_flop"]
    for low, high in zip(EQUITY_BUCKETS[:-1], EQUITY_BUCKETS[1:]):
        rows = [(spot, s) for spot, s in preflop if low <= spot["equity"] < high]
        if not rows:
            continue
        facing = [(spot, s) for spot, s in rows if spot["legal"][Head.FOLD]]
        bucket = {"equity": [low, min(high, 1.0)], "n": len(rows), "n_facing_bet": len(facing),
                  "fold": float(np.mean([spot["greedy"] == Head.FOLD for spot, _ in rows])),
                  "regret": _nanmean([s["regret"] for _, s in rows])}
        for name in ("net", "agent", "max"):
            bucket[name] = {
                "fold": _nanmean([s[name][Head.FOLD] for _, s in facing]),
                "call": _nanmean([s[name][Head.CHECK_CALL] for _, s in facing]),
                "raise": _nanmean([s[name][largest_raise(spot["legal"])] for spot, s in facing
                                   if largest_raise(spot["legal"]) is not None]),
            }
        report["preflop_by_equity"].append(bucket)
    return report


def format_check(report, title=""):
    lines = [f"Q check{': ' + title if title else ''} ({report['n_spots']} spots; values in BB per deal)"]
    lines.append(f"  {'street':<9}{'n':>5}{'fold':>7}{'bias':>8}{'regret':>8}{'not best':>10}")
    for street, row in report["streets"].items():
        lines.append(f"  {street:<9}{row['n']:>5}{row['fold']:>7.0%}{row['bias']:>+8.2f}{row['regret']:>+8.3f}"
                     f"{row['not_best']:>10.0%}")
    lines.append("  preflop facing a bet, by equity vs random hands: Q(fold) / Q(call) / Q(largest raise)")
    lines.append(f"  {'equity':<11}{'n':>4}{'fold':>6}  {'net':<20}{'agent rollouts':<20}{'max rollouts':<20}{'regret':>7}")
    for bucket in report["preflop_by_equity"]:
        low, high = bucket["equity"]
        cells = ["/".join(f"{bucket[name][head]:+.1f}" for head in ("fold", "call", "raise"))
                 for name in ("net", "agent", "max")]
        lines.append(f"  {low:.2f}-{high:.2f}{bucket['n_facing_bet']:>5}{bucket['fold']:>6.0%}  "
                     f"{cells[0]:<20}{cells[1]:<20}{cells[2]:<20}{bucket['regret']:>+7.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True, help="a poker.dqn .pt model")
    parser.add_argument("--opponent", default="maxraise", choices=CARD_BLIND)
    parser.add_argument("--spots", type=int, default=400)
    parser.add_argument("--rollouts", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=300, help="deals played first, to fill the HUD")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", help="write the report (and the raw spots) here")
    args = parser.parse_args()

    single_threaded_torch()
    from poker.dqn import load_agent

    agent = load_agent(args.agent)
    spots = collect_spots(agent, args.opponent, args.spots, args.rollouts, args.warmup, args.seed)
    report = check_report(spots)
    report.update(agent=args.agent, opponent=args.opponent, rollouts=args.rollouts, warmup=args.warmup,
                  seed=args.seed)
    print(format_check(report, f"{args.agent} vs 2x {args.opponent}"))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(report, spots=spots), f)


if __name__ == "__main__":
    main()
