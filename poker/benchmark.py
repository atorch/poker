"""
Benchmark an agent against a fixed panel of opponents.

Metrics, all from the point of view of the agent being benchmarked:

1. Chips per deal (duplicate): each deal starts from fixed stacks. Every shuffled deck is
   played once with the agent in each seat (opponents fill the other seats), so the agent
   gets every hand and every position for the same cards. This cancels most of the card
   luck, which makes this metric much less noisy than win rates. 0 means break-even.
   The decks come from a dedicated random generator seeded by (seed, opponent), so every
   agent benchmarked with the same seed plays exactly the same decks (paired comparisons).

2. Style statistics from the same deals: VPIP, PFR, postflop aggression frequency,
   fold-to-bet, went-to-showdown and won-at-showdown (see StyleStats).

3. Bust-out win rate (optional, --games 0 skips it): play full games until someone runs out
   of chips; the agent "wins" if it ends with the most chips. 1/n_players is break-even.

4. The M1 acceptance check from TICKET_learner_redesign.md, and a behaviour fingerprint
   from poker.diagnostics (preflop hand selection and a few reference spots).

Agents and opponents are given as specs: a scripted agent name (see SCRIPTED_AGENTS; the
default panel is DEFAULT_PANEL, and --opponents held-out adds HELD_OUT_PANEL) or the path of a
saved model (poker.dqn `.pt`, or an old Keras `.h5` / `.weights.h5`).

Usage:
    uv run python -m poker.benchmark                                     # default model
    uv run python -m poker.benchmark --agent maxraise                    # benchmark a baseline
    uv run python -m poker.benchmark --agent models/foo.weights.h5 --decks 5000 --games 0
    uv run python -m poker.benchmark --opponents maxraise models/old.h5  # models as opponents
    uv run python -m poker.benchmark --json results.json                 # full results as JSON
"""
import argparse
import contextlib
import io
import json
import math
import os
import random
import time
import zlib
from functools import partial

import numpy as np

from poker.baseline_agents import CallStationAgent, MaxRaiseAgent, TagAgent
from poker.bot_families import FAMILIES, HELD_OUT_AGENTS, HELD_OUT_PANEL
from poker.cards import FULL_DECK
from poker.config import MAX_INITIAL_WEALTH, MIN_INITIAL_WEALTH, TYPICAL_INITIAL_WEALTH
from poker.consistent_random_agent import ConsistentRandomAgent
from poker.hud import Hud, StyleStats
from poker.random_agent import RandomAgent
from poker.skillful_random_agent import SkillfulRandomAgent
from poker.state import GameStage, State

# The M1 panel: the seven bots the learner has been trained and judged against
PANEL_AGENTS = {
    "random": RandomAgent,
    "skillful": SkillfulRandomAgent,
    "consistent": ConsistentRandomAgent,
    "maxraise": MaxRaiseAgent,
    "callstation": CallStationAgent,
    "tag": TagAgent,
    "tag-calldown": partial(TagAgent, fold_postflop=False),
}
DEFAULT_PANEL = list(PANEL_AGENTS)
# Note: every scripted spec: the panel, the held-out bots (never trained against) and the bot
#  families, which draw new parameters each time they build an agent (poker.bot_families)
SCRIPTED_AGENTS = {
    **PANEL_AGENTS,
    **HELD_OUT_AGENTS,
    **{name: (lambda player_index=0, sample=sample: sample()(player_index=player_index))
       for name, sample in FAMILIES.items()},
}
DEFAULT_MODEL = "models/player_0_latest.weights.h5"

# M1 acceptance criteria (TICKET_learner_redesign.md), on chips per deal at stacks of 20:
#  opponent -> (description, test on (mean, 95% CI half-width))
M1_CRITERIA = {
    "maxraise": (">= +0.5", lambda mean, ci: mean >= 0.5),
    "callstation": (">= +0.5", lambda mean, ci: mean >= 0.5),
    "tag": ("CI > 0", lambda mean, ci: mean - ci > 0),
    "tag-calldown": ("CI > 0", lambda mean, ci: mean - ci > 0),
    "random": ("> 0", lambda mean, ci: mean > 0),
    "skillful": ("> 0", lambda mean, ci: mean > 0),
    "consistent": ("> 0", lambda mean, ci: mean > 0),
}


class SeatedAgent:
    """Lets one agent object (e.g. one loaded model) play from any seat."""

    def __init__(self, agent, seat):
        self.agent = agent
        self.player_index = seat

    def get_action(self, game_state):
        self.agent.player_index = self.player_index
        return self.agent.get_action(game_state, proba_random_action=0.0)

    def action_probabilities(self, game_state):
        """{action: probability} if the agent exposes its policy, otherwise None."""
        if not hasattr(self.agent, "action_probabilities"):
            return None
        self.agent.player_index = self.player_index
        return self.agent.action_probabilities(game_state)


def load_model_agent(model_path, hidden_layers=(128, 128), temperature=1.0):
    from poker.agent import Agent

    with contextlib.redirect_stdout(io.StringIO()):
        agent = Agent(player_index=0, n_players=3, hidden_layers=hidden_layers, temperature=temperature)
        loaded = agent.load_model(model_path)
    if not loaded:
        raise FileNotFoundError(f"Could not load model from {model_path}")
    return agent


def agent_factory(spec, temperature=None):
    """
    make_agent(seat) -> SeatedAgent for a spec: a scripted agent name or a saved model path
    (a poker.dqn `.pt` model, or an old Keras `.h5` / `.weights.h5` model).

    A model is loaded once and shared across seats. Callables are passed through, so code that
    already has a live agent (e.g. a trainer) can pass its own make_agent. temperature=None uses
    each model type's default: greedy for poker.dqn models, softmax at 1.0 for the old models.
    """
    if callable(spec):
        return spec
    if spec in SCRIPTED_AGENTS:
        constructor = SCRIPTED_AGENTS[spec]
        return lambda seat: SeatedAgent(constructor(player_index=seat), seat)
    if str(spec).endswith(".pt"):
        from poker.dqn import load_agent

        model_agent = load_agent(spec, temperature=0.0 if temperature is None else temperature)
    else:
        model_agent = load_model_agent(spec, temperature=1.0 if temperature is None else temperature)
    return lambda seat: SeatedAgent(model_agent, seat)


OPPONENT_ALIASES = {"panel": DEFAULT_PANEL, "held-out": HELD_OUT_PANEL}


def expand_opponents(specs):
    """Replace the aliases 'panel' and 'held-out' with their members (order kept, no duplicates)."""
    expanded = []
    for spec in specs:
        for member in OPPONENT_ALIASES.get(spec, [spec]) if isinstance(spec, str) else [spec]:
            if member not in expanded:
                expanded.append(member)
    return expanded


def panel_means(report):
    """{"panel": mean chips/deal over the panel bots, "held_out": ... over the held-out bots} (None if absent)."""
    means = {}
    for key, members in [("panel", DEFAULT_PANEL), ("held_out", HELD_OUT_PANEL)]:
        values = [report["opponents"][name]["chips_per_deal"] for name in members if name in report["opponents"]]
        means[key] = float(np.mean(values)) if values else None
    return means


def display_name(spec):
    return os.path.basename(spec) if isinstance(spec, str) and spec not in SCRIPTED_AGENTS else str(spec)


def mean_and_ci(values, z=1.96):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()) if len(values) else 0.0, float("nan")
    return float(values.mean()), z * float(values.std(ddof=1)) / math.sqrt(len(values))


def seed_for(seed, *labels):
    """A deterministic 32-bit seed for (seed, labels), independent of PYTHONHASHSEED."""
    return zlib.crc32(":".join(str(part) for part in (seed,) + labels).encode())


def play_one_deal(players, deck, initial_wealth, dealer, on_decision=None, hud=None):
    """
    Play a single deal from fixed stacks.

    Returns (each player's chip change, the final State). on_decision(seat, state, action) is
    called before each action is applied. hud ({seat: poker.hud.OpponentStats}) is attached to
    the state and updated with those seats' actions and the deal's result.
    """
    state = State(
        n_players=len(players), initial_wealth=initial_wealth, initial_dealer=dealer, deck=list(deck)
    )
    state.hud = hud
    while state.n_deals == 1 and not state.terminal:
        seat = state.current_player
        action = players[seat].get_action(state)
        if on_decision is not None:
            on_decision(seat, state, action)
        Hud.record_decision(state, action)
        state.update(action)
    if hud is not None:
        Hud.record_deal_end(state, hud)
    return [wealth - initial_wealth for wealth in state.wealth], state


class Calibration:
    """
    For agents that report the value they expect from each decision (poker.dqn.DQNAgent.last_value,
    the deal's chip change in big blinds), the mean of expected minus realized result by street:
    positive means the agent overestimates its prospects.
    """

    def __init__(self):
        self.totals = {stage.name.lower(): [0, 0.0] for stage in GameStage}
        self._pending = []

    def record_decision(self, state, agent):
        value = getattr(agent, "last_value", None)
        if value is not None:
            self._pending.append((state.game_stage.name.lower(), value))

    def record_deal_end(self, realized_bb):
        for street, value in self._pending:
            self.totals[street][0] += 1
            self.totals[street][1] += value - realized_bb
        self._pending = []

    def summary(self):
        """{street: mean bias in big blinds} (None for streets with no decisions), or None if nothing was recorded."""
        if not any(n for n, _ in self.totals.values()):
            return None
        return {street: (total / n if n else None) for street, (n, total) in self.totals.items()}


def chips_per_deal_duplicate(make_agent, make_opponent, n_decks, rng, n_players=3,
                             initial_wealth=TYPICAL_INITIAL_WEALTH, style=None, calibration=None):
    """
    Mean chips won per deal by the agent (and its 95% CI), averaging each deck over all agent seats.

    Decks and dealers are drawn only from `rng` (a random.Random), so they don't depend on how
    the agents use randomness. If `style` (a StyleStats) is given, the agent's decisions are
    recorded in it, and likewise its expected values in `calibration` (a Calibration).

    Everyone keeps a HUD (poker.hud) on everyone across all the decks, as at a table where the
    same players sit for a long session: opponent i sits i + 1 seats to the agent's left, and id
    n_players - 1 is the agent (learned opponents read their stats on it).
    """
    hud = Hud(range(n_players))
    per_deck = []
    for _ in range(n_decks):
        deck = rng.sample(FULL_DECK, k=len(FULL_DECK))
        dealer = rng.randrange(n_players)
        results = []
        for agent_seat in range(n_players):
            players = [
                make_agent(seat) if seat == agent_seat else make_opponent(seat) for seat in range(n_players)
            ]

            def on_decision(seat, state, action, agent_seat=agent_seat):
                if seat == agent_seat:
                    if style is not None:
                        style.record_decision(state, action)
                    if calibration is not None:
                        calibration.record_decision(state, getattr(players[seat], "agent", players[seat]))

            seat_of = {i: (agent_seat + 1 + i) % n_players for i in range(n_players - 1)}
            seat_of[n_players - 1] = agent_seat
            chip_changes, final_state = play_one_deal(players, deck, initial_wealth, dealer, on_decision,
                                                      hud=hud.by_seat(seat_of))
            if style is not None:
                style.record_deal_end(final_state, agent_seat)
            if calibration is not None:
                calibration.record_deal_end(chip_changes[agent_seat] / final_state.big_blind)
            results.append(chip_changes[agent_seat])
        per_deck.append(np.mean(results))
    return mean_and_ci(per_deck)


def bust_out_win_rate(make_agent, make_opponent, n_games, n_players=3, max_deals=500):
    """Fraction of full games (until someone busts) the agent finishes with the most chips."""
    wins = []
    for _ in range(n_games):
        agent_seat = random.randrange(n_players)
        players = [make_agent(seat) if seat == agent_seat else make_opponent(seat) for seat in range(n_players)]
        state = State(
            n_players=n_players,
            initial_wealth=np.random.randint(MIN_INITIAL_WEALTH, MAX_INITIAL_WEALTH + 1),
            initial_dealer=random.randrange(n_players),
        )
        while not state.terminal and state.n_deals < max_deals:
            state.update(players[state.current_player].get_action(state))
        wins.append(float(int(np.argmax(state.wealth)) == agent_seat))
    return mean_and_ci(wins)


def check_m1(opponent_results):
    """Evaluate the M1 criteria that apply to the opponents in `opponent_results`."""
    checks = {}
    for name, (description, test) in M1_CRITERIA.items():
        if name in opponent_results:
            result = opponent_results[name]
            checks[name] = bool(test(result["chips_per_deal"], result["chips_ci"]))
    return {
        "passed": sum(checks.values()),
        "checked": len(checks),
        "total": len(M1_CRITERIA),
        "pass": len(checks) == len(M1_CRITERIA) and all(checks.values()),
        "checks": checks,
    }


def run_benchmark(agent, opponents=DEFAULT_PANEL, n_decks=500, n_games=0, seed=0,
                  initial_wealth=TYPICAL_INITIAL_WEALTH, fingerprint=True, temperature=None, agent_name=None):
    """
    Benchmark `agent` (a spec or a make_agent callable) against each opponent spec; return a
    JSON-serializable report (format it with format_report).

    The global random / np.random states are restored afterwards, so a trainer that calls this
    periodically keeps its own random stream.
    """
    random_state, np_random_state = random.getstate(), np.random.get_state()
    try:
        return _run_benchmark(agent, opponents, n_decks, n_games, seed, initial_wealth, fingerprint,
                              temperature, agent_name)
    finally:
        random.setstate(random_state)
        np.random.set_state(np_random_state)


def _run_benchmark(agent, opponents, n_decks, n_games, seed, initial_wealth, fingerprint, temperature,
                   agent_name):
    make_agent = agent_factory(agent, temperature=temperature)
    opponents = expand_opponents(opponents)
    report = {
        "agent": agent_name or display_name(agent),
        "initial_wealth": initial_wealth,
        "n_decks": n_decks,
        "n_games": n_games,
        "seed": seed,
        "opponents": {},
    }

    for opponent in opponents:
        name = opponent if isinstance(opponent, str) else str(opponent)
        make_opponent = agent_factory(opponent, temperature=temperature)
        # Note: agents' own randomness is reseeded per opponent, so results don't depend on panel order
        random.seed(seed_for(seed, name, "agents"))
        np.random.seed(seed_for(seed, name, "agents"))
        start = time.time()

        style, calibration = StyleStats(), Calibration()
        chips, chips_ci = chips_per_deal_duplicate(
            make_agent, make_opponent, n_decks, random.Random(seed_for(seed, name, "decks")),
            initial_wealth=initial_wealth, style=style, calibration=calibration,
        )
        result = {"chips_per_deal": chips, "chips_ci": chips_ci, "style": style.summary()}
        if calibration.summary() is not None:
            result["q_bias"] = calibration.summary()
        if n_games > 0:
            win_rate, win_ci = bust_out_win_rate(make_agent, make_opponent, n_games)
            result.update(bust_out_win_rate=win_rate, bust_out_ci=win_ci)
        result["seconds"] = time.time() - start
        report["opponents"][name] = result

    report["m1"] = check_m1(report["opponents"])

    if fingerprint:
        from poker.diagnostics import fingerprint as compute_fingerprint

        report["fingerprint"] = compute_fingerprint(make_agent)

    return report


def format_style_value(value):
    return "  -  " if value is None else f"{value:5.2f}"


def format_report(report, title=True):
    """Compact text table for a report from run_benchmark (about 15 lines)."""
    lines = []
    if title:
        games = f", {report['n_games']} bust-out games" if report["n_games"] else ""
        lines.append(f"Benchmark: {report['agent']} | stacks {report['initial_wealth']} | "
                     f"{report['n_decks']} decks x 3 seats{games} | seed {report['seed']}")

    has_bust_out = any("bust_out_win_rate" in result for result in report["opponents"].values())
    header = f"{'vs 2x':<14} {'chips/deal':>15}"
    if has_bust_out:
        header += f" {'bust-out':>14}"
    header += "  " + " ".join(f"{label:>5}" for label in StyleStats.LABELS) + "   M1"
    lines.append(header)

    for name, result in report["opponents"].items():
        line = f"{display_name(name)[:14]:<14} {result['chips_per_deal']:>+7.2f} ± {result['chips_ci']:<5.2f}"
        if has_bust_out:
            if "bust_out_win_rate" in result:
                line += f" {100 * result['bust_out_win_rate']:>6.1f}% ± {100 * result['bust_out_ci']:<4.1f}"
            else:
                line += " " * 15
        line += "  " + " ".join(format_style_value(result["style"][key]) for key in StyleStats.KEYS)
        if name in report["m1"]["checks"]:
            description = M1_CRITERIA[name][0]
            line += f"   {'pass' if report['m1']['checks'][name] else 'FAIL'} ({description})"
        lines.append(line)

    m1 = report["m1"]
    if m1["checked"]:
        verdict = "PASS" if m1["pass"] else "FAIL"
        missing = m1["total"] - m1["checked"]
        lines.append(f"M1: {verdict}, {m1['passed']} of {m1['checked']} criteria met"
                     + (f" ({missing} not run)" if missing else ""))
    biased = {name: result["q_bias"] for name, result in report["opponents"].items() if result.get("q_bias")}
    if biased:
        streets = [stage.name.lower() for stage in GameStage]
        means = []
        for street in streets:
            values = [bias[street] for bias in biased.values() if bias[street] is not None]
            means.append(f"{street} {np.mean(values):+.2f}" if values else f"{street} -")
        worst_name, worst_street = max(((name, street) for name, bias in biased.items() for street in streets
                                        if bias[street] is not None),
                                       key=lambda item: abs(biased[item[0]][item[1]]))
        lines.append(f"Q bias (expected - realized, BB), mean over opponents: {', '.join(means)}; "
                     f"largest: {display_name(worst_name)} {worst_street} {biased[worst_name][worst_street]:+.2f}")
    means = panel_means(report)
    if means["held_out"] is not None:
        panel = f"panel mean {means['panel']:+.2f}, " if means["panel"] is not None else ""
        lines.append(f"{panel}held-out mean {means['held_out']:+.2f} ({', '.join(HELD_OUT_PANEL)})")

    if "fingerprint" in report:
        from poker.diagnostics import format_fingerprint

        lines.extend(format_fingerprint(report["fingerprint"]))
    return lines


def single_threaded_torch():
    """
    Use one torch thread: a benchmark evaluates one feature row at a time, where extra threads only
    add overhead (and several benchmarks in parallel would oversubscribe the CPU).
    """
    import torch

    torch.set_num_threads(1)


def main():
    single_threaded_torch()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", default=DEFAULT_MODEL,
                        help=f"scripted agent name ({', '.join(SCRIPTED_AGENTS)}) or model path")
    parser.add_argument("--temperature", type=float, default=None,
                        help="softmax temperature for model agents (default: greedy for .pt models, 1.0 for old models)")
    parser.add_argument("--opponents", nargs="+", default=DEFAULT_PANEL,
                        help="scripted agent names and/or model paths; 'panel' and 'held-out' stand for "
                             "DEFAULT_PANEL and HELD_OUT_PANEL")
    parser.add_argument("--decks", type=int, default=500, help="decks for the duplicate chips/deal metric")
    parser.add_argument("--games", type=int, default=200, help="games for the bust-out win rate (0 skips it)")
    parser.add_argument("--no-fingerprint", action="store_true", help="skip the behaviour fingerprint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", metavar="PATH", help="also write the full report as JSON")
    args = parser.parse_args()

    report = run_benchmark(
        args.agent, opponents=args.opponents, n_decks=args.decks, n_games=args.games, seed=args.seed,
        fingerprint=not args.no_fingerprint, temperature=args.temperature,
    )
    print("\n".join(format_report(report)))
    seconds = sum(result["seconds"] for result in report["opponents"].values())
    print(f"({seconds:.0f}s)")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
