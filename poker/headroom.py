"""
Headroom test: how much a learned agent would gain from simpler postflop play against one bot.

Keeps the agent's own preflop play and replaces its postflop decisions with a scripted line:

  none      the agent's own play (the baseline)
  potodds   facing a bet, call if the equity against random hands (poker.hand_strength, the
            features' value) is at least the pot odds, otherwise fold; else the agent decides
  max       always put in the maximum (the postflop half of `jam`)

Results are paired: every mode plays the same duplicate-dealt decks.

    uv run python -m poker.headroom --agent runs/<run>/final.pt --opponents maxraise tag
"""
import argparse
import random

from poker.benchmark import SCRIPTED_AGENTS, SeatedAgent, chips_per_deal_duplicate, single_threaded_torch
from poker.features import strength_spot
from poker.hand_strength import strength_features

MODES = ("none", "potodds", "max")


class PostflopOverride:
    """Plays `agent` preflop and the scripted `mode` line after the flop (see the module docstring)."""

    def __init__(self, agent, mode, player_index=0):
        self.agent, self.mode, self.player_index = agent, mode, player_index

    def get_action(self, state, proba_random_action=0.0):
        self.agent.player_index = self.player_index
        if state.public_cards and self.mode != "none":
            if self.mode == "max":
                return max(state.legal_actions())
            owed = state.minimum_legal_bet()
            if owed > 0:
                hole, board, n_opponents = strength_spot(state, self.player_index)
                equity = strength_features(hole, board, n_opponents)[0]
                return owed if equity >= owed / (state.total_bets() + owed) else -1
        return self.agent.get_action(state)


def headroom(agent, opponent, n_decks=1000, seed=0, modes=MODES):
    """{mode: (chips per deal, 95% CI)} against 2x `opponent` (a scripted bot name)."""
    results = {}
    for mode in modes:
        results[mode] = chips_per_deal_duplicate(
            lambda seat: SeatedAgent(PostflopOverride(agent, mode, seat), seat),
            lambda seat: SCRIPTED_AGENTS[opponent](player_index=seat), n_decks, random.Random(seed))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", required=True, help="a poker.dqn .pt model")
    parser.add_argument("--opponents", nargs="+", default=["maxraise", "tag"])
    parser.add_argument("--decks", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    single_threaded_torch()
    from poker.dqn import load_agent

    agent = load_agent(args.agent)
    for opponent in args.opponents:
        results = headroom(agent, opponent, args.decks, args.seed)
        print(f"vs 2x {opponent:<12}" + "  ".join(f"{mode} {mean:+.2f} ± {ci:.2f}" for mode, (mean, ci) in results.items()))


if __name__ == "__main__":
    main()
