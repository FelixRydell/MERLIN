#####################################################################################################################################################
## Sensor and weapon usage in new test games
#####################################################################################################################################################
#
# Plays new games between both teams' agents of each checkpoint epoch and reports how they use
# their sensors and weapons: mean uses per game (95% interval), round of first use,
# HOVERTAC vs INFOTAC, launch success, hit rates and kills by weapon and target, riser and
# SLAMEYE detection rates, kills and losses per unit type, and the game outcome.
# Results go to <run>/game_statistics[_average]/: per epoch epoch_EEEEE/ (summary.csv, summary.json,
# games.csv), and over all epochs summary.csv, summary.json and game_statistics_values.tex
# (\val{<method>.stats.<epoch>.<key>}). See source/project/training/game_statistics.py.
#
#     python -m scripts.game_statistics --method ataraxos --run y26_w48/06_Sunday/001

import argparse
from typing import Any

#####################################################################################################################################################
## Run
##

def main() -> None:
    config: dict[str, Any] = {
        # Method folder under runs/ that "run" counts from: "ppo_baseline", "ataraxos" (or e.g.
        # "blue_ataraxos__red_ppo_baseline"). None = look in runs/ppo_baseline and runs/ataraxos.
        "method": "ppo_baseline",
        # Training run folder relative to runs/<method>, e.g. "y26_w48/03_Thursday/005", an absolute
        # path, or a list of a run and its resumed continuations. "latest" = the newest run.
        "run": "latest",
        # Checkpoint epochs: at each, that epoch's BLUE and RED agents play `games` games.
        # "latest" = the newest checkpoint only.
        "epochs": [100, 200, 500, 2000, 4000],
        # "current" = the trained agent in the checkpoint. ("average" = the weight average over the
        # last ~10 epochs that some runs save next to it; "auto" = whatever the run's config says.)
        "weights": "current",

        "games": 1024,
        # Nucleus sampling of the action policies: 1.0 = sample the full distribution.
        "top p": 0.95,
        "seed": 123,
        # Unset keys come from the run's run_config.yml "evaluation" settings:
        # "batch size", "chunk steps", "max steps".
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", default=None, help="Run folder(s) or latest; overrides config['run'].")
    parser.add_argument("--method", default=None, help="Method folder under runs/; overrides config['method'].")
    parser.add_argument("--epochs", nargs="+", default=None, help="Checkpoint epochs or latest; overrides config['epochs'].")
    parser.add_argument("--games", type=int, default=None, help="Number of games; overrides config['games'].")
    parser.add_argument("--top-p", type=float, default=None, help="Top p; overrides config['top p'].")
    args = parser.parse_args()
    if args.run:
        config["run"] = args.run if len(args.run) > 1 else args.run[0]
    if args.method:
        config["method"] = None if args.method.lower() == "none" else args.method
    if args.epochs:
        config["epochs"] = "latest" if args.epochs == ["latest"] else [int(epoch) for epoch in args.epochs]
    if args.games:
        config["games"] = args.games
    if args.top_p is not None:
        config["top p"] = args.top_p

    from source.project.training.game_statistics import game_statistics

    game_statistics(config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################
