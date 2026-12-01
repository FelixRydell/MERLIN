
#####################################################################################################################################################
## Learning curve of a trained run
#####################################################################################################################################################
#
# For a normal (non-PBT) training run: frozen BLUE and RED agents from a few
# epochs each play the other team's agents from every `opponent interval`
# epochs, starting at epoch 0. Results go to <run>/learning_curve/
# (learning_curve.csv, learning_curve.json, matches.jsonl). A rerun with the
# same settings continues where it stopped.

import argparse

#####################################################################################################################################################
## Run
##

def main() -> None:
    config = {
        # Method folder under runs/ that "run" counts from: "ppo_baseline", "ataraxos" (or e.g.
        # "blue_ataraxos__red_ppo_baseline"). None = look in runs/ppo_baseline and runs/ataraxos
        # (an error if the folder exists in both).
        "method": "ppo_baseline",
        # Training run folder relative to runs/<method>, e.g. "y26_w48/03_Thursday/005", or an
        # absolute path. A list takes a run and its resumed continuations (the later folder wins for
        # an epoch saved in both). "latest" = the run with the newest checkpoint (of that method).
        "run": "latest",

        "frozen epochs": [100, 500, 1000, 2000, 4000],
        # Opponents: the other team's agents at epochs 0, 100, 200, ... up to `last opponent epoch`
        # (None = the largest frozen epoch). Needs a checkpoint at each of these epochs.
        "opponent interval": 100,
        "last opponent epoch": None,

        "games": 128,
        # "current" = the trained agent in each checkpoint. ("average" = the weight average over the
        # last ~10 epochs that some runs save next to it; "auto" = whatever the run's config says.)
        "weights": "current",
        # Nucleus sampling of the action policies in the evaluation games (1.0 = the full
        # distribution); the same as the game statistics and the runs' own evaluation.
        "top p": 0.95,
        # Unset keys come from the run's run_config.yml "evaluation" settings:
        # "seed", "batch size", "chunk steps", "max steps".
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", default=None, help="Run folder(s); overrides config['run'].")
    parser.add_argument("--method", default=None, help="Method folder under runs/; overrides config['method'].")
    args = parser.parse_args()
    if args.method:
        config["method"] = None if args.method.lower() == "none" else args.method
    if args.run:
        config["run"] = args.run if len(args.run) > 1 else args.run[0]

    from source.project.training.learning_curve import learning_curve

    learning_curve(config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################
