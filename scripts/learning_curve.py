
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
        # Training run folder relative to runs/ppo_baseline, e.g. "y26_w48/03_Thursday/005", or an
        # absolute path. A list takes a run and its resumed continuations (the later folder wins for
        # an epoch saved in both). "latest" = the run with the newest checkpoint.
        "run": "latest",

        "frozen epochs": [100, 500, 1000, 2000, 4000],
        # Opponents: the other team's agents at epochs 0, 100, 200, ... up to `last opponent epoch`
        # (None = the largest frozen epoch). Needs a checkpoint at each of these epochs.
        "opponent interval": 100,
        "last opponent epoch": None,

        "games": 128,
        # Unset keys come from the run's run_config.yml "evaluation" settings:
        # "seed", "batch size", "chunk steps", "max steps", "top p".
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", default=None, help="Run folder(s); overrides config['run'].")
    args = parser.parse_args()
    if args.run:
        config["run"] = args.run if len(args.run) > 1 else args.run[0]

    from source.project.training.learning_curve import learning_curve

    learning_curve(config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################
