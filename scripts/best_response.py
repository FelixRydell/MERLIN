
#####################################################################################################################################################
## Best responses to frozen agents of a trained run
#####################################################################################################################################################
#
# For a normal (non-PBT) training run: for each epoch, freeze both teams' agents,
# then train BLUE alone against the frozen RED for `response epochs` epochs, and
# separately RED alone against the frozen BLUE. Both are evaluated against the
# frozen opponent before and after: wins / ties / losses and score
# (wins + ties / 2). Results go to <run>/best_response/ (best_response.csv,
# best_response.json). A rerun with the same settings continues where it stopped.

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
        # absolute path, or a list of a run and its resumed continuations. "latest" = the run with
        # the newest checkpoint (of that method).
        "run": "latest",

        "epochs": [100, 500, 1000, 2000, 4000],
        "teams": ["BLUE", "RED"],
        "response epochs": 500,
        # Response checkpoints for continuing an interrupted response; only the final one is kept.
        "checkpoint interval": 100,

        "games": 128,
        # Nucleus sampling of the action policies in the evaluation games (1.0 = the full
        # distribution); the same as the game statistics and the runs' own evaluation.
        "top p": 0.95,
        # Unset keys come from the run's run_config.yml "evaluation" settings:
        # "seed", "batch size", "chunk steps", "max steps".

        # Responses trained at the same time, as for population members: capped by free RAM
        # (member memory gib each) and GPU memory (member gpu memory gib + 0.5 each). See the README.
        "parallel": 3,
        "member memory gib": 9.0,
        "member gpu memory gib": 5.0,
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", nargs="+", default=None, help="Run folder(s) or latest; overrides config['run'].")
    parser.add_argument("--method", default=None, help="Method folder under runs/; overrides config['method'].")
    args = parser.parse_args()
    if args.method:
        config["method"] = None if args.method.lower() == "none" else args.method
    if args.run:
        config["run"] = args.run if len(args.run) > 1 else args.run[0]

    from source.project.training.response_training import best_response

    best_response(config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################
