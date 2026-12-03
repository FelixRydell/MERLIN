#####################################################################################################################################################
## Cross-play between the methods: PPO baseline vs Ataraxos
#####################################################################################################################################################
#
# At each epoch, agents of that same epoch play four matches: PPO BLUE vs Ataraxos RED, Ataraxos
# BLUE vs PPO RED, and each method's BLUE vs its own RED. Results go to
# runs/method_cross_play/ppo_<run>__ata_<run>/ (method_cross_play.csv, .json and
# method_cross_play_values.tex). A rerun plays only the missing matches.
#
#     python -m scripts.method_cross_play --ppo y26_w48/03_Thursday/005 --ata y26_w48/06_Sunday/001

import argparse
from typing import Any

#####################################################################################################################################################
## Run
##

def main() -> None:
    config: dict[str, Any] = {
        # Training run folders relative to runs/ppo_baseline and runs/ataraxos, e.g.
        # "y26_w48/03_Thursday/005", absolute paths, or a list of a run and its resumed
        # continuations. "latest" = the method's run with the newest checkpoint.
        "ppo_baseline run": "latest",
        "ataraxos run": "latest",

        # Both runs need a checkpoint at each of these epochs.
        "epochs": [100, 200, 500, 2000, 4000],

        "games": 1024,
        # Nucleus sampling of the action policies: 1.0 = sample the full distribution.
        "top p": 0.95,
        "seed": 123,
        # Unset keys come from the PPO run's run_config.yml "evaluation" settings:
        # "batch size", "chunk steps", "max steps".
    }

    parser = argparse.ArgumentParser()
    parser.add_argument("--ppo", nargs="+", default=None, help="PPO run folder(s); overrides config['ppo_baseline run'].")
    parser.add_argument("--ata", nargs="+", default=None, help="Ataraxos run folder(s); overrides config['ataraxos run'].")
    parser.add_argument("--epochs", nargs="+", type=int, default=None, help="Checkpoint epochs; overrides config['epochs'].")
    parser.add_argument("--games", type=int, default=None, help="Games per match; overrides config['games'].")
    args = parser.parse_args()
    if args.ppo:
        config["ppo_baseline run"] = args.ppo if len(args.ppo) > 1 else args.ppo[0]
    if args.ata:
        config["ataraxos run"] = args.ata if len(args.ata) > 1 else args.ata[0]
    if args.epochs:
        config["epochs"] = args.epochs
    if args.games:
        config["games"] = args.games

    from source.project.training.method_cross_play import method_cross_play

    method_cross_play(config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################
