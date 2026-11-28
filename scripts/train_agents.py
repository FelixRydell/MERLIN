
#####################################################################################################################################################
## Train agents
#####################################################################################################################################################

#####################################################################################################################################################
## Imports
##

import argparse

#####################################################################################################################################################
## Run
##

def main() -> None:
    """Run training; optional CLI arguments override run_config."""

    run_config = {
        "BLUE method": "ppo_baseline", # "ataraxos",
        "RED method": "ppo_baseline",
        "checkpoint": "fresh",
        "seed": 0,
    }

    ## Command-line overrides.
    parser = argparse.ArgumentParser()

    parser.add_argument("--blue", default=run_config["BLUE method"])
    parser.add_argument("--red", default=run_config["RED method"])
    parser.add_argument("--checkpoint", default=run_config["checkpoint"])
    parser.add_argument("--seed", type=int, default=run_config["seed"])

    args = parser.parse_args()

    run_config.update({
        "BLUE method": args.blue,
        "RED method": args.red,
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        ## configs/agents.yml
        "BLUE full info": False,
        "RED full info": False,
        "batch size": 32,
        # Decisions per environment collected before an update.
        "rollout steps": 256, # Full: 1440
        "optimization step length": 128,
        "epochs": 4000,
        "reuse": 4,

        # Weight averaging (Ataraxos-style EMA, any method): after each epoch,
        # average <- decay * average + (1 - decay) * weights; saved next to every
        # checkpoint (ema_agents.msgpack). decay 0.9 averages about the last 10
        # epochs; None = off. evaluate: the population search's cross-play and
        # the learning curve ("weights": "auto") use the averaged weights.
        "weight averaging": {"decay": 0.9, "evaluate": True},

        # Ataraxos advantage filtering (ataraxos teams only): train each update on
        # this fraction of decisions with the largest |advantage|, and only on
        # those with |advantage| >= the threshold (paper: 0.25 and 0.01).
        "ataraxos action keep fraction": 0.25,
        "ataraxos advantage threshold": 0.01,

        "population based training": {
            "apply": True,               # False = one normal training run
            "members": 8,
            "generations": 10,
            "epochs per generation": 50, # Replaces "epochs" above.
            "search seed": 123,
            # Members trained at the same time (they share the GPU). Capped at
            # run time by free RAM ("member memory gib" each, a member peaks at
            # about 8 GiB) and by GPU memory ("member gpu memory gib" + 0.5 each:
            # 3.5 fits 2 on a 12 GB GPU; on a 24 GB GPU 5 fits 3 and <= 4 fits 4).
            # See the README.
            "parallel members": 4,
            "member gpu memory gib": 4.5,
            # Continue a crashed search: its folder relative to runs/pbt, e.g.
            # "y26_w48/03_Thursday/000" (None = new search). Finished generations
            # are replayed, not retrained; keep every other setting and the
            # method configs as in the original run.
            "resume": None,
        },

        "best response": {
            "epochs": 50,                  # Response update cycles.
            "training games": 128,         # Complete games per cycle (default: batch size). Each update holds
                                           # whole games on the GPU, so lower this, not batch size, on OOM.
            "evaluation cycles": [25, 50], # Validated candidates (cycle 0 = unchanged is always one).
            "evaluation games": 128,       # Candidate selection.
            "test games": 128,             # Independent final comparison.
            "interval": 100,
        },

        "evaluation": {
            "games": 64,
            "batch size": 64,
            "chunk steps": 16,
            "max steps": 1440,
            "seed": 123,
            "top p": 0.95
        },

        "print dictionary": {
            "interval": 10,
            "rollout stats": True,
            "train step stats": True,
            "rollout and training time": True,
            "peak memory": True,
        },

        "checkpoint dictionary": {
            "interval": 10,
        },

        "test dictionary": {
            # Interval 0 disables a test.
            "against initial": {
                "interval": 50,
            },
            "against prior": {
                "interval": 50,
            },
            "best response": {
                "interval": 100,
            },
        },
    })

    ## The coordinator validates methods and supported pairings.
    ## Run training
    if run_config["population based training"]["apply"]:
        from source.project.training.population import train_population

        train_population(run_config)
    else:
        from source.project.training.train import train

        train(run_config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################