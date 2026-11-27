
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
        "BLUE full info": True,
        "RED full info": True,
        "batch size": 64,
        # Decisions per environment collected before an update.
        "rollout steps": 256, # Full: 1440
        "optimization step length": 128,
        "epochs": 10000,
        "reuse": 4,

        "population training": True,
    
        "best response": {
            "epochs": 20,
            "evaluation games": 256,  # Candidate selection.
            "test games": 256,        # Independent final comparison.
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
    if run_config["population training"]:
        from source.project.training.population import train_population

        train_population(
            run_config,
            members=4,
            generations=10,
            epochs_per_generation=50,
            search_seed=123,
            # Members trained at the same time (they share the GPU). Capped at
            # run time by free RAM, about 8-9 GiB per member, and by GPU memory
            # (member_gpu_memory_gib=3.5 each, so 2 on a 12 GB GPU; with 5 on a
            # 24 GB GPU, 3 at a time, and 4 at a time needs <= 4): see the README.
            parallel_members=4,
            # Continue a crashed search: its folder relative to runs/pbt, e.g.
            # resume="y26_w48/03_Thursday/000" (None = new search). Finished
            # generations are replayed, not retrained; keep every other setting
            # and the method configs as in the original run.
            resume=None,
        )
    else:
        from source.project.training.train import train

        train(run_config)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################