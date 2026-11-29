#####################################################################################################################################################
## Rewrite the paper values of a population run
#####################################################################################################################################################
#
# Rewrites <run>/pbt_values.tex and <run>/best.json from the run's population.jsonl,
# without training anything. Use it for runs whose pbt_values.tex predates a change to
# what the file contains (e.g. the pbt.best.gNNN.* keys: the first-ranked member of
# every generation). The search is replayed exactly as resume does, with the settings
# the run itself recorded, so the current run config and method configs do not matter.
# Run it on the machine that ran the search: population.jsonl stores absolute paths.
#
#     python -m scripts.rewrite_pbt_values --run y26_w48/06_Sunday/000

import argparse

#####################################################################################################################################################
## Run
##

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Population run folder, relative to runs/pbt or absolute.")
    args = parser.parse_args()

    from source.project.training.population import rewrite_paper_values

    rewrite_paper_values(args.run)

##

if __name__ == "__main__":
    main()

#####################################################################################################################################################
