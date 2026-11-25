
############################################################################################################################
## Visualize PPO baseline agents
############################################################################################################################

############################################################################################################################
## Imports
#

## Local

from source.project.visualization.replay.visualize_game import visualize_game

############################################################################################################################
## Main
############################################################################################################################

def main():
    """Generate MP4 replays using a trained PPO baseline checkpoint."""

    ## PPO configuration used to reconstruct the checkpoint templates.
    vis_config = {
        ## Checkpoint: None means latest.
        "checkpoint path": None,

        ## Replay sampling.
        "seed": 123,
        "max steps": 1440,
        "top p": 0.95,

        ## Not implemented for PPO.
        "test time search": {
            "BLUE": False,
            "RED": False,
        },

        ## Animated replays.
        "num of animations": 10,
    }

    ## Restore, collect and render.
    return visualize_game(vis_config)

##

if __name__ == "__main__":
    main()

############################################################################################################################
