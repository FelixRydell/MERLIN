
#####################################################################################################################################################
## Computation of global, local, and numeric observations  
# Each method may modify use these base observations. 
#####################################################################################################################################################

#####################################################################################################################################################
## Imports 
## 

import jax.numpy as jnp

## Local

from source.project.environment.classes import GameState

#####################################################################################################################################################
## Rewards
##

def make_get_reward(env):
    """Return BLUE's terminal reward: +1 for a win, -1 for a loss."""

    ##

    def get_reward(
        new_gamestate: GameState,
        gamestate: GameState,
    ) -> jnp.ndarray:

        ## Reward only the transition that ends the game.
        ended = new_gamestate.done & ~gamestate.done

        ## Use the same victory condition as the environment.
        blue_won, _ = env._terminal_status(new_gamestate)

        return jnp.where(
            ended,
            jnp.where(blue_won, 1.0, -1.0),
            0.0,
        ).astype(jnp.float32)  # (B, 1)

    ##

    return get_reward

#####################################################################################################################################################