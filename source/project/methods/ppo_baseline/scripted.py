
############################################################################################################################
## Scripted reference policies (evaluation anchors)
############################################################################################################################

############################################################################################################################
## Imports
#

import jax.numpy as jnp
import numpy as np

from source.project.methods.ppo_baseline.policies.action import decode_finish_movements

############################################################################################################################
## Helpers
#

def _prefer(mask: jnp.ndarray, preferred: int) -> jnp.ndarray:
    """Choose `preferred` where legal, otherwise the first legal ID."""
    first_legal = jnp.argmax(mask, axis=-1).astype(jnp.int32)
    return jnp.where(mask[:, preferred], preferred, first_legal).astype(jnp.int32)

############################################################################################################################
## BLUE: drive north
#

def make_drive_north_blue(env):
    """BLUE that only finishes its turn, moving every ship at top speed toward the goal.

    Aircraft are never used. This is the simplest policy that can win the race,
    so it is a fixed yardstick for RED: a RED that cannot stop it has not
    learned to intercept. It follows the shared rollout callback contract.
    """
    speed_options = env.get_movement_speed_options_sea()
    directions = np.asarray(env.course_directions)
    goal = int(np.asarray(env.goal_rows).min())
    start = int(np.min(np.asarray(env.GAME_SETTING["ASW commander"]["starting rows"]))) - 1
    toward_goal = -1 if goal < start else 1
    north = int(np.flatnonzero((directions[:, 0] == 0) & (directions[:, 1] == toward_goal))[0])
    fastest = tuple(int(np.argmax(np.asarray(options))) for options in speed_options)
    num_heads = 4 + 2 * len(speed_options)

    ##

    def sample(state, game, history, rng):
        del state
        batch = game.turn.shape[0]
        actions: tuple[jnp.ndarray, ...] = ()
        for head in range(num_heads):
            mask = env.get_action_mask_sea(game, actions)
            if head == 0:
                action = jnp.where(mask[:, 4], 4, 3).astype(jnp.int32)
            elif head < 4:
                action = jnp.zeros((batch,), dtype=jnp.int32)
            elif (head - 4) % 2 == 0:
                action = _prefer(mask, fastest[(head - 4) // 2])
            else:
                action = _prefer(mask, north)
            actions += (action,)
        courses, speeds = decode_finish_movements(actions, speed_options)
        return {"actions": actions, "courses": courses, "speeds": speeds}, history, rng

    ##

    return sample
