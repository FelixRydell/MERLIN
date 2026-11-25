
############################################################################################################################
## PPO callbacks for shared rollout collection
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from jax.experimental import checkify

## Local

from source.project.environment.merlin import Merlin_Env
from source.project.methods.ppo_baseline.policies.action import decode_finish_movements


############################################################################################################################
## Factory
############################################################################################################################

def _top_p_logits(logits: jax.Array, top_p: float) -> jax.Array:
    """Keep the shortest descending prefix with probability mass at least top_p."""
    order = jnp.argsort(logits, axis=-1, descending=True, stable=True)
    sorted_logits = jnp.take_along_axis(logits, order, axis=-1)
    probabilities = jax.nn.softmax(sorted_logits, axis=-1)
    cumulative = jnp.cumsum(probabilities, axis=-1)
    mass_before = jnp.concatenate(
        (jnp.zeros_like(cumulative[..., :1]), cumulative[..., :-1]), axis=-1,
    )
    keep = (mass_before < top_p) & jnp.isfinite(sorted_logits)
    inverse_order = jnp.argsort(order, axis=-1)
    keep = jnp.take_along_axis(keep, inverse_order, axis=-1)
    return jnp.where(keep, logits, -jnp.inf)

##

def make_ppo_rollout_callbacks(
    env: Merlin_Env,
    get_obs_B: Callable[..., Any],
    get_obs_R: Callable[..., Any],
    *,
    top_p: float = 1.0,
) -> dict[str, Callable[..., Any]]:
    """Wrap existing PPO inference in the shared rollout callback contract.

    Each team uses its own TrainState and observation function. These callbacks
    contain all policy-specific sampling and value evaluation; the shared
    collector only receives environment action IDs and decoded movements.
    Set top_p below 1.0 for evaluation sampling.
    """
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise ValueError("evaluation/top p must be a number in (0, 1].")

    ##

    def apply_array(state: TrainState, method: str, *args: Any) -> jax.Array:
        return cast(jax.Array, state.apply_fn(
            {"params": state.params}, *args, method=method, mutable=False,
        ))

    ##

    def make_team_callbacks(team: str):
        get_obs = get_obs_B if team == "BLUE" else get_obs_R
        get_mask = env.get_action_mask_sea if team == "BLUE" else env.get_action_mask_eva
        sizes = (
            env.get_action_mask_sizes_sea() + env.get_movement_mask_sizes_sea()
            if team == "BLUE"
            else env.get_action_mask_sizes_eva() + env.get_movement_mask_sizes_eva()
        )
        speed_options = (
            env.get_movement_speed_options_sea() if team == "BLUE"
            else env.get_movement_speed_options_eva()
        )

        ##

        def sample(state, game, history, rng):
            observation = get_obs(game)
            shared = apply_array(state, "encode", observation, history)
            actions: tuple[jax.Array, ...] = ()
            masks: tuple[jax.Array, ...] = ()
            log_prob = jnp.zeros((game.turn.shape[0],), dtype=jnp.float32)

            for size in sizes:
                mask = get_mask(game, actions)
                if mask.shape != (game.turn.shape[0], size):
                    raise ValueError("Environment masks and PPO head dimensions disagree.")
                checkify.check(jnp.all(jnp.any(mask, axis=-1)), "An action head has no legal choice.")
                logits = apply_array(state, "get_logits", shared, actions, mask)
                if top_p < 1.0:
                    logits = _top_p_logits(logits, top_p)
                    mask = mask & jnp.isfinite(logits)
                rng, sample_rng = jax.random.split(rng)
                action = jax.random.categorical(sample_rng, logits, axis=-1).astype(jnp.int32)
                log_prob += jnp.take_along_axis(
                    jax.nn.log_softmax(logits, axis=-1), action[:, None], axis=-1,
                )[:, 0]
                actions += (action,)
                masks += (mask,)

            courses, speeds = decode_finish_movements(actions, speed_options)
            next_history = apply_array(state, "update_hist_emb", shared, actions, history)
            record = {
                "observation": observation,
                "history": history,
                "actions": actions,
                "masks": masks,
                "log_prob": log_prob,
                "value": apply_array(state, "get_value", shared),
                "courses": courses,
                "speeds": speeds,
            }
            return record, next_history, rng

        ##

        def bootstrap(state, game, history):
            shared = apply_array(state, "encode", get_obs(game), history)
            return apply_array(state, "get_value", shared)

        ##

        return sample, bootstrap

    ##

    sample_B, bootstrap_B = make_team_callbacks("BLUE")
    sample_R, bootstrap_R = make_team_callbacks("RED")
    return {
        "infer_sample_act_B": sample_B,
        "infer_sample_act_R": sample_R,
        "bootstrap_B": bootstrap_B,
        "bootstrap_R": bootstrap_R,
    }


############################################################################################################################
