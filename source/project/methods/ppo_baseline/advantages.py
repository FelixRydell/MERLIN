
############################################################################################################################
## PPO advantages
############################################################################################################################

############################################################################################################################
## Imports
#

from typing import Any
from collections.abc import Callable

import jax
import jax.numpy as jnp

Trajectory = dict[str, Any]


############################################################################################################################
## GAE and normalization
############################################################################################################################

@jax.jit
def _gae(
    rewards: jax.Array,
    values: jax.Array,
    done: jax.Array,
    round_advanced: jax.Array,
    bootstrap: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """GAE over every global decision, including opponent/idle ticks."""
    if rewards.ndim != 2 or rewards.shape != values.shape or done.shape != values.shape:
        raise ValueError("Rewards, values and done must have matching (T, B) shapes.")
    if round_advanced.shape != rewards.shape:
        raise ValueError("Round boundaries must have shape (T, B).")
    if rewards.shape[0] == 0 or bootstrap.shape != rewards.shape[1:]:
        raise ValueError("GAE requires T > 0 and bootstrap shape (B,).")

    ##

    def backward(carry, transition):
        next_advantage, next_value = carry
        reward, value, terminal, advanced = transition
        discount = jnp.where(terminal, 0.0, jnp.where(advanced, gamma, 1.0))
        delta = reward + discount * next_value - value
        advantage = delta + discount * gae_lambda * next_advantage
        return (advantage, value), advantage

    ##

    _, advantage = jax.lax.scan(
        backward, (jnp.zeros_like(bootstrap), bootstrap),
        (rewards, values, done, round_advanced), reverse=True,
    )
    return advantage, advantage + values
##

def _masked_sum(values: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.sum(jnp.where(mask, values, 0.0))
##

def _normalize_advantage(advantage: jax.Array, mask: jax.Array) -> jax.Array:
    mask = jnp.broadcast_to(mask, advantage.shape)
    count = jnp.maximum(jnp.sum(mask), 1)
    mean = _masked_sum(advantage, mask) / count
    variance = _masked_sum(jnp.square(advantage - mean), mask) / count
    normalized = (advantage - mean) * jax.lax.rsqrt(variance + 1e-8)
    return jnp.where(mask, normalized, 0.0)

############################################################################################################################
## Advantage factory
############################################################################################################################

def make_compute_advantages(
    *,
    gamma: float,
    gae_lambda: float,
    normalize_advantages: bool,
) -> Callable[[Trajectory], Trajectory]:
    """Create action-GAE and completed-deployment target computation.

    GAE includes opponent ticks. Actor normalization is masked; value targets
    retain unnormalized advantages. Placement decisions share the completed
    game's discounted return target.
    """
    if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
        raise ValueError("gamma and gae_lambda must be between zero and one.")
    normalize = normalize_advantages

    ##

    def compute_advantages(trajectories: Trajectory) -> Trajectory:
        action: Trajectory = {}
        deployment: Trajectory = {}
        for team in ("BLUE", "RED"):
            record = trajectories["action"][team]
            advantage, target = _gae(
                record["reward"], record["value"], record["done"], record["round_advanced"],
                trajectories["bootstrap_value"][team], gamma, gae_lambda,
            )
            actor_advantage = (
                _normalize_advantage(advantage, record["valid"])
                if normalize else jnp.where(record["valid"], advantage, 0.0)
            )
            action[team] = {
                **record, "raw_advantage": advantage,
                "advantage": actor_advantage, "target": target,
            }
            record = trajectories["deployment"][team]
            old_value = record["trajectory"]["value"]
            valid = jnp.broadcast_to(record["valid"][:, None, :], old_value.shape)
            target = jnp.broadcast_to(record["return"][:, None, :], old_value.shape)
            advantage = jnp.where(valid, target - old_value, 0.0)
            actor_advantage = _normalize_advantage(advantage, valid) if normalize else advantage
            deployment[team] = {
                **record, "raw_advantage": advantage, "advantage": actor_advantage,
                "target": jnp.where(valid, target, 0.0),
            }
        batch = {**trajectories, "action": action, "deployment": deployment}
        return jax.tree.map(jax.lax.stop_gradient, batch)

    ##

    return compute_advantages
