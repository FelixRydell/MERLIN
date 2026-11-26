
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
import numpy as np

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
    """GAE over every global decision, including opponent/idle ticks.

    Both gamma and lambda act per ROUND, not per decision: inside a round the
    trace is undiscounted and un-decayed (a full Monte Carlo sum to the round
    boundary); gamma and lambda are each applied once when the round advances.
    """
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
        trace = jnp.where(advanced, gae_lambda, 1.0)
        delta = reward + discount * next_value - value
        advantage = delta + discount * trace * next_advantage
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

@jax.jit
def _normalize_advantage(advantage: jax.Array, mask: jax.Array) -> jax.Array:
    mask = jnp.broadcast_to(mask, advantage.shape)
    count = jnp.maximum(jnp.sum(mask), 1)
    mean = _masked_sum(advantage, mask) / count
    variance = _masked_sum(jnp.square(advantage - mean), mask) / count
    normalized = (advantage - mean) * jax.lax.rsqrt(variance + 1e-8)
    return jnp.where(mask, normalized, 0.0)
##

def _host(value: Any) -> np.ndarray:
    return np.asarray(jax.device_get(value))
##

def _compact_deployment(record: Trajectory, normalize: bool) -> Trajectory:
    """Keep only completed games on the host: (T, P, B, ...) -> (G, P, ...).

    Rollouts store the running game's deployment trace at every tick, so the
    uncompacted arrays are T times larger than the data PPO actually uses.
    """
    valid = _host(record["valid"]).astype(bool)                     # (T, B)
    completed = np.flatnonzero(valid.reshape(-1))

    ##

    def gather(value: Any) -> np.ndarray:
        value = _host(value)
        order = (0, 2, 1) + tuple(range(3, value.ndim))
        value = np.transpose(value, order)
        value = value.reshape((valid.size, value.shape[2]) + value.shape[3:])
        return value[completed]

    ##

    trajectory = jax.tree.map(gather, record["trajectory"])
    returns = _host(record["return"]).reshape(-1)[completed].astype(np.float32)   # (G,)
    old_value = np.asarray(trajectory["value"], dtype=np.float32)                 # (G, P)
    target = np.broadcast_to(returns[:, None], old_value.shape).astype(np.float32)
    advantage = target - old_value
    raw_advantage = advantage
    if normalize and advantage.size:
        advantage = (advantage - advantage.mean()) / np.sqrt(advantage.var() + 1e-8)
    return {
        "trajectory": trajectory,
        "raw_advantage": raw_advantage,
        "advantage": advantage.astype(np.float32),
        "target": target,
        "games": int(completed.size),
    }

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

    Trajectories may live on the host (chunked collection). Only the small
    (T, B) reward/value/done arrays are sent to the device for GAE; results
    come back as host arrays, so large observation/mask arrays never move.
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
            valid = jnp.asarray(record["valid"])
            advantage, target = _gae(
                jnp.asarray(record["reward"]), jnp.asarray(record["value"]),
                jnp.asarray(record["done"]), jnp.asarray(record["round_advanced"]),
                jnp.asarray(trajectories["bootstrap_value"][team]), gamma, gae_lambda,
            )
            actor_advantage = (
                _normalize_advantage(advantage, valid)
                if normalize else jnp.where(valid, advantage, 0.0)
            )
            action[team] = {
                **record,
                "raw_advantage": _host(advantage),
                "advantage": _host(actor_advantage),
                "target": _host(target),
            }
            deployment[team] = _compact_deployment(trajectories["deployment"][team], normalize)
        return {**trajectories, "action": action, "deployment": deployment}

    ##

    return compute_advantages
