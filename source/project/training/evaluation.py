
############################################################################################################################
## Fixed-policy game evaluation
############################################################################################################################

############################################################################################################################
## Imports
##

from collections.abc import Callable, Mapping
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

from source.project.training.rollout import make_collect_rollout

############################################################################################################################
## Factory
##

def make_evaluate_agents(
    *,
    env: Any,
    infer_sample_act_B: Callable,
    infer_sample_act_R: Callable,
    infer_sample_dep_B: Callable,
    infer_sample_dep_R: Callable,
    get_dummy_hist_B: Callable,
    get_dummy_hist_R: Callable,
    get_reward: Callable,
    config: Mapping[str, Any],
) -> Callable:
    """Evaluate fixed agents without updates or mutation of training RNG/state.

    get_reward must return BLUE's terminal +1/-1 outcome, zero otherwise.
    The inference/deployment contracts are those of training/rollout.py.
    Exactly the first game per slot is counted; unfinished samples are reported
    and never silently treated as losses or excluded from a reported win rate.
    Chunking and bounded evaluation batches avoid storing a full game rollout.
    """
    games = config["games"]
    batch_size = config["batch size"]
    chunk_steps = config["chunk steps"]
    max_steps = config["max steps"]
    for name, value in (("games", games), ("batch size", batch_size),
                        ("chunk steps", chunk_steps), ("max steps", max_steps)):
        if type(value) is not int or value < 1:
            raise ValueError(f"evaluation/{name} must be a positive integer.")
    batch_size = min(batch_size, games)
    reset = jax.jit(checkify.checkify(env.reset))
    collect = make_collect_rollout(
        env=env,
        infer_sample_act_B=infer_sample_act_B,
        infer_sample_act_R=infer_sample_act_R,
        infer_sample_dep_B=infer_sample_dep_B,
        infer_sample_dep_R=infer_sample_dep_R,
        get_reward=get_reward,
        gamma=1.0,
    )

    ##

    def initialize(states, rng):
        rng_env, rng_infer = jax.random.split(rng)
        sea, trace_B, rng_infer = infer_sample_dep_B(states["deploy"]["BLUE"], rng_infer, batch_size)
        eva, trace_R, rng_infer = infer_sample_dep_R(states["deploy"]["RED"], rng_infer, batch_size)
        error, game = reset(sea, eva)
        error.throw()
        if bool(jax.device_get(jnp.any(game.done))):
            raise ValueError("An evaluation deployment starts in a terminal state.")
        return {
            "gamestate": game,
            "history_B": get_dummy_hist_B(batch_size),
            "history_R": get_dummy_hist_R(batch_size),
            "rng_env": rng_env,
            "rng_infer": rng_infer,
            "episode_start": jnp.ones((batch_size,), dtype=jnp.bool_),
            "episode_id": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_length": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discounted_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discount": jnp.ones((batch_size,), dtype=jnp.float32),
            "deployment_B": trace_B,
            "deployment_R": trace_R,
        }

    ##

    def evaluate(states, rng):
        completed_count = 0
        blue_wins = 0
        for index, first in enumerate(range(0, games, batch_size)):
            take = min(batch_size, games - first)
            carry = initialize(states, jax.random.fold_in(rng, index))
            completed = np.zeros(batch_size, dtype=np.bool_)
            wins = np.zeros(batch_size, dtype=np.bool_)
            steps = 0
            while not completed[:take].all() and steps < max_steps:
                count = min(chunk_steps, max_steps - steps)
                error, result = collect(states["action"], states["deploy"], carry, num_steps=count)
                error.throw()
                carry, trajectories, _ = result
                record = jax.device_get(trajectories["action"]["BLUE"])
                terminal = np.asarray(record["done"]) & (np.asarray(record["episode_id"]) == 0)
                wins |= np.any(terminal & (np.asarray(record["objective_reward"]) > 0), axis=0)
                completed |= np.any(terminal, axis=0)
                steps += count
            completed_count += int(completed[:take].sum())
            blue_wins += int((wins[:take] & completed[:take]).sum())
        finished = completed_count == games
        blue_rate = blue_wins / games if finished else float("nan")
        result = {}
        for team, wins in (("BLUE", blue_wins), ("RED", completed_count - blue_wins)):
            rate = (blue_rate if team == "BLUE" else 1 - blue_rate)
            low = high = float("nan")
            if finished:
                z = 1.959963984540054
                divisor = 1 + z * z / games
                centre = (rate + z * z / (2 * games)) / divisor
                radius = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / divisor
                low, high = max(0.0, centre - radius), min(1.0, centre + radius)
            result[team] = {
                "games": games, "completed_games": completed_count,
                "unfinished_games": games - completed_count, "wins": wins,
                "win_rate": rate, "win_rate_ci_low": low, "win_rate_ci_high": high,
            }
        return result

    ##

    return evaluate

############################################################################################################################
