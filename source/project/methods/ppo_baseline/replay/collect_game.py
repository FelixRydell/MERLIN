############################################################################################################################
## Collect complete games for replay
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from jax.experimental import checkify

## Local

from source.project.environment.classes import GameState
from source.project.environment.merlin import Merlin_Env
from source.project.methods.ppo_baseline.policies.action import decode_finish_movements
from source.project.methods.ppo_baseline.rollout_adapter import _top_p_logits


############################################################################################################################
## Types
############################################################################################################################

Actions = tuple[jax.Array, ...]
TeamStates = Mapping[str, TrainState]
TrainStates = Mapping[str, TeamStates]
ObservationFunction = Callable[[GameState], Mapping[str, jax.Array]]
HistoryFunction = Callable[[int], jax.Array]


############################################################################################################################
## Factory
############################################################################################################################

def make_collect_game(
    env: Merlin_Env,
    get_obs_B: ObservationFunction,
    get_obs_R: ObservationFunction,
    get_dummy_hist_B: HistoryFunction,
    get_dummy_hist_R: HistoryFunction,
    infer_sample_dep_B: Callable[..., Any],
    infer_sample_dep_R: Callable[..., Any],
    *,
    top_p: float = 1.0,
) -> Callable[..., tuple[list[dict[str, Any]], jax.Array]]:
    """Create a collector for independent games, with no automatic resets.

    collect_game(train_states, rng, *, batch_size=1, max_steps=1440)
    returns (trajectories, next_rng). train_states has deploy/action keys,
    each containing BLUE/RED TrainStates. Both gameplay policies use the
    environment masks and optionally apply top-p filtering.

    Each trajectory contains NumPy arrays ready for a replay renderer:
      gamestates: GameState leaves shaped (T + 1, 1, ...).
      actions['team']: (T, 1), 0=BLUE and 1=RED, before the decision.
      actions['BLUE'/'RED']: (T, 1, number_of_heads).
      deployment['BLUE'/'RED']: sampled deployment, with batch size 1.
      terminated/truncated: whether the game ended or hit max_steps.

    Nonacting teams have a no-op action. Finish-turn group 4 includes the
    movement heads. Every recorded successor is the actual stochastic result;
    terminal states are never reconstructed by stepping a second time.
    """
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise ValueError("top p must be a number in (0, 1].")

    sizes_B = env.get_action_mask_sizes_sea() + env.get_movement_mask_sizes_sea()
    sizes_R = env.get_action_mask_sizes_eva() + env.get_movement_mask_sizes_eva()
    speeds_B = env.get_movement_speed_options_sea()
    speeds_R = env.get_movement_speed_options_eva()
    reset = jax.jit(checkify.checkify(env.reset))

    ##

    def apply_array(state: TrainState, method: str, *args: Any) -> jax.Array:
        return cast(jax.Array, state.apply_fn(
            {"params": state.params}, *args, method=method, mutable=False,
        ))

    ##

    def select_rows(mask, selected, other):
        shape = (mask.shape[0],) + (1,) * (selected.ndim - 1)
        return jnp.where(mask.reshape(shape), selected, other)

    ##

    def sample_action(state, game, history, rng, team):
        observation = get_obs_B(game) if team == "BLUE" else get_obs_R(game)
        get_mask = env.get_action_mask_sea if team == "BLUE" else env.get_action_mask_eva
        sizes = sizes_B if team == "BLUE" else sizes_R
        shared = apply_array(state, "encode", observation, history)
        actions: Actions = ()

        for size in sizes:
            mask = get_mask(game, actions)
            if mask.shape != (game.turn.shape[0], size):
                raise ValueError("Environment masks and policy head dimensions disagree.")
            checkify.check(jnp.all(jnp.any(mask, axis=-1)), "An action head has no legal choice.")
            logits = apply_array(state, "get_logits", shared, actions, mask)
            if top_p < 1.0:
                logits = _top_p_logits(logits, top_p)
            rng, sample_rng = jax.random.split(rng)
            action = jax.random.categorical(sample_rng, logits, axis=-1).astype(jnp.int32)
            actions += (action,)

        next_history = apply_array(state, "update_hist_emb", shared, actions, history)
        return actions, next_history, rng

    ##

    def step(action_states, game, history_B, history_R, rng_env, rng_infer):
        actions_B, proposed_history_B, rng_infer = sample_action(
            action_states["BLUE"], game, history_B, rng_infer, "BLUE",
        )
        actions_R, proposed_history_R, rng_infer = sample_action(
            action_states["RED"], game, history_R, rng_infer, "RED",
        )
        group_B, unit_B, action_B, choice_B = (x[:, None] for x in actions_B[:4])
        group_R, unit_R, action_R, choice_R = (x[:, None] for x in actions_R[:4])
        valid_B = ((game.turn == 0) & ~game.done & (group_B != 3))[:, 0]
        valid_R = ((game.turn == 1) & ~game.done & (group_R != 3))[:, 0]
        checkify.check(
            jnp.all(game.done[:, 0] | valid_B | valid_R),
            "An active game has neither a playable action nor a legal finish.",
        )
        finish_B = valid_B[:, None] & (group_B == 4)
        finish_R = valid_R[:, None] & (group_R == 4)
        step_group_B = jnp.where(valid_B[:, None] & (group_B < 3), group_B, 3)
        step_group_R = jnp.where(valid_R[:, None] & (group_R < 3), group_R, 3)
        courses_B, movement_speeds_B = decode_finish_movements(actions_B, speeds_B)
        courses_R, movement_speeds_R = decode_finish_movements(actions_R, speeds_R)

        ## BLUE action or end-of-turn movement.
        next_game, rng_env = jax.lax.cond(
            jnp.any(step_group_B < 3),
            lambda pair: env.step_turn_sea(
                pair[0], step_group_B, unit_B, action_B, choice_B, pair[1],
            ),
            lambda pair: pair,
            (game, rng_env),
        )
        next_game = jax.lax.cond(
            jnp.any(finish_B),
            lambda current: env.finish_turn_sea(
                current, courses_B[:, :env.N_fr], movement_speeds_B[:, :env.N_fr],
                courses_B[:, env.N_fr:], movement_speeds_B[:, env.N_fr:],
                mask_finish=finish_B,
            ),
            lambda current: current,
            next_game,
        )

        ## RED action or end-of-turn movement. Broadcast keeps the current WSM.
        next_game, rng_env = jax.lax.cond(
            jnp.any(step_group_R < 3),
            lambda pair: env.step_turn_eva(
                pair[0], step_group_R, unit_R, action_R, choice_R,
                pair[0].evader.vert_div, pair[0].evader.hori_div,
                pair[0].evader.shde_div, pair[1],
            ),
            lambda pair: pair,
            (next_game, rng_env),
        )
        next_game = jax.lax.cond(
            jnp.any(finish_R),
            lambda current: env.finish_turn_eva(
                current, courses_R[:, :env.N_ki], movement_speeds_R[:, :env.N_ki],
                courses_R[:, env.N_ki:], movement_speeds_R[:, env.N_ki:],
                mask_finish=finish_R,
            ),
            lambda current: current,
            next_game,
        )

        ## Freeze already completed batch entries while other games continue.
        next_game = jax.tree.map(
            lambda new, old: select_rows(~game.done[:, 0], new, old), next_game, game,
        )
        next_history_B = select_rows(valid_B, proposed_history_B, history_B)
        next_history_R = select_rows(valid_R, proposed_history_R, history_R)
        record = {
            "team": game.turn[:, 0],
            "BLUE": jnp.stack(actions_B, axis=-1),
            "RED": jnp.stack(actions_R, axis=-1),
        }
        return next_game, next_history_B, next_history_R, rng_env, rng_infer, record

    ## Compile one decision; the host loop stops as soon as every game ends.
    compiled_step = jax.jit(checkify.checkify(step))

    ##

    def collect_game(
        train_states: TrainStates,
        rng: jax.Array,
        *,
        batch_size: int = 1,
        max_steps: int = 1440,
    ) -> tuple[list[dict[str, Any]], jax.Array]:
        """Sample fresh deployments and return one trimmed trajectory per game."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")

        ## next_rng is an unused sibling of both streams consumed here.
        next_rng, rng_env, rng_infer = jax.random.split(rng, 3)
        sea, _, rng_infer = infer_sample_dep_B(
            train_states["deploy"]["BLUE"], rng_infer, batch_size,
        )
        eva, _, rng_infer = infer_sample_dep_R(
            train_states["deploy"]["RED"], rng_infer, batch_size,
        )
        error, game = reset(sea, eva)
        error.throw()
        history_B = get_dummy_hist_B(batch_size)
        history_R = get_dummy_hist_R(batch_size)
        if history_B.ndim != 2 or history_R.ndim != 2:
            raise ValueError("Histories must have shape (batch size, history dimension).")
        if history_B.shape[0] != batch_size or history_R.shape[0] != batch_size:
            raise ValueError("History batch sizes must match the sampled deployments.")

        ## Store host copies for rendering rather than accumulating GPU buffers.
        states = [jax.device_get(game)]
        decisions: list[dict[str, Any]] = []
        for _ in range(max_steps):
            if bool(np.all(states[-1].done)):
                break
            error, result = compiled_step(
                train_states["action"], game, history_B, history_R, rng_env, rng_infer,
            )
            error.throw()
            game, history_B, history_R, rng_env, rng_infer, decision = result
            states.append(jax.device_get(game))
            decisions.append(jax.device_get(decision))

        trajectories: list[dict[str, Any]] = []
        host_sea, host_eva = jax.device_get((sea, eva))
        for index in range(batch_size):
            terminal_indices = [
                t for t, state in enumerate(states)
                if bool(np.asarray(state.done)[index, 0])
            ]
            terminated = bool(terminal_indices)
            length = terminal_indices[0] if terminated else len(decisions)
            game_states = jax.tree.map(
                lambda *values: np.stack([np.asarray(x)[index:index + 1] for x in values]),
                *states[:length + 1],
            )
            if length:
                action_records = jax.tree.map(
                    lambda *values: np.stack([np.asarray(x)[index:index + 1] for x in values]),
                    *decisions[:length],
                )
            else:
                action_records = {
                    "team": np.empty((0, 1), dtype=np.int32),
                    "BLUE": np.empty((0, 1, len(sizes_B)), dtype=np.int32),
                    "RED": np.empty((0, 1, len(sizes_R)), dtype=np.int32),
                }
            trajectories.append({
                "gamestates": game_states,
                "actions": action_records,
                "deployment": {
                    "BLUE": jax.tree.map(lambda x: np.asarray(x)[index:index + 1], host_sea),
                    "RED": jax.tree.map(lambda x: np.asarray(x)[index:index + 1], host_eva),
                },
                "num_steps": length,
                "terminated": terminated,
                "truncated": not terminated,
            })

        return trajectories, next_rng

    ##

    return collect_game


############################################################################################################################
