
############################################################################################################################
## Shared rollout collection
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import checkify

## Local

from source.project.environment.classes import Deployment_Searcher, Deployment_Evader, GameState
from source.project.environment.merlin import Merlin_Env


############################################################################################################################
## Contracts
############################################################################################################################

Actions = tuple[jax.Array, ...]
Trajectory = dict[str, Any]
RolloutState = dict[str, Any]
TeamStates = Mapping[str, Any]
TrainStates = dict[str, TeamStates]
RewardFunction = Callable[[GameState, GameState], Any]
HeuristicRewardFunction = Callable[
    [GameState, GameState, Mapping[str, Actions], Any],
    tuple[Mapping[str, Any], Any, Mapping[str, Any]],
]
SampleSeaDeployment = Callable[
    [Any, jax.Array, int], tuple[Deployment_Searcher, Trajectory, jax.Array]
]
SampleEvaDeployment = Callable[
    [Any, jax.Array, int], tuple[Deployment_Evader, Trajectory, jax.Array]
]

# One rollout tick is one decision per game, made by its currently acting team.
# BLUE and RED callbacks can come from different methods. No method module or
# neural-network implementation is imported by this collector.
#
# sample_action(state, game, history, rng) -> (record, next_history, next_rng)
# The record must contain:
#   actions: tuple of (B,) integer arrays; first four are group/unit/action/choice.
#   courses: (B, N, 2), actual finish-turn movement vectors.
#   speeds: (B, N), actual finish-turn speeds, not categorical IDs.
# BLUE movement order: frigates, RFAs. RED movement order: Kilos, Akulas.
# Nonacting batch rows must use group 3 (no-op); group 4 means finish-turn.
# Other record fields are method-specific, fixed-structure array pytrees.
#
# Deployment callbacks return (Deployment_Searcher/Evader, trace, next_rng).
# Default trace layout is (placement_time, batch, ...); override the selection
# callbacks when a method uses another layout. Histories may be array pytrees
# with batch first. Supply reset callbacks if their initial values are nonzero.
#
# Rewards for BOTH teams are stored at every tick, including opponent ticks.
# Actor losses use valid; value_valid marks all live transitions. A PPO adapter
# supplies values/log probabilities/masks; another method may supply other data.
# Completed deployment traces receive the discounted full-game reward target.


############################################################################################################################
## Helpers
############################################################################################################################

def _select_rows(mask: jax.Array, selected: jax.Array, other: jax.Array) -> jax.Array:
    """Select batch rows of an ordinary game/history array."""
    shaped = mask.reshape((mask.shape[0],) + (1,) * (selected.ndim - 1))
    return jnp.where(shaped, selected, other)
##

def _select_deployment_rows(
    mask: jax.Array,
    selected: jax.Array,
    other: jax.Array,
) -> jax.Array:
    """Deployment trace leaves have placement time first, batch second."""
    shaped = mask.reshape((1, mask.shape[0]) + (1,) * (selected.ndim - 2))
    return jnp.where(shaped, selected, other)
##

def _reward_vector(value: Any, batch_size: int) -> jax.Array:
    """Accept scalar placeholders, (B,) rewards or (B, 1) rewards."""
    reward = jnp.asarray(value, dtype=jnp.float32)
    if reward.shape == ():
        return jnp.broadcast_to(reward, (batch_size,))
    if reward.shape in ((batch_size,), (batch_size, 1)):
        return reward.reshape(batch_size)
    raise ValueError("Rewards must be scalar, (B,), or (B, 1).")
##

def _select_history(mask: jax.Array, new: Any, old: Any) -> Any:
    """Select batch-first leaves of an arbitrary history pytree."""
    return jax.tree.map(lambda selected, other: _select_rows(mask, selected, other), new, old)

##

def _reset_history(mask: jax.Array, history: Any) -> Any:
    """Default reset for zero-initialized, batch-first history pytrees."""
    return jax.tree.map(lambda leaf: _select_rows(mask, jnp.zeros_like(leaf), leaf), history)

############################################################################################################################
## Rollout factory
############################################################################################################################

def make_collect_rollout(
    env: Merlin_Env,
    infer_sample_act_B: Callable[..., Any],
    infer_sample_act_R: Callable[..., Any],
    infer_sample_dep_B: SampleSeaDeployment,
    infer_sample_dep_R: SampleEvaDeployment,
    get_reward: RewardFunction,
    *,
    gamma: float,
    get_reward_heuristics: HeuristicRewardFunction | None = None,
    initialize_heuristic_state: Callable[[GameState], Any] | None = None,
    bootstrap_B: Callable[..., jax.Array] | None = None,
    bootstrap_R: Callable[..., jax.Array] | None = None,
    reset_history_B: Callable[..., Any] = _reset_history,
    reset_history_R: Callable[..., Any] = _reset_history,
    select_deployment_B: Callable[..., Any] = _select_deployment_rows,
    select_deployment_R: Callable[..., Any] = _select_deployment_rows,
) -> Callable[..., Any]:
    """Build shared stepping from the selected BLUE and RED method callbacks.

    Return a checkified/jitted collector. Call error.throw() on its first output.
    collect(action_states, deployment_states, rollout_state, num_steps=N) returns
    the usual next rollout state, trajectories and scalar metrics. States are
    opaque JAX pytrees; they need not be Flax TrainStates.

    Bootstrap callbacks return (B,) values and are optional for methods without
    critics. Each method owns its observations, sampling and memory updates.
    Optional shaping callbacks contain all method-specific heuristic logic.
    get_reward_heuristics(new_game, game, actions, state) returns
    ({'BLUE': reward, 'RED': reward}, next_state, component_metrics).
    initialize_heuristic_state(game) returns a batch-first array pytree (or {}).
    Both callbacks must be supplied together, or both omitted.
    Shaping state is carried under rollout_state['heuristic_state'] and reset
    only for new episodes. Component metrics are scalar or batch reward arrays.

    collect(..., num_steps=N, heuristic_weight=...) accepts a dynamic scalar
    annealing weight, default zero. No annealing schedule or heuristic formula
    is defined here. Action/deployment targets use shaped team rewards; episode
    return metrics remain unshaped. BLUE and RED shaping need not be zero-sum.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be between zero and one.")
    if (get_reward_heuristics is None) != (initialize_heuristic_state is None):
        raise ValueError("Supply both shaping callbacks, or omit both.")

    ##

    def bootstrap(callback, state, game, history):
        if callback is None:
            return jnp.zeros((game.turn.shape[0],), dtype=jnp.float32)
        values = jnp.asarray(callback(state, game, history), dtype=jnp.float32)
        if values.shape != (game.turn.shape[0],):
            raise ValueError("Bootstrap callbacks must return shape (batch size,).")
        return jnp.where(game.done[:, 0], 0.0, values)

    ##

    def collect(
        action_states: TeamStates,
        deployment_states: TeamStates,
        rollout_state: RolloutState,
        *,
        num_steps: int,
        heuristic_weight: Any = 0.0,
    ) -> tuple[RolloutState, Trajectory, dict[str, jax.Array]]:
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")
        batch_size = cast(GameState, rollout_state["gamestate"]).turn.shape[0]
        weight = jnp.asarray(heuristic_weight, dtype=jnp.float32)
        if weight.shape != ():
            raise ValueError("heuristic_weight must be a scalar.")
        checkify.check(jnp.isfinite(weight) & (weight >= 0), "Heuristic weight must be finite and nonnegative.")
        # Add missing fields once before scan, keeping its carry structure fixed.
        # Persist the returned state on subsequent calls; otherwise episode-wide
        # tracking and deployment targets would restart at each rollout boundary.
        rollout_state = dict(rollout_state)
        if "heuristic_state" not in rollout_state:
            rollout_state["heuristic_state"] = (
                initialize_heuristic_state(cast(GameState, rollout_state["gamestate"]))
                if initialize_heuristic_state is not None else {}
            )
        rollout_state.setdefault("episode_discounted_return_R", -rollout_state["episode_discounted_return_B"])
        for name in ("episode_heuristic_return_B", "episode_heuristic_return_R",
                     "episode_weighted_heuristic_return_B", "episode_weighted_heuristic_return_R"):
            rollout_state.setdefault(name, jnp.zeros((batch_size,), dtype=jnp.float32))

        ##

        def reset_completed(carry: RolloutState) -> RolloutState:
            old_game = cast(GameState, carry["gamestate"])
            reset = old_game.done[:, 0]
            sea, trace_B, rng = infer_sample_dep_B(
                deployment_states["BLUE"], carry["rng_infer"], batch_size,
            )
            eva, trace_R, rng = infer_sample_dep_R(deployment_states["RED"], rng, batch_size)
            fresh = env.reset(sea, eva)
            checkify.check(jnp.all(~reset | ~fresh.done[:, 0]), "A sampled deployment starts in a terminal state.")
            return {
                **carry,
                "gamestate": jax.tree.map(
                    lambda new, old: _select_rows(reset, new, old), fresh, old_game,
                ),
                "history_B": reset_history_B(reset, carry["history_B"]),
                "history_R": reset_history_R(reset, carry["history_R"]),
                "heuristic_state": (
                    _select_history(reset, initialize_heuristic_state(fresh), carry["heuristic_state"])
                    if initialize_heuristic_state is not None else carry["heuristic_state"]
                ),
                "rng_infer": rng,
                "episode_start": reset,
                "episode_id": carry["episode_id"] + reset.astype(jnp.int32),
                "episode_length": jnp.where(reset, 0, carry["episode_length"]),
                "episode_return_B": jnp.where(reset, 0.0, carry["episode_return_B"]),
                "episode_discounted_return_B": jnp.where(reset, 0.0, carry["episode_discounted_return_B"]),
                "episode_discounted_return_R": jnp.where(reset, 0.0, carry["episode_discounted_return_R"]),
                "episode_heuristic_return_B": jnp.where(reset, 0.0, carry["episode_heuristic_return_B"]),
                "episode_heuristic_return_R": jnp.where(reset, 0.0, carry["episode_heuristic_return_R"]),
                "episode_weighted_heuristic_return_B": jnp.where(reset, 0.0, carry["episode_weighted_heuristic_return_B"]),
                "episode_weighted_heuristic_return_R": jnp.where(reset, 0.0, carry["episode_weighted_heuristic_return_R"]),
                "episode_discount": jnp.where(reset, 1.0, carry["episode_discount"]),
                "deployment_B": jax.tree.map(
                    lambda new, old: select_deployment_B(reset, new, old), trace_B, carry["deployment_B"],
                ),
                "deployment_R": jax.tree.map(
                    lambda new, old: select_deployment_R(reset, new, old), trace_R, carry["deployment_R"],
                ),
            }

        ##

        def step(carry: RolloutState, _: None) -> tuple[RolloutState, Trajectory]:
            carry = jax.lax.cond(
                jnp.any(cast(GameState, carry["gamestate"]).done),
                reset_completed, lambda current: current, carry,
            )
            game = cast(GameState, carry["gamestate"])
            record_B, history_B, rng_infer = infer_sample_act_B(
                action_states["BLUE"], game, carry["history_B"], carry["rng_infer"],
            )
            record_R, history_R, rng_infer = infer_sample_act_R(
                action_states["RED"], game, carry["history_R"], rng_infer,
            )
            actions_B = cast(Actions, record_B["actions"])
            actions_R = cast(Actions, record_R["actions"])
            if len(actions_B) < 4 or len(actions_R) < 4:
                raise ValueError("Action records need group, unit, action and choice arrays.")
            for actions in (actions_B, actions_R):
                for action in actions:
                    if action.shape != (batch_size,) or not jnp.issubdtype(action.dtype, jnp.integer):
                        raise ValueError("Action IDs must be integer arrays with shape (batch size,).")
            checkify.check(
                jnp.all(jnp.where(game.turn[:, 0] == 0, actions_R[0] == 3, actions_B[0] == 3)),
                "The nonacting team must use no-op group 3.",
            )
            group_B, unit_B, action_B, choice_B = (value[:, None] for value in actions_B[:4])
            group_R, unit_R, action_R, choice_R = (value[:, None] for value in actions_R[:4])
            checkify.check(
                jnp.all((group_B >= 0) & (group_B <= 4) & (group_R >= 0) & (group_R <= 4)),
                "Action groups must be between 0 and 4.",
            )
            valid_B = ((game.turn == 0) & ~game.done & (group_B != 3))[:, 0]
            valid_R = ((game.turn == 1) & ~game.done & (group_R != 3))[:, 0]
            checkify.check(
                jnp.all(valid_B | valid_R),
                "An active game has neither a playable action nor a legal finish.",
            )
            finish_B = (group_B == 4) & valid_B[:, None]
            finish_R = (group_R == 4) & valid_R[:, None]
            step_group_B = jnp.where(group_B == 4, 3, group_B)
            step_group_R = jnp.where(group_R == 4, 3, group_R)
            courses_B, speeds_B = record_B["courses"], record_B["speeds"]
            courses_R, speeds_R = record_R["courses"], record_R["speeds"]
            if courses_B.shape != (batch_size, env.N_fr + env.N_wa, 2) or speeds_B.shape != (batch_size, env.N_fr + env.N_wa):
                raise ValueError("BLUE movement arrays must follow frigate/RFA order.")
            if courses_R.shape != (batch_size, env.N_ki + env.N_ak, 2) or speeds_R.shape != (batch_size, env.N_ki + env.N_ak):
                raise ValueError("RED movement arrays must follow Kilo/Akula order.")

            ## Each game receives exactly one decision from its pre-step actor.
            next_game, rng_env = jax.lax.cond(
                jnp.any(step_group_B < 3),
                lambda pair: env.step_turn_sea(
                    pair[0], step_group_B, unit_B, action_B, choice_B, pair[1],
                ),
                lambda pair: pair,
                (game, carry["rng_env"]),
            )
            next_game = jax.lax.cond(
                jnp.any(finish_B),
                lambda current: env.finish_turn_sea(
                    current, courses_B[:, :env.N_fr], speeds_B[:, :env.N_fr],
                    courses_B[:, env.N_fr:], speeds_B[:, env.N_fr:], mask_finish=finish_B,
                ),
                lambda current: current, next_game,
            )

            ## A RED group-2 broadcast uses the current WSM allocation.
            # Learning WSM amendments requires additional heads; none are invented here.
            next_game, rng_env = jax.lax.cond(
                jnp.any(step_group_R < 3),
                lambda pair: env.step_turn_eva(
                    pair[0], step_group_R, unit_R, action_R, choice_R,
                    pair[0].evader.vert_div, pair[0].evader.hori_div,
                    pair[0].evader.shde_div, pair[1],
                ),
                lambda pair: pair, (next_game, rng_env),
            )
            next_game = jax.lax.cond(
                jnp.any(finish_R),
                lambda current: env.finish_turn_eva(
                    current, courses_R[:, :env.N_ki], speeds_R[:, :env.N_ki],
                    courses_R[:, env.N_ki:], speeds_R[:, env.N_ki:], mask_finish=finish_R,
                ),
                lambda current: current, next_game,
            )

            ## Evaluate rewards on the actual transition, before any reset.
            objective = _reward_vector(get_reward(next_game, game), batch_size)
            value_valid = ~game.done[:, 0]
            objective = jnp.where(value_valid, objective, 0.0)
            heuristic_B = jnp.zeros((batch_size,), dtype=jnp.float32)
            heuristic_R = jnp.zeros((batch_size,), dtype=jnp.float32)
            heuristic_state = carry["heuristic_state"]
            component_metrics = {}
            if get_reward_heuristics is not None:
                heuristic_rewards, proposed_state, components = get_reward_heuristics(
                    next_game, game, {"BLUE": actions_B, "RED": actions_R}, heuristic_state,
                )
                heuristic_B = jnp.where(value_valid, _reward_vector(heuristic_rewards["BLUE"], batch_size), 0.0)
                heuristic_R = jnp.where(value_valid, _reward_vector(heuristic_rewards["RED"], batch_size), 0.0)
                heuristic_state = _select_history(value_valid, proposed_state, heuristic_state)
                component_metrics = {
                    name: jnp.where(value_valid, _reward_vector(value, batch_size), 0.0)
                    for name, value in components.items()
                }
            checkify.check(jnp.all(jnp.isfinite(heuristic_B) & jnp.isfinite(heuristic_R)), "Nonfinite heuristic rewards.")
            reward_B = objective + weight * heuristic_B
            reward_R = -objective + weight * heuristic_R
            round_advanced = next_game.round[:, 0] > game.round[:, 0]
            done = next_game.done[:, 0]
            completed = done & ~game.done[:, 0]
            meu_units = (
                next_game.searcher.wave_class_rfas if env.meu_type == "wave class rfa"
                else next_game.searcher.type_23_frigates
            )
            meu_alive = meu_units.active[:, 0]
            blue_won, unreachable = env._terminal_status(next_game)
            blue_lost = completed & ~blue_won[:, 0]
            episode_return = carry["episode_return_B"] + objective
            discounted_return = (
                carry["episode_discounted_return_B"] + carry["episode_discount"] * reward_B
            )
            discounted_return_R = carry["episode_discounted_return_R"] + carry["episode_discount"] * reward_R
            heuristic_return_B = carry["episode_heuristic_return_B"] + heuristic_B
            heuristic_return_R = carry["episode_heuristic_return_R"] + heuristic_R
            weighted_return_B = carry["episode_weighted_heuristic_return_B"] + weight * heuristic_B
            weighted_return_R = carry["episode_weighted_heuristic_return_R"] + weight * heuristic_R
            length = carry["episode_length"] + 1
            common = {
                "round_advanced": round_advanced,
                "done": done,
                "episode_start": carry["episode_start"],
                "episode_id": carry["episode_id"],
                "value_valid": value_valid,
            }
            record_B = {
                **record_B, **common, "reward": reward_B,
                "objective_reward": objective, 
                "heuristic_reward": heuristic_B,
                "weighted_heuristic_reward": weight * heuristic_B,
                "valid": valid_B,
            }
            record_R = {
                **record_R, **common, "reward": reward_R,
                "objective_reward": -objective,
                "heuristic_reward": heuristic_R,
                "weighted_heuristic_reward": weight * heuristic_R,
                "valid": valid_R,
            }
            deployment = {
                "BLUE": {
                    "trajectory": carry["deployment_B"], "valid": completed,
                    "return": discounted_return, "episode_id": carry["episode_id"],
                },
                "RED": {
                    "trajectory": carry["deployment_R"], "valid": completed,
                    "return": discounted_return_R, "episode_id": carry["episode_id"],
                },
            }
            next_carry = {
                **carry,
                "gamestate": next_game,
                "history_B": _select_history(valid_B, history_B, carry["history_B"]),
                "history_R": _select_history(valid_R, history_R, carry["history_R"]),
                "heuristic_state": heuristic_state,
                "rng_env": rng_env,
                "rng_infer": rng_infer,
                "episode_start": jnp.zeros_like(done),
                "episode_length": length,
                "episode_return_B": episode_return,
                "episode_discounted_return_B": discounted_return,
                "episode_discounted_return_R": discounted_return_R,
                "episode_heuristic_return_B": heuristic_return_B,
                "episode_heuristic_return_R": heuristic_return_R,
                "episode_weighted_heuristic_return_B": weighted_return_B,
                "episode_weighted_heuristic_return_R": weighted_return_R,
                "episode_discount": carry["episode_discount"] * jnp.where(round_advanced, gamma, 1.0),
            }
            return next_carry, {
                "action": {"BLUE": record_B, "RED": record_R},
                "deployment": deployment,
                "completed": completed,
                "completed_round": jnp.where(completed, game.round[:, 0], 0),
                "loss_meu_eliminated": blue_lost & ~meu_alive,
                "loss_goal_out_of_time": blue_lost & meu_alive & unreachable[:, 0],
                "completed_return_B": jnp.where(completed, episode_return, 0.0),
                "completed_length": jnp.where(completed, length, 0),
                "heuristic_components": component_metrics,
                "completed_heuristic_return_B": jnp.where(completed, heuristic_return_B, 0.0),
                "completed_heuristic_return_R": jnp.where(completed, heuristic_return_R, 0.0),
                "completed_weighted_heuristic_return_B": jnp.where(completed, weighted_return_B, 0.0),
                "completed_weighted_heuristic_return_R": jnp.where(completed, weighted_return_R, 0.0),
            }

        ##

        final_state, records = jax.lax.scan(step, rollout_state, None, length=num_steps)
        final_game = cast(GameState, final_state["gamestate"])
        trajectories = {
            "action": records["action"],
            "deployment": records["deployment"],
            "heuristic_components": records["heuristic_components"],
            "bootstrap_value": {
                "BLUE": bootstrap(bootstrap_B, action_states["BLUE"], final_game, final_state["history_B"]),
                "RED": bootstrap(bootstrap_R, action_states["RED"], final_game, final_state["history_R"]),
            },
        }
        completed_count = jnp.sum(records["completed"], dtype=jnp.int32)
        denominator = jnp.maximum(completed_count, 1)
        blue = records["action"]["BLUE"]
        red = records["action"]["RED"]
        group_b, _, action_b, _ = blue["actions"][:4]
        group_r, _, action_r, _ = red["actions"][:4]
        frigate = blue["valid"] & (group_b == 0)
        merlin = blue["valid"] & (group_b == 1)
        helicopter = merlin | (blue["valid"] & (group_b == 2))
        akula = red["valid"] & (group_r == 1)
        submarine = akula | (red["valid"] & (group_r == 0))
        uses = {
            "LFAS": frigate & (action_b == 0),
            "helicopter dips": merlin & (action_b == 3),
            "active sonar": submarine & (action_r == 1),
            "periscope": submarine & (action_r == 0),
            "MTLS": frigate & (action_b == 1),
            "Stingray": helicopter & (action_b == 4),
            "torpedoes": submarine & (action_r == 2),
            "cruise missiles": akula & (action_r == 3),
        }
        metrics = {
            "action_uses": {name: jnp.sum(mask, dtype=jnp.int32) for name, mask in uses.items()},
            "loss_meu_eliminated": jnp.sum(records["loss_meu_eliminated"], dtype=jnp.int32),
            "loss_goal_out_of_time": jnp.sum(records["loss_goal_out_of_time"], dtype=jnp.int32),
            "mean_episode_rounds": jnp.sum(records["completed_round"]) / denominator,
            "episodes_completed": completed_count,
            "mean_episode_return_B": jnp.sum(records["completed_return_B"]) / denominator,
            "mean_episode_return_R": -jnp.sum(records["completed_return_B"]) / denominator,
            "mean_episode_length": jnp.sum(records["completed_length"]) / denominator,
            "decisions_B": jnp.sum(records["action"]["BLUE"]["valid"], dtype=jnp.int32),
            "decisions_R": jnp.sum(records["action"]["RED"]["valid"], dtype=jnp.int32),
            "finish_turns_B": jnp.sum(records["action"]["BLUE"]["actions"][0] == 4, dtype=jnp.int32),
            "finish_turns_R": jnp.sum(records["action"]["RED"]["actions"][0] == 4, dtype=jnp.int32),
            "heuristic_weight": weight,
            # Mean per global decision (including rewards on opponent ticks).
            "mean_reward_heuristic_B": jnp.mean(records["action"]["BLUE"]["heuristic_reward"]),
            "mean_reward_heuristic_R": jnp.mean(records["action"]["RED"]["heuristic_reward"]),
            "mean_weighted_reward_heuristic_B": jnp.mean(records["action"]["BLUE"]["weighted_heuristic_reward"]),
            "mean_weighted_reward_heuristic_R": jnp.mean(records["action"]["RED"]["weighted_heuristic_reward"]),
            "mean_episode_heuristic_return_B": jnp.sum(records["completed_heuristic_return_B"]) / denominator,
            "mean_episode_heuristic_return_R": jnp.sum(records["completed_heuristic_return_R"]) / denominator,
            "mean_episode_weighted_heuristic_return_B": jnp.sum(records["completed_weighted_heuristic_return_B"]) / denominator,
            "mean_episode_weighted_heuristic_return_R": jnp.sum(records["completed_weighted_heuristic_return_R"]) / denominator,
        }
        metrics.update({
            f"heuristic_components/{name}": jnp.mean(value)
            for name, value in records["heuristic_components"].items()
        })
        return jax.tree.map(jax.lax.stop_gradient, (final_state, trajectories, metrics))

    ##

    return jax.jit(checkify.checkify(collect), static_argnames=("num_steps",))

############################################################################################################################
