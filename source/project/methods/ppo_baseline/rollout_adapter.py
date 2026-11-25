
############################################################################################################################
## PPO callbacks for shared rollout collection
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable
from types import SimpleNamespace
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

## Fields consumed by the shared observation builders. Store coordinates and
## per-unit values before they are expanded into board maps or one-hot vectors.
_SURFACE = ("grid_position", "active", "health", "speed", "course")
_AIRCRAFT = (
    "grid_position", "active", "on_deck", "running_status", "has_flown",
    "launched_this_turn", "recovered_this_turn", "host_ship", "turn_budget",
    "endurance", "remaining_stingrays", "stingrays_fired_this_turn", "afbf_time_left",
    "deck_alert_time_left", "resupply_time_left", "etbol",
)
_SUBMARINE = _SURFACE + (
    "depth", "mast_exposed", "periscope_used", "active_sonar_used",
    "torpedoes_remaining", "torpedoes_turn_ammo", "periscope_contacts",
    "periscope_classification", "active_sensor_contacts",
)
_OBSERVATION_FIELDS = {
    "searcher": (
        "passive_sonar_rows", "passive_sonar_cols", "sub_colored_squares",
        "rise_contacts", "slameye_contacts",
    ),
    "evader": (
        "passive_sonar_rows", "passive_sonar_cols", "merlin_squares",
        "heli_squares", "heli_colored_squares", "announced_frigates", "mtls_squares",
        "heli_target_squares", "comms_broadcast_done", "vert_div", "hori_div", "shde_div",
    ),
}
_UNIT_FIELDS = {
    "searcher": {
        "type_23_frigates": _SURFACE + ("lfas_ready", "lfas_on", "lfas_contacts", "mtls_turn_ammo"),
        "wave_class_rfas": _SURFACE,
        "merchant_vessels": _SURFACE,
        "merlin_mk2s": _AIRCRAFT + ("dips_this_turn", "dip_contacts", "dip_classification"),
        "wildcats": _AIRCRAFT,
    },
    "evader": {
        "kilo_ssks": _SUBMARINE + ("battery", "snorting"),
        "akula_ssns": _SUBMARINE + ("cruise_missiles_remaining", "cruise_missiles_turn_ammo"),
        "nonsubs": ("grid_position", "active", "health"),
    },
}

##

def _pack_observation_state(game: Any) -> dict[str, Any]:
    snapshot = {name: getattr(game, name) for name in ("round", "time", "turn")}
    for side, fields in _OBSERVATION_FIELDS.items():
        units = getattr(game, side)
        snapshot[side] = {name: getattr(units, name) for name in fields}
        for unit_name, unit_fields in _UNIT_FIELDS[side].items():
            unit = getattr(units, unit_name)
            snapshot[side][unit_name] = {name: getattr(unit, name) for name in unit_fields}
    return snapshot

##

def reconstruct_observation(
    get_obs: Callable[..., Any], snapshot: dict[str, Any],
) -> dict[str, jax.Array]:
    """Run the original observation builder on a compact replay snapshot."""

    ##

    def restore(node: Any) -> Any:
        if isinstance(node, dict):
            return SimpleNamespace(**{name: restore(value) for name, value in node.items()})
        return node

    return get_obs(restore(snapshot))

##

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
    reconstruct_teams: tuple[str, ...] = (),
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
                "history": history,
                "actions": actions,
                "masks": masks,
                "log_prob": log_prob,
                "value": apply_array(state, "get_value", shared),
                "courses": courses,
                "speeds": speeds,
            }
            if team in reconstruct_teams:
                record["observation_state"] = _pack_observation_state(game)
            else:
                record["observation"] = observation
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
