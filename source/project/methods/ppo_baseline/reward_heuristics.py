
############################################################################################################################
## PPO reward heuristics
############################################################################################################################

############################################################################################################################
## Imports
##

from collections.abc import Mapping
import math
from typing import Any

import jax
import jax.numpy as jnp

############################################################################################################################
## Factory
##

def make_get_reward_heuristics(
    env: Any,
    config: Mapping[str, Any],
    *,
    blue_full_info: bool = False,
    red_full_info: bool = False,
):
    """Return (get_reward_heuristics, initialize_heuristic_state).

    YAML must be loaded during setup. No file I/O occurs here.
    Rewards and component metrics have shape (B, 1).

    get_reward_heuristics(new_game, old_game, actions, heuristic_state)
        -> rewards, next_heuristic_state, metrics

    actions is {'BLUE': (...), 'RED': (...)}. Each value is either a tuple
    of (B,) head arrays or a stacked integer array (B, number_of_heads).
    The first four heads are group, unit, action, choice. The old turn selects
    which team's action executes. Call BEFORE resetting completed games.

    Carry heuristic_state with rollout_state and reset its completed rows when
    starting new episodes. Episode-wide precision maxima prevent repeated
    rewards when contacts are cleared at round boundaries or shuffled.
    """
    precision = config["information precision"]
    blue_weights = config["BLUE detection weights"]
    red_weights = config["RED detection weights"]
    exposure_scale = float(config["exposure penalty multiplier"])
    if not 0 <= exposure_scale < 1:
        raise ValueError("exposure penalty multiplier must be in [0, 1).")
    partial = float(precision["row or column"])
    zone = float(precision["coloured zone"])
    exact = float(precision["exact position"])
    if not 0 <= partial <= zone < exact:
        raise ValueError("Require 0 <= row/column <= coloured zone < exact position.")
    for section in (blue_weights, red_weights, config["escort"], config["action costs"], config["detected attack bonus"]):
        for name, value in section.items():
            if not isinstance(value, (int, float)) or not 0 <= float(value) < float("inf"):
                raise ValueError(f"Invalid nonnegative finite heuristic setting: {name}.")
    n_subs = int(env.N_ki + env.N_ak)
    n_red = int(n_subs + env.N_no)
    n_surface = int(env.N_fr + env.N_wa + env.N_mv)
    n_blue = int(n_surface + env.N_me + env.N_wi)
    red_values = jnp.asarray(
        [float(blue_weights["submarine"])] * n_subs
        + [0.0] * int(env.N_no), dtype=jnp.float32,
    )
    blue_values = jnp.asarray(
        [float(red_weights["surface vessel"])] * n_surface
        + [float(red_weights["helicopter"])] * int(env.N_me + env.N_wi), dtype=jnp.float32,
    )
    zone_map = jnp.asarray(env.colored_zone_ids, dtype=jnp.int32)
    meu_name = "wave_class_rfas" if env.meu_type == "wave class rfa" else "type_23_frigates"
    progress_bonus = float(config.get("terminal progress bonus", 0.0))
    if not 0.0 <= progress_bonus < 1.0:
        raise ValueError("terminal progress bonus must be in [0, 1).")
    goal_rows = jnp.asarray(env.goal_rows).reshape(-1)
    starting_rows = jnp.asarray(env.sea["starting rows"]) - 1
    max_start_distance = jnp.maximum(
        1, jnp.max(jnp.min(jnp.abs(starting_rows[:, None] - goal_rows), axis=1))
    )
    escort_radius = float(config["escort"]["radius"])
    if escort_radius <= 0:
        raise ValueError("escort radius must be positive.")
    escort_weight = float(config["escort"]["reward per frigate per round"])
    hit_rewards = config.get("BLUE sensor hit rewards", {})
    lfas_hit_reward = float(hit_rewards.get("LFAS", 0.0))
    dip_hit_reward = float(hit_rewards.get("dip", 0.0))
    team_cost = float(config["action costs"]["full team turn"])
    # Fixed per-unit allowances for this ruleset, independent of current readiness.
    # Aircraft can launch, recover and start resupply once each in the same turn.
    merlin_cap = env.sea["merlin square budget"] + env.Merlin_Mk2_dict["maximum ammunition load"] + 3
    wildcat_cap = env.sea["wildcat square budget"] + env.Wildcat_dict["maximum ammunition load"] + 3
    frigate_cap = 1 + env.Type_23_Frigate_dict["mtls"]["attacks per turn"]
    # Both submarines have two sensor actions. Kilo also has one snort.
    kilo_cap = 3 + env.Kilo_SSK_dict["torpedo"]["shots per turn"]
    akula_cap = (
        2 + env.Akula_SSN_dict["torpedo"]["shots per turn"]
        + env.Akula_SSN_dict["cruise missile"]["shots per turn"]
    )
    blue_share = team_cost / max(1, env.N_fr + env.N_me + env.N_wi)
    red_share = team_cost / max(1, n_subs)
    for name, value in (
        ("LFAS hit reward", lfas_hit_reward),
        ("dip hit reward", dip_hit_reward),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")

    ##

    def vectors(units):
        return units.grid_position, units.active

    ##

    def concatenate_units(units):
        return (
            jnp.concatenate(tuple(vectors(unit)[0] for unit in units), axis=1),
            jnp.concatenate(tuple(vectors(unit)[1] for unit in units), axis=1),
        )

    ##

    def ids_mask(ids, count, batch_size):
        ids = ids.reshape(batch_size, -1)
        return jnp.any(ids[..., None] == jnp.arange(count)[None, None, :], axis=1)

    ##

    def positions_mask(reports, positions):
        reports = reports.reshape(positions.shape[0], -1, 2)
        return jnp.any(
            jnp.all(reports[:, :, None, :] == positions[:, None, :, :], axis=-1)
            & jnp.all(reports >= 0, axis=-1)[..., None], axis=1,
        )

    ##

    def coarse_information(positions, rows, cols, zones):
        x, y = positions[..., 0], positions[..., 1]
        row_hit = jnp.any(y[..., None] == rows[:, None, :], axis=-1)
        col_hit = jnp.any(x[..., None] == cols[:, None, :], axis=-1)
        zone_ids = zone_map[jnp.clip(y, 0, env.height - 1), jnp.clip(x, 0, env.width - 1)]
        zone_hit = jnp.take_along_axis(zones.reshape(positions.shape[0], -1), zone_ids, axis=1)
        # A reported row and column are not a paired exact contact.
        return jnp.maximum(jnp.where(row_hit | col_hit, partial, 0.0), jnp.where(zone_hit, zone, 0.0))

    ##

    def information(game):
        blue, red = game.searcher, game.evader
        batch_size = game.turn.shape[0]
        red_positions, red_active = concatenate_units((red.kilo_ssks, red.akula_ssns, red.nonsubs))
        blue_positions, blue_active = concatenate_units((
            blue.type_23_frigates, blue.wave_class_rfas, blue.merchant_vessels, blue.merlin_mk2s, blue.wildcats,
        ))
        red_ids = jnp.concatenate(tuple(getattr(red, field).reshape(batch_size, -1) for field in (
            "lfas_contacts_id", "dip_contacts_id", "rise_contacts_id", "slameye_contacts_id",
        )), axis=1)
        red_exact = ids_mask(red_ids, n_red, batch_size)
        red_precision = coarse_information(red_positions, blue.passive_sonar_rows, blue.passive_sonar_cols, blue.sub_colored_squares)
        red_precision = jnp.where(red_exact, exact, red_precision) * red_active
        surface_ids = jnp.concatenate((
            blue.periscope_contacts_id.reshape(batch_size, -1),
            blue.active_sensor_contacts_id.reshape(batch_size, -1),
        ), axis=1)
        surface_exact = ids_mask(surface_ids, n_surface, batch_size)
        # Frigate announcements identify the frigate by slot.
        surface_exact = surface_exact.at[:, :env.N_fr].max(jnp.all(red.announced_frigates >= 0, axis=-1))
        surface_positions = blue_positions[:, :n_surface]
        empty_zones = jnp.zeros_like(red.heli_colored_squares)
        surface_precision = coarse_information(surface_positions, red.passive_sonar_rows, red.passive_sonar_cols, empty_zones)
        surface_precision = jnp.where(surface_exact, exact, surface_precision)
        helicopter_positions = blue_positions[:, n_surface:]
        heli_zone_ids = zone_map[helicopter_positions[..., 1], helicopter_positions[..., 0]]
        heli_zone = jnp.take_along_axis(red.heli_colored_squares.reshape(batch_size, -1), heli_zone_ids, axis=1)
        heli_reports = jnp.concatenate((red.merlin_squares.reshape(batch_size, -1, 2), red.heli_squares.reshape(batch_size, -1, 2)), axis=1)
        heli_exact = positions_mask(heli_reports, helicopter_positions)
        airborne = jnp.concatenate((~blue.merlin_mk2s.on_deck, ~blue.wildcats.on_deck), axis=1)
        heli_precision = jnp.where(heli_exact, exact, jnp.where(heli_zone & airborne, zone, 0.0))
        blue_precision = jnp.concatenate((surface_precision, heli_precision), axis=1) * blue_active
        return red_precision.astype(jnp.float32), blue_precision.astype(jnp.float32)

    ##

    def initialize_heuristic_state(game):
        """Initialize from the actual deployment; do not reward pre-existing info."""
        red_precision, blue_precision = information(game)
        return {
            "RED precision": red_precision,
            "BLUE precision": blue_precision,
            "seen_nonsubs": jnp.zeros((red_precision.shape[0], n_red - n_subs), dtype=jnp.bool_),
        }

    ##

    def heads(actions, team):
        value = actions[team]
        if isinstance(value, tuple):
            return tuple(jnp.asarray(head, dtype=jnp.int32).reshape(-1) for head in value[:4])
        value = jnp.asarray(value, dtype=jnp.int32)
        return tuple(value[:, index] for index in range(4))

    ##

    def detected_red_attack(game, actions):
        group, unit, action, choice = heads(actions, "RED")
        blue, red = game.searcher, game.evader
        batch_size = game.turn.shape[0]
        contacts = jnp.concatenate((red.announced_frigates,
            red.kilo_ssks.periscope_contacts.reshape(batch_size, -1, 2), red.akula_ssns.periscope_contacts.reshape(batch_size, -1, 2),
            red.kilo_ssks.active_sensor_contacts.reshape(batch_size, -1, 2), red.akula_ssns.active_sensor_contacts.reshape(batch_size, -1, 2)), axis=1)
        surface_positions, surface_active = concatenate_units((blue.type_23_frigates, blue.wave_class_rfas, blue.merchant_vessels))
        known = positions_mask(contacts, surface_positions) & surface_active
        result = jnp.zeros((batch_size,), dtype=jnp.bool_)
        for group_id, units, cfg in ((0, red.kilo_ssks, env.Kilo_SSK_dict), (1, red.akula_ssns, env.Akula_SSN_dict)):
            positions = jnp.concatenate((units.grid_position, jnp.zeros((batch_size, 1, 2), dtype=jnp.int32)), axis=1)
            origin = positions[jnp.arange(batch_size), jnp.clip(unit, 0, positions.shape[1] - 1)]
            for action_id, name, default in ((2, "torpedo", "3x3"), (3, "cruise missile", "13x13")):
                if name not in cfg:
                    continue
                options = cfg[name]
                weapon = {**env.weapon_configs[options["weapon"]], **options}
                offsets = jnp.asarray(env._range_offsets(weapon, default))
                padded = jnp.concatenate((contacts, jnp.full((batch_size, 1, 2), -1)), axis=1)
                offset_target = origin + offsets[jnp.clip(choice, 0, offsets.shape[0] - 1)]
                contact_target = padded[jnp.arange(batch_size), jnp.clip(choice - offsets.shape[0], 0, padded.shape[1] - 1)]
                target = jnp.where((choice < offsets.shape[0])[:, None], offset_target, contact_target)
                detected = jnp.any(jnp.all(target[:, None, :] == surface_positions, axis=-1) & known, axis=1)
                result |= (group == group_id) & (action == action_id) & detected
        return result, jnp.ones((batch_size,), dtype=jnp.float32)

    ##

    def get_reward_heuristics(new_gamestate, gamestate, actions, heuristic_state):
        """Call on a legal executed transition, before any automatic reset."""
        batch_size = gamestate.turn.shape[0]
        valid = ~gamestate.done.reshape(batch_size)
        acting_blue = gamestate.turn.reshape(batch_size) == 0
        red_info, blue_info = information(new_gamestate)
        red_peak = jnp.maximum(heuristic_state["RED precision"], red_info)
        blue_peak = jnp.maximum(heuristic_state["BLUE precision"], blue_info)
        gain_blue = jnp.sum((red_peak - heuristic_state["RED precision"]) * red_values, axis=1)
        gain_red = jnp.sum((blue_peak - heuristic_state["BLUE precision"]) * blue_values, axis=1)
        group_B, _, action_B, choice_B = heads(actions, "BLUE")
        group_R, _, _, _ = heads(actions, "RED")
        # One charge per selected unit action, using the starting roster.
        cost_blue = blue_share * (
            (group_B == 0) / frigate_cap
            + (group_B == 1) / merlin_cap
            + (group_B == 2) / wildcat_cap
        )
        cost_red = red_share * ((group_R == 0) / kilo_cap + (group_R == 1) / akula_cap)
        shot_red, multiplier_red = detected_red_attack(gamestate, actions)
        previous_blue = gamestate.searcher
        current_blue = new_gamestate.searcher
        frigates = current_blue.type_23_frigates

        # Count reports from the new activation only.
        lfas_started = frigates.lfas_on & ~previous_blue.type_23_frigates.lfas_on
        lfas_contacts = jnp.all(frigates.lfas_contacts >= 0, axis=-1)
        lfas_reports = lfas_started[..., None] & lfas_contacts

        # Reclassification copies old reports. Count hits only for a search dip.
        merlins = current_blue.merlin_mk2s
        previous_dips = previous_blue.merlin_mk2s.dips_this_turn
        new_dip_slots = (
            (merlins.dips_this_turn > previous_dips)[..., None]
            & (jnp.arange(merlins.dip_contacts.shape[2]) == previous_dips[..., None])
        )
        dip_contacts = jnp.all(merlins.dip_contacts >= 0, axis=-1)
        dip_reports = new_dip_slots[..., None] & dip_contacts

        activated_lfas = acting_blue & (group_B == 0) & (action_B == 0)
        searched_with_dip = acting_blue & (group_B == 1) & (action_B == 3) & (choice_B == 0)
        # Both sensors use the same RED-unit ID space. The padding ID is n_red.
        seen = heuristic_state["seen_nonsubs"]
        red = new_gamestate.evader
        lfas_ids = jnp.where(lfas_reports, red.lfas_contacts_id, n_red)
        dip_ids = jnp.where(dip_reports, red.dip_contacts_id, n_red)
        lfas_hits = jnp.sum((lfas_ids >= 0) & (lfas_ids < n_subs), axis=(1, 2))
        dip_hits = jnp.sum((dip_ids >= 0) & (dip_ids < n_subs), axis=(1, 2, 3))

        meu = getattr(new_gamestate.searcher, meu_name)
        distance = jnp.max(jnp.abs(frigates.grid_position - meu.grid_position[:, :1]), axis=-1)
        eligible = frigates.active & meu.active[:, :1]
        if env.meu_type == "type 23 frigate":
            eligible &= jnp.arange(env.N_fr)[None, :] != 0
        closeness = jnp.maximum(1.0 - distance / escort_radius, 0.0) * eligible
        # Exactly once on BLUE's finish-turn transition; never for extra aircraft actions.
        finish_blue = acting_blue & (group_B == 4)
        escort = jnp.sum(closeness, axis=1) * escort_weight * finish_blue
        if blue_full_info:
            gain_blue = jnp.zeros_like(gain_blue)
        if red_full_info:
            gain_red = jnp.zeros_like(gain_red)

        terminal_progress = jnp.zeros((batch_size,), dtype=jnp.float32)
        if progress_bonus > 0.0:
            blue_won, _ = env._terminal_status(new_gamestate)
            lost = valid & new_gamestate.done.reshape(batch_size) & ~blue_won.reshape(batch_size)
            previous_meu = getattr(gamestate.searcher, meu_name)
            row = meu.grid_position[:, 0, 1]
            # Some environments clear the position when a piece is removed.
            row = jnp.where(row < 0, previous_meu.grid_position[:, 0, 1], row)
            remaining = jnp.min(jnp.abs(row[:, None] - goal_rows), axis=1)
            progress = jnp.clip(1.0 - remaining / max_start_distance, 0.0, 1.0)
            terminal_progress = jnp.where(lost, progress_bonus * progress, 0.0)

        components = {
            "BLUE/terminal progress": terminal_progress,
            "BLUE/detection": gain_blue,
            "BLUE/LFAS hits": lfas_hit_reward * lfas_hits * activated_lfas,
            "BLUE/dip hits": dip_hit_reward * dip_hits * searched_with_dip,
            "BLUE/exposure": -exposure_scale * gain_red,
            "BLUE/escort": escort,
            "BLUE/action cost": -cost_blue * acting_blue,
            "BLUE/detected attack": jnp.zeros_like(gain_blue),
            "RED/detection": gain_red,
            "RED/exposure": -exposure_scale * gain_blue,
            "RED/action cost": -cost_red * ~acting_blue,
            "RED/detected attack": shot_red * multiplier_red * float(config["detected attack bonus"]["RED"]) * ~acting_blue,
        }
        metrics = {name: jnp.where(valid, value, 0.0).astype(jnp.float32)[:, None] for name, value in components.items()}
        score_B = sum(
            value for name, value in metrics.items()
            if name.startswith("BLUE/")
        )
        score_R = sum(
            value for name, value in metrics.items()
            if name.startswith("RED/")
        )

        heuristic_B = score_B - score_R

        rewards = {
            "BLUE": heuristic_B,
            "RED": -heuristic_B,
        }
        next_state = {
            "seen_nonsubs": seen,
            "RED precision": jnp.where(valid[:, None], red_peak, heuristic_state["RED precision"]),
            "BLUE precision": jnp.where(valid[:, None], blue_peak, heuristic_state["BLUE precision"]),
        }
        return rewards, next_state, metrics

    ##

    return get_reward_heuristics, initialize_heuristic_state

##

def get_heuristic_weight(epoch, config):
    """Linearly reduce heuristic influence."""
    schedule = config["annealing"]
    start = schedule["start epoch"]
    end = schedule["end epoch"]

    if end <= start:
        raise ValueError("Annealing end epoch must exceed start epoch.")

    progress = min(max((epoch - start) / (end - start), 0.0), 1.0)

    return (
        schedule["initial weight"]
        + progress
        * (schedule["final weight"] - schedule["initial weight"])
    )

############################################################################################################################
