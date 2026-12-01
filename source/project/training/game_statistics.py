############################################################################################################################
## Sensor and weapon usage in new test games
############################################################################################################################
#
# Plays new games between both teams' agents of each requested checkpoint (sampling with top p) and
# records, per game, every sensor and weapon use, its outcome, kills by weapon and target,
# detections of RED (riser, SLAMEYE) and the game outcome. Output in
# <run>/<output folder>[_average]/:
#   epoch_EEEEE/summary.csv|json  one row per statistic: counts per game and rates, with 95% intervals
#   epoch_EEEEE/games.csv         one row per game: every recorded count (for your own analysis)
#   summary.csv / summary.json    all epochs together (summary.csv has an epoch column)
#   game_statistics_values.tex    \val{<method>.stats.<epoch>.<key>} macros (percentages in %)
#
# Events are recorded inside the rollout through its per-step shaping hook (weight 0, so
# rewards and play are unchanged). Every step carries exactly one decision, so a hit, kill or
# detection in a step belongs to that step's action.
#
# HOVERTAC: a Merlin attacks a contact from its own dipping sonar. INFOTAC: it attacks a
# contact another unit holds (frigate LFAS or the other Merlin's dip). Wildcats have no
# sonar, so all their attacks are INFOTAC.

import csv
import json
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import yaml

from source.project.training.learning_curve import (
    TEAMS, MatchEvaluator, _checkpoints, _resolve_runs, _terminal_reward, evaluation_settings,
    fixed_values, use_weight_average,
)

############################################################################################################################
## Per-step events
############################################################################################################################

# Uses: (key, label). Each is counted per game; the summary gives the mean number of uses per
# game (95% interval) and the mean round of the first use.
USES = (
    ("lfas", "BLUE LFAS"),
    ("mtls", "BLUE MTLS"),
    ("merlin_launch_attempt", "BLUE Merlin launch attempt"),
    ("merlin_launch", "BLUE Merlin launch (successful)"),
    ("wildcat_launch_attempt", "BLUE Wildcat launch attempt"),
    ("wildcat_launch", "BLUE Wildcat launch (successful)"),
    ("dip", "BLUE search dip"),
    ("reclass_dip", "BLUE reclassification dip"),
    ("stingray_merlin", "BLUE Stingray from Merlin"),
    ("hovertac", "BLUE Merlin HOVERTAC attack"),
    ("infotac_merlin", "BLUE Merlin INFOTAC attack"),
    ("stingray_wildcat", "BLUE Stingray from Wildcat (INFOTAC)"),
    ("periscope", "RED periscope (any submarine)"),
    ("periscope_kilo", "RED Kilo periscope"),
    ("periscope_akula", "RED Akula periscope"),
    ("active_sonar", "RED active sonar (any submarine)"),
    ("active_sonar_kilo", "RED Kilo active sonar"),
    ("active_sonar_akula", "RED Akula active sonar"),
    ("torpedo_kilo", "RED Kilo torpedo"),
    ("torpedo_akula", "RED Akula torpedo"),
    ("cruise_missile", "RED Akula cruise missile"),
    ("snort", "RED Kilo snort"),
    ("wsm", "RED WSM communications broadcast"),
    ("mast_exposure", "RED mast/snorkel exposure"),
    ("riser_detection", "BLUE riser detection (mast/snorkel)"),
    ("slameye_detection", "BLUE SLAMEYE detection (cruise missile launch)"),
    ("lfas_sub_contact", "BLUE LFAS use that detected a submarine"),
    ("dip_sub_contact", "BLUE search dip that detected a submarine"),
)
BLUE_WEAPONS = (("mtls", "MTLS"), ("hovertac", "Stingray Merlin HOVERTAC"),
                ("infotac_merlin", "Stingray Merlin INFOTAC"), ("stingray_wildcat", "Stingray Wildcat"))
RED_WEAPONS = (("torpedo_kilo", "Kilo torpedo"), ("torpedo_akula", "Akula torpedo"),
               ("cruise_missile", "Akula cruise missile"))
RED_TARGETS = (("kilo", "Kilos"), ("akula", "Akulas"), ("nonsub", "NonSubs"))
BLUE_TARGETS = (("frigate", "frigates"), ("wave", "Wave Class RFAs"), ("merchant", "merchant vessels"))

##

def make_event_recorder(env):
    """get_reward_heuristics for make_collect_rollout: zero rewards, one count per event and game."""
    N_fr, N_me = env.N_fr, env.N_me
    N_ki, N_ak, N_R = env.N_ki, env.N_ak, env.N_R
    subs = N_ki + N_ak
    lfas_contacts = N_fr * N_R  # attack contact list: frigate LFAS contacts, then each Merlin's two dips
    red_slices = {"kilo": slice(0, N_ki), "akula": slice(N_ki, subs), "nonsub": slice(subs, N_R)}
    blue_slices = {"frigate": slice(0, N_fr), "wave": slice(N_fr, N_fr + env.N_wa),
                   "merchant": slice(N_fr + env.N_wa, None)}

    def count(mask):
        return jnp.sum(mask.reshape(mask.shape[0], -1), axis=1).astype(jnp.float32)

    def unit_row(array, unit):
        """array[b, unit[b]] for a (B, N, ...) array."""
        index = jnp.clip(unit, 0, array.shape[1] - 1).reshape((-1, 1) + (1,) * (array.ndim - 2))
        return jnp.take_along_axis(array, index, axis=1)[:, 0]

    def events(new, old, actions, state):
        live = ~old.done[:, 0]
        blue_turn = live & (old.turn[:, 0] == 0)
        red_turn = live & (old.turn[:, 0] == 1)
        group_B, unit_B, action_B, choice_B = actions["BLUE"][:4]
        group_R, unit_R, action_R, choice_R = actions["RED"][:4]
        blue = lambda group, action: blue_turn & (group_B == group) & (action_B == action)
        red = lambda group, action: red_turn & (group_R == group) & (action_R == action)
        f = lambda mask: mask.astype(jnp.float32)
        e: dict[str, jax.Array] = {"round": old.round[:, 0].astype(jnp.float32)}

        ## BLUE actions
        sea_old, sea_new = old.searcher, new.searcher
        lfas, mtls = blue(0, 0), blue(0, 1)
        dip, reclass = blue(1, 3) & (choice_B == 0), blue(1, 3) & (choice_B == 1)
        merlin_attack, wildcat_attack = blue(1, 4), blue(2, 4)
        own = lfas_contacts + jnp.clip(unit_B, 0, N_me - 1) * 2 * N_R
        hovertac = merlin_attack & (choice_B >= own) & (choice_B < own + 2 * N_R)
        infotac = merlin_attack & ~hovertac
        for name, aircraft in (("merlin", "merlin_mk2s"), ("wildcat", "wildcats")):
            before, after = getattr(sea_old, aircraft), getattr(sea_new, aircraft)
            e[f"{name}_launch_attempt"] = f(blue(1 if name == "merlin" else 2, 1))
            e[f"{name}_launch"] = count(before.on_deck & ~after.on_deck & after.active)
            e[f"{name}_lost"] = count(before.active & ~after.active)
        e.update({
            "lfas": f(lfas), "mtls": f(mtls), "dip": f(dip), "reclass_dip": f(reclass),
            "stingray_merlin": f(merlin_attack), "hovertac": f(hovertac), "infotac_merlin": f(infotac),
            "stingray_wildcat": f(wildcat_attack),
        })
        # Sensor results: the acting unit's contact list right after the use.
        lfas_ids = unit_row(new.evader.lfas_contacts_id, unit_B)                      # (B, N_R)
        e["lfas_sub_contact"] = f(lfas & jnp.any(lfas_ids < subs, axis=-1))
        dips_done = unit_row(sea_new.merlin_mk2s.dips_this_turn, unit_B)
        dip_ids = unit_row(unit_row(new.evader.dip_contacts_id, unit_B), jnp.clip(dips_done - 1, 0, 1))
        e["dip_sub_contact"] = f(dip & jnp.any(dip_ids < subs, axis=-1))
        # Reclassification: the dip copies the previous dip's contacts into its slot; each
        # PossSub within one square of the Merlin may become Sub or NonSub, or stay PossSub.
        merlins_old, merlins_new = sea_old.merlin_mk2s, sea_new.merlin_mk2s
        previous = jnp.clip(unit_row(merlins_old.dips_this_turn, unit_B) - 1, 0, 1)
        previous_classes = unit_row(unit_row(merlins_old.dip_classification, unit_B), previous)  # (B, N_R)
        previous_contacts = unit_row(unit_row(merlins_old.dip_contacts, unit_B), previous)       # (B, N_R, 2)
        merlin_position = unit_row(merlins_new.grid_position, unit_B)                              # (B, 2)
        attempted = reclass[:, None] & (previous_classes == 0) & jnp.all(
            jnp.abs(previous_contacts - merlin_position[:, None, :]) <= 1, axis=-1,
        )
        new_classes = unit_row(unit_row(merlins_new.dip_classification, unit_B), jnp.clip(dips_done - 1, 0, 1))
        e["reclass_contacts"] = count(attempted)
        e["reclass_to_sub"] = count(attempted & (new_classes == 1))
        e["reclass_to_nonsub"] = count(attempted & (new_classes == 2))

        ## RED actions
        e.update({
            "periscope_kilo": f(red(0, 0)), "periscope_akula": f(red(1, 0)),
            "active_sonar_kilo": f(red(0, 1)), "active_sonar_akula": f(red(1, 1)),
            "torpedo_kilo": f(red(0, 2)), "torpedo_akula": f(red(1, 2)),
            "cruise_missile": f(red(1, 3)), "snort": f(red(0, 3)),
            "wsm": f(red_turn & (group_R == 2)),
        })
        e["periscope"] = e["periscope_kilo"] + e["periscope_akula"]
        e["active_sonar"] = e["active_sonar_kilo"] + e["active_sonar_akula"]
        eva_old, eva_new = old.evader, new.evader
        # Sensor results: the acting submarine's contact list right after the use (each use overwrites it).
        for sensor, field in (("periscope", "periscope_contacts"), ("active_sonar", "active_sensor_contacts")):
            found = jnp.zeros(live.shape, dtype=jnp.bool_)
            for group, units_name in ((0, "kilo_ssks"), (1, "akula_ssns")):
                contacts = unit_row(getattr(getattr(eva_new, units_name), field), unit_R)          # (B, N_blue, 2)
                found |= red(group, 0 if sensor == "periscope" else 1) & jnp.any(jnp.all(contacts >= 0, axis=-1), axis=-1)
            e[f"{sensor}_found"] = f(found)
        meu_class = 1 if env.meu_type == "wave class rfa" else 0  # periscope classes: 0 frigate, 1 Wave Class, 2 merchant
        found_meu = jnp.zeros(live.shape, dtype=jnp.bool_)
        for group, units_name in ((0, "kilo_ssks"), (1, "akula_ssns")):
            classes = unit_row(getattr(eva_new, units_name).periscope_classification, unit_R)       # (B, N_blue)
            found_meu |= red(group, 0) & jnp.any(classes == meu_class, axis=-1)
        e["periscope_found_meu"] = f(found_meu)
        e["mast_exposure"] = (
            count(~eva_old.kilo_ssks.mast_exposed & eva_new.kilo_ssks.mast_exposed)
            + count(~eva_old.akula_ssns.mast_exposed & eva_new.akula_ssns.mast_exposed)
        )
        # One decision per step: at most one exposure or launch, so one detection event.
        e["riser_detection"] = f(count(sea_new.rise_contact_detectors) > count(sea_old.rise_contact_detectors))
        e["slameye_detection"] = f(
            count(sea_new.slameye_contact_detectors) > count(sea_old.slameye_contact_detectors)
        )

        ## Hits (health lost) and kills, attributed to the step's weapon
        def units(team_state, names):
            parts = [getattr(team_state, name) for name in names]
            return (jnp.concatenate([p.health for p in parts], axis=1),
                    jnp.concatenate([p.active for p in parts], axis=1))
        red_names = ("kilo_ssks", "akula_ssns", "nonsubs")
        blue_names = ("type_23_frigates", "wave_class_rfas", "merchant_vessels")
        (red_hp0, red_on0), (red_hp1, red_on1) = units(eva_old, red_names), units(eva_new, red_names)
        (blue_hp0, blue_on0), (blue_hp1, blue_on1) = units(sea_old, blue_names), units(sea_new, blue_names)
        red_hit, red_kill = red_hp1 < red_hp0, red_on0 & ~red_on1
        blue_hit, blue_kill = blue_hp1 < blue_hp0, blue_on0 & ~blue_on1
        for weapons, targets, slices, hit, kill in (
            (BLUE_WEAPONS, RED_TARGETS, red_slices, red_hit, red_kill),
            (RED_WEAPONS, BLUE_TARGETS, blue_slices, blue_hit, blue_kill),
        ):
            for target, _ in targets:
                e[f"kills.any.{target}"] = count(kill[:, slices[target]])
                for weapon, _ in weapons:
                    e[f"hits.{weapon}.{target}"] = e[weapon] * count(hit[:, slices[target]])
                    e[f"kills.{weapon}.{target}"] = e[weapon] * count(kill[:, slices[target]])
        blue_fire = mtls | merlin_attack | wildcat_attack
        red_fire = red(0, 2) | red(1, 2) | red(1, 3)
        e["check.unattributed_red_damage"] = f(~blue_fire) * count(red_hit)
        e["check.unattributed_blue_damage"] = f(~red_fire) * count(blue_hit)

        ## Outcome, at the step that ends the game
        completed = new.done[:, 0] & live
        blue_won, unreachable = env._terminal_status(new)
        meu = sea_new.wave_class_rfas if env.meu_type == "wave class rfa" else sea_new.type_23_frigates
        subs_alive = jnp.any(eva_new.kilo_ssks.active, axis=1) | jnp.any(eva_new.akula_ssns.active, axis=1)
        e.update({
            "game.completed": f(completed),
            "game.blue_won": f(completed & blue_won[:, 0]),
            "game.blue_won_all_subs_sunk": f(completed & blue_won[:, 0] & ~subs_alive),
            "game.meu_eliminated": f(completed & ~blue_won[:, 0] & ~meu.active[:, 0]),
            "game.goal_out_of_time": f(completed & ~blue_won[:, 0] & meu.active[:, 0] & unreachable[:, 0]),
            "game.rounds": f(completed) * new.round[:, 0].astype(jnp.float32),
        })
        zero = jnp.zeros(live.shape, dtype=jnp.float32)
        return {"BLUE": zero, "RED": zero}, state, e

    return events

############################################################################################################################
## Games
############################################################################################################################

GameTotals = tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]

def make_player(setup: Mapping[str, Any], settings: Mapping[str, Any]) -> Callable[[Any, jax.Array], GameTotals]:
    """play(states, key): per-game totals {event: (games,)}, first-use rounds {event: (games,)}
    (nan = never) and completed flags. The collector is built (and compiled) once for all calls."""
    from jax.experimental import checkify
    from source.project.methods.ppo_baseline.rollout_adapter import make_ppo_rollout_callbacks
    from source.project.training.rollout import make_collect_rollout

    env = setup["env"]
    callbacks = make_ppo_rollout_callbacks(env, setup["get_obs_B"], setup["get_obs_R"], top_p=settings["top p"])
    collect = make_collect_rollout(
        env=env,
        infer_sample_act_B=callbacks["infer_sample_act_B"], infer_sample_act_R=callbacks["infer_sample_act_R"],
        infer_sample_dep_B=setup["infer_sample_dep_B"], infer_sample_dep_R=setup["infer_sample_dep_R"],
        get_reward=_terminal_reward(env), gamma=1.0,
        get_reward_heuristics=make_event_recorder(env), initialize_heuristic_state=lambda game: {},
    )
    reset = jax.jit(checkify.checkify(env.reset))
    games, batch_size = settings["games"], min(settings["batch size"], settings["games"])

    def play(states: Any, key: jax.Array) -> GameTotals:
        return _play(setup, states, settings, key, collect, reset, games, batch_size)

    return play

##

def _play(setup, states, settings, key, collect, reset, games: int, batch_size: int) -> GameTotals:
    totals: dict[str, list[np.ndarray]] = {}
    firsts: dict[str, list[np.ndarray]] = {}
    completed_all = []
    for index, first in enumerate(range(0, games, batch_size)):
        take = min(batch_size, games - first)
        rng_env, rng_infer = jax.random.split(jax.random.fold_in(key, index))
        sea, trace_B, rng_infer = setup["infer_sample_dep_B"](states["deploy"]["BLUE"], rng_infer, batch_size)
        eva, trace_R, rng_infer = setup["infer_sample_dep_R"](states["deploy"]["RED"], rng_infer, batch_size)
        error, game = reset(sea, eva)
        error.throw()
        carry = {
            "gamestate": game,
            "history_B": setup["get_dummy_hist_B"](batch_size), "history_R": setup["get_dummy_hist_R"](batch_size),
            "rng_env": rng_env, "rng_infer": rng_infer,
            "episode_start": jnp.ones((batch_size,), dtype=jnp.bool_),
            "episode_id": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_length": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discounted_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discount": jnp.ones((batch_size,), dtype=jnp.float32),
            "deployment_B": trace_B, "deployment_R": trace_R,
        }
        batch_totals: dict[str, np.ndarray] = {}
        batch_firsts: dict[str, np.ndarray] = {}
        completed = np.zeros(batch_size, dtype=np.bool_)
        steps = 0
        while not completed[:take].all() and steps < settings["max steps"]:
            count = min(settings["chunk steps"], settings["max steps"] - steps)
            error, result = collect(states["action"], states["deploy"], carry, num_steps=count)
            error.throw()
            carry, trajectories, _ = result
            host = jax.device_get({
                "events": trajectories["heuristic_components"],
                "episode_id": trajectories["action"]["BLUE"]["episode_id"],
                "done": trajectories["action"]["BLUE"]["done"],
            })
            first_game = np.asarray(host["episode_id"]) == 0                                  # (T, B)
            rounds = np.asarray(host["events"]["round"])
            for name, values in host["events"].items():
                values = np.where(first_game, np.asarray(values, dtype=np.float64), 0.0)
                batch_totals[name] = batch_totals.get(name, 0.0) + values.sum(axis=0)
                used = values > 0
                step_first = np.where(used.any(axis=0), np.where(used, rounds, np.inf).min(axis=0), np.inf)
                batch_firsts[name] = np.minimum(batch_firsts.get(name, np.full(batch_size, np.inf)), step_first)
            completed |= np.any(np.asarray(host["done"], dtype=np.bool_) & first_game, axis=0)
            steps += count
        for name, values in batch_totals.items():
            totals.setdefault(name, []).append(values[:take])
            firsts.setdefault(name, []).append(batch_firsts[name][:take])
        completed_all.append(completed[:take])
        print(f"  games {first + take}/{games} played", flush=True)
    return (
        {name: np.concatenate(parts) for name, parts in totals.items()},
        {name: np.where(np.isinf(v := np.concatenate(parts)), np.nan, v) for name, parts in firsts.items()},
        np.concatenate(completed_all),
    )

############################################################################################################################
## Summary
############################################################################################################################

def _wilson(successes: float, trials: int) -> tuple[float | None, float | None]:
    if trials <= 0:
        return None, None
    z = 1.959963984540054
    rate = successes / trials
    divisor = 1 + z * z / trials
    centre = (rate + z * z / (2 * trials)) / divisor
    radius = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / divisor
    return max(0.0, centre - radius), min(1.0, centre + radius)

##

def summarize(totals, firsts, env) -> list[dict[str, Any]]:
    """Rows {key, section, label, value, unit, ci_low, ci_high, numerator, denominator}."""
    games = len(totals["game.completed"])
    rows: list[dict[str, Any]] = []

    def add(section, key, label, value, unit, ci=(None, None), numerator=None, denominator=None):
        rows.append({"section": section, "key": key, "label": label,
                     "value": None if value is None or (isinstance(value, float) and math.isnan(value)) else value,
                     "unit": unit, "ci_low": ci[0], "ci_high": ci[1],
                     "numerator": numerator, "denominator": denominator})

    def share_of_games(section, key, label, mask):
        hits = int(np.sum(mask))
        low, high = _wilson(hits, games)
        add(section, key, label, 100 * hits / games, "% of games",
            (None if low is None else 100 * low, None if high is None else 100 * high), hits, games)

    def per_game(section, key, label, values):
        """Mean count per game with a normal-approximation 95% interval."""
        values = np.asarray(values, dtype=np.float64)
        mean = float(np.mean(values))
        radius = 1.959963984540054 * float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else 0.0
        add(section, key, label, mean, "per game", (max(0.0, mean - radius), mean + radius),
            float(np.sum(values)), len(values))

    def ratio(section, key, label, numerator, denominator, unit="%"):
        numerator, denominator = float(np.sum(numerator)), float(np.sum(denominator))
        value = (100 if unit == "%" else 1) * numerator / denominator if denominator else None
        low, high = _wilson(numerator, int(denominator)) if unit == "%" and denominator else (None, None)
        add(section, key, label, value, unit,
            (None if low is None else 100 * low, None if high is None else 100 * high), numerator, denominator)

    ## Outcome
    section = "Outcome"
    share_of_games(section, "game.blue_win", "BLUE wins", totals["game.blue_won"] > 0)
    share_of_games(section, "game.blue_win_all_subs_sunk", "BLUE wins with both submarines sunk",
                   totals["game.blue_won_all_subs_sunk"] > 0)
    share_of_games(section, "game.meu_eliminated", "BLUE loses: MEU eliminated", totals["game.meu_eliminated"] > 0)
    share_of_games(section, "game.goal_out_of_time", "BLUE loses: goal out of time", totals["game.goal_out_of_time"] > 0)
    per_game(section, "game.rounds", "Rounds per game", totals["game.rounds"])

    ## Uses
    for key, label in USES:
        section = "BLUE sensors and weapons" if label.startswith("BLUE") else "RED sensors and weapons"
        if key in ("mast_exposure", "riser_detection", "slameye_detection", "lfas_sub_contact", "dip_sub_contact"):
            section = "Detections"
        per_game(section, f"{key}.per_game", f"{label}: per game", totals[key])
        add(section, f"{key}.first_round", f"{label}: round of first use (games with a use)",
            float(np.nanmean(firsts[key])) if np.any(np.isfinite(firsts[key])) else None, "mean")

    ## Rates
    section = "Rates"
    ratio(section, "rate.merlin_launch_success", "Merlin launch success", totals["merlin_launch"],
          totals["merlin_launch_attempt"])
    ratio(section, "rate.wildcat_launch_success", "Wildcat launch success", totals["wildcat_launch"],
          totals["wildcat_launch_attempt"])
    ratio(section, "rate.hovertac_share", "HOVERTAC share of Merlin attacks", totals["hovertac"],
          totals["stingray_merlin"])
    ratio(section, "rate.lfas_sub_contact", "LFAS uses that detected a submarine", totals["lfas_sub_contact"],
          totals["lfas"])
    ratio(section, "rate.dip_sub_contact", "Search dips that detected a submarine", totals["dip_sub_contact"],
          totals["dip"])
    ratio(section, "rate.riser_detection", "Riser detections per mast/snorkel exposure", totals["riser_detection"],
          totals["mast_exposure"])
    ratio(section, "rate.slameye_detection", "SLAMEYE detections per cruise missile launch",
          totals["slameye_detection"], totals["cruise_missile"])

    ## Reclassification dips
    section = "Reclassification dips"
    per_game(section, "reclass_contacts.per_game", "PossSub contacts in reach of a reclassification dip, per game",
             totals["reclass_contacts"])
    per_game(section, "reclass_to_sub.per_game", "Contacts reclassified as Sub, per game", totals["reclass_to_sub"])
    per_game(section, "reclass_to_nonsub.per_game", "Contacts reclassified as NonSub, per game",
             totals["reclass_to_nonsub"])
    per_game(section, "reclass_unresolved.per_game", "Contacts still PossSub after the dip, per game",
             totals["reclass_contacts"] - totals["reclass_to_sub"] - totals["reclass_to_nonsub"])
    ratio(section, "rate.reclass_resolved", "Contacts resolved (Sub or NonSub) per contact in reach",
          totals["reclass_to_sub"] + totals["reclass_to_nonsub"], totals["reclass_contacts"])
    ratio(section, "rate.reclass_sub_share", "Sub share of resolved contacts", totals["reclass_to_sub"],
          totals["reclass_to_sub"] + totals["reclass_to_nonsub"])

    ## RED sensor results
    section = "RED sensor results"
    share_of_games(section, "periscope_found.games", "Games where the periscope found a BLUE ship",
                   totals["periscope_found"] > 0)
    share_of_games(section, "periscope_found_meu.games", "Games where the periscope found the MEU (Wave Class RFA)",
                   totals["periscope_found_meu"] > 0)
    share_of_games(section, "active_sonar_found.games", "Games where active sonar found a BLUE ship",
                   totals["active_sonar_found"] > 0)
    ratio(section, "rate.periscope_found", "Periscope uses that found a BLUE ship", totals["periscope_found"],
          totals["periscope"])
    ratio(section, "rate.active_sonar_found", "Active sonar uses that found a BLUE ship", totals["active_sonar_found"],
          totals["active_sonar"])

    ## Hits and kills by weapon
    for weapons, targets, side in ((BLUE_WEAPONS, RED_TARGETS, "BLUE"), (RED_WEAPONS, BLUE_TARGETS, "RED")):
        section = f"{side} weapon effect"
        for weapon, label in weapons:
            hits = sum(totals[f"hits.{weapon}.{target}"] for target, _ in targets)
            ratio(section, f"rate.hit.{weapon}", f"{label}: shots that damaged a unit", hits, totals[weapon])
            for target, target_label in targets:
                per_game(section, f"kills.{weapon}.{target}", f"{label}: {target_label} sunk per game",
                         totals[f"kills.{weapon}.{target}"])

    ## Kills and losses
    section = "Kills and losses"
    for target, label, count in (("kilo", "Kilo", env.N_ki), ("akula", "Akula", env.N_ak)):
        kills = totals[f"kills.any.{target}"]
        ratio(section, f"kill.{target}.probability", f"P({label} sunk), per {label}", kills,
              np.full_like(kills, count))
    for target, label, plural, count in (("nonsub", "NonSub", "NonSubs", env.N_no),
                                         ("frigate", "frigate", "frigates", env.N_fr),
                                         ("wave", "Wave Class RFA", "Wave Class RFAs", env.N_wa),
                                         ("merchant", "merchant vessel", "merchant vessels", env.N_mv)):
        kills = totals[f"kills.any.{target}"]
        per_game(section, f"kill.{target}.per_game", f"{plural} sunk per game (of {count})", kills)
    for name, label in (("merlin_lost", "Merlins lost (fuel or host ship) per game"),
                        ("wildcat_lost", "Wildcats lost (fuel or host ship) per game")):
        per_game(section, f"{name}.per_game", label, totals[name])
    return rows

############################################################################################################################
## Run
############################################################################################################################

def _print_rows(rows: list[dict[str, Any]]) -> None:
    section = None
    for row in rows:
        if row["section"] != section:
            section = row["section"]
            print(f"\n{section}", flush=True)
        value = row["value"]
        percent = row["unit"].startswith("%")
        text = "n/a" if value is None else (f"{value:.1f}%" if percent else f"{value:.3g}")
        interval = "" if row["ci_low"] is None else (
            f"  [{row['ci_low']:.1f}, {row['ci_high']:.1f}]" if percent
            else f"  [{row['ci_low']:.3g}, {row['ci_high']:.3g}]"
        )
        counts = (f"  ({row['numerator']:g}/{row['denominator']:g})"
                  if row["numerator"] is not None and row["unit"] == "%" else "")
        print(f"  {row['label']:<68} {text:>8}{interval}{counts}", flush=True)

##

def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

##

def _requested_epochs(config: Mapping[str, Any], available: Mapping[int, Path]) -> list[int]:
    """config "epochs": a list of checkpoint epochs, or "latest" (the newest checkpoint)."""
    requested = config.get("epochs", "latest")
    if isinstance(requested, str):
        if requested.lower() != "latest":
            raise ValueError('epochs must be a list of checkpoint epochs or "latest".')
        return [max(available)]
    epochs = sorted({int(epoch) for epoch in ([requested] if isinstance(requested, int) else requested)})
    missing = [epoch for epoch in epochs if epoch not in available]
    if not epochs or missing:
        raise FileNotFoundError(
            f"No checkpoint for epochs {missing or '(none requested)'} "
            f"(saved: {sorted(available)[:3]} ... {sorted(available)[-3:]})."
        )
    return epochs

##

def game_statistics(config: Mapping[str, Any]) -> Path:
    """Play new games between the agents of each requested checkpoint epoch; returns the output folder.

    Output in <run>/<output folder>[_average]/: epoch_EEEEE/ (summary.csv, summary.json, games.csv)
    for every epoch, and over all epochs summary.csv (with an epoch column) and
    game_statistics_values.tex (keys stats.<epoch>.<statistic>). An epoch whose summary.json
    has the same settings is not played again.
    """
    from source.project.training.paper_values import method_tag, write_values_tex

    root = Path(__file__).resolve().parents[3]
    folders = _resolve_runs(config.get("run"), root, config.get("method"))
    run_dir = folders[0]
    run_config = yaml.safe_load((run_dir / "run_config.yml").read_text(encoding="utf-8"))
    available = _checkpoints(folders)
    if not available:
        raise FileNotFoundError(f"No checkpoints in {[str(folder) for folder in folders]}.")
    epochs = _requested_epochs(config, available)
    average = use_weight_average(config, run_config)
    settings: dict[str, Any] = {**evaluation_settings(config, run_config), "weights": "average" if average else "current"}
    if average:
        # The average starts from the current weights at the first update, so epoch 0 has no file of its own.
        missing = [epoch for epoch in epochs
                   if epoch > 0 and not (available[epoch].parent / "ema_agents.msgpack").is_file()]
        if missing:
            raise FileNotFoundError(
                f"No ema_agents.msgpack next to the checkpoints of epochs {missing}: the run did not save "
                'weight averages there. Set "weights": "current".'
            )
    output = folders[-1] / f"{config.get('output folder', 'game_statistics')}{'_average' if average else ''}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"Game statistics for {run_dir}, epochs {epochs} ({settings['weights']} weights): "
          f"{settings['games']} games each, top p {settings['top p']}, seed {settings['seed']}", flush=True)

    evaluator: MatchEvaluator | None = None
    play: Callable[[Any, jax.Array], GameTotals] | None = None
    # The same game key for every epoch, so epochs differ by their agents only.
    key = jax.random.fold_in(jax.random.PRNGKey(settings["seed"]), 0x5354)
    results: dict[int, dict[str, Any]] = {}
    for epoch in epochs:
        folder = output / f"epoch_{epoch:05}"
        saved = folder / "summary.json"
        if saved.is_file():
            previous = json.loads(saved.read_text(encoding="utf-8"))
            if previous.get("settings") == settings:
                print(f"\nEpoch {epoch}: already played with these settings ({saved}).", flush=True)
                results[epoch] = previous
                continue
            print(f"\nEpoch {epoch}: {saved} has other settings; playing it again.", flush=True)
        if evaluator is None or play is None:
            evaluator = MatchEvaluator(run_dir, run_config, settings)
            play = make_player(evaluator.setup, settings)
        print(f"\nEpoch {epoch}: playing {settings['games']} games", flush=True)
        averaged = average and (available[epoch].parent / "ema_agents.msgpack").is_file()
        agents = evaluator.checkpoint_agents(available[epoch], epoch=None if averaged else epoch, average=averaged)
        states = {kind: {
            team: evaluator.templates[kind][team].replace(
                params=jax.device_put(agents[kind][team]), opt_state=(), step=jnp.asarray(0, dtype=jnp.int32),
            ) for team in TEAMS
        } for kind in ("action", "deploy")}
        totals, firsts, completed = play(states, key)
        unfinished = int((~completed).sum())
        if not completed.any():
            raise RuntimeError(f"Epoch {epoch}: no game finished; nothing to summarize.")
        if unfinished:
            print(f"WARNING: {unfinished} of {len(completed)} games did not finish within {settings['max steps']} "
                  "decisions; they are left out of every statistic (raise \"max steps\").", flush=True)
        finished = {name: values[completed] for name, values in totals.items()}
        finished_firsts = {name: values[completed] for name, values in firsts.items()}
        for name in ("check.unattributed_red_damage", "check.unattributed_blue_damage"):
            if np.sum(finished[name]):
                print(f"WARNING: {name} = {np.sum(finished[name]):g}: damage in steps without a weapon of the "
                      "other team; the weapon attribution may be off.", flush=True)
        rows = summarize(finished, finished_firsts, evaluator.setup["env"])
        print(f"\nEpoch {epoch}", flush=True)
        _print_rows(rows)

        folder.mkdir(parents=True, exist_ok=True)
        _write_rows_csv(folder / "summary.csv", rows)
        names = sorted(name for name in totals if name != "round")
        with (folder / "games.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["game", "finished", *names, *[f"first_round.{name}" for name, _ in USES]])
            for game in range(len(completed)):
                writer.writerow([game, int(completed[game]), *[f"{totals[name][game]:g}" for name in names],
                                 *["" if np.isnan(firsts[name][game]) else f"{firsts[name][game]:g}"
                                   for name, _ in USES]])
        results[epoch] = {
            "settings": settings, "epoch": epoch, "run": [str(path) for path in folders],
            "finished_games": int(completed.sum()), "unfinished_games": unfinished, "rows": rows,
        }
        saved.write_text(json.dumps(results[epoch], indent=2) + "\n", encoding="utf-8")

    ## Over all epochs
    combined = [{"epoch": epoch, **row} for epoch in epochs for row in results[epoch]["rows"]]
    _write_rows_csv(output / "summary.csv", combined)
    (output / "summary.json").write_text(json.dumps({
        "settings": settings, "run": [str(path) for path in folders], "epochs": epochs,
        "results": {str(epoch): results[epoch] for epoch in epochs},
    }, indent=2) + "\n", encoding="utf-8")
    values = fixed_values("stats", run_dir, run_config)
    values.update({f"stats.settings.{name}": value for name, value in settings.items()})
    values.update({f"stats.epochs.{index}": epoch for index, epoch in enumerate(epochs)})
    for epoch in epochs:
        values[f"stats.{epoch}.finished_games"] = results[epoch]["finished_games"]
        values[f"stats.{epoch}.unfinished_games"] = results[epoch]["unfinished_games"]
        for row in results[epoch]["rows"]:
            values[f"stats.{epoch}.{row['key']}"] = row["value"]
            if row["ci_low"] is not None:
                values[f"stats.{epoch}.{row['key']}.ci_low"] = row["ci_low"]
                values[f"stats.{epoch}.{row['key']}.ci_high"] = row["ci_high"]
    write_values_tex(output / "game_statistics_values.tex", values, method=method_tag(run_config), header=(
        f"Game statistics of {run_dir}, epochs {epochs} ({settings['weights']} weights), "
        f"{settings['games']} games per epoch, top p {settings['top p']}\n"
        "stats.<epoch>.<use>.per_game: mean uses per game (.ci_low/.ci_high: 95% interval); .first_round: mean\n"
        "round of the first use; stats.<epoch>.rate.*: % of the denominator in summary.csv; stats.<epoch>.kill.*."
    ))
    print(f"\nWrote {output / 'summary.csv'}, summary.json and game_statistics_values.tex "
          f"(per epoch: {output}/epoch_EEEEE/)", flush=True)
    return output

############################################################################################################################
