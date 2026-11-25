#########################################################################################################################
## Action availability for the debug interface
## Environment checkify checks remain authoritative when an action is submitted.
#########################################################################################################################

from typing import Any

JsonObject = dict[str, Any]

##

def action_availability(env: Any, state: JsonObject, unit: JsonObject,
                        targets: JsonObject) -> dict[str, JsonObject]:
    """Use own-unit state and known contacts only; never inspect hidden target health."""

    group, fields = unit["group"], unit["fields"]
    side = "BLUE" if state["turn"][0][0] == 0 else "RED"
    statuses: dict[str, JsonObject] = {}
    ready = unit["active"] and unit["side"] == side and not state["done"][0][0]

    ##

    def add(code: int, condition: bool, reason: str, choices: list[int] | None = None) -> None:
        values = [0] if choices is None else choices
        enabled = bool(ready and condition and values)
        statuses[str(code)] = {
            "enabled": enabled, "choices": values if enabled else [],
            "reason": "" if enabled else (
                "Game over" if state["done"][0][0] else
                "Unit inactive" if not unit["active"] else
                "Not this team's turn" if unit["side"] != side else reason
            )
        }

    ##

    attack_choices = [int(t["choice"]) for t in targets.get("attack", []) if t["in_range"]]
    if group == "fr":
        add(0, fields["lfas_ready"] and not fields["lfas_on"],
            "Requires LFAS activation speed and LFAS not already used")
        capacity = len(state["evader"]["mtls_targets"][0])
        shots = sum(v != env.N_R for v in state["evader"]["mtls_targets"][0])
        add(1, fields["mtls_turn_ammo"] > 0 and shots < capacity,
            "Requires an MTLS shot remaining and a known target in the 3×3 area", attack_choices)
        return statuses

    if group in ("me", "wi"):
        cfg = env.Merlin_Mk2_dict if group == "me" else env.Wildcat_dict
        available = all(fields[name] == 0 for name in ("afbf_time_left", "resupply_time_left", "etbol"))
        service_reason = ("AF/BF service in progress" if fields["afbf_time_left"] else
                          "Resupply in progress" if fields["resupply_time_left"] else
                          "Failed-launch delay in progress" if fields["etbol"] else "")
        airborne = available and not fields["on_deck"] and fields["running_status"] and fields["endurance"] > 0
        air_reason = service_reason or "Requires an airborne helicopter with fuel remaining"
        ship_units = []
        for key in ("type_23_frigates", "wave_class_rfas"):
            ships = state["searcher"][key]
            ship_units.extend(zip(ships["active"][0], ships["grid_position"][0]))
        host = fields["host_ship"]
        host_valid = 0 <= host < len(ship_units) and bool(ship_units[host][0])
        if group == "wi":
            host_valid = host_valid and host < env.N_fr
        loaded = int(fields["remaining_stingrays"])
        loads = list(range(min(loaded, cfg["maximum ammunition load"]) + 1))
        add(0, available and fields["on_deck"] and not fields["has_flown"],
            service_reason or "Requires a helicopter on deck before its first flight")
        launch = (available and fields["on_deck"] and host_valid
                  and not fields["launched_this_turn"]
                  and (fields["has_flown"] or fields["deck_alert_time_left"] > 0)
                  and fields["endurance"] > 0)
        launch_reason = (service_reason or
                         "Launch already attempted this round" if available and fields["launched_this_turn"] else
                         service_reason or "Requires an active host, deck-alert readiness and fuel")
        add(1, launch, launch_reason, loads)

        moves = []
        for dx in range(-7, 8):
            for dy in range(-7, 8):
                cost = max(abs(dx), abs(dy))
                x, y = unit["position"][0] + dx, unit["position"][1] + dy
                if 0 < cost <= fields["turn_budget"] and 0 <= x < env.width and 0 <= y < env.height:
                    moves.append((dx + 7) * 15 + dy + 7)
        add(2, airborne, air_reason if not airborne else "Movement budget exhausted", moves)

        if group == "me":
            dips = int(fields["dips_this_turn"])
            slot = dips - 1 if dips else 0
            slot = min(max(slot, 0), 1)
            reclass = dips > 0 and any(
                cls == 0 and min(p) >= 0
                and max(abs(p[0] - unit["position"][0]), abs(p[1] - unit["position"][1])) <= 1
                for p, cls in zip(fields["dip_contacts"][slot], fields["dip_classification"][slot])
            )
            choices = [0, 1] if reclass else [0]
            dip_ok = airborne and fields["turn_budget"] >= cfg["sonar"]["dip cost"] and dips < 2
            add(3, dip_ok, air_reason if not airborne else "Requires three budget steps and a dip slot remaining", choices)

        add(4, airborne and fields["turn_budget"] >= 1,
            air_reason if not airborne else "Movement budget exhausted")
        shots = sum(v != env.N_R for v in state["evader"]["heli_targets"][0])
        remaining_slot = shots < len(state["evader"]["heli_targets"][0])
        can_shoot = (airborne and loaded > 0 and remaining_slot
                     and fields["stingrays_fired_this_turn"] < cfg["maximum ammunition load"])
        add(5, can_shoot, air_reason if not airborne else
            "Requires ammunition, a shot allowance and a known target in range", attack_choices)

        recovery = []
        max_host = env.N_fr if group == "wi" else len(ship_units)
        for index, (active, position) in enumerate(ship_units[:max_host]):
            host_cfg = env.Type_23_Frigate_dict if index < env.N_fr else env.Wave_Class_RFA_dict
            allowed = host_cfg["host"]["merlin" if group == "me" else "wildcat"]
            occupied = any(
                live and on_deck and host_id == index
                for key in ("merlin_mk2s", "wildcats")
                for live, on_deck, host_id in zip(state["searcher"][key]["active"][0],
                                                 state["searcher"][key]["on_deck"][0],
                                                 state["searcher"][key]["host_ship"][0])
            )
            if active and allowed and not occupied and position == unit["position"]:
                recovery.append(index)
        add(6, airborne and not fields["recovered_this_turn"],
            air_reason if not airborne else "Requires an empty eligible deck in the same square and no prior recovery this round", recovery)
        add(7, available and fields["on_deck"] and fields["has_flown"] and host_valid,
            service_reason or "Requires a recovered helicopter on an active host")
        return statuses

    if group in ("ki", "ak"):
        cfg = env.Kilo_SSK_dict if group == "ki" else env.Akula_SSN_dict
        add(0, fields["depth"] == 0 and cfg["periscope sensor"]["available"] and not fields["periscope_used"],
            "Requires shallow depth and an unused periscope search")
        add(1, cfg["active sonar sensor"]["available"] and not fields["active_sonar_used"],
            "Active sonar unavailable or already used this round")
        weapon = env.weapon_configs[cfg["torpedo"]["weapon"]]
        add(2, fields["torpedoes_remaining"] > 0 and fields["torpedoes_turn_ammo"] > 0
            and (fields["depth"] == 0 or weapon["can fire from deep"]),
            "Requires torpedo ammunition, a shot allowance and permitted depth", attack_choices)
        if group == "ki":
            add(3, fields["depth"] == 0 and not fields["snorting"], "Requires shallow depth and not already snorting")
        else:
            weapon = env.weapon_configs[cfg["cruise missile"]["weapon"]]
            choices = [int(t["choice"]) for t in targets.get("missile", []) if t["in_range"]]
            add(3, fields["cruise_missiles_remaining"] > 0 and fields["cruise_missiles_turn_ammo"] > 0
                and (fields["depth"] == 0 or weapon["can fire from deep"]),
                "Requires missile ammunition, a launch allowance and permitted depth", choices)
    return statuses
