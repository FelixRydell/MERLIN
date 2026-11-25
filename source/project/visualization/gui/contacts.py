
#########################################################################################################################
## Public sensor contacts and their observation provenance
## Keys beginning with '_' are private controller bookkeeping and never serialized to a team.
#########################################################################################################################

import hashlib
from copy import deepcopy
from typing import Any

JsonObject = dict[str, Any]
CLASSIFICATIONS = {0: "possub", 1: "Sub", 2: "NonSub"}

##

def public_contact(record: JsonObject) -> JsonObject:
    return {key: deepcopy(value) for key, value in record.items() if not key.startswith("_")}

##

def contact_slots(state: JsonObject, n_ki: int) -> list[JsonObject]:
    s, r = state["searcher"], state["evader"]
    result: list[JsonObject] = []

    def add(sensor: str, source: str, unit: int, dip: int, positions: Any, ids: Any,
            classifications: Any, observer: str, owner: str) -> None:
        for slot, (p, entity, classification) in enumerate(zip(positions, ids, classifications)):
            if min(p) < 0:
                continue
            result.append({"_key": f"{sensor}:{unit}:{dip}:{slot}", "_entity": int(entity),
                           "_unit": unit, "_dip": dip, "observer": observer, "side": owner,
                           "sensor": sensor, "source": source, "slot": slot, "dip": dip + 1 if sensor == "Dip" else None,
                           "position": list(p), "classification": classification})

    ##

    for unit, positions in enumerate(s["type_23_frigates"]["lfas_contacts"][0]):
        add("LFAS", f"Frigate {unit + 1}", unit, 0, positions, r["lfas_contacts_id"][0][unit],
            ["possub"] * len(positions), "BLUE", "RED")
    for unit, dips in enumerate(s["merlin_mk2s"]["dip_contacts"][0]):
        for dip, positions in enumerate(dips):
            classes = [CLASSIFICATIONS.get(c, "unused") for c in s["merlin_mk2s"]["dip_classification"][0][unit][dip]]
            add("Dip", f"Merlin {unit + 1}", unit, dip, positions, r["dip_contacts_id"][0][unit][dip], classes, "BLUE", "RED")
    for group, label, start in (("kilo_ssks", "Kilo", 0), ("akula_ssns", "Akula", n_ki)):
        for unit, positions in enumerate(r[group]["periscope_contacts"][0]):
            classes = [{0: "Frigate", 1: "Wave Class", 2: "Merchant"}.get(c, "Surface vessel")
                       for c in r[group]["periscope_classification"][0][unit]]
            add("Periscope", f"{label} {unit + 1}", start + unit, 0, positions,
                s["periscope_contacts_id"][0][start + unit], classes, "RED", "BLUE")
        for unit, positions in enumerate(r[group]["active_sensor_contacts"][0]):
            add("Active sonar", f"{label} {unit + 1}", start + unit, 0, positions,
                s["active_sensor_contacts_id"][0][start + unit], ["Surface vessel"] * len(positions), "RED", "BLUE")
    for sensor, field, id_field in (("Mast", "rise_contacts", "rise_contacts_id"),
                                     ("SLAMEYE", "slameye_contacts", "slameye_contacts_id")):
        positions = s[field][0]
        detector_field = "rise_contact_detectors" if sensor == "Mast" else "slameye_contact_detectors"
        flags = s[detector_field][0]
        n_me = len(s["merlin_mk2s"]["active"][0])
        aircraft_names = ([f"Merlin {i + 1}" for i in range(n_me)]
                          + [f"Wildcat {i + 1}" for i in range(len(s["wildcats"]["active"][0]))])
        for slot, position in enumerate(positions):
            if min(position) < 0:
                continue
            detectors = [name for name, succeeded in zip(aircraft_names, flags[slot]) if succeeded]
            add(sensor, ", ".join(detectors), 0, 0, [position], [r[id_field][0][slot]], ["Sub"], "BLUE", "RED")
            result[-1].update(_key=f"{sensor}:0:0:{slot}", slot=slot, detectors=detectors)
    result.extend(announcement_slots(state))
    return result

##

def announcement_slots(state: JsonObject) -> list[JsonObject]:
    red = state["evader"]
    records: list[JsonObject] = []
    fields = (("announced_frigates", "LFAS transmission"), ("merlin_squares", "Dip announcement"),
              ("heli_squares", "Stingray drop"))
    for field, sensor in fields:
        array = red[field][0]
        entries = [(unit, dip, p) for unit, dips in enumerate(array) for dip, p in enumerate(dips)] if field == "merlin_squares" else [(slot, 0, p) for slot, p in enumerate(array)]
        for unit, dip, position in entries:
            if min(position) < 0:
                continue
            source = (f"Frigate {unit + 1}" if field == "announced_frigates" else
                      f"Merlin {unit + 1}" if field == "merlin_squares" else "Helicopter (identity not announced)")
            records.append({"_key": f"Announcement:{field}:{unit}:{dip}", "_entity": unit,
                            "_unit": unit, "_dip": dip, "observer": "RED", "side": "BLUE",
                            "sensor": sensor, "source": source, "slot": unit,
                            "dip": dip + 1 if field == "merlin_squares" else None,
                            "position": list(position), "classification": "Announcement", "announcement": True})
    return records

##

def sync_contacts(previous: dict[str, JsonObject], state: JsonObject, command: JsonObject,
                  round_number: int, revision: int, n_ki: int) -> dict[str, JsonObject]:
    group, action = command.get("group"), command.get("action")
    unit = command.get("unit", 0)
    fresh_sensor = ("LFAS" if group == "fr" and action == 0 else
                    "Dip" if group == "me" and action == 3 else
                    "Periscope" if group in ("ki", "ak") and action == 0 else
                    "Active sonar" if group in ("ki", "ak") and action == 1 else None)
    fresh_unit = n_ki + unit if group == "ak" else unit
    fresh_dip = state["searcher"]["merlin_mk2s"]["dips_this_turn"][0][unit] - 1 if fresh_sensor == "Dip" else 0
    records: dict[str, JsonObject] = {}
    for item in contact_slots(state, n_ki):
        key = item["_key"]
        old = previous.get(key)
        fresh = item["sensor"] == fresh_sensor and item["_unit"] == fresh_unit and item["_dip"] == fresh_dip
        matched = None
        if fresh and fresh_sensor == "Dip":
            for candidate in previous.values():
                if candidate["sensor"] != "Dip" or candidate["_unit"] != fresh_unit or candidate["_entity"] != item["_entity"]:
                    continue
                same_round_reclass = command.get("choice") == 1 and candidate["_dip"] == fresh_dip - 1
                remembered_nonsub = candidate["classification"] == "NonSub" and item["classification"] == "NonSub"
                if same_round_reclass or remembered_nonsub:
                    matched = candidate
                    if remembered_nonsub:
                        break
        if not fresh and old and old["_entity"] == item["_entity"] and old["position"] == item["position"]:
            matched = old
        # Packing at round-end changes the slot, but not a confirmed NonSub's provenance.
        if matched is None and item["sensor"] in ("Mast", "SLAMEYE"):
            matched = next((v for v in previous.values() if v["sensor"] == item["sensor"]
                            and v["_entity"] == item["_entity"] and v["position"] == item["position"]), None)
        if matched is None and item["sensor"] == "Dip" and item["classification"] == "NonSub":
            matched = next((v for v in previous.values() if v["sensor"] == "Dip"
                            and v["_unit"] == item["_unit"] and v["_entity"] == item["_entity"]
                            and v["classification"] == "NonSub"), None)
        if matched:
            meta = {name: deepcopy(matched[name]) for name in
                    ("id", "detected_round", "original_slot", "original_dip", "classified_round")}
            if fresh and matched["classification"] != item["classification"]:
                meta["classified_round"] = round_number
        else:
            token = f"{revision}:{key}"
            meta = {"id": hashlib.sha256(token.encode()).hexdigest()[:12], "detected_round": round_number,
                    "original_slot": item["slot"], "original_dip": item["dip"],
                    "classified_round": round_number if item["classification"] == "NonSub" else None}
        records[key] = {**item, **meta, "label": item["classification"],
                        "retained": item["classification"] == "NonSub" and meta["detected_round"] < round_number}
    return records

##

def sensor_reports(env: Any, before: JsonObject, after: JsonObject, command: JsonObject,
                   contacts: dict[str, JsonObject], previous: dict[str, JsonObject], revision: int) -> list[JsonObject]:
    group, action, unit = command.get("group"), command.get("action"), command.get("unit", 0)
    sensor = ("LFAS" if group == "fr" and action == 0 else "Dip" if group == "me" and action == 3 else
              "Periscope" if group in ("ki", "ak") and action == 0 else
              "Active sonar" if group in ("ki", "ak") and action == 1 else None)
    exposures = exposure_reports(contacts, previous, revision)
    announcements = announcement_reports(contacts, previous, revision)
    if sensor is None:
        return exposures + announcements
    if not isinstance(group, str):
        raise ValueError("Sensor report group must be a string.")
    observer = "BLUE" if group in ("fr", "me") else "RED"
    field = {"fr": "type_23_frigates", "me": "merlin_mk2s", "ki": "kilo_ssks", "ak": "akula_ssns"}[group]
    team = "searcher" if observer == "BLUE" else "evader"
    position = before[team][field]["grid_position"][0][unit]
    if sensor == "LFAS":
        offsets = env.lfas_offsets.tolist()
        footprint = [[position[0] + x, position[1] + y] for x, y in offsets]
    elif sensor == "Dip":
        footprint = [[position[0] + x, position[1] + y] for x in range(-1, 2) for y in range(-1, 2)]
    else:
        zones = env.colored_zone_ids.tolist()
        zone = zones[position[1]][position[0]]
        footprint = [[x, y] for y, row in enumerate(zones) for x, value in enumerate(row) if value == zone]
    footprint = [p for p in footprint if 0 <= p[0] < env.width and 0 <= p[1] < env.height]
    source_unit = env.N_ki + unit if group == "ak" else unit
    dip = after["searcher"]["merlin_mk2s"]["dips_this_turn"][0][unit] - 1 if sensor == "Dip" else 0
    selected = [v for v in contacts.values() if v["sensor"] == sensor and v["_unit"] == source_unit and v["_dip"] == dip]
    old_ns = {v["_entity"] for v in previous.values() if v["sensor"] == "Dip" and v["_unit"] == source_unit and v["classification"] == "NonSub"}
    remembered = [v for v in selected if sensor == "Dip" and v["classification"] == "NonSub" and v["_entity"] in old_ns]
    found = [public_contact(v) for v in selected if v not in remembered]
    counts = {name: sum(c["classification"] == name for c in found) for name in sorted({c["classification"] for c in found})}
    summary = ", ".join(f"{count} {name}" for name, count in counts.items()) if found else ("No new contacts" if remembered else "No contacts")
    source = {"fr": "Frigate", "me": "Merlin", "ki": "Kilo", "ak": "Akula"}[group] + f" {unit + 1}"
    return [{"id": f"search-{revision}", "observer": observer, "sensor": sensor, "source": source,
             "round": before["round"][0][0], "origin": position, "footprint": footprint,
             "summary": summary, "contacts": found, "remembered_count": len(remembered),
             "reclassification": sensor == "Dip" and command.get("choice") == 1}] + exposures + announcements

##

def exposure_reports(contacts: dict[str, JsonObject], previous: dict[str, JsonObject], revision: int) -> list[JsonObject]:
    reports: list[JsonObject] = []
    old = {(v["sensor"], v["_entity"], tuple(v["position"])) for v in previous.values()}
    for item in contacts.values():
        if item["sensor"] not in ("Mast", "SLAMEYE") or (item["sensor"], item["_entity"], tuple(item["position"])) in old:
            continue
        reports.append({"id": f"exposure-{revision}-{item['id']}", "observer": "BLUE", "sensor": item["sensor"],
                        "source": item["source"], "round": item["detected_round"], "footprint": [],
                        "summary": "Sub contact reported", "contacts": [public_contact(item)], "remembered_count": 0})
    return reports

##

def announcement_reports(contacts: dict[str, JsonObject], previous: dict[str, JsonObject], revision: int) -> list[JsonObject]:
    reports: list[JsonObject] = []
    for key, item in contacts.items():
        if not item.get("announcement") or (key in previous and previous[key]["id"] == item["id"]):
            continue
        reports.append({"id": f"announcement-{revision}-{item['id']}", "observer": "RED",
                        "sensor": item["sensor"], "source": item["source"], "round": item["detected_round"],
                        "footprint": [], "summary": f"{item['sensor']} at announced position",
                        "contacts": [public_contact(item)], "remembered_count": 0})
    return reports
