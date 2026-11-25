#########################################################################################################################
## GameState to browser data
#########################################################################################################################

from typing import Any, cast
from .controller import ACTIONS, GROUPS, Debug_Controller, plain
from .availability import action_availability
from .contacts import public_contact

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

##

def square(position):
    x, y = position
    return f"{LETTERS[int(x)]}{int(y) + 1}" if 0 <= x < 24 and 0 <= y < 24 else "unused"

##

def flatten_contacts(array):
    """Flatten all contact axes while retaining the final coordinate pair."""
    if len(array) == 2 and all(isinstance(v, (int, float)) for v in array):
        return [array]
    return [p for child in array for p in flatten_contacts(child)]

##

def snapshots(controller: Debug_Controller) -> dict[str, Any] | None:
    g = controller.gamestate
    return cast(dict[str, Any], plain(g)) if g is not None else None

##

def blue_targets(g, group, index):
    contacts = []
    counter = 0
    for fr, positions in enumerate(g["searcher"]["type_23_frigates"]["lfas_contacts"][0]):
        for slot, pos in enumerate(positions):
            contacts.append((counter, pos, f"LFAS F{fr + 1}, contact {slot + 1}"))
            counter += 1
    me = g["searcher"]["merlin_mk2s"]
    for heli, dips in enumerate(me["dip_contacts"][0]):
        for dip, positions in enumerate(dips):
            for slot, pos in enumerate(positions):
                cls = me["dip_classification"][0][heli][dip][slot]
                name = {0: "possub", 1: "sub", 2: "NonSub"}.get(cls, "unused")
                contacts.append((counter, pos, f"Dip M{heli + 1}/{dip + 1}, contact {slot + 1}, {name}"))
                counter += 1
    actor = g["searcher"][GROUPS[group][2]]["grid_position"][0][index]
    radius = 0 if group == "me" else 1
    return [{"choice": n, "position": p, "label": f"{n}: {square(p)} · {label}",
             "in_range": max(abs(p[0] - actor[0]), abs(p[1] - actor[1])) <= radius}
            for n, p, label in contacts if min(p) >= 0]

##

def red_targets(g, group, index, missile=False):
    radius = 6 if missile else 1
    actor = g["evader"][GROUPS[group][2]]["grid_position"][0][index]
    result = []
    counter = 0
    for dx in range(radius, -radius - 1, -1):
        for dy in range(radius, -radius - 1, -1):
            p = [actor[0] + dx, actor[1] + dy]
            if 0 <= p[0] < 24 and 0 <= p[1] < 24:
                result.append({"choice": counter, "position": p, "label": f"{counter}: square {square(p)}",
                               "in_range": True, "square": True})
            counter += 1
    lists = [(g["evader"]["announced_frigates"][0], "announced frigate")]
    for sensor in ("periscope_contacts", "active_sensor_contacts"):
        for key in ("kilo_ssks", "akula_ssns"):
            for sub, positions in enumerate(g["evader"][key][sensor][0]):
                source_name = "Kilo" if key == "kilo_ssks" else "Akula"
                sensor_name = "periscope" if sensor == "periscope_contacts" else "active sonar"
                lists.append((positions, f"{source_name} {sub + 1} {sensor_name} contact"))
    for positions, source in lists:
        for slot, pos in enumerate(positions):
            if min(pos) >= 0:
                result.append({"choice": counter, "position": pos,
                               "label": f"{counter}: {square(pos)} · {source} {slot + 1}",
                               "in_range": max(abs(pos[0] - actor[0]), abs(pos[1] - actor[1])) <= radius})
            counter += 1
    # Ordering is presentation only: preserve every engine choice index.
    return sorted(result, key=lambda target: bool(target.get("square", False)))

##

def serialize(controller, perspective="ALL"):
    e = controller.env
    g = snapshots(controller)
    turn = controller.deployment_team if g is None else ("BLUE" if g["turn"][0][0] == 0 else "RED")
    view = turn if perspective == "TURN" else perspective
    if view not in ("ALL", "BLUE", "RED"):
        raise ValueError("Unknown perspective.")
    allowed = {"BLUE", "RED"} if view == "ALL" else {view}
    data: dict[str, Any] = {"phase": "deployment" if g is None else "play", "turn": turn,
            "round": 0 if g is None else g["round"][0][0], "time": 0 if g is None else g["time"][0][0],
            "done": False if g is None else g["done"][0][0], "view": view,
            "revision": controller.revision, "seed": controller.seed,
            "pieces": [], "contacts": [], "units": [], "targets": {}, "availability": {}, "movements": [],
            "zones": plain(e.colored_zone_ids), "slopes": plain(e.slope_directions),
            "actions": ACTIONS, "hosts": [], "events": [], "inspector": {}, "announcements": []}
    sea_rows = list(e.GAME_SETTING["ASW commander"]["starting rows"])
    red_rows = list(e.GAME_SETTING["Submarine commander"]["starting rows"])
    data["deployment_rows"] = {key: sea_rows if key in ("fr", "wa", "mv", "me", "wi") else red_rows
                               for key in ("fr", "wa", "mv", "me", "wi", "ki", "ak")}
    data["submarine_labels"] = ([f"Kilo {i + 1}" for i in range(e.N_ki)]
                                 + [f"Akula {i + 1}" for i in range(e.N_ak)])

    for group in ("fr", "wa"):
        for i in range(getattr(e, "N_" + group)):
            data["hosts"].append({"id": len(data["hosts"]), "label": f"{GROUPS[group][1]} {i + 1}", "group": group})

    if g is None:
        data["deployment"] = controller.deployment
        data["deployment_team"] = controller.deployment_team
        for group in ("fr", "wa", "mv", "ki", "ak", "no"):
            side, label, _, _ = GROUPS[group]
            if side != controller.deployment_team:
                continue
            for i, pos in enumerate(controller.deployment[group]):
                data["pieces"].append({"key": f"{group}:{i}", "group": group, "unit": i, "side": side,
                                       "label": f"{label} {i + 1}", "position": pos, "active": True})
        return data

    for group, (side, label, attr, _) in GROUPS.items():
        if side not in allowed:
            continue
        units = g["searcher" if side == "BLUE" else "evader"][attr]
        for i, pos in enumerate(units["grid_position"][0]):
            fields = {name: value[0][i] for name, value in units.items()}
            entry = {"key": f"{group}:{i}", "group": group, "unit": i, "side": side,
                     "label": f"{label} {i + 1}", "position": pos, "active": fields["active"], "fields": fields}
            data["units"].append(entry)
            data["pieces"].append(entry)
            if side == turn and group in ACTIONS:
                if side == "BLUE":
                    data["targets"][entry["key"]] = {"attack": blue_targets(g, group, i)}
                else:
                    data["targets"][entry["key"]] = {"attack": red_targets(g, group, i),
                                                     "missile": red_targets(g, group, i, missile=True)}
                data["availability"][entry["key"]] = action_availability(e, g, entry, data["targets"][entry["key"]])

    ##

    def contacts(array, side, source, classification=None):
        for i, p in enumerate(flatten_contacts(array)):
            if min(p) >= 0:
                data["contacts"].append({"position": p, "side": side, "label": f"{source} {i + 1}",
                                         "classification": classification})

    # Detailed sensor contacts carry safe observation IDs, never underlying unit IDs.
    # Reclassification snapshots share an observation ID; show the latest classification once.
    latest: dict[str, dict[str, Any]] = {}
    for record in controller.contact_metadata.values():
        if record["observer"] not in allowed:
            continue
        old = latest.get(record["id"])
        if old is None or record["classification"] != "possub" or old["classification"] == "possub":
            latest[record["id"]] = public_contact(record)
    data["contacts"].extend(latest.values())

    if "BLUE" in allowed:
        s = g["searcher"]
        data["inspector"]["BLUE"] = s
    if "RED" in allowed:
        r = g["evader"]
        data["inspector"]["RED"] = r
    if "RED" in allowed:
        data["waterspace"] = {k: v[0] for k, v in g["evader"]["waterspace_management"].items()}

    for observer, holder, target in (("BLUE", g["searcher"], "RED"), ("RED", g["evader"], "BLUE")):
        if observer not in allowed:
            continue
        data["announcements"].append({"observer": observer, "target": target,
                                     "rows": [v for v in holder["passive_sonar_rows"][0] if v != 24],
                                     "cols": [v for v in holder["passive_sonar_cols"][0] if v != 24]})

    if turn in allowed:
        keys = ("fr", "wa") if turn == "BLUE" else ("ki", "ak")
        for key in keys:
            cfg = getattr(e, {"fr": "Type_23_Frigate_dict", "wa": "Wave_Class_RFA_dict",
                              "ki": "Kilo_SSK_dict", "ak": "Akula_SSN_dict"}[key])
            speeds = sorted(set(([0] if turn == "BLUE" else []) +
                                [value for block in cfg["speeds"].values() for value in block.values()]))
            for unit in (u for u in data["units"] if u["group"] == key):
                reasons: dict[str, str] = {}
                fields = unit["fields"]
                for speed in speeds:
                    if not fields["active"]:
                        continue
                    if key in ("ki", "ak") and fields["health"] < cfg["health"] and speed > cfg["damaged maximum speed"]:
                        reasons[f"{speed:g}"] = "Damage limits this submarine's speed."
                    if key == "ki":
                        if fields["snorting"] and speed > cfg["battery"]["snort maximum speed"]:
                            reasons[f"{speed:g}"] = "Kilo cannot exceed the snorting speed limit while snorting."
                        elif not fields["snorting"] and speed > 0.5 and fields["battery"] < cfg["battery"]["depletion"]:
                            reasons[f"{speed:g}"] = "Kilo has insufficient battery for this speed. Choose 0 or 0.5 squares per turn, or snort."
                data["movements"].append({"key": unit["key"], "label": unit["label"], "group": key,
                                           "unit": unit["unit"], "course": unit["fields"]["course"],
                                           "speed": unit["fields"]["speed"], "speeds": speeds,
                                           "active": unit["active"], "position": fields["position"], "speed_reasons": reasons})

    # Raw diffs may contain hidden health/identity data. Only omniscient view receives them.
    for event in controller.events[-100:]:
        if view == "ALL":
            data["events"].append(event)
        elif event["side"] == view:
            safe = {k: v for k, v in event.items() if k not in ("changes", "sensor_reports")}
            safe["sensor_reports"] = [report for report in event.get("sensor_reports", []) if report["observer"] == view]
            data["events"].append(safe)
        elif any(report["observer"] == view for report in event.get("sensor_reports", [])):
            data["events"].append({"number": event["number"], "round": event["round"], "side": view,
                                   "label": "Sensor finding", "sensor_reports": [report for report in event["sensor_reports"] if report["observer"] == view]})
        elif event["type"] == "finish":
            data["events"].append({k: v for k, v in event.items() if k not in ("changes", "label")} | {"label": "Turn finished"})
    data["can_undo"] = bool(controller.checkpoints)
    if data["done"]:
        blue_won, unreachable = e._terminal_status(controller.gamestate)
        wa = g["searcher"]["wave_class_rfas"]
        arrived = any(active and pos[1] in plain(e.goal_rows) for active, pos in zip(wa["active"][0], wa["grid_position"][0]))
        if bool(blue_won[0, 0]):
            data["result"] = ("BLUE wins — the RFA reached its goal row." if arrived else
                              "BLUE wins — all RED submarines are destroyed and the RFA can reach its goal in time.")
        elif not any(wa["active"][0]):
            data["result"] = "RED wins — the RFA was destroyed."
        elif bool(unreachable[0, 0]):
            data["result"] = "RED wins — the RFA can no longer reach its goal before the deadline."
        else:
            data["result"] = "RED wins — the time limit was reached."
    return data
