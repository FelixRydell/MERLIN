#########################################################################################################################
## Merlin debug controller
#########################################################################################################################

#########################################################################################################################
## Imports
#

from copy import deepcopy
from pathlib import Path
import hashlib
import inspect
import json
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import checkify
import yaml

from source.project.environment.merlin import Merlin_Env
from source.project.environment.classes import Deployment_Searcher, Deployment_Evader, Waterspace_Management, GameState
from .contacts import sync_contacts, sensor_reports

#########################################################################################################################
## Configuration
#

GROUPS = {
    "fr": ("BLUE", "Frigate", "type_23_frigates", 0),
    "wa": ("BLUE", "Wave Class", "wave_class_rfas", None),
    "mv": ("BLUE", "Merchant", "merchant_vessels", None),
    "me": ("BLUE", "Merlin", "merlin_mk2s", 1),
    "wi": ("BLUE", "Wildcat", "wildcats", 2),
    "ki": ("RED", "Kilo", "kilo_ssks", 0),
    "ak": ("RED", "Akula", "akula_ssns", 1),
    "no": ("RED", "NonSub", "nonsubs", None),
}

ACTIONS = {
    "fr": [(0, "LFAS search"), (1, "Fire MTLS")],
    "me": [(0, "AF/BF service"), (1, "Launch"), (2, "Move"), (3, "Sonar dip"),
           (4, "Loiter"), (5, "Fire Stingray"), (6, "Recover"), (7, "Resupply")],
    "wi": [(0, "AF/BF service"), (1, "Launch"), (2, "Move"), (4, "Loiter"),
           (5, "Fire Stingray"), (6, "Recover"), (7, "Resupply")],
    "ki": [(0, "Periscope"), (1, "Active sonar"), (2, "Fire torpedo"), (3, "Snort")],
    "ak": [(0, "Periscope"), (1, "Active sonar"), (2, "Fire torpedo"), (3, "Fire cruise missile")],
}

##

def load_environment(config_dir=None):
    """Read the project's current YAMLs; never supply a separate rules implementation."""
    if config_dir:
        root = Path(config_dir).expanduser().resolve()
    else:
        root = next((p / "configs" for p in Path(__file__).resolve().parents
                     if (p / "configs/scenarios/game_setting.yml").is_file()), None)
        if root is None:
            raise ValueError("Cannot locate configs. Set MERLIN_CONFIG_DIR to the configs directory.")

    ##

    def read(*candidates):
        for relative in candidates:
            path = root / relative
            if path.is_file():
                with path.open() as stream:
                    return yaml.safe_load(stream)
        raise ValueError("Missing configuration: " + str(root / candidates[0]))

    env = Merlin_Env(
        GAME_SETTING = read("scenarios/game_setting.yml"),
        Type_23_Frigate_dict = read("units/Type_23_Frigate.yml"),
        Wave_Class_RFA_dict = read("units/Wave_Class_RFA.yml"),
        Merchant_Vessel_dict = read("units/Merchant_Vessel.yml"),
        Merlin_Mk2_dict = read("units/Merlin_Mk2.yml"),
        Wildcat_dict = read("units/Wildcat.yml"),
        Kilo_SSK_dict = read("units/Kilo_SSK.yml"),
        Akula_SSN_dict = read("units/Akula_SSN.yml"),
        NonSub_dict = read("units/Non_Sub.yml", "units/NonSub.yml"),
        Stingray_Torpedo_dict = read("units/Stingray_Torpedo.yml"),
        Torpedo_dict = read("units/Torpedo.yml"),
        Cruise_Missile_dict = read("units/Cruise_Missile.yml"),
        config_dir = str(root)
    )
    env.setup()
    return env

##

def integer(value, name, minimum=0, maximum=100000):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} to {maximum}.")
    return value

##

def plain(value: Any) -> Any:
    if hasattr(value, "_asdict"):
        return {name: plain(v) for name, v in value._asdict().items()}
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "tolist"):
        return jax.device_get(value).tolist()
    return value

#########################################################################################################################
## Controller
#

class Debug_Controller:
    """One batch entry, one reproducible game, and transactional action updates."""

    ##

    def __init__(self, env):
        self.env = env
        self.seed = 0
        self.rng = jax.random.PRNGKey(0)
        self.gamestate: GameState | None = None
        self.deployment = self.default_deployment()
        self.deployment_team = "BLUE"
        self.blue_deployment: dict[str, Any] | None = None
        self.initial_deployment: dict[str, Any] | None = None
        self.commands: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.checkpoints: list[tuple[GameState, Any, int, int, dict[str, dict[str, Any]]]] = []
        self.contact_metadata: dict[str, dict[str, Any]] = {}
        self.revision = 0
        self.settings: dict[str, Any] = cast(dict[str, Any], plain({
            name: getattr(env, name) for name in (
                "GAME_SETTING", "Type_23_Frigate_dict", "Wave_Class_RFA_dict", "Merchant_Vessel_dict",
                "Merlin_Mk2_dict", "Wildcat_dict", "Kilo_SSK_dict", "Akula_SSN_dict", "NonSub_dict",
                "Stingray_Torpedo_dict", "Torpedo_dict", "Cruise_Missile_dict"
            )
        }))
        self.settings["board data"] = plain({name: getattr(env, name) for name in (
            "colored_zone_ids", "lfas_offsets", "slope_directions"
        )})
        self.settings["engine sha256"] = hashlib.sha256(Path(inspect.getfile(type(env))).read_bytes()).hexdigest()

    ##

    def begin_deployment(self) -> None:
        """Prepare a fresh BLUE-first deployment after the user requests a new game."""
        self.gamestate = None
        self.deployment = self.default_deployment()
        self.deployment_team = "BLUE"
        self.blue_deployment = None
        self.commands, self.events, self.checkpoints = [], [], []
        self.contact_metadata = {}
        self.revision += 1

    ##

    def confirm_blue_deployment(self, data: Any, seed: Any) -> None:
        """Validate and lock BLUE before exposing RED's deployment controls."""
        if self.gamestate is not None or self.deployment_team != "BLUE":
            raise ValueError("BLUE deployment is not currently open.")
        if not isinstance(data, dict):
            raise ValueError("Deployment must be an object.")
        keys = ("fr", "wa", "mv", "host_me", "host_wi")
        candidate_data = deepcopy(self.deployment)
        for key in keys:
            if key not in data:
                raise ValueError(f"Missing BLUE deployment field: {key}.")
            candidate_data[key] = deepcopy(data[key])
        # Validate through the real reset rules without activating or mutating this session.
        candidate = type(self)(self.env)
        candidate.deploy(candidate_data, seed)
        self.deployment = candidate_data
        self.blue_deployment = {key: deepcopy(candidate_data[key]) for key in keys}
        self.seed = candidate.seed
        self.deployment_team = "RED"
        self.revision += 1

    ##

    def default_deployment(self):
        e = self.env
        sea = e.GAME_SETTING["ASW commander"]
        red = e.GAME_SETTING["Submarine commander"]
        top = max(sea["starting rows"]) - 1
        bottom = min(red["starting rows"]) - 1
        n_vert, n_hori = red["num vertical divisions"], red["num horizontal divisions"]
        n_subs = e.N_ki + e.N_ak
        if n_subs > 2:
            raise ValueError("The default GUI deployment supports at most two submarines; provide a scenario preset.")
        total_hosts = e.N_fr + e.N_wa
        if e.N_me + e.N_wi > total_hosts or e.N_wi > e.N_fr:
            raise ValueError("Not enough eligible aircraft hosts in this scenario.")
        fr = [[int((i + 1) * 24 / (e.N_fr + 1)), top] for i in range(e.N_fr)]
        wa = [[12, top] for _ in range(e.N_wa)]
        wi_hosts = list(range(e.N_wi))
        me_hosts = [i for i in range(total_hosts) if i not in wi_hosts][:e.N_me]
        return {
            "fr": fr, "wa": wa,
            "mv": [[(3 + 9 * i) % 24, top] for i in range(e.N_mv)],
            "ki": [[4, bottom] for _ in range(e.N_ki)],
            "ak": [[18, bottom] for _ in range(e.N_ak)],
            "no": [[(3 + 4 * i) % 24, 5 + i % 3] for i in range(e.N_no)],
            "host_me": me_hosts, "host_wi": wi_hosts,
            "vert_div": [int((i + 1) * 24 / (n_vert + 1)) for i in range(n_vert)],
            "hori_div": [int((i + 1) * 24 / (n_hori + 1)) for i in range(n_hori)],
            "shde_div": [[0, 1 if n_subs > 1 else n_subs] for _ in range((n_vert + 1) * (n_hori + 1))],
        }

    ##

    def _array(self, value, shape, name, floating=False):
        try:
            a = jnp.asarray(value, dtype=jnp.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {name}.") from exc
        if a.shape != shape:
            raise ValueError(f"{name} must have shape {shape}.")
        if not bool(jnp.all(jnp.isfinite(a))):
            raise ValueError(f"{name} must contain finite numbers.")
        if not floating and not bool(jnp.all(a == jnp.floor(a))):
            raise ValueError(f"{name} must contain integers.")
        return a.astype(jnp.float32 if floating else jnp.int32)

    ##

    def _checked(self, fn, *args):
        err, result = checkify.checkify(fn)(*args)
        try:
            err.throw()
        except Exception as exc:
            raise ValueError(str(exc)) from exc
        # Array computations/errors must finish before the state is committed.
        jax.tree.map(lambda x: x.block_until_ready() if hasattr(x, "block_until_ready") else x, result)
        return result

    ##

    def deploy(self, data, seed):
        e = self.env
        integer(seed, "Seed", 0, 2**32 - 1)
        if not isinstance(data, dict):
            raise ValueError("Deployment must be an object.")
        ##

        def pos(key, n):
            array = self._array(data.get(key), (n, 2), key)
            if key in ("fr", "wa", "mv", "ki", "ak"):
                commander = "ASW commander" if key in ("fr", "wa", "mv") else "Submarine commander"
                rows = jnp.asarray(e.GAME_SETTING[commander]["starting rows"], dtype=jnp.int32) - 1
                if not bool(jnp.all(jnp.any(array[:, 1, None] == rows, axis=-1))):
                    raise ValueError(f"{GROUPS[key][1]} deployment is restricted to rows {plain(rows + 1)}.")
            return array[None]
        red = e.GAME_SETTING["Submarine commander"]
        n_vert, n_hori = red["num vertical divisions"], red["num horizontal divisions"]
        wsm = Waterspace_Management(
            vert_div = self._array(data.get("vert_div"), (n_vert,), "vert_div")[None],
            hori_div = self._array(data.get("hori_div"), (n_hori,), "hori_div")[None],
            shde_div = self._array(data.get("shde_div"), ((n_vert + 1) * (n_hori + 1), 2), "shde_div")[None]
        )
        sea_dep = Deployment_Searcher(
            sample_pos_fr = pos("fr", e.N_fr), sample_pos_wa = pos("wa", e.N_wa), sample_pos_mv = pos("mv", e.N_mv),
            sample_host_me = self._array(data.get("host_me"), (e.N_me,), "host_me")[None],
            sample_host_wi = self._array(data.get("host_wi"), (e.N_wi,), "host_wi")[None]
        )
        eva_dep = Deployment_Evader(sample_pos_ki = pos("ki", e.N_ki), sample_pos_ak = pos("ak", e.N_ak),
                                   sample_pos_no = pos("no", e.N_no), waterspace_management = wsm)
        state = self._checked(e.reset, sea_dep, eva_dep)
        self.gamestate, self.seed, self.rng = state, seed, jax.random.PRNGKey(seed)
        self.deployment = deepcopy(data)
        self.initial_deployment = deepcopy(data)
        self.deployment_team = "COMPLETE"
        self.commands, self.events, self.checkpoints = [], [], []
        self.contact_metadata = {}
        self.revision += 1

    ##

    def _perform(self, command):
        if self.gamestate is None:
            raise ValueError("Complete deployment first.")
        g, e = self.gamestate, self.env
        if bool(g.done[0, 0]):
            raise ValueError("Game over. Undo or start a new deployment.")
        side = "BLUE" if int(g.turn[0, 0]) == 0 else "RED"
        next_rng, action_rng = jax.random.split(self.rng)
        ##

        def one(value):
            return jnp.array([[value]], dtype=jnp.int32)
        kind = command.get("type")
        if kind == "action":
            group = command.get("group")
            if group not in GROUPS or GROUPS[group][0] != side or GROUPS[group][3] is None:
                raise ValueError("Choose an acting unit from the current team.")
            unit = integer(command.get("unit"), "Unit index")
            action = integer(command.get("action"), "Action code", 0, 7)
            choice = integer(command.get("choice", 0), "Choice", 0, 100000)
            group_id = GROUPS[group][3]
            if side == "BLUE":
                state = self._checked(e.step_turn_sea, g, one(group_id), one(unit), one(action), one(choice), action_rng)
            else:
                w = g.evader.waterspace_management
                state = self._checked(e.step_turn_eva, g, one(group_id), one(unit), one(action), one(choice),
                                      w.vert_div, w.hori_div, w.shde_div, action_rng)
            label = next((label for code, label in ACTIONS[group] if code == action), str(action))
            label = f"{GROUPS[group][1]} {unit + 1}: {label}; choice {choice}"
        elif kind == "broadcast":
            if side != "RED":
                raise ValueError("Comms broadcast is a RED action.")
            old = g.evader.waterspace_management
            vert = self._array(command.get("vert_div"), old.vert_div.shape[1:], "vert_div")[None]
            hori = self._array(command.get("hori_div"), old.hori_div.shape[1:], "hori_div")[None]
            shde = self._array(command.get("shde_div"), old.shde_div.shape[1:], "shde_div")[None]
            state = self._checked(e.step_turn_eva, g, one(2), one(0), one(0), one(0), vert, hori, shde, action_rng)
            label = "Comms broadcast and WSM amendment"
        elif kind == "finish":
            movements = command.get("movements")
            if not isinstance(movements, dict):
                raise ValueError("Provide the final movements.")
            keys = ("fr", "wa") if side == "BLUE" else ("ki", "ak")
            args = []
            for key in keys:
                n = getattr(e, "N_" + key)
                move = movements.get(key)
                if not isinstance(move, list) or len(move) != n:
                    raise ValueError(f"Provide movement for each {key} unit.")
                args.extend([
                    self._array([v.get("course") for v in move], (n, 2), key + " course")[None],
                    self._array([v.get("speed") for v in move], (n,), key + " speed", floating=True)[None]
                ])
            fn = e.finish_turn_sea if side == "BLUE" else e.finish_turn_eva
            state = self._checked(fn, g, *args)
            label = "Finish turn and apply final movement"
        else:
            raise ValueError("Unsupported engine command.")

        checkpoint = (g, self.rng, len(self.commands), len(self.events), deepcopy(self.contact_metadata))
        result = self._action_result(command, g, state)
        changes = self._changes(g, state)
        current = plain(state)
        metadata = sync_contacts(self.contact_metadata, current, command, int(state.round[0, 0]),
                                 len(self.commands) + 1, e.N_ki)
        reports = sensor_reports(e, plain(g), current, command, metadata,
                                 self.contact_metadata, len(self.commands) + 1)
        # No state, RNG, event or history mutation before all checks succeed.
        self.gamestate, self.rng = state, next_rng
        self.contact_metadata = metadata
        self.checkpoints.append(checkpoint)
        self.commands.append(deepcopy(command))
        self.events.append({"number": len(self.commands), "round": int(g.round[0, 0]), "side": side,
                            "label": label, "type": kind,
                            "result": result, "changes": changes, "sensor_reports": reports})
        self.revision += 1

    ##

    def _changes(self, before, after):
        changes = []
        for group, (side, label, attr, _) in GROUPS.items():
            team = "searcher" if side == "BLUE" else "evader"
            old, new = getattr(getattr(before, team), attr), getattr(getattr(after, team), attr)
            for field in ("health", "active", "battery", "remaining_stingrays", "stingray_hit_rolls",
                          "mtls_hit_rolls", "torpedo_hit_rolls", "cruise_missile_hit_rolls", "etbol",
                          "lfas_contacts", "dip_contacts", "dip_classification", "periscope_contacts", "active_sensor_contacts"):
                if hasattr(new, field):
                    a, b = plain(getattr(old, field))[0], plain(getattr(new, field))[0]
                    if a != b:
                        changes.append({"unit": label, "field": field, "before": a, "after": b})
        return changes

    ##

    def _action_result(self, command, before, after):
        if command.get("type") != "action":
            return ""
        group, index, action = command["group"], command["unit"], command["action"]
        side, _, attr, _ = GROUPS[group]
        team = "searcher" if side == "BLUE" else "evader"
        old, new = getattr(getattr(before, team), attr), getattr(getattr(after, team), attr)
        if group in ("me", "wi") and action == 1:
            return "Launch failed; ETBOL " + str(int(new.etbol[0, index])) + " min" if bool(new.on_deck[0, index]) else "Launch successful"
        field = allowance = None
        if group in ("me", "wi") and action == 5:
            field, slot = "stingray_hit_rolls", int(old.stingrays_fired_this_turn[0, index])
        elif group == "fr" and action == 1:
            field, slot = "mtls_hit_rolls", self.env.Type_23_Frigate_dict["mtls"]["attacks per turn"] - int(old.mtls_turn_ammo[0, index])
        elif group in ("ki", "ak") and action in (2, 3) and not (group == "ki" and action == 3):
            cfg = self.env.Kilo_SSK_dict if group == "ki" else self.env.Akula_SSN_dict
            missile = action == 3
            allowance = "cruise_missiles_turn_ammo" if missile else "torpedoes_turn_ammo"
            field = "cruise_missile_hit_rolls" if missile else "torpedo_hit_rolls"
            slot = cfg["cruise missile" if missile else "torpedo"]["shots per turn"] - int(getattr(old, allowance)[0, index])
        if field is not None:
            return ("Hit roll succeeded" if bool(getattr(new, field)[0, index, slot]) else "Hit roll failed") + "; this alone does not confirm target damage or destruction."
        return ""

    ##

    def undo(self):
        if not self.checkpoints:
            raise ValueError("Nothing to undo.")
        state, rng, n_commands, n_events, metadata = self.checkpoints.pop()
        self.gamestate, self.rng = state, rng
        self.contact_metadata = metadata
        del self.commands[n_commands:]
        del self.events[n_events:]
        self.revision += 1

    ##

    def export_replay(self):
        if self.gamestate is None:
            raise ValueError("There is no deployed game to export.")
        return {"format": "merlin-debug-v1", "seed": self.seed,
                "deployment": deepcopy(self.initial_deployment), "settings": self.settings,
                "commands": deepcopy(self.commands),
                "notice": "Contains both teams' deployment and actions. Treat as omniscient debugging data."}

    ##

    def import_replay(self, replay):
        if not isinstance(replay, dict) or replay.get("format") != "merlin-debug-v1":
            raise ValueError("Unsupported replay format.")
        commands = replay.get("commands")
        if not isinstance(commands, list) or len(commands) > 10000:
            raise ValueError("Replay must contain at most 10000 commands.")
        if replay.get("settings") != self.settings:
            raise ValueError("Replay configuration differs from this environment. Use the original configs.")
        candidate = type(self)(self.env)
        candidate.deploy(replay.get("deployment"), replay.get("seed"))
        for index, command in enumerate(commands):
            try:
                candidate._perform(command)
            except Exception as exc:
                raise ValueError(f"Replay command {index + 1} failed: {exc}") from exc
        previous_revision = self.revision
        self.__dict__.update(candidate.__dict__)
        self.revision = previous_revision + 1

    ##

    def dispatch(self, command):
        if not isinstance(command, dict):
            raise ValueError("Expected a command object.")
        kind = command.get("type")
        if kind == "confirm_blue":
            self.confirm_blue_deployment(command.get("deployment"), command.get("seed", 0))
        elif kind == "deploy":
            if self.gamestate is not None or self.deployment_team != "RED" or self.blue_deployment is None:
                raise ValueError("Confirm BLUE deployment before deploying RED.")
            data = command.get("deployment")
            if not isinstance(data, dict) or any(data.get(key) != value for key, value in self.blue_deployment.items()):
                raise ValueError("BLUE deployment is locked; RED may only change RED positions and WSM.")
            if command.get("seed", 0) != self.seed:
                raise ValueError("The deployment seed was fixed when BLUE confirmed.")
            if command.get("wsm_confirmed") is not True:
                raise ValueError("Choose and confirm RED's deployment WSM first.")
            self.deploy(command.get("deployment"), command.get("seed", 0))
        elif kind == "undo":
            self.undo()
        elif kind == "import":
            self.import_replay(command.get("replay"))
        else:
            self._perform(command)
