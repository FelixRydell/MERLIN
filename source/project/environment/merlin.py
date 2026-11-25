############################################################################################################################
## Description
## Merlin ASW environment.
############################################################################################################################

############################################################################################################################
## Imports
#

import yaml
import jax
import jax.numpy as jnp
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload
from jax.experimental import checkify

## Local

from source.project.environment.classes import (
    Deployment_Searcher, Deployment_Evader,
    Searcher, Evader,
    Type_23_Frigate, Wave_Class_RFA, Merchant_Vessel, 
    Merlin_Mk2, Wildcat,
    Kilo_SSK, Akula_SSN, NonSub, 
    GameState
)
from source.project.environment.utils import get_sensor_hit
from source.project.environment.utils import select_batch

#####################################################################################################
## Environment 
#

@dataclass
class Merlin_Env:
    """Batched ASW rules; policies, observations and rewards remain external.

    Coordinates are zero-based (x, y); scenario rows are one-based.
    Round 1 starts with BLUE. Apply checkify.checkify before jit/scan.
    has_flown tracks successful first launch, so recovered aircraft do not
    require another AF/BF. Initial fuel/ammunition are loaded at deployment.
    Endurance is a remaining-minute abstraction: launch caps it by load,
    firing/removing weapons never replenishes it, and resupply restores it.
    Call setup once before tracing, then close over this configuration object.

    Required additions to BOTH Merlin_Mk2 and Wildcat NamedTuples:
        has_flown: jnp.ndarray # (B, N): ever launched successfully
        stingrays_fired_this_turn: jnp.ndarray # (B, N): shot counter, reset each round

    step_turn_eva uses action_group_eva only (the duplicate unit_type_eva
    argument was removed). Group 3 is a no-op for inactive batch entries;
    finish_turn_sea/eva perform the actual turn transitions.
    Construct using keyword configuration arguments, including the separate
    Torpedo_dict, Cruise_Missile_dict and Stingray_Torpedo_dict dictionaries,
    or let setup load these three weapon YAMLs from config_dir.
    Merchant vessels remain at the southern board edge after reaching it.
    """

    GAME_SETTING: dict[str, Any] = field(default_factory=dict)
    Type_23_Frigate_dict: dict[str, Any] = field(default_factory=dict)
    Wave_Class_RFA_dict: dict[str, Any] = field(default_factory=dict)
    Merchant_Vessel_dict: dict[str, Any] = field(default_factory=dict)
    Merlin_Mk2_dict: dict[str, Any] = field(default_factory=dict)
    Wildcat_dict: dict[str, Any] = field(default_factory=dict)
    Kilo_SSK_dict: dict[str, Any] = field(default_factory=dict)
    Akula_SSN_dict: dict[str, Any] = field(default_factory=dict)
    NonSub_dict: dict[str, Any] = field(default_factory=dict)
    Stingray_Torpedo_dict: dict[str, Any] = field(default_factory=dict)
    Torpedo_dict: dict[str, Any] = field(default_factory=dict)
    Cruise_Missile_dict: dict[str, Any] = field(default_factory=dict)
    Stringray_Torpedo_dict: dict[str, Any] | None = None # legacy spelling
                                   
    ## --------------------------------------------------------------------------------------------
    ## Setup --------------------------------------------------------------------------------------
    ## --------------------------------------------------------------------------------------------   

    def setup(self, config_dir: str | Path = Path(__file__).resolve().parent / "configs"):
        """Load static rule data once, before compiling environment functions."""
      
        config_dir = Path(config_dir).resolve()

        ##

        def load_config(relative_path: str | Path) -> dict[str, Any]:
            with (config_dir / relative_path).open("r") as file:
                data = yaml.safe_load(file)

            if not isinstance(data, dict):
                raise ValueError(
                    f"Configuration must contain a dictionary: {relative_path}"
                )
            return data

        ##

        def resolve_config(
            config: dict[str, Any] | None,
            relative_path: str | Path,
        ) -> dict[str, Any]:
            if not config:
                return load_config(relative_path)
            return config

        ## Scenario, units and weapons
        if not self.Stingray_Torpedo_dict and self.Stringray_Torpedo_dict is not None:
            self.Stingray_Torpedo_dict = self.Stringray_Torpedo_dict

        self.GAME_SETTING = resolve_config(
            self.GAME_SETTING, "scenarios/game_setting.yml",
        )
        self.Type_23_Frigate_dict = resolve_config(
            self.Type_23_Frigate_dict, "units/Type_23_Frigate.yml",
        )
        self.Wave_Class_RFA_dict = resolve_config(
            self.Wave_Class_RFA_dict, "units/Wave_Class_RFA.yml",
        )
        self.Merchant_Vessel_dict = resolve_config(
            self.Merchant_Vessel_dict, "units/Merchant_Vessel.yml",
        )
        self.Merlin_Mk2_dict = resolve_config(
            self.Merlin_Mk2_dict, "units/Merlin_Mk2.yml",
        )
        self.Wildcat_dict = resolve_config(
            self.Wildcat_dict, "units/Wildcat.yml",
        )
        self.Kilo_SSK_dict = resolve_config(
            self.Kilo_SSK_dict, "units/Kilo_SSK.yml",
        )
        self.Akula_SSN_dict = resolve_config(
            self.Akula_SSN_dict, "units/Akula_SSN.yml",
        )
        self.NonSub_dict = resolve_config(
            self.NonSub_dict, "units/NonSub.yml",
        )
        self.Stingray_Torpedo_dict = resolve_config(
            self.Stingray_Torpedo_dict, "units/Stingray_Torpedo.yml",
        )
        self.Torpedo_dict = resolve_config(
            self.Torpedo_dict, "units/Torpedo.yml",
        )
        self.Cruise_Missile_dict = resolve_config(
            self.Cruise_Missile_dict, "units/Cruise_Missile.yml",
        )

        ## Scenario parameters
        self.game_setting = self.GAME_SETTING
        self.sea = self.GAME_SETTING["ASW commander"]
        self.eva = self.GAME_SETTING["Submarine commander"]
        sea = self.sea
        eva = self.eva

        self.time_step = self.GAME_SETTING["step time"]
        self.N_fr = sea["num of type 23 frigates"]
        self.N_wa = sea["num of wave class rfas"]
        self.N_mv = sea["num of merchant ships"]
        self.N_me = sea["num of merlin mk2s"]
        self.N_wi = sea["num of wildcats"]
        self.N_ki = eva["num of kilo ssks"]
        self.N_ak = eva["num of akula ssns"]
        self.N_no = eva["num of nonsubs"]
        self.N_R = self.N_ki + self.N_ak + self.N_no
        self.width, self.height = self.GAME_SETTING["board size"]

        if min(
            self.N_fr, self.N_wa, self.N_me,
            self.N_wi, self.N_ki, self.N_ak,
        ) < 1:
            raise ValueError(
                "This scenario requires at least one of each controlled unit type."
            )

        if (self.width, self.height) != (24, 24):
            raise ValueError(
                "The supplied colouring and slope maps require a 24 by 24 board."
            )

        if self.time_step <= 0 or self.GAME_SETTING["termination step"] < 1:
            raise ValueError("Step time and termination step must be positive.")

        self.weapon_configs: dict[str, dict[str, Any]] = {
            "Stingray_Torpedo": self.Stingray_Torpedo_dict,
            "Torpedo": self.Torpedo_dict,
            "Cruise_Missile": self.Cruise_Missile_dict,
        }
        for cfg in (self.Kilo_SSK_dict, self.Akula_SSN_dict):
            for key in ("torpedo", "cruise missile"):
                if key in cfg:
                    weapon = cfg[key]
                    if weapon["weapon"] not in self.weapon_configs:
                        raise ValueError(f"Unknown weapon: {weapon['weapon']}")

        for cfg in (self.Merlin_Mk2_dict, self.Wildcat_dict):
            if cfg["weapon"] not in self.weapon_configs:
                raise ValueError(f"Unknown aircraft weapon: {cfg['weapon']}")
            if cfg["maximum ammunition load"] != 2:
                raise ValueError("The current contact/shot storage supports two aircraft weapons.")
            if any(cfg["endurance"].get(f"{i} ammo", 0) is None
                   or cfg["endurance"].get(f"{i} ammo", 0) <= 0 for i in range(3)):
                raise ValueError("Provide positive endurance for each aircraft load, including 0 ammo.")

        for cls in (Merlin_Mk2, Wildcat):
            if not {"has_flown", "stingrays_fired_this_turn"}.issubset(cls._fields):
                raise ValueError("Add has_flown and stingrays_fired_this_turn to both helicopter NamedTuples.")

        ## Matrices
        ##

        def load_matrix(filename, key="matrix"):
            with (config_dir / "matrices" / filename).open("r") as file:
                data = yaml.safe_load(file)
            if isinstance(data, dict):
                if key not in data:
                    raise ValueError(f"Matrix {filename} must contain {key!r}.")
                data = data[key]
            if not isinstance(data, list):
                raise ValueError(f"Matrix {filename} must contain a list.")
            return data

        ## LFAS
        offsets = [tuple(v) for v in load_matrix("lfas.yml")]
        expected = {
            (x, y)
            for x in range(-3, 4)
            for y in range(-3, 4)
            if (x, y) != (0, 0) and not (abs(x) == 3 and abs(y) == 3)
        }
        if len(offsets) != len(expected) or set(offsets) != expected:
            raise ValueError(
                "LFAS offsets must cover the 7 by 7 area except centre and four corners."
            )
        self.lfas = jnp.asarray(offsets, dtype=jnp.int32)
        self.lfas_offsets = self.lfas

        ## Search and weapon offsets
        self.area_3x3 = jnp.asarray(load_matrix("3x3.yml"), dtype=jnp.int32)
        self.area_5x5 = jnp.asarray(load_matrix("5x5.yml"), dtype=jnp.int32)
        self.area_13x13 = jnp.asarray(load_matrix("13x13.yml"), dtype=jnp.int32)
        for name in ("area_3x3", "area_5x5", "area_13x13"):
            matrix = getattr(self, name)
            if matrix.ndim != 2 or matrix.shape[1] != 2:
                raise ValueError(f"{name} must contain (dx, dy) offsets.")

        ## Continental shelf
        directions = {
            0: (0, 0), "u": (0, 1), "r": (1, 0),
            "d": (0, -1), "l": (-1, 0),
        }
        if self.GAME_SETTING["continental shelf"]:
            slope_config = load_matrix("slope.yml", key="slopes")
            self.slope_directions = jnp.asarray(
                [[directions[value] for value in row] for row in slope_config],
                dtype=jnp.int8,
            )
        else:
            self.slope_directions = jnp.zeros(
                (self.height, self.width, 2), dtype=jnp.int8,
            )
        if self.slope_directions.shape != (self.height, self.width, 2):
            raise ValueError("Invalid slope matrix shape.")
        self.slope = self.slope_directions

        ## Coloured zones: the YAML is the authoritative board map.
        self.colored_zones = jnp.asarray(
            load_matrix("colored_zones.yml"), dtype=jnp.int32,
        )
        self.colored_zone_ids = self.colored_zones
        if self.colored_zone_ids.shape != (self.height, self.width):
            raise ValueError("Invalid coloured-zone matrix shape.")
        if not bool(jnp.all((self.colored_zone_ids >= 0) & (self.colored_zone_ids < 25))):
            raise ValueError("Coloured-zone IDs must be between 0 and 24.")

        ## Hosting
        self.host_merlin = jnp.array(
            [self.Type_23_Frigate_dict["host"]["merlin"]] * self.N_fr
            + [self.Wave_Class_RFA_dict["host"]["merlin"]] * self.N_wa,
            dtype=jnp.bool_
        )
        self.host_wildcat = jnp.array(
            [self.Type_23_Frigate_dict["host"]["wildcat"]] * self.N_fr,
            dtype=jnp.bool_
        )
        self.host_capacity = jnp.array(
            [self.Type_23_Frigate_dict["host"]["aircraft"]] * self.N_fr
            + [self.Wave_Class_RFA_dict["host"]["aircraft"]] * self.N_wa,
            dtype=jnp.int32
        )
        if self.Type_23_Frigate_dict["host"]["aircraft"] != 1 or self.Wave_Class_RFA_dict["host"]["aircraft"] != 1:
            raise ValueError("Recovery rules currently require one aircraft space per eligible ship.")

        ## Static course IDs, shared with the action policy movement decoder.
        self.course_directions = jnp.asarray(
            [(0, 1), (1, 1), (1, 0), (1, -1),
             (0, -1), (-1, -1), (-1, 0), (-1, 1)],
            dtype=jnp.int32,
        )

        ## Static movement options
        def speeds(cfg):
            return jnp.array([v for group in cfg["speeds"].values()
                              for v in group.values()], dtype=jnp.float32)

        self.speeds_fr = speeds(self.Type_23_Frigate_dict)
        self.speeds_wa = speeds(self.Wave_Class_RFA_dict)
        self.speeds_ki = speeds(self.Kilo_SSK_dict)
        self.speeds_ak = speeds(self.Akula_SSN_dict)
        self.goal_rows = jnp.array(sea["mission essential unit goal rows"], dtype=jnp.int32) - 1
        ## The first unit of the configured type is the MEU.
        self.meu_type = sea["mission essential unit"]
        if self.meu_type not in ("wave class rfa", "type 23 frigate"):
            raise ValueError("Unsupported mission essential unit type.")

        ## Configured action permissions: names follow existing action IDs.
        action_definitions = {
            "frigate": (
                self.Type_23_Frigate_dict,
                ("lfas", "mtls"),
            ),
            "merlin": (
                self.Merlin_Mk2_dict,
                (
                    "afbf", "launch", "move", "dip",
                    "attack", "recover", "resupply",
                ),
            ),
            "wildcat": (
                self.Wildcat_dict,
                (
                    "afbf", "launch", "move", "dip",
                    "attack", "recover", "resupply",
                ),
            ),
            "kilo": (
                self.Kilo_SSK_dict,
                ("periscope", "active sonar", "torpedo", "snort"),
            ),
            "akula": (
                self.Akula_SSN_dict,
                ("periscope", "active sonar", "torpedo", "cruise missile"),
            ),
        }

        self.action_permissions = {
            unit_type: jnp.asarray(
                [config.get("actions", {}).get(name, False) for name in names],
                dtype=jnp.bool_,
            )
            for unit_type, (config, names) in action_definitions.items()
        }
                            
    ## Helpers -------------------------------------------------------------------------------------

    def _range_offsets(self, cfg, default):
        """Resolve a named YAML offset matrix; preserve its configured order."""
        name = cfg.get("range", default)
        matrices = {
            "3x3": self.area_3x3,
            "5x5": self.area_5x5,
            "13x13": self.area_13x13,
            "lfas": self.lfas_offsets,
        }
        if not isinstance(name, str) or name not in matrices:
            raise ValueError(f"Unsupported range matrix: {name!r}.")
        return matrices[name]

    ##

    def get_action_mask_sizes_sea(self) -> tuple[int, int, int, int]:
        """Return mask dimensions: group, unit, action, choice.

        Groups: 0 frigate, 1 Merlin, 2 Wildcat, 3 no-op, 4 finish turn.
        """
        contacts = (self.N_fr + 2 * self.N_me) * self.N_R
        choices = max(
            1, contacts, self.N_fr + self.N_wa,
            int(self.Merlin_Mk2_dict["maximum ammunition load"]) + 1,
            int(self.Wildcat_dict["maximum ammunition load"]) + 1,
            (2 * int(self.Merlin_Mk2_dict["speed"]["squares"]) + 1) ** 2,
            (2 * int(self.Wildcat_dict["speed"]["squares"]) + 1) ** 2,
            2,
        )
        return 5, max(1, self.N_fr, self.N_me, self.N_wi), 7, choices

    ##

    def get_action_mask_sizes_eva(self) -> tuple[int, int, int, int]:
        """Groups: 0 Kilo, 1 Akula, 2 comms/WSM, 3 no-op, 4 finish turn."""
        contacts = self.N_fr + 2 * (self.N_ki + self.N_ak) * (
            self.N_fr + self.N_wa + self.N_mv
        )
        counts = []
        for config in (self.Kilo_SSK_dict, self.Akula_SSN_dict):
            for name, default in (("torpedo", "3x3"), ("cruise missile", "13x13")):
                if name in config:
                    options = config[name]
                    weapon = {**self.weapon_configs[options["weapon"]], **options}
                    counts.append(self._range_offsets(weapon, default).shape[0])
        return 5, max(1, self.N_ki, self.N_ak), 4, max(counts, default=1) + contacts

    ##

    def get_movement_mask_sizes_sea(self) -> tuple[int, ...]:
        """Speed/course heads: frigates first, then Wave Class RFAs."""
        return (len(self.speeds_fr), 8) * self.N_fr + (len(self.speeds_wa), 8) * self.N_wa

    ##

    def get_movement_mask_sizes_eva(self) -> tuple[int, ...]:
        """Speed/course heads: Kilos first, then Akulas."""
        return (len(self.speeds_ki), 8) * self.N_ki + (len(self.speeds_ak), 8) * self.N_ak

    ##

    def get_movement_speed_options_sea(self) -> tuple[jax.Array, ...]:
        """One configured speed array per unit, in finish-head order."""
        return (self.speeds_fr,) * self.N_fr + (self.speeds_wa,) * self.N_wa

    ##

    def get_movement_speed_options_eva(self) -> tuple[jax.Array, ...]:
        """One configured speed array per unit, in finish-head order."""
        return (self.speeds_ki,) * self.N_ki + (self.speeds_ak,) * self.N_ak

    ##

    def _ship_movement_rules(
        self,
        position: jax.Array,
        active: jax.Array,
        course: jax.Array,
        speed: jax.Array,
        options: jax.Array,
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        """Physical movement rules shared by BLUE masks and execution."""
        destination = position + course * speed[..., None]
        conditions = {
            "course": jnp.all(
                (course >= -1) & (course <= 1) & (course == jnp.floor(course)), axis=-1,
            ) & jnp.any(course != 0, axis=-1),
            "speed": (speed == 0) | jnp.any(speed[..., None] == options, axis=-1),
            "inside": jnp.all(
                (destination >= 0)
                & (destination <= jnp.array([self.width - 1, self.height - 1])), axis=-1,
            ),
        }
        legal = ~active | (conditions["course"] & conditions["speed"] & conditions["inside"])
        return destination, legal, conditions

    ##

    def _submarine_movement_rules(
        self,
        red: Evader,
        *,
        position: jax.Array,
        active: jax.Array,
        health: jax.Array,
        depth: jax.Array,
        course: jax.Array,
        speed: jax.Array,
        options: jax.Array,
        config: dict[str, Any],
        ids: jax.Array,
        battery: jax.Array | None = None,
        snorting: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, dict[str, jax.Array]]:
        """RED movement, WSM, damage and Kilo battery/snort rules."""
        destination = position + course * speed[..., None]
        grid = jnp.floor(destination + 0.5).astype(jnp.int32)
        next_depth, allocated = self._depth(red, grid, ids, active)
        conditions = {
            "course": jnp.all(
                (course >= -1) & (course <= 1) & (course == jnp.floor(course)), axis=-1,
            ) & ((speed == 0) | jnp.any(course != 0, axis=-1)),
            "speed": jnp.any(speed[..., None] == options, axis=-1),
            "damage": (health >= config["health"]) | (speed <= config["damaged maximum speed"]),
            "inside": jnp.all(
                (destination >= 0)
                & (destination <= jnp.array([self.width - 1, self.height - 1])), axis=-1,
            ),
            "allocated": allocated,
        }
        if battery is not None and snorting is not None:
            battery_config = config["battery"]
            discharge = jnp.where(speed > 0.5, battery_config["depletion"], 0)
            conditions["battery"] = snorting | (battery >= discharge)
            conditions["snort"] = ~snorting | (
                (speed <= battery_config["snort maximum speed"])
                & (depth == 0) & (next_depth == 0)
            )
        legal = jnp.ones_like(allocated)
        for condition in conditions.values():
            legal &= condition
        legal = ~active | legal
        return destination, grid, next_depth, legal, conditions

    ##

    def _movement_choices_sea(self, gamestate: GameState) -> tuple[jax.Array, ...]:
        """Per-unit (B, speed, course) masks, independent of hidden RED state."""
        tables: tuple[jax.Array, ...] = ()
        course = self.course_directions[None, None, None, :, :]
        for units, options in (
            (gamestate.searcher.type_23_frigates, self.speeds_fr),
            (gamestate.searcher.wave_class_rfas, self.speeds_wa),
        ):
            _, legal, _ = self._ship_movement_rules(
                units.position[:, :, None, None, :], units.active[:, :, None, None],
                course, options[None, None, :, None], options,
            )
            canonical = (options[:, None] != 0) | (jnp.arange(8)[None, :] == 0)
            dummy = (jnp.arange(len(options))[:, None] == 0) & (jnp.arange(8)[None, :] == 0)
            legal = jnp.where(units.active[:, :, None, None], legal & canonical, dummy)
            tables += tuple(legal[:, index] for index in range(units.active.shape[1]))
        return tables

    ##

    def _movement_choices_eva(self, gamestate: GameState) -> tuple[jax.Array, ...]:
        """Per-unit masks include destination allocation and Kilo constraints."""
        red = gamestate.evader
        tables: tuple[jax.Array, ...] = ()
        course = self.course_directions[None, None, None, :, :]
        for units, options, config, offset, is_kilo in (
            (red.kilo_ssks, self.speeds_ki, self.Kilo_SSK_dict, 0, True),
            (red.akula_ssns, self.speeds_ak, self.Akula_SSN_dict, self.N_ki, False),
        ):
            _, _, _, legal, _ = self._submarine_movement_rules(
                red,
                position=units.position[:, :, None, None, :],
                active=units.active[:, :, None, None],
                health=units.health[:, :, None, None],
                depth=units.depth[:, :, None, None],
                course=course, speed=options[None, None, :, None], options=options,
                config=config, ids=offset + jnp.arange(units.active.shape[1]),
                battery=red.kilo_ssks.battery[:, :, None, None] if is_kilo else None,
                snorting=red.kilo_ssks.snorting[:, :, None, None] if is_kilo else None,
            )
            canonical = (options[:, None] != 0) | (jnp.arange(8)[None, :] == 0)
            dummy = (jnp.arange(len(options))[:, None] == 0) & (jnp.arange(8)[None, :] == 0)
            legal = jnp.where(units.active[:, :, None, None], legal & canonical, dummy)
            tables += tuple(legal[:, index] for index in range(units.active.shape[1]))
        return tables

    ##

    def _normalize_mask_prefix(
        self,
        gamestate: GameState,
        prefix: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, ...]:
        """Accept selector vectors (B,) or selector columns (B, 1)."""
        batch_size = gamestate.turn.shape[0]
        result: tuple[jax.Array, ...] = ()
        for value in prefix:
            value = jnp.asarray(value)
            if value.shape not in ((batch_size,), (batch_size, 1)):
                raise ValueError("Mask prefixes must have shape (B,) or (B, 1).")
            if not jnp.issubdtype(value.dtype, jnp.integer):
                raise TypeError("Mask prefixes must contain integer selectors.")
            result += (value.reshape(batch_size),)
        return result

    ##

    def _next_action_mask(
        self,
        gamestate: GameState,
        prefix: tuple[jax.Array, ...],
        tables: tuple[jax.Array, ...],
        sizes: tuple[int, int, int, int],
        movement: tuple[jax.Array, ...],
        team: int,
    ) -> jax.Array:
        """Next-head legality for unit actions, no-op and finish movements.

        Finish is group 4; its unit/action/choice IDs are zero. Movement heads
        are speed/course pairs in fixed unit order. All movement IDs are zero
        on ordinary actions/no-op. No-op is offered only when neither an
        action nor a complete legal finish is available. It never ends a turn.
        Invalid prefixes produce all-False masks.
        """
        prefix = self._normalize_mask_prefix(gamestate, prefix)
        head = len(prefix)
        total_heads = 4 + 2 * len(movement)
        if head >= total_heads:
            raise ValueError("The prefix already contains every action and movement head.")
        batch_size = gamestate.turn.shape[0]
        batch = jnp.arange(batch_size)
        group_legal = jnp.stack(
            tuple(jnp.any(table, axis=(1, 2, 3)) for table in tables), axis=-1,
        )
        can_finish = ((gamestate.turn == team) & ~gamestate.done)[:, 0]
        for table in movement:
            can_finish &= jnp.any(table, axis=(1, 2))
        noop = ~(jnp.any(group_legal, axis=-1) | can_finish)
        root = jnp.concatenate((group_legal, noop[:, None], can_finish[:, None]), axis=-1)
        if head == 0:
            return root
        group = prefix[0]

        ##

        def primary_mask(index: int) -> jax.Array:
            result = jnp.zeros((batch_size, sizes[index]), dtype=jnp.bool_)
            for group_id, table in enumerate(tables):
                if index == 1:
                    mask = jnp.any(table, axis=(2, 3))
                else:
                    unit = prefix[1]
                    valid_unit = (unit >= 0) & (unit < table.shape[1])
                    selected = table[batch, jnp.clip(unit, 0, table.shape[1] - 1)]
                    if index == 2:
                        mask = jnp.any(selected, axis=-1) & valid_unit[:, None]
                    else:
                        action = prefix[2]
                        valid_action = (action >= 0) & (action < table.shape[2])
                        mask = selected[batch, jnp.clip(action, 0, table.shape[2] - 1)]
                        mask &= (valid_unit & valid_action)[:, None]
                mask = jnp.pad(mask, ((0, 0), (0, sizes[index] - mask.shape[1])))
                result |= (group == group_id)[:, None] & mask
            dummy = jnp.arange(sizes[index])[None, :] == 0
            return result | (((group == 3) | (group == 4))[:, None] & dummy)

        ##

        def movement_mask(index: int) -> jax.Array:
            local_index = index - 4
            table = movement[local_index // 2]
            if local_index % 2 == 0:
                mask = jnp.any(table, axis=-1)
            else:
                speed = prefix[index - 1]
                valid_speed = (speed >= 0) & (speed < table.shape[1])
                mask = table[batch, jnp.clip(speed, 0, table.shape[1] - 1)]
                mask &= valid_speed[:, None]
            dummy = jnp.arange(mask.shape[1])[None, :] == 0
            return jnp.where((group == 4)[:, None], mask, dummy)

        ## Every recorded choice must belong to a legal preceding mask.
        valid = (group >= 0) & (group < 5)
        valid &= root[batch, jnp.clip(group, 0, 4)]
        for index in range(1, head):
            previous_mask = primary_mask(index) if index < 4 else movement_mask(index)
            choice = prefix[index]
            valid &= (choice >= 0) & (choice < previous_mask.shape[1])
            valid &= previous_mask[batch, jnp.clip(choice, 0, previous_mask.shape[1] - 1)]
        mask = primary_mask(head) if head < 4 else movement_mask(head)
        return valid[:, None] & mask

    ##

    def _aircraft_legal_choices(
        self,
        gamestate: GameState,
        aircraft: Merlin_Mk2 | Wildcat,
        config: dict[str, Any],
        is_merlin: bool,
        choice_size: int,
    ) -> jax.Array:
        """Own aircraft state and BLUE's reported contacts determine legality."""
        blue = gamestate.searcher
        choices = jnp.arange(choice_size)[None, None, :]
        available = (
            aircraft.active & (aircraft.afbf_time_left == 0)
            & (aircraft.resupply_time_left == 0) & (aircraft.etbol == 0)
        )[..., None]
        on_deck = aircraft.on_deck[..., None]
        airborne = (
            available & ~on_deck & aircraft.running_status[..., None]
            & (aircraft.endurance[..., None] > 0)
        )
        position = aircraft.grid_position[:, :, None, :]
        host_count = self.N_fr + self.N_wa if is_merlin else self.N_fr
        host_active = jnp.concatenate(
            (blue.type_23_frigates.active, blue.wave_class_rfas.active), axis=1,
        )[:, :host_count]
        host_positions = jnp.concatenate(
            (blue.type_23_frigates.grid_position, blue.wave_class_rfas.grid_position), axis=1,
        )[:, :host_count]
        host = aircraft.host_ship
        valid_host = (host >= 0) & (host < host_count)
        alive_host = jnp.take_along_axis(
            host_active, jnp.clip(host, 0, host_count - 1), axis=1,
        )
        launch = (
            available & on_deck & (valid_host & alive_host)[..., None]
            & ~aircraft.launched_this_turn[..., None]
            & (aircraft.has_flown | (aircraft.deck_alert_time_left > 0))[..., None]
            & (aircraft.endurance[..., None] > 0)
            & (choices <= int(config["maximum ammunition load"]))
            & (choices <= aircraft.remaining_stingrays[..., None])
        )
        radius = int(config["speed"]["squares"])
        side = 2 * radius + 1
        offsets = jnp.stack(
            (choices // side - radius, choices % side - radius), axis=-1,
        )
        cost = jnp.max(jnp.abs(offsets), axis=-1)
        destination = position + offsets
        move = (
            airborne & (choices < side ** 2) & (cost > 0)
            & (cost <= aircraft.turn_budget[..., None])
            & jnp.all(
                (destination >= 0) & (destination < jnp.array([self.width, self.height])),
                axis=-1,
            )
        )
        dip = jnp.zeros_like(move)
        if is_merlin:
            # The caller passes a Merlin here; use its typed fields directly.
            merlins = blue.merlin_mk2s
            previous = jnp.clip(merlins.dips_this_turn - 1, 0, 1)
            contacts = jnp.take_along_axis(
                merlins.dip_contacts, previous[..., None, None, None], axis=2,
            )[:, :, 0]
            classes = jnp.take_along_axis(
                merlins.dip_classification, previous[..., None, None], axis=2,
            )[:, :, 0]
            can_reclass = (merlins.dips_this_turn > 0) & jnp.any(
                (classes == 0) & jnp.all(jnp.abs(contacts - position) <= 1, axis=-1),
                axis=-1,
            )
            dip = (
                airborne & (aircraft.turn_budget[..., None] >= config["sonar"]["dip cost"])
                & (merlins.dips_this_turn[..., None] < 2)
                & ((choices == 0) | ((choices == 1) & can_reclass[..., None]))
            )

        contacts = jnp.concatenate(
            (blue.type_23_frigates.lfas_contacts.reshape(position.shape[0], -1, 2),
             blue.merlin_mk2s.dip_contacts.reshape(position.shape[0], -1, 2)), axis=1,
        )
        safe_contact = jnp.clip(jnp.arange(choice_size), 0, contacts.shape[1] - 1)
        targets = contacts[:, safe_contact, :][:, None, :, :]
        difference = targets - position
        in_range = (
            jnp.all(difference == 0, axis=-1) if is_merlin
            else jnp.all(jnp.abs(difference) <= 1, axis=-1)
        )
        shots_used = (
            jnp.sum(blue.merlin_mk2s.stingrays_fired_this_turn, axis=1)
            + jnp.sum(blue.wildcats.stingrays_fired_this_turn, axis=1)
        )[:, None, None]
        attack = (
            airborne & (aircraft.remaining_stingrays[..., None] > 0)
            & (aircraft.stingrays_fired_this_turn[..., None] < config["maximum ammunition load"])
            & (choices < contacts.shape[1]) & jnp.all(targets >= 0, axis=-1) & in_range
            & (shots_used < gamestate.evader.heli_targets.shape[1])
        )
        host_choices = jnp.arange(choice_size)
        safe_host = jnp.clip(host_choices, 0, host_count - 1)
        host_occupied = jnp.zeros((position.shape[0], choice_size), dtype=jnp.bool_)
        for other in (blue.merlin_mk2s, blue.wildcats):
            host_occupied |= jnp.any(
                (other.active & other.on_deck)[..., None]
                & (other.host_ship[..., None] == host_choices), axis=1,
            )
        host_permission = self.host_merlin if is_merlin else self.host_wildcat
        recover = (
            airborne & (choices < host_count)
            & host_active[:, safe_host][:, None, :]
            & host_permission[safe_host][None, None, :] & ~host_occupied[:, None, :]
            & jnp.all(position == host_positions[:, safe_host, :][:, None, :, :], axis=-1)
            & ~aircraft.recovered_this_turn[..., None]
        )
        permissions = self.action_permissions["merlin" if is_merlin else "wildcat"]
        masks = (
            available & on_deck & ~aircraft.has_flown[..., None] & (choices == 0),
            launch,
            move,
            dip,
            attack,
            recover,
            available & on_deck & aircraft.has_flown[..., None]
            & (valid_host & alive_host)[..., None] & (choices == 0),
        )
        turn = ((gamestate.turn == 0) & ~gamestate.done)[:, :, None, None]
        return jnp.stack(masks, axis=2) & permissions[None, None, :, None] & turn

    ##

    def _legal_choices_sea(self, gamestate: GameState) -> tuple[jax.Array, ...]:
        choice_size = self.get_action_mask_sizes_sea()[3]
        blue = gamestate.searcher
        frigates = blue.type_23_frigates
        batch_size = gamestate.turn.shape[0]
        choices = jnp.arange(choice_size)[None, None, :]
        contacts = jnp.concatenate(
            (frigates.lfas_contacts.reshape(batch_size, -1, 2),
             blue.merlin_mk2s.dip_contacts.reshape(batch_size, -1, 2)), axis=1,
        )
        target = contacts[:, jnp.clip(jnp.arange(choice_size), 0, contacts.shape[1] - 1)]
        target = target[:, None, :, :]
        shots_used = jnp.sum(
            self.Type_23_Frigate_dict["mtls"]["attacks per turn"] - frigates.mtls_turn_ammo,
            axis=1,
        )[:, None, None]
        lfas = frigates.lfas_ready[..., None] & ~frigates.lfas_on[..., None] & (choices == 0)
        mtls = (
            (frigates.mtls_turn_ammo[..., None] > 0) & (choices < contacts.shape[1])
            & jnp.all(target >= 0, axis=-1)
            & jnp.all(jnp.abs(target - frigates.grid_position[:, :, None, :]) <= 1, axis=-1)
            & (shots_used < gamestate.evader.mtls_targets.shape[1])
        )
        fr = jnp.stack((lfas, mtls), axis=2)
        fr &= self.action_permissions["frigate"][None, None, :, None]
        fr &= frigates.active[:, :, None, None]
        fr &= ((gamestate.turn == 0) & ~gamestate.done)[:, :, None, None]
        return (
            fr,
            self._aircraft_legal_choices(gamestate, blue.merlin_mk2s, self.Merlin_Mk2_dict, True, choice_size),
            self._aircraft_legal_choices(gamestate, blue.wildcats, self.Wildcat_dict, False, choice_size),
        )

    ##

    def _broadcast_legal(
        self,
        gamestate: GameState,
        vert_div: jax.Array,
        hori_div: jax.Array,
        shde_div: jax.Array,
    ) -> jax.Array:
        """Validate an explicitly supplied WSM amendment; never search for one."""
        red = gamestate.evader
        batch_size = gamestate.turn.shape[0]
        if (vert_div.shape != red.vert_div.shape or hori_div.shape != red.hori_div.shape
                or shde_div.shape != red.shde_div.shape):
            raise ValueError("WSM amendment shapes must match the current state.")
        for value in (vert_div, hori_div, shde_div):
            if not jnp.issubdtype(value.dtype, jnp.integer):
                raise TypeError("WSM amendments must contain integer indices.")
        positions = jnp.concatenate((red.kilo_ssks.grid_position, red.akula_ssns.grid_position), axis=1)
        active = jnp.concatenate((red.kilo_ssks.active, red.akula_ssns.active), axis=1)
        region_x = jnp.sum(positions[..., 0, None] >= vert_div[:, None, :], axis=-1)
        region_y = jnp.sum(positions[..., 1, None] >= hori_div[:, None, :], axis=-1)
        region = region_y * (vert_div.shape[1] + 1) + region_x
        allocations = shde_div[jnp.arange(batch_size)[:, None], region]
        assigned = allocations == jnp.arange(self.N_ki + self.N_ak)[None, :, None]
        legal = (
            (gamestate.turn == 1) & ~gamestate.done & ~red.comms_broadcast_done
            & self.eva["waterspace management"] & jnp.any(active, axis=1, keepdims=True)
            & jnp.all((shde_div >= 0) & (shde_div <= self.N_ki + self.N_ak), axis=(1, 2))[:, None]
            & jnp.all(~active | (jnp.sum(assigned, axis=-1) == 1), axis=1, keepdims=True)
        )
        for boundaries, limit in ((vert_div, self.width), (hori_div, self.height)):
            legal &= jnp.all((boundaries > 0) & (boundaries < limit), axis=1, keepdims=True)
            legal &= jnp.all(jnp.diff(boundaries, axis=1) > 0, axis=1, keepdims=True)
        return legal

    ##

    def _submarine_legal_choices(
        self,
        gamestate: GameState,
        units: Kilo_SSK | Akula_SSN,
        config: dict[str, Any],
        is_akula: bool,
        choice_size: int,
    ) -> jax.Array:
        red = gamestate.evader
        batch_size = gamestate.turn.shape[0]
        choices = jnp.arange(choice_size)[None, None, :]
        contacts = jnp.concatenate(
            (red.announced_frigates, red.kilo_ssks.periscope_contacts.reshape(batch_size, -1, 2),
             red.akula_ssns.periscope_contacts.reshape(batch_size, -1, 2),
             red.kilo_ssks.active_sensor_contacts.reshape(batch_size, -1, 2),
             red.akula_ssns.active_sensor_contacts.reshape(batch_size, -1, 2)), axis=1,
        )
        position = units.grid_position[:, :, None, :]
        shallow = units.depth[..., None] == 0
        masks = [
            shallow & config["periscope sensor"]["available"] & ~units.periscope_used[..., None] & (choices == 0),
            config["active sonar sensor"]["available"] & ~units.active_sonar_used[..., None] & (choices == 0),
        ]
        for name, default in (("torpedo", "3x3"), ("cruise missile", "13x13")):
            if name == "cruise missile" and not is_akula:
                break
            options = config[name]
            weapon = {**self.weapon_configs[options["weapon"]], **options}
            offsets = self._range_offsets(weapon, default)
            n_offsets = offsets.shape[0]
            is_square = choices < n_offsets
            square = position + offsets[jnp.clip(jnp.arange(choice_size), 0, n_offsets - 1)][None, None, :, :]
            target_contacts = contacts[:, jnp.clip(jnp.arange(choice_size) - n_offsets, 0, contacts.shape[1] - 1)]
            target = jnp.where(is_square[..., None], square, target_contacts[:, None, :, :])
            in_range = jnp.any(
                jnp.all(target[..., None, :] - position[..., None, :] == offsets, axis=-1), axis=-1,
            )
            if name == "torpedo":
                remaining, allowance = units.torpedoes_remaining, units.torpedoes_turn_ammo
                storage = units.torpedo_hit_rolls.shape[-1]
            else:
                akulas = red.akula_ssns
                remaining, allowance = akulas.cruise_missiles_remaining, akulas.cruise_missiles_turn_ammo
                storage = akulas.cruise_missile_hit_rolls.shape[-1]
            shot = int(weapon["shots per turn"]) - allowance
            masks.append(
                (choices < n_offsets + contacts.shape[1])
                & jnp.all((target >= 0) & (target < jnp.array([self.width, self.height])), axis=-1)
                & in_range & (is_square | jnp.all(target_contacts[:, None, :, :] >= 0, axis=-1))
                & (remaining[..., None] > 0) & (allowance[..., None] > 0)
                & (shot[..., None] >= 0) & (shot[..., None] < int(weapon["shots per turn"]))
                & (shot[..., None] < storage) & (shallow | weapon["can fire from deep"])
            )
        if not is_akula:
            masks.append(shallow & ~red.kilo_ssks.snorting[..., None] & (choices == 0))
        permission = self.action_permissions["akula" if is_akula else "kilo"]
        return (
            jnp.stack(masks, axis=2) & permission[None, None, :, None]
            & units.active[:, :, None, None]
            & ((gamestate.turn == 1) & ~gamestate.done)[:, :, None, None]
        )

    ##

    def _legal_choices_eva(
        self,
        gamestate: GameState,
        waterspace: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    ) -> tuple[jax.Array, ...]:
        choice_size = self.get_action_mask_sizes_eva()[3]
        red = gamestate.evader
        if waterspace is None:
            waterspace = (red.vert_div, red.hori_div, red.shde_div)
        broadcast = self._broadcast_legal(gamestate, *waterspace)
        shared = (
            broadcast[:, :, None, None]
            & (jnp.arange(4)[None, None, :, None] == 0)
            & (jnp.arange(choice_size)[None, None, None, :] == 0)
        )
        return (
            self._submarine_legal_choices(gamestate, red.kilo_ssks, self.Kilo_SSK_dict, False, choice_size),
            self._submarine_legal_choices(gamestate, red.akula_ssns, self.Akula_SSN_dict, True, choice_size),
            shared,
        )

    ##

    def get_action_mask_sea(
        self,
        gamestate: GameState,
        prefix: tuple[jax.Array, ...] = (),
    ) -> jax.Array:
        """Return BLUE's next-head mask, including finish speed/course heads.

        Route group 4 to finish_turn_sea, and groups 0..3 to step_turn_sea.
        Only own state and BLUE-accessible contacts enter these masks.
        """
        return self._next_action_mask(
            gamestate, prefix, self._legal_choices_sea(gamestate), self.get_action_mask_sizes_sea(),
            self._movement_choices_sea(gamestate), 0,
        )

    ##

    def get_action_mask_eva(
        self,
        gamestate: GameState,
        prefix: tuple[jax.Array, ...] = (),
        *,
        waterspace: tuple[jax.Array, jax.Array, jax.Array] | None = None,
    ) -> jax.Array:
        """Return RED's next-head mask; optional WSM is an explicit candidate.

        Without a candidate, group 2 broadcasts the current allocation.
        Group 4 finishes using appended speed/course heads. The caller routes
        that group to finish_turn_eva rather than step_turn_eva. A WSM amendment
        is a separate group-2 action; finish uses the current state's allocation.
        """
        return self._next_action_mask(
            gamestate, prefix, self._legal_choices_eva(gamestate, waterspace), self.get_action_mask_sizes_eva(),
            self._movement_choices_eva(gamestate), 1,
        )

    ##

    def _selected_action_legal(
        self,
        tables: tuple[jax.Array, ...],
        group: jax.Array,
        unit: jax.Array,
        action: jax.Array,
        choice: jax.Array,
    ) -> jax.Array:
        """Use the same choice tables for execution and public masks."""
        group, unit, action, choice = (value.reshape(-1) for value in (group, unit, action, choice))
        batch = jnp.arange(group.shape[0])
        legal = jnp.zeros_like(group, dtype=jnp.bool_)
        for group_id, table in enumerate(tables):
            valid = (
                (group == group_id) & (unit >= 0) & (unit < table.shape[1])
                & (action >= 0) & (action < table.shape[2])
                & (choice >= 0) & (choice < table.shape[3])
            )
            selected = table[
                batch, jnp.clip(unit, 0, table.shape[1] - 1),
                jnp.clip(action, 0, table.shape[2] - 1), jnp.clip(choice, 0, table.shape[3] - 1),
            ]
            legal |= valid & selected
        return legal[:, None]

    ##

    def _apply_damage(self, units, damage):
        health = jnp.maximum(units.health - damage, 0).astype(units.health.dtype)
        return units._replace(health = health, active = units.active & (health > 0))

    ##

    @overload
    def _pack_contacts(
        self,
        positions: jnp.ndarray,
        ids: jnp.ndarray,
        classification: None = None,
        sentinel: int | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray]: ...

    ##

    @overload
    def _pack_contacts(
        self,
        positions: jnp.ndarray,
        ids: jnp.ndarray,
        classification: jnp.ndarray,
        sentinel: int | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: ...

    ##

    def _pack_contacts(
        self,
        positions: jnp.ndarray,
        ids: jnp.ndarray,
        classification: jnp.ndarray | None = None,
        sentinel: int | None = None,
    ) -> tuple[jnp.ndarray, jnp.ndarray] | tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Pack valid slots first without changing their already-randomized relative order."""
        if sentinel is None:
            sentinel = self.N_R
        order = jnp.argsort(ids == sentinel, axis=-1, stable=True)
        positions = jnp.take_along_axis(positions, order[..., None], axis=-2)
        ids = jnp.take_along_axis(ids, order, axis=-1)
        if classification is None:
            return positions, ids
        return positions, ids, jnp.take_along_axis(classification, order, axis=-1)

    ##

    def _depth(self, wsm, positions, ids, active):
        """Find allocated depth; supports extra candidate speed/course axes."""
        extra = (1,) * (positions.ndim - 2)
        vert = wsm.vert_div.reshape((positions.shape[0],) + extra + (wsm.vert_div.shape[1],))
        hori = wsm.hori_div.reshape((positions.shape[0],) + extra + (wsm.hori_div.shape[1],))
        region_x = jnp.sum(positions[..., 0, None] >= vert, axis=-1)
        region_y = jnp.sum(positions[..., 1, None] >= hori, axis=-1)
        region = region_y * (wsm.vert_div.shape[1] + 1) + region_x
        batch = jnp.arange(positions.shape[0]).reshape(
            (positions.shape[0],) + (1,) * (region.ndim - 1)
        )
        allocation = wsm.shde_div[batch, region]
        shaped_ids = ids.reshape((1, ids.shape[0]) + (1,) * (region.ndim - 2))
        assigned = allocation == shaped_ids[..., None]
        legal = ~active | (jnp.sum(assigned, axis=-1) == 1)
        return jnp.argmax(assigned, axis=-1).astype(jnp.int8), legal

    ##

    def _passive_reports(self, positions, active, speed, cfg, round):
        """Report unique departure rows/columns for detectable speeds."""
        values = tuple(cfg["speeds"].get("detectable", {}).values())
        detectable = jnp.zeros_like(active)
        for value in values:
            detectable = detectable | (speed == value)
        report = active & detectable
        size = positions.shape[1]

        ##

        def unique_coordinate(coordinate):
            candidates = jnp.where(report, coordinate, 24).astype(jnp.int32)
            ordered = jnp.sort(candidates, axis=1)
            previous = jnp.concatenate([jnp.full((ordered.shape[0], 1), -1), ordered[:, :-1]], axis=1)
            return jnp.sort(jnp.where(ordered != previous, ordered, 24), axis=1)[:, :size]

        rows = unique_coordinate(positions[..., 1])
        cols = unique_coordinate(positions[..., 0])
        return (jnp.where(round % 2 == 0, rows, 24),
                jnp.where(round % 2 == 1, cols, 24))

    ##

    def _terminal_status(self, gamestate: GameState) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Return BLUE-win and unreachable-goal flags, one per batch row."""
        if self.meu_type == "wave class rfa":
            units = gamestate.searcher.wave_class_rfas
            maximum_speed = jnp.max(self.speeds_wa)
        else:
            units = gamestate.searcher.type_23_frigates
            maximum_speed = jnp.max(self.speeds_fr)
        meu = jax.tree.map(lambda value: value[:, :1], units)
        reached = jnp.any(meu.grid_position[..., 1, None] == self.goal_rows, axis=-1)
        arrived = jnp.any(meu.active & reached, axis=1, keepdims=True)
        # A round has one BLUE movement; include this round only before BLUE finishes.
        moves_left = jnp.maximum(
            self.GAME_SETTING["termination step"] - gamestate.round
            + (gamestate.turn == 0).astype(jnp.int32), 0
        )
        distance = jnp.min(jnp.abs(meu.position[..., 1, None] - self.goal_rows), axis=-1)
        # Rounding uses floor(y + 0.5); equality at the upper half-square is outside.
        required = jnp.ceil(jnp.maximum(distance - 0.5 + 1e-6, 0) / jnp.maximum(maximum_speed, 1e-6))
        can_reach = jnp.any(
            meu.active & (reached | ((maximum_speed > 0) & (required <= moves_left))),
            axis=1, keepdims=True
        )
        submarines_alive = (
            jnp.any(gamestate.evader.kilo_ssks.active, axis=1, keepdims=True)
            | jnp.any(gamestate.evader.akula_ssns.active, axis=1, keepdims=True)
        )
        return arrived | (~submarines_alive & can_reach), ~can_reach

    ##

    def _terminal(self, gamestate: GameState, deadline=False) -> GameState:
        """End immediately on arrival, impossibility, or elimination of the last submarine."""
        blue_won, unreachable = self._terminal_status(gamestate)
        return gamestate._replace(done=gamestate.done | blue_won | unreachable | deadline)

    ##

    def _pack_exposure_contacts(
        self, positions: jnp.ndarray, ids: jnp.ndarray, detectors: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Keep detector flags aligned with packed public contact slots."""
        order = jnp.argsort(ids == self.N_R, axis=1, stable=True)
        return (
            jnp.take_along_axis(positions, order[..., None], axis=1),
            jnp.take_along_axis(ids, order, axis=1),
            jnp.take_along_axis(detectors, order[..., None], axis=1),
        )

    ##

    def reset(
        self, 
        sampled_sea_dep: Deployment_Searcher, 
        sampled_eva_dep: Deployment_Evader,
    ): # -> GameState
        """Deploy fully fuelled, armed aircraft with the full deck-alert allowance."""

        B = sampled_sea_dep.sample_pos_fr.shape[0]
        
        ## Check deployment
        for positions, count in (
            (sampled_sea_dep.sample_pos_fr, self.N_fr),
            (sampled_sea_dep.sample_pos_wa, self.N_wa),
            (sampled_sea_dep.sample_pos_mv, self.N_mv),
            (sampled_eva_dep.sample_pos_ki, self.N_ki),
            (sampled_eva_dep.sample_pos_ak, self.N_ak),
            (sampled_eva_dep.sample_pos_no, self.N_no),
        ):
            if positions.shape != (B, count, 2):
                raise ValueError("Invalid deployment position shape.")
            checkify.check(jnp.all((positions >= 0) & (positions < self.width)
                                  & (positions == jnp.floor(positions))),
                           "Deployment positions must be integer board squares.")
        for positions in (sampled_sea_dep.sample_pos_fr, sampled_sea_dep.sample_pos_wa, sampled_sea_dep.sample_pos_mv):
            rows = jnp.array(self.GAME_SETTING["ASW commander"]["starting rows"]) - 1
            checkify.check(jnp.all(jnp.any(positions[..., 1, None] == rows, axis=-1)),
                           "BLUE controlled ships must start in their permitted rows.")
        for positions in (sampled_eva_dep.sample_pos_ki, sampled_eva_dep.sample_pos_ak):
            rows = jnp.array(self.GAME_SETTING["Submarine commander"]["starting rows"]) - 1
            checkify.check(jnp.all(jnp.any(positions[..., 1, None] == rows, axis=-1)),
                           "Submarines must start in their permitted rows.")
        if sampled_sea_dep.sample_host_me.shape != (B, self.N_me):
            raise ValueError("sample_host_me must contain one host index per Merlin.")
        if sampled_sea_dep.sample_host_wi.shape != (B, self.N_wi):
            raise ValueError("sample_host_wi must contain one host index per Wildcat.")
        hosts = jnp.concatenate([sampled_sea_dep.sample_host_me, sampled_sea_dep.sample_host_wi], axis=1)
        checkify.check(jnp.all((sampled_sea_dep.sample_host_me >= 0)
                              & (sampled_sea_dep.sample_host_me < self.N_fr + self.N_wa)),
                       "Invalid Merlin host.")
        checkify.check(jnp.all((sampled_sea_dep.sample_host_wi >= 0)
                              & (sampled_sea_dep.sample_host_wi < self.N_fr)),
                       "Wildcats must start on frigates.")
        occupancy = jnp.sum(hosts[..., None] == jnp.arange(self.N_fr + self.N_wa), axis=1)
        checkify.check(jnp.all(occupancy <= self.host_capacity[None, :]),
                       "Deployment exceeds aircraft deck capacity.")
        safe_me = jnp.clip(sampled_sea_dep.sample_host_me, 0, self.N_fr + self.N_wa - 1)
        safe_wi = jnp.clip(sampled_sea_dep.sample_host_wi, 0, self.N_fr - 1)
        checkify.check(jnp.all(self.host_merlin[safe_me]), "This ship cannot host Merlin.")
        checkify.check(jnp.all(self.host_wildcat[safe_wi]), "This frigate cannot host Wildcat.")

        wsm = sampled_eva_dep
        n_vert = self.GAME_SETTING["Submarine commander"]["num vertical divisions"]
        n_hori = self.GAME_SETTING["Submarine commander"]["num horizontal divisions"]
        if (wsm.vert_div.shape != (B, n_vert) or wsm.hori_div.shape != (B, n_hori)
                or wsm.shde_div.shape != (B, (n_vert + 1) * (n_hori + 1), 2)):
            raise ValueError("Invalid deployment waterspace shapes.")
        for boundaries, limit in ((wsm.vert_div, self.width), (wsm.hori_div, self.height)):
            checkify.check(jnp.all((boundaries > 0) & (boundaries < limit)
                                  & (boundaries == jnp.floor(boundaries)))
                           & jnp.all(jnp.diff(boundaries, axis=1) > 0),
                           "Waterspace boundaries must be increasing interior grid boundaries.")
        checkify.check(jnp.all((wsm.shde_div >= 0) & (wsm.shde_div <= self.N_ki + self.N_ak)
                              & (wsm.shde_div == jnp.floor(wsm.shde_div))),
                       "Invalid waterspace submarine allocation IDs.")

        ## TEAM Searcher
        # Searcher frigates
        type_23_frigates = Type_23_Frigate(

            active = jnp.ones((B, self.N_fr), dtype=jnp.bool_), # (B, N): whether the ship is active
            position = sampled_sea_dep.sample_pos_fr.astype(jnp.float32),               # (B, N, 2): position on the board
            grid_position = sampled_sea_dep.sample_pos_fr.astype(jnp.int32),               # (B, N, 2): position on the board
            course = jnp.broadcast_to(
                jnp.array([0, -1], dtype=jnp.int8),
                (B, self.N_fr, 2)
            ),  
            speed = jnp.zeros((B, self.N_fr), dtype=jnp.float16),                  # (B, N): current speed

            health = (
                self.Type_23_Frigate_dict["health"] * jnp.ones((B, self.N_fr), dtype=jnp.float16)
            ),          # (B, N): hits required to destroy the ship
            
            lfas_ready = jnp.zeros((B, self.N_fr), dtype=jnp.bool_),                 # (B, N): whether speed allows LFAS activation
            lfas_on = jnp.zeros((B, self.N_fr), dtype=jnp.bool_), # (B, N_fr): whether LFAS is currently on; activation requires it to be off
            lfas_contacts = jnp.full((B, self.N_fr, self.N_R, 2), -1, dtype=jnp.int32), # (B, N_fr, N_red_units, 2): contact positions (x, y) in randomly assigned slots to conceal unit identity; (-1, -1) indicates an unused slot
            
            mtls_turn_ammo = jnp.full((B, self.N_fr), self.Type_23_Frigate_dict["mtls"]["attacks per turn"], dtype=jnp.int32), # (B, N_fr): MTLS shots remaining this turn; reset to 2 at turn start
            mtls_hit_rolls = jnp.zeros((B, self.N_fr, self.Type_23_Frigate_dict["mtls"]["attacks per turn"]), dtype=jnp.bool_) # (B, N_fr, 2): hit-roll results per frigate shot, in firing order; False for misses or unused slots
                
        ) 
        # Searcher rfa
        wave_class_rfas = Wave_Class_RFA(

            active = jnp.ones((B, self.N_wa), dtype = jnp.bool_), # (B, N): whether the ship is active
            position = sampled_sea_dep.sample_pos_wa.astype(jnp.float32),               # (B, N, 2): position on the board
            grid_position = sampled_sea_dep.sample_pos_wa.astype(jnp.int32),               # (B, N, 2): position on the board
            course = jnp.broadcast_to(
                jnp.array([0, -1], dtype=jnp.int8), 
                (B, self.N_wa, 2)
            ),                  # (B, N, 2): current course
            speed = jnp.zeros((B, self.N_wa), dtype=jnp.float16), # (B, N): current speed

            health = (
                self.Wave_Class_RFA_dict["health"] * jnp.ones((B, self.N_wa), dtype=jnp.float16)
            )

        )
        # Merchant vessel
        merchant_vessels = Merchant_Vessel(

            active = jnp.ones((B, self.N_mv), dtype=jnp.bool_),
            position = sampled_sea_dep.sample_pos_mv.astype(jnp.float32),              # (B, N, 2): position on the board
            grid_position = sampled_sea_dep.sample_pos_mv.astype(jnp.int32),               # (B, N, 2): position on the board
            course = jnp.broadcast_to(
                jnp.asarray(self.Merchant_Vessel_dict["course"], dtype=jnp.int8), 
                (B, self.N_mv, 2)
            ),               # (B, N, 2): current course
            speed = jnp.full((B, self.N_mv), self.Merchant_Vessel_dict["speeds"]["detectable"]["fixed speed"], dtype=jnp.float16),              # (B, N): current speed

            health = (
                self.Merchant_Vessel_dict["health"] * jnp.ones((B, self.N_mv), dtype=jnp.float16)
            )         # (B, N): hits required to destroy the ship

        )

        ## Merlin aircraft
        pos_ships = jnp.concatenate(
            [
                sampled_sea_dep.sample_pos_fr,
                sampled_sea_dep.sample_pos_wa,
            ],
            axis=1
        )

        host_me = sampled_sea_dep.sample_host_me.astype(jnp.int32)

        merlin_mk2s = Merlin_Mk2(

            active = jnp.ones(
                (B, self.N_me),
                dtype=jnp.bool_
            ),
            grid_position = jnp.take_along_axis(
                pos_ships,
                host_me[..., None],
                axis=1
            ).astype(jnp.int32),
            turn_budget = jnp.full(
                (B, self.N_me),
                self.GAME_SETTING["ASW commander"]["merlin square budget"],
                dtype=jnp.int32
            ),
            dips_this_turn = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.int32
            ),

            endurance = jnp.full(
                (B, self.N_me),
                self.Merlin_Mk2_dict["endurance"]["0 ammo"],
                dtype=jnp.float32
            ),

            on_deck = jnp.ones(
                (B, self.N_me),
                dtype=jnp.bool_
            ),
            running_status = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.bool_
            ),
            host_ship = host_me,
            afbf_time_left = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.int32
            ),
            deck_alert_time_left = jnp.full(
                (B, self.N_me),
                self.Merlin_Mk2_dict["maximum time at deck alert"],
                dtype=jnp.int32
            ),
            resupply_time_left = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.int32
            ),
            etbol = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.int32
            ),

            remaining_stingrays = jnp.full(
                (B, self.N_me),
                self.Merlin_Mk2_dict["maximum ammunition load"],
                dtype=jnp.int32
            ),
            has_flown = jnp.zeros((B, self.N_me), dtype=jnp.bool_),
            stingrays_fired_this_turn = jnp.zeros((B, self.N_me), dtype=jnp.int32),
            stingray_hit_rolls = jnp.zeros(
                (
                    B,
                    self.N_me,
                    self.Merlin_Mk2_dict["maximum ammunition load"],
                ),
                dtype=jnp.bool_
            ),

            launched_this_turn = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.bool_
            ),
            recovered_this_turn = jnp.zeros(
                (B, self.N_me),
                dtype=jnp.bool_
            ),

            dip_contacts = jnp.full(
                (B, self.N_me, 2, self.N_R, 2),
                -1,
                dtype=jnp.int32
            ),
            dip_classification = jnp.full(
                (B, self.N_me, 2, self.N_R),
                -1,
                dtype=jnp.int32
            )

        )
        # Wildcat aircraft
        host_wi = sampled_sea_dep.sample_host_wi.astype(jnp.int32)

        wildcats = Wildcat(

            active = jnp.ones(
                (B, self.N_wi),
                dtype=jnp.bool_
            ),
            grid_position = jnp.take_along_axis(
                pos_ships,
                host_wi[..., None],
                axis=1
            ).astype(jnp.int32),
            turn_budget = jnp.full(
                (B, self.N_wi),
                self.GAME_SETTING["ASW commander"]["wildcat square budget"],
                dtype=jnp.int32
            ),

            endurance = jnp.full(
                (B, self.N_wi),
                self.Wildcat_dict["endurance"]["0 ammo"],
                dtype=jnp.float32
            ),

            on_deck = jnp.ones(
                (B, self.N_wi),
                dtype=jnp.bool_
            ),
            running_status = jnp.zeros(
                (B, self.N_wi),
                dtype=jnp.bool_
            ),
            host_ship = host_wi,
            afbf_time_left = jnp.zeros(
                (B, self.N_wi),
                dtype=jnp.int32
            ),
            deck_alert_time_left = jnp.full(
                (B, self.N_wi),
                self.Wildcat_dict["maximum time at deck alert"],
                dtype=jnp.int32
            ),
            resupply_time_left = jnp.zeros(
                (B, self.N_wi),
                dtype=jnp.int32
            ),
            etbol = jnp.zeros(
                (B, self.N_wi),
                dtype=jnp.int32
            ),

            remaining_stingrays = jnp.full(
                (B, self.N_wi),
                self.Wildcat_dict["maximum ammunition load"],
                dtype=jnp.int32
            ),
            has_flown = jnp.zeros((B, self.N_wi), dtype=jnp.bool_),
            stingrays_fired_this_turn = jnp.zeros((B, self.N_wi), dtype=jnp.int32),
            stingray_hit_rolls = jnp.zeros(
                (
                    B,
                    self.N_wi,
                    self.Wildcat_dict["maximum ammunition load"],
                ),
                dtype=jnp.bool_
            ),

            launched_this_turn = jnp.zeros(
                (B, self.N_wi),
                dtype=jnp.bool_
            ),
            recovered_this_turn = jnp.zeros(
                (B, self.N_wi),
                dtype=jnp.bool_
            )

        )
        # Searcher
        searcher = Searcher(

            ## Units
            type_23_frigates = type_23_frigates,
            wave_class_rfas = wave_class_rfas,
            merchant_vessels = merchant_vessels,
            merlin_mk2s = merlin_mk2s,
            wildcats = wildcats,

            ## Shared information
            passive_sonar_rows = jnp.full(
                (B, self.N_ki + self.N_ak),
                24,
                dtype=jnp.int32
            ),
            passive_sonar_cols = jnp.full(
                (B, self.N_ki + self.N_ak),
                24,
                dtype=jnp.int32
            ),
            sub_colored_squares = jnp.zeros(
                (B, 5, 5),
                dtype=jnp.bool_
            ),
            rise_contacts = jnp.full(
                (B, self.N_ki + self.N_ak, 2),
                -1,
                dtype=jnp.int32
            ),
            slameye_contacts = jnp.full(
                (B, self.N_ak, 2),
                -1,
                dtype=jnp.int32
            ),

            rise_contact_detectors = jnp.zeros(
                (B, self.N_ki + self.N_ak, self.N_me + self.N_wi), dtype=jnp.bool_
            ),
            slameye_contact_detectors = jnp.zeros(
                (B, self.N_ak, self.N_me + self.N_wi), dtype=jnp.bool_
            ),

            ## BLUE units detected by RED
            periscope_contacts_id = jnp.full(
                (
                    B,
                    self.N_ki + self.N_ak,
                    self.N_fr + self.N_wa + self.N_mv,
                ),
                self.N_fr + self.N_wa + self.N_mv,
                dtype=jnp.int32
            ),
            active_sensor_contacts_id = jnp.full(
                (
                    B,
                    self.N_ki + self.N_ak,
                    self.N_fr + self.N_wa + self.N_mv,
                ),
                self.N_fr + self.N_wa + self.N_mv,
                dtype=jnp.int32
            )

        )
        ## TEAM Evader
        ## Kilo depth from waterspace management
        waterspace_management = sampled_eva_dep
        positions_ki = sampled_eva_dep.sample_pos_ki

        region_x = jnp.sum(
            positions_ki[..., 0, None]
            >= waterspace_management.vert_div[:, None, :],
            axis=-1
        )
        region_y = jnp.sum(
            positions_ki[..., 1, None]
            >= waterspace_management.hori_div[:, None, :],
            axis=-1
        )

        region_ki = (
            region_y * (waterspace_management.vert_div.shape[1] + 1)
            + region_x
        ) # (B, N_ki)

        allocation_ki = waterspace_management.shde_div[
            jnp.arange(B)[:, None],
            region_ki,
            :
        ] # (B, N_ki, N_depth)

        assigned_ki = (
            allocation_ki
            == jnp.arange(self.N_ki)[None, :, None]
        )

        checkify.check(
            jnp.all(jnp.sum(assigned_ki, axis=-1) == 1),
            "Each Kilo must have exactly one depth allocation in its starting region."
        )

        depth_ki = jnp.argmax(
            assigned_ki,
            axis=-1
        ).astype(jnp.int8) # (B, N_ki): 0 = shallow, 1 = deep
        # Submarines 
        kilo_ssks = Kilo_SSK(

            active = jnp.ones(
                (B, self.N_ki),
                dtype=jnp.bool_
            ),
            position = sampled_eva_dep.sample_pos_ki.astype(jnp.float32),
            grid_position = sampled_eva_dep.sample_pos_ki.astype(jnp.int32),
            course = jnp.broadcast_to(
                jnp.array([0, 1], dtype=jnp.int8),
                (B, self.N_ki, 2)
            ),
            speed = jnp.zeros(
                (B, self.N_ki),
                dtype=jnp.float32
            ),
            depth = depth_ki.astype(jnp.int8),

            mast_exposed = jnp.zeros(
                (B, self.N_ki),
                dtype=jnp.bool_
            ),
            battery = jnp.full(
                (B, self.N_ki),
                self.Kilo_SSK_dict["battery"]["full charge"],
                dtype=jnp.int32
            ),
            snorting = jnp.zeros(
                (B, self.N_ki),
                dtype=jnp.bool_
            ),
            periscope_used = jnp.zeros(
                (B, self.N_ki),
                dtype=jnp.bool_
            ),

            active_sonar_used = jnp.zeros(
                (B, self.N_ki),
                dtype=jnp.bool_
            ),

            torpedoes_turn_ammo = jnp.full(
                (B, self.N_ki),
                self.Kilo_SSK_dict["torpedo"]["shots per turn"],
                dtype=jnp.int32
            ),
            torpedoes_remaining = jnp.full(
                (B, self.N_ki),
                self.Kilo_SSK_dict["torpedo"]["ammunition"],
                dtype=jnp.int32
            ),
            torpedo_hit_rolls = jnp.zeros(
                (
                    B,
                    self.N_ki,
                    self.Kilo_SSK_dict["torpedo"]["shots per turn"],
                ),
                dtype=jnp.bool_
            ),

            health = jnp.full(
                (B, self.N_ki),
                self.Kilo_SSK_dict["health"],
                dtype=jnp.float16
            ),

            periscope_contacts = jnp.full(
                (
                    B,
                    self.N_ki,
                    self.N_fr + self.N_wa + self.N_mv,
                    2,
                ),
                -1,
                dtype=jnp.int32
            ),
            periscope_classification = jnp.full(
                (
                    B,
                    self.N_ki,
                    self.N_fr + self.N_wa + self.N_mv,
                ),
                -1,
                dtype=jnp.int32
            ),
            active_sensor_contacts = jnp.full(
                (
                    B,
                    self.N_ki,
                    self.N_fr + self.N_wa + self.N_mv,
                    2,
                ),
                -1,
                dtype=jnp.int32
            )

        )
        ##
        ## Akula depth from waterspace management
        waterspace_management = sampled_eva_dep
        positions_ak = sampled_eva_dep.sample_pos_ak

        region_x = jnp.sum(
            positions_ak[..., 0, None]
            >= waterspace_management.vert_div[:, None, :],
            axis=-1
        )
        region_y = jnp.sum(
            positions_ak[..., 1, None]
            >= waterspace_management.hori_div[:, None, :],
            axis=-1
        )

        region_ak = (
            region_y * (waterspace_management.vert_div.shape[1] + 1)
            + region_x
        )

        allocation_ak = waterspace_management.shde_div[
            jnp.arange(B)[:, None],
            region_ak,
            :
        ]

        assigned_ak = (
            allocation_ak
            == (self.N_ki + jnp.arange(self.N_ak))[None, :, None]
        )

        checkify.check(
            jnp.all(jnp.sum(assigned_ak, axis=-1) == 1),
            "Each Akula must have exactly one depth allocation in its starting region."
        )

        depth_ak = jnp.argmax(
            assigned_ak,
            axis=-1
        ).astype(jnp.int8)

        ## Akula submarines
        akula_ssns = Akula_SSN(

            active = jnp.ones((B, self.N_ak), dtype=jnp.bool_),
            position = positions_ak.astype(jnp.float32),
            grid_position = positions_ak.astype(jnp.int32),
            course = jnp.broadcast_to(
                jnp.array([0, 1], dtype=jnp.int8),
                (B, self.N_ak, 2)
            ),
            speed = jnp.zeros((B, self.N_ak), dtype=jnp.float32),
            depth = depth_ak,

            mast_exposed = jnp.zeros((B, self.N_ak), dtype=jnp.bool_),
            periscope_used = jnp.zeros((B, self.N_ak), dtype=jnp.bool_),

            active_sonar_used = jnp.zeros((B, self.N_ak), dtype=jnp.bool_),

            torpedoes_turn_ammo = jnp.full(
                (B, self.N_ak),
                self.Akula_SSN_dict["torpedo"]["shots per turn"],
                dtype=jnp.int32
            ),
            torpedoes_remaining = jnp.full(
                (B, self.N_ak),
                self.Akula_SSN_dict["torpedo"]["ammunition"],
                dtype=jnp.int32
            ),
            torpedo_hit_rolls = jnp.zeros(
                (
                    B,
                    self.N_ak,
                    self.Akula_SSN_dict["torpedo"]["shots per turn"],
                ),
                dtype=jnp.bool_
            ),
            cruise_missiles_turn_ammo = jnp.full(
                (B, self.N_ak),
                self.Akula_SSN_dict["cruise missile"]["shots per turn"],
                dtype=jnp.int32
            ),
            cruise_missiles_remaining = jnp.full(
                (B, self.N_ak),
                self.Akula_SSN_dict["cruise missile"]["ammunition"],
                dtype=jnp.int32
            ),
            cruise_missile_hit_rolls = jnp.zeros(
                (
                    B,
                    self.N_ak,
                    self.Akula_SSN_dict["cruise missile"]["shots per turn"],
                ),
                dtype=jnp.bool_
            ),

            health = jnp.full(
                (B, self.N_ak),
                self.Akula_SSN_dict["health"],
                dtype=jnp.float16
            ),

            periscope_contacts = jnp.full(
                (B, self.N_ak, self.N_fr + self.N_wa + self.N_mv, 2),
                -1,
                dtype=jnp.int32
            ),
            periscope_classification = jnp.full(
                (B, self.N_ak, self.N_fr + self.N_wa + self.N_mv),
                -1,
                dtype=jnp.int32
            ),
            active_sensor_contacts = jnp.full(
                (B, self.N_ak, self.N_fr + self.N_wa + self.N_mv, 2),
                -1,
                dtype=jnp.int32
            )

        )
        ##
        nonsubs = NonSub(
            
            active = jnp.ones((B, self.N_no), dtype = jnp.bool_), # (B, N): whether the unit is active
            grid_position = sampled_eva_dep.sample_pos_no.astype(jnp.int32),               # (B, N, 2): position on the board
            health = jnp.full(
                (B, self.N_no), self.NonSub_dict["health"], dtype=jnp.float16
            )          # (B, N): hits required to destroy the unit
        
        )
        ## Evader
        evader = Evader(

            ## Units
            kilo_ssks = kilo_ssks,
            akula_ssns = akula_ssns,
            nonsubs = nonsubs,
            vert_div = waterspace_management.vert_div,
            hori_div = waterspace_management.hori_div,
            shde_div = waterspace_management.shde_div,

            ## Shared information
            comms_broadcast_done = jnp.zeros(
                (B, 1),
                dtype=jnp.bool_
            ),
            passive_sonar_rows = jnp.full(
                (B, self.N_fr + self.N_wa + self.N_mv),
                24,
                dtype=jnp.int32
            ),
            passive_sonar_cols = jnp.full(
                (B, self.N_fr + self.N_wa + self.N_mv),
                24,
                dtype=jnp.int32
            ),
            heli_colored_squares = jnp.zeros(
                (B, 5, 5),
                dtype=jnp.bool_
            ),
            announced_frigates = jnp.full(
                (B, self.N_fr, 2),
                -1,
                dtype=jnp.int32
            ),
            mtls_squares = jnp.full(
                (B, self.N_fr * 2, 2),
                -1,
                dtype=jnp.int32
            ),
            mtls_targets = jnp.full(
                (B, self.N_fr * 2),
                self.N_R,
                dtype=jnp.int32
            ),
            merlin_squares = jnp.full(
                (B, self.N_me, 2, 2),
                -1,
                dtype=jnp.int32
            ),
            heli_squares = jnp.full(
                (B, (self.N_me + self.N_wi) * 2, 2),
                -1,
                dtype=jnp.int32
            ),
            heli_target_squares = jnp.full(
                (B, (self.N_me + self.N_wi) * 2, 2),
                -1,
                dtype=jnp.int32
            ),
            heli_targets = jnp.full(
                (B, (self.N_me + self.N_wi) * 2),
                self.N_R,
                dtype=jnp.int32
            ),

            ## RED units detected by BLUE
            lfas_contacts_id = jnp.full(
                (B, self.N_fr, self.N_R),
                self.N_R,
                dtype=jnp.int32
            ),
            dip_contacts_id = jnp.full(
                (B, self.N_me, 2, self.N_R),
                self.N_R,
                dtype=jnp.int32
            ),
            rise_contacts_id = jnp.full(
                (B, self.N_ki + self.N_ak),
                self.N_R,
                dtype=jnp.int32
            ),
            slameye_contacts_id = jnp.full(
                (B, self.N_ak),
                self.N_R,
                dtype=jnp.int32
            )

        )
        ##
        gamestate = GameState(

            ## Step, time, and done 
            round = jnp.ones((B, 1), dtype=jnp.int32), 
            turn = jnp.zeros((B, 1), dtype=jnp.int8),
            time = jnp.zeros((B, 1), dtype=jnp.int16),
            done = jnp.zeros((B, 1), dtype=jnp.bool_),

           # TEAM Searcher 
            searcher = searcher,

            # TEAM Evader  
            evader = evader

        )
        
        ## reset return ##
        return self._terminal(gamestate)

    ##

    def reset_done(
        self, 
        gamestate: GameState,   
        sampled_sea_dep: Deployment_Searcher,
        sampled_eva_dep: Deployment_Evader,
    ):
        """Reset done gamestates using the supplied deployments."""

        mask_done = gamestate.done
        reset_gamestate = self.reset(
            sampled_sea_dep, 
            sampled_eva_dep,
        )

        gamestate = jax.tree.map(
            lambda reset, current: select_batch(mask_done, reset, current),
            reset_gamestate,
            gamestate,
        )

        return gamestate

    ## ---------------------------------------------------------------------------------------------------------
    ## Searcher turn step --------------------------------------------------------------------------------------
    ## ---------------------------------------------------------------------------------------------------------
    
    def step_turn_sea(
        self, 
        gamestate: GameState, 
        action_group_sea,
        unit_id_sea,
        action_sea,
        choice_sea,
        rng_env
    ): # -> tuple[GameState, jax.Array]
        """Resolve a batched BLUE action and return (gamestate, rng_env).

        rng_env is one JAX key for the entire batch, separate from policy RNG.
        """

        ## Unpack
        round = gamestate.round
        time = gamestate.time
        done = gamestate.done

        searcher = gamestate.searcher
        type_23_frigates = searcher.type_23_frigates
        wave_class_rfas = searcher.wave_class_rfas
        merchant_vessels = searcher.merchant_vessels
        merlin_mk2s = searcher.merlin_mk2s
        wildcats = searcher.wildcats

        evader = gamestate.evader
        kilo_ssks = evader.kilo_ssks
        akula_ssns = evader.akula_ssns
        nonsubs = evader.nonsubs

        B = round.shape[0]
        for array in (action_group_sea, unit_id_sea, action_sea, choice_sea):
            if array.shape != (B, 1) or not jnp.issubdtype(array.dtype, jnp.integer):
                raise ValueError("Action selectors and choices must be integer arrays of shape (B, 1).")
        selected_group = action_group_sea < 3
        checkify.check(jnp.all((action_group_sea >= 0) & (action_group_sea <= 3)),
                       "Invalid action group; 3 is an inactive batch slot.")
        checkify.check(jnp.all(~selected_group | ((gamestate.turn == 0) & ~gamestate.done)),
                       "Action submitted outside the team's active turn.")

        selected_legal = self._selected_action_legal(
            self._legal_choices_sea(gamestate),
            action_group_sea, unit_id_sea, action_sea, choice_sea,
        )

        ## RNG
        rng_next, rng_sea = jax.random.split(rng_env)

        ## -- Unit type functions ---------------------------------------------

        def type_fr(
            _
        ):
            """
            value 0: LFAS on
            value 1: MTLS fire; choices: sensor-contact index
            target count: (N_fr + 2 * N_me) * N_red_units
            """

            ## Setup
            valid_unit_id = (
                (unit_id_sea >= 0)
                & (unit_id_sea < self.N_fr)
            )

            safe_unit_id = jnp.clip(
                unit_id_sea,
                0,
                self.N_fr - 1
            )

            frigate_active = jnp.take_along_axis(
                type_23_frigates.active,
                safe_unit_id,
                axis=1
            )

            frigate_position = jnp.take_along_axis(
                type_23_frigates.grid_position,
                safe_unit_id[..., None],
                axis=1
            ) # (B, 1, 2)

            rng_detection, rng_order, rng_attack = jax.random.split(
                rng_sea,
                3
            )

            red_positions = jnp.concatenate(
                [kilo_ssks.grid_position, akula_ssns.grid_position, nonsubs.grid_position], axis=1
            ).astype(jnp.int32)

            ## Helpers

            def check_action(action: int, message: str) -> jax.Array:
                chosen = (action_group_sea == 0) & (action_sea == action)
                enabled = self.action_permissions["frigate"][action]
                checkify.check(
                    jnp.all(~chosen | enabled),
                    "Selected frigate action is disabled in its unit configuration.",
                )
                checkify.check(jnp.all(~chosen | selected_legal), message)
                return chosen & selected_legal

            ##

            def record_one(array, slot, value, execute):
                safe_slot = jnp.clip(
                    slot,
                    0,
                    array.shape[1] - 1
                )

                mask = (
                    (jnp.arange(array.shape[1])[None, :] == safe_slot)
                    & execute
                )
                mask = mask.reshape(
                    mask.shape + (1,) * (array.ndim - 2)
                )

                return jnp.where(
                    mask,
                    jnp.asarray(value, dtype=array.dtype),
                    array
                )

            ## Actions

            def do_lfas(
                _
            ):

                ## Check if legal
                frigate_ready = jnp.take_along_axis(
                    type_23_frigates.lfas_ready,
                    safe_unit_id,
                    axis=1
                )

                frigate_lfas_on = jnp.take_along_axis(
                    type_23_frigates.lfas_on,
                    safe_unit_id,
                    axis=1
                )

                execute = check_action(
                    0,
                    'Selected frigate cannot use LFAS.',
                )

                ## Update BLUE
                # Get target positions
                red_positions = jnp.concatenate(
                    [
                        kilo_ssks.grid_position,
                        akula_ssns.grid_position,
                        nonsubs.grid_position,
                    ],
                    axis=1
                ).astype(jnp.int32) # (B, N_red_units, 2)

                red_active = jnp.concatenate(
                    [
                        kilo_ssks.active,
                        akula_ssns.active,
                        nonsubs.active,
                    ],
                    axis=1
                ) # (B, N_red_units)

                # Roll for detection
                rolls = jax.random.uniform(
                    rng_detection,
                    shape=(B, self.N_R) if self.Type_23_Frigate_dict["lfas"]["independent rolls"] else (B, 1)
                )

                lfas_hits = get_sensor_hit(
                    sensor_position = frigate_position,
                    target_positions = red_positions,
                    target_active = red_active,
                    detection_probability = jnp.where(
                        jnp.concatenate([kilo_ssks.speed > 0, akula_ssns.speed > 0,
                                         jnp.zeros_like(nonsubs.active)], axis=1),
                        self.Type_23_Frigate_dict["lfas"]["detection probability"]["moving target"],
                        self.Type_23_Frigate_dict["lfas"]["detection probability"]["stationary target"]
                    ),
                    rolls = rolls,
                    sensor_offsets = self._range_offsets(self.Type_23_Frigate_dict["lfas"], "lfas"),
                    slope_directions = self.slope_directions
                ) # (B, N_red_units)

                contacts = jnp.where(
                    lfas_hits[..., None],
                    red_positions,
                    -1
                )

                contact_ids = jnp.where(
                    lfas_hits,
                    jnp.arange(self.N_R, dtype=jnp.int32)[None, :],
                    self.N_R
                )

                # Randomize slots independently for each batch
                rng_order_batch = jax.random.split(
                    rng_order,
                    B
                )

                order = jax.vmap(
                    lambda key: jax.random.permutation(key, self.N_R)
                )(rng_order_batch)

                contacts = jnp.take_along_axis(
                    contacts,
                    order[..., None],
                    axis=1
                )

                contact_ids = jnp.take_along_axis(
                    contact_ids,
                    order,
                    axis=1
                )
                contacts, contact_ids = self._pack_contacts(contacts, contact_ids)

                # Update the selected frigate
                update_mask = (
                    (jnp.arange(self.N_fr)[None, :] == safe_unit_id)
                    & execute
                ) # (B, N_fr)

                next_frigates = type_23_frigates._replace(
                    lfas_on = type_23_frigates.lfas_on | update_mask,
                    lfas_contacts = jnp.where(
                        update_mask[..., None, None],
                        contacts[:, None, :, :],
                        type_23_frigates.lfas_contacts
                    )
                )

                ## Update RED
                # Preserve the contact-ID mapping and announce the frigate
                next_evader = evader._replace(
                    lfas_contacts_id = jnp.where(
                        update_mask[..., None],
                        contact_ids[:, None, :],
                        evader.lfas_contacts_id
                    ),
                    announced_frigates = jnp.where(
                        update_mask[..., None],
                        frigate_position,
                        evader.announced_frigates
                    )
                )

                ## Update gamestate
                next_gamestate = gamestate._replace(
                    searcher = searcher._replace(
                        type_23_frigates = next_frigates
                    ),
                    evader = next_evader
                )

                return next_gamestate

            ##

            def do_mtls(
                _
            ):

                ## Check if legal
                frigate_ammo = jnp.take_along_axis(
                    type_23_frigates.mtls_turn_ammo,
                    safe_unit_id,
                    axis=1
                )

                contacts = jnp.concatenate(
                    [
                        type_23_frigates.lfas_contacts.reshape(B, -1, 2),
                        merlin_mk2s.dip_contacts.reshape(B, -1, 2),
                    ],
                    axis=1
                ) # (B, N_contacts, 2)

                contact_ids = jnp.concatenate(
                    [
                        evader.lfas_contacts_id.reshape(B, -1),
                        evader.dip_contacts_id.reshape(B, -1),
                    ],
                    axis=1
                ) # (B, N_contacts)

                n_contacts = contacts.shape[1]

                safe_target = jnp.clip(
                    choice_sea,
                    0,
                    n_contacts - 1
                )

                target_position = jnp.take_along_axis(
                    contacts,
                    safe_target[..., None],
                    axis=1
                ) # (B, 1, 2)

                target_id = jnp.take_along_axis(
                    contact_ids,
                    safe_target,
                    axis=1
                ) # (B, 1)

                target_known = jnp.all(
                    target_position >= 0,
                    axis=-1
                )

                target_in_range = jnp.all(
                    jnp.abs(
                        target_position.astype(jnp.int32)
                        - frigate_position.astype(jnp.int32)
                    ) <= 1,
                    axis=-1
                )

                shots_recorded = jnp.sum(
                    evader.mtls_targets != self.N_R,
                    axis=1,
                    keepdims=True,
                    dtype=jnp.int32
                ) # (B, 1)

                execute = check_action(
                    1,
                    'Selected frigate cannot fire MTLS at this target.',
                )

                ## Resolve attack
                hit = (
                    execute
                    & (
                        jax.random.uniform(
                            rng_attack,
                            shape=(B, 1)
                        )
                        < self.Type_23_Frigate_dict["mtls"]["probability hit"]
                    )
                )

                target_present = jnp.all(red_positions == target_position, axis=-1)
                damage = jnp.where(
                    hit
                    & target_present
                    & (
                        target_id
                        == jnp.arange(self.N_R)[None, :]
                    ),
                    self.Type_23_Frigate_dict["mtls"]["damage"],
                    0.0
                ) # (B, N_red_units)

                ##

                def apply_damage(units, unit_damage):
                    return self._apply_damage(units, unit_damage)

                ## Update RED
                # Record the target even when the torpedo misses
                next_evader = evader._replace(
                    kilo_ssks = apply_damage(
                        kilo_ssks,
                        damage[:, :self.N_ki]
                    ),
                    akula_ssns = apply_damage(
                        akula_ssns,
                        damage[:, self.N_ki:self.N_ki + self.N_ak]
                    ),
                    nonsubs = apply_damage(
                        nonsubs,
                        damage[:, self.N_ki + self.N_ak:]
                    ),
                    mtls_squares = record_one(
                        evader.mtls_squares,
                        shots_recorded,
                        target_position,
                        execute
                    ),
                    mtls_targets = record_one(
                        evader.mtls_targets,
                        shots_recorded,
                        target_id,
                        execute
                    )
                )

                ## Update BLUE
                # Deduct one torpedo from the selected frigate
                update_mask = (
                    (jnp.arange(self.N_fr)[None, :] == safe_unit_id)
                    & execute
                )

                shot_slot = self.Type_23_Frigate_dict["mtls"]["attacks per turn"] - frigate_ammo
                shot_mask = update_mask[..., None] & (
                    jnp.arange(type_23_frigates.mtls_hit_rolls.shape[-1])[None, None, :]
                    == shot_slot[..., None]
                )
                next_frigates = type_23_frigates._replace(
                    mtls_hit_rolls = jnp.where(shot_mask, hit[..., None], type_23_frigates.mtls_hit_rolls),
                    mtls_turn_ammo = (
                        type_23_frigates.mtls_turn_ammo
                        - update_mask.astype(jnp.int32)
                    ).astype(type_23_frigates.mtls_turn_ammo.dtype)
                )

                ## Update gamestate
                next_gamestate = gamestate._replace(
                    searcher = searcher._replace(
                        type_23_frigates = next_frigates
                    ),
                    evader = next_evader
                )

                return next_gamestate

            ## Select action functions

            def select_action(lfas, mtls):
                shape = (B,) + (1,) * (lfas.ndim - 1)
                action = action_sea.reshape(shape)

                return jnp.where(
                    action == 0,
                    lfas,
                    mtls
                )

            ## Update gamestate
            checkify.check(
                jnp.all(
                    (action_group_sea != 0)
                    | ((action_sea >= 0) & (action_sea < 2))
                ),
                "Invalid frigate action."
            )

            next_gamestate = jax.tree.map(
                select_action,
                do_lfas(None),
                do_mtls(None)
            )

            return next_gamestate

        ##

        def type_me(
            _
        ):
            """
            value 0: afbf
            value 1: launch; choices: ammunition load (0: 0 ammo, ..., 2: 2 ammo)
            value 2: move; choices: configured displacement index
            value 3: dip; choices: 0 = search dip, 1 = reclassification dip
            value 4: attack; choices: sensor-contact target
            value 5: recover; choices: host ship, frigates first then Wave Class RFAs
            value 6: resupply
            """

            ## Setup
            cfg = self.Merlin_Mk2_dict
            red = evader

            selected = action_group_sea == 1 # (B, 1)
            valid_unit_id = (
                (unit_id_sea >= 0)
                & (unit_id_sea < self.N_me)
            )
            safe_unit_id = jnp.clip(unit_id_sea, 0, self.N_me - 1)

            rng_launch, rng_delay, rng_dip, rng_order, rng_reclass, rng_attack = (
                jax.random.split(rng_sea, 6)
            )


            ship_positions = jnp.concatenate(
                [
                    type_23_frigates.grid_position,
                    wave_class_rfas.grid_position,
                ],
                axis=1
            )
            ship_active = jnp.concatenate(
                [
                    type_23_frigates.active,
                    wave_class_rfas.active,
                ],
                axis=1
            )
            n_ships = self.N_fr + self.N_wa

            red_positions = jnp.concatenate(
                [
                    kilo_ssks.grid_position,
                    akula_ssns.grid_position,
                    nonsubs.grid_position,
                ],
                axis=1
            ).astype(jnp.int32)

            red_active = jnp.concatenate(
                [
                    kilo_ssks.active,
                    akula_ssns.active,
                    nonsubs.active,
                ],
                axis=1
            )

            ## Helpers

            def get_me(name):
                array = getattr(merlin_mk2s, name)
                indices = safe_unit_id.reshape(
                    (B, 1) + (1,) * (array.ndim - 2)
                )

                return jnp.take_along_axis(
                    array,
                    indices,
                    axis=1
                )

            ##

            def check_action(action: int, message: str) -> jax.Array:
                chosen = selected & (action_sea == action)
                enabled = self.action_permissions["merlin"][action]
                checkify.check(
                    jnp.all(~chosen | enabled),
                    "Selected Merlin action is disabled in its unit configuration.",
                )
                checkify.check(jnp.all(~chosen | selected_legal), message)
                return chosen & selected_legal

            ##

            def update_me(execute, **changes):
                unit_mask = (
                    (jnp.arange(self.N_me)[None, :] == safe_unit_id)
                    & execute
                )

                updates = {}

                for name, value in changes.items():
                    current = getattr(merlin_mk2s, name)
                    mask = unit_mask.reshape(
                        (B, self.N_me) + (1,) * (current.ndim - 2)
                    )

                    updates[name] = jnp.where(
                        mask,
                        jnp.asarray(value, dtype=current.dtype),
                        current
                    )

                return gamestate._replace(
                    searcher = searcher._replace(
                        merlin_mk2s = merlin_mk2s._replace(**updates)
                    )
                )

            ##

            def record_one(array, slot, value, execute):
                safe_slot = jnp.clip(slot, 0, array.shape[1] - 1)
                mask = (
                    (jnp.arange(array.shape[1])[None, :] == safe_slot)
                    & execute
                )
                mask = mask.reshape(
                    mask.shape + (1,) * (array.ndim - 2)
                )

                return jnp.where(
                    mask,
                    jnp.asarray(value, dtype=array.dtype),
                    array
                )

            active = get_me("active")
            on_deck = get_me("on_deck")
            running = get_me("running_status")
            position = get_me("grid_position")
            budget = get_me("turn_budget")
            endurance = get_me("endurance")
            ammunition = get_me("remaining_stingrays")

            available = (
                active
                & (get_me("afbf_time_left") == 0)
                & (get_me("resupply_time_left") == 0)
                & (get_me("etbol") == 0)
            )

            airborne = (
                available
                & ~on_deck
                & running
                & (endurance > 0)
            )

            ## Actions

            def do_afbf(
                _
            ):

                ## Check if legal
                execute = check_action(
                    0,
                    'Selected Merlin cannot start AF/BF servicing.',
                )

                ## Update gamestate
                # Reset deck-alert allowance when servicing completes
                return update_me(
                    execute,
                    running_status = False,
                    afbf_time_left = cfg["AF/BF duration"]
                )

            ##

            def do_launch(
                _
            ):

                ## Check if legal
                valid_load = (
                    (choice_sea >= 0)
                    & (choice_sea <= cfg["maximum ammunition load"])
                )

                # Launch can unload weapons, but never add ammunition
                valid_load = valid_load & (
                    (choice_sea <= ammunition)
                )

                valid_host = (
                    (get_me("host_ship") >= 0)
                    & (get_me("host_ship") < n_ships)
                )
                safe_host = jnp.clip(
                    get_me("host_ship"),
                    0,
                    n_ships - 1
                )

                host_active = jnp.take_along_axis(
                    ship_active,
                    safe_host,
                    axis=1
                )
                host_position = jnp.take_along_axis(
                    ship_positions,
                    safe_host[..., None],
                    axis=1
                )

                execute = check_action(
                    1,
                    'Selected Merlin cannot launch with this load.',
                )

                ## Resolve launch
                successful = (
                    running
                    | (
                        jax.random.uniform(rng_launch, shape=(B, 1))
                        < cfg["successful launch probability"]
                    )
                )

                launch = execute & successful
                failed = execute & ~successful

                delays = cfg["failed launch delay"]

                delay_roll = jax.random.uniform(
                    rng_delay,
                    shape=(B, 1)
                )

                delay = jnp.where(
                    delay_roll < delays["big delay"][0],
                    delays["big delay"][1],
                    jnp.where(
                        delay_roll < (
                            delays["big delay"][0]
                            + delays["mid delay"][0]
                        ),
                        delays["mid delay"][1],
                        delays["small delay"][1]
                    )
                )

                load_endurance = jnp.array(
                    [
                        cfg["endurance"]["0 ammo"],
                        cfg["endurance"]["1 ammo"],
                        cfg["endurance"]["2 ammo"],
                    ],
                    dtype=endurance.dtype
                )
                safe_load = jnp.clip(choice_sea, 0, cfg["maximum ammunition load"])

                # Loading weapons may reduce endurance; launch never adds fuel
                next_endurance = jnp.minimum(endurance, load_endurance[safe_load])

                ## Update gamestate
                return update_me(
                    execute,
                    on_deck = jnp.where(launch, False, on_deck),
                    running_status = jnp.where(
                        failed,
                        False,
                        running | launch
                    ),
                    grid_position = jnp.where(
                        launch[..., None],
                        host_position,
                        position
                    ),
                    host_ship = jnp.where(
                        launch,
                        n_ships,
                        get_me("host_ship")
                    ),
                    endurance = jnp.where(
                        launch,
                        next_endurance,
                        endurance
                    ),
                    remaining_stingrays = jnp.where(
                        launch,
                        choice_sea,
                        ammunition
                    ),
                    launched_this_turn = True,
                    has_flown = get_me("has_flown") | launch,
                    etbol = jnp.where(
                        failed,
                        delay,
                        get_me("etbol")
                    )
                )

            ##

            def do_move(
                _
            ):

                ## Decode choice
                radius = int(cfg["speed"]["squares"])
                side = 2 * radius + 1
                num_choices = side ** 2
                safe_choice = jnp.clip(choice_sea, 0, num_choices - 1)

                displacement = jnp.stack(
                    [
                        safe_choice // side - radius,
                        safe_choice % side - radius,
                    ],
                    axis=-1
                ) # (B, 1, 2)

                cost = jnp.max(
                    jnp.abs(displacement),
                    axis=-1
                ) # (B, 1)

                destination = (
                    position.astype(jnp.int32)
                    + displacement
                )

                ## Check if legal
                inside_board = jnp.all(
                    (destination >= 0) & (destination < jnp.array([self.width, self.height])),
                    axis=-1
                )

                execute = check_action(
                    2,
                    'Selected Merlin cannot move to this square.',
                )

                ## Update gamestate
                return update_me(
                    execute,
                    grid_position = destination,
                    turn_budget = budget - cost
                )

            ##

            def do_dip(
                _
            ):

                ## Check if legal
                dips = get_me("dips_this_turn")
                safe_slot = jnp.clip(dips, 0, 1)

                old_contacts = get_me("dip_contacts")[:, 0]
                old_classes = get_me("dip_classification")[:, 0]

                old_ids = jnp.take_along_axis(
                    red.dip_contacts_id,
                    safe_unit_id[..., None, None],
                    axis=1
                )[:, 0]

                # Only a completed dip from this same round may be reclassified.
                previous_slot = jnp.clip(dips - 1, 0, 1)

                previous_contacts = jnp.take_along_axis(
                    old_contacts,
                    previous_slot[..., None, None],
                    axis=1
                )[:, 0]
                previous_classes = jnp.take_along_axis(
                    old_classes,
                    previous_slot[..., None],
                    axis=1
                )[:, 0]
                previous_ids = jnp.take_along_axis(
                    old_ids,
                    previous_slot[..., None],
                    axis=1
                )[:, 0]

                previous_known = previous_classes >= 0
                previous_in_range = jnp.all(
                    jnp.abs(
                        previous_contacts.astype(jnp.int32)
                        - position.astype(jnp.int32)
                    ) <= 1,
                    axis=-1
                )

                can_reclass = (dips > 0) & jnp.any(
                    previous_known
                    & previous_in_range
                    & (previous_classes == 0),
                    axis=1,
                    keepdims=True
                )

                execute = check_action(
                    3,
                    'Selected Merlin cannot perform this dip.',
                )

                ## Resolve search dip
                in_range = jnp.all(
                    jnp.abs(
                        red_positions
                        - position.astype(jnp.int32)
                    ) <= 1,
                    axis=-1
                )

                detection_probability = jnp.where(
                    jnp.all(red_positions == position, axis=-1),
                    cfg["sonar"]["detection probability"]["same square"],
                    cfg["sonar"]["detection probability"]["adjacent square"]
                )
                detected = get_sensor_hit(
                    sensor_position = position,
                    target_positions = red_positions,
                    target_active = red_active,
                    detection_probability = detection_probability,
                    rolls = jax.random.uniform(
                        rng_dip, shape=(B, self.N_R) if cfg["sonar"]["independent rolls"] else (B, 1)
                    ),
                    sensor_offsets = self._range_offsets(cfg["sonar"], "3x3"),
                    slope_directions = self.slope_directions
                )

                ## Retain confirmed stationary NonSubs when a new dip replaces a snapshot
                all_ids = jnp.arange(self.N_R)[None, None, None, :]
                matches = (old_classes[..., None] == 2) & (old_ids[..., None] == all_ids)
                remembered = jnp.any(matches, axis=(1, 2))
                old_positions = old_contacts.reshape(B, -1, 2)
                memory_slot = jnp.argmax(matches.reshape(B, -1, self.N_R), axis=1)
                memory_positions = jnp.take_along_axis(old_positions, memory_slot[..., None], axis=1)
                known = detected | remembered
                search_contacts = jnp.where(
                    remembered[..., None], memory_positions,
                    jnp.where(detected[..., None], red_positions, -1)
                )
                search_ids = jnp.where(known, jnp.arange(self.N_R)[None, :], self.N_R)
                search_classes = jnp.where(remembered, 2, jnp.where(detected, 0, -1))

                order_keys = jax.random.split(rng_order, B)
                order = jax.vmap(
                    lambda key: jax.random.permutation(key, self.N_R)
                )(order_keys)

                search_contacts = jnp.take_along_axis(
                    search_contacts,
                    order[..., None],
                    axis=1
                )
                search_ids = jnp.take_along_axis(
                    search_ids,
                    order,
                    axis=1
                )
                search_classes = jnp.take_along_axis(
                    search_classes,
                    order,
                    axis=1
                )
                search_contacts, search_ids, search_classes = self._pack_contacts(
                    search_contacts, search_ids, search_classes
                )

                ## Resolve reclassification dip
                classified = (
                    previous_known
                    & previous_in_range
                    & (previous_classes == 0)
                    & (
                        jax.random.uniform(
                            rng_reclass,
                            shape=(B, self.N_R)
                        )
                        < cfg["sonar"]["reclassification success probability"]
                    )
                )

                true_class = jnp.where(
                    previous_ids < self.N_ki + self.N_ak,
                    1,
                    2
                )

                reclass_classes = jnp.where(
                    classified,
                    true_class,
                    previous_classes
                )

                reclass = choice_sea == 1

                contacts = jnp.where(
                    reclass[..., None],
                    previous_contacts,
                    search_contacts
                )
                classes = jnp.where(
                    reclass,
                    reclass_classes,
                    search_classes
                )
                contact_ids = jnp.where(
                    reclass,
                    previous_ids,
                    search_ids
                )

                slot_mask = (
                    jnp.arange(2)[None, :] == safe_slot
                )

                next_contacts = jnp.where(
                    slot_mask[..., None, None],
                    contacts[:, None, :, :],
                    old_contacts
                )
                next_classes = jnp.where(
                    slot_mask[..., None],
                    classes[:, None, :],
                    old_classes
                )

                next_gamestate = update_me(
                    execute,
                    turn_budget = budget - cfg["sonar"]["dip cost"],
                    dips_this_turn = dips + 1,
                    dip_contacts = next_contacts[:, None, :, :, :],
                    dip_classification = next_classes[:, None, :, :]
                )

                ## Update RED knowledge
                update_mask = (
                    (jnp.arange(self.N_me)[None, :] == safe_unit_id)
                    & execute
                )
                dip_mask = (
                    update_mask[..., None]
                    & slot_mask[:, None, :]
                )

                next_evader = red._replace(
                    dip_contacts_id = jnp.where(
                        dip_mask[..., None],
                        contact_ids[:, None, None, :],
                        red.dip_contacts_id
                    ),
                    merlin_squares = jnp.where(
                        dip_mask[..., None],
                        position[:, :, None, :],
                        red.merlin_squares
                    )
                )

                return next_gamestate._replace(
                    evader = next_evader
                )

            ##

            def do_attack(
                _
            ):

                ## Check if legal
                contacts = jnp.concatenate(
                    [
                        type_23_frigates.lfas_contacts.reshape(B, -1, 2),
                        merlin_mk2s.dip_contacts.reshape(B, -1, 2),
                    ],
                    axis=1
                )
                contact_ids = jnp.concatenate(
                    [
                        red.lfas_contacts_id.reshape(B, -1),
                        red.dip_contacts_id.reshape(B, -1),
                    ],
                    axis=1
                )

                n_contacts = contacts.shape[1]
                safe_target = jnp.clip(choice_sea, 0, n_contacts - 1)

                target_position = jnp.take_along_axis(
                    contacts,
                    safe_target[..., None],
                    axis=1
                )
                target_id = jnp.take_along_axis(
                    contact_ids,
                    safe_target,
                    axis=1
                )

                target_known = jnp.all(
                    target_position >= 0,
                    axis=-1
                )
                target_in_range = jnp.all(
                    target_position == position,
                    axis=-1
                )

                shots_recorded = jnp.sum(
                    red.heli_targets != self.N_R,
                    axis=1,
                    keepdims=True,
                    dtype=jnp.int32
                )

                execute = check_action(
                    4,
                    'Selected Merlin cannot attack this contact.',
                )

                ## Resolve attack
                hit = (
                    execute
                    & (
                        jax.random.uniform(rng_attack, shape=(B, 1))
                        < self.weapon_configs[cfg["weapon"]]["probability hit"]
                    )
                )

                target_present = jnp.all(red_positions == target_position, axis=-1)
                damage = jnp.where(
                    hit
                    & target_present
                    & (
                        target_id
                        == jnp.arange(self.N_R)[None, :]
                    ),
                    self.weapon_configs[cfg["weapon"]]["damage"],
                    0.0
                )

                ##

                def apply_damage(units, unit_damage):
                    return self._apply_damage(units, unit_damage)

                ## Update BLUE
                selected_rolls = get_me("stingray_hit_rolls")
                shot_slot = get_me("stingrays_fired_this_turn")
                shot_mask = jnp.arange(selected_rolls.shape[-1])[None, None, :] == shot_slot[..., None]
                next_gamestate = update_me(
                    execute,
                    remaining_stingrays = ammunition - 1,
                    stingrays_fired_this_turn = shot_slot + 1,
                    stingray_hit_rolls = jnp.where(shot_mask, hit[..., None], selected_rolls)
                )

                ## Update RED
                next_evader = red._replace(
                    kilo_ssks = apply_damage(
                        kilo_ssks,
                        damage[:, :self.N_ki]
                    ),
                    akula_ssns = apply_damage(
                        akula_ssns,
                        damage[:, self.N_ki:self.N_ki + self.N_ak]
                    ),
                    nonsubs = apply_damage(
                        nonsubs,
                        damage[:, self.N_ki + self.N_ak:]
                    ),
                    heli_squares = record_one(
                        red.heli_squares,
                        shots_recorded,
                        position,
                        execute
                    ),
                    heli_target_squares = record_one(
                        red.heli_target_squares,
                        shots_recorded,
                        target_position,
                        execute
                    ),
                    heli_targets = record_one(
                        red.heli_targets,
                        shots_recorded,
                        target_id,
                        execute
                    )
                )

                return next_gamestate._replace(
                    evader = next_evader
                )

            ##

            def do_recover(
                _
            ):

                ## Check if legal
                safe_host = jnp.clip(choice_sea, 0, n_ships - 1)

                host_position = jnp.take_along_axis(
                    ship_positions,
                    safe_host[..., None],
                    axis=1
                )
                host_active = jnp.take_along_axis(
                    ship_active,
                    safe_host,
                    axis=1
                )

                merlin_occupancy = (
                    merlin_mk2s.active
                    & merlin_mk2s.on_deck
                    & (merlin_mk2s.host_ship == safe_host)
                )
                wildcat_occupancy = (
                    wildcats.active
                    & wildcats.on_deck
                    & (wildcats.host_ship == safe_host)
                )

                host_occupied = (
                    jnp.any(merlin_occupancy, axis=1, keepdims=True)
                    | jnp.any(wildcat_occupancy, axis=1, keepdims=True)
                )

                same_square = jnp.all(
                    position == host_position,
                    axis=-1
                )

                execute = check_action(
                    5,
                    'Selected Merlin cannot recover on this ship.',
                )

                ## Update gamestate
                return update_me(
                    execute,
                    on_deck = True,
                    host_ship = choice_sea,
                    grid_position = host_position,
                    recovered_this_turn = True,
                    deck_alert_time_left = jnp.maximum(
                        self.GAME_SETTING["termination step"] * self.time_step - gamestate.time, 0
                    ).astype(get_me("deck_alert_time_left").dtype)
                )

            ##

            def do_resupply(
                _
            ):

                ## Check if legal
                safe_host = jnp.clip(
                    get_me("host_ship"),
                    0,
                    n_ships - 1
                )
                host_active = jnp.take_along_axis(
                    ship_active,
                    safe_host,
                    axis=1
                )

                execute = check_action(
                    6,
                    'Selected Merlin cannot start resupply.',
                )

                ## Update gamestate
                # Restore fuel and ammunition when resupply completes
                return update_me(
                    execute,
                    running_status = False,
                    resupply_time_left = cfg["rearm time"]
                )

            ## Select action functions

            def select_action(*states):
                result = states[0]
                shape = (B,) + (1,) * (result.ndim - 1)
                action = action_sea.reshape(shape)

                for i in range(1, len(states)):
                    result = jnp.where(
                        action == i,
                        states[i],
                        result
                    )

                return result

            ## Update gamestate

            checkify.check(
                jnp.all(
                    ~selected
                    | (
                        (action_sea >= 0)
                        & (action_sea < 7)
                    )
                ),
                "Invalid Merlin action."
            )

            next_gamestate = jax.tree.map(
                select_action,
                do_afbf(None),
                do_launch(None),
                do_move(None),
                do_dip(None),
                do_attack(None),
                do_recover(None),
                do_resupply(None)
            )

            return next_gamestate

        ##

        def type_wi(
            _
        ):
            """
            value 0: afbf
            value 1: launch; choices: ammunition load
            value 2: move; choices: configured displacement index
            value 3: unavailable (dip)
            value 4: attack; choices: sensor-contact target
            value 5: recover; choices: frigate index
            value 6: resupply
            """

            ## Setup
            cfg = self.Wildcat_dict
            red_positions = jnp.concatenate(
                [kilo_ssks.grid_position, akula_ssns.grid_position, nonsubs.grid_position], axis=1
            ).astype(jnp.int32)

            selected = action_group_sea == 2
            valid_unit_id = (
                (unit_id_sea >= 0)
                & (unit_id_sea < self.N_wi)
            )
            safe_unit_id = jnp.clip(
                unit_id_sea,
                0,
                self.N_wi - 1
            )

            rng_launch, rng_delay, rng_attack = jax.random.split(
                rng_sea,
                3
            )


            ## Helpers

            def get_wi(name):
                array = getattr(wildcats, name)
                indices = safe_unit_id.reshape(
                    (B, 1) + (1,) * (array.ndim - 2)
                )

                return jnp.take_along_axis(
                    array,
                    indices,
                    axis=1
                )

            ##

            def check_action(action: int, message: str) -> jax.Array:
                chosen = selected & (action_sea == action)
                enabled = self.action_permissions["wildcat"][action]
                checkify.check(
                    jnp.all(~chosen | enabled),
                    "Selected Wildcat action is disabled in its unit configuration.",
                )
                checkify.check(jnp.all(~chosen | selected_legal), message)
                return chosen & selected_legal
            
            ##

            def update_wi(execute, **changes):
                unit_mask = (
                    (jnp.arange(self.N_wi)[None, :] == safe_unit_id)
                    & execute
                )

                updates = {}

                for name, value in changes.items():
                    current = getattr(wildcats, name)
                    mask = unit_mask.reshape(
                        (B, self.N_wi) + (1,) * (current.ndim - 2)
                    )

                    updates[name] = jnp.where(
                        mask,
                        jnp.asarray(value, dtype=current.dtype),
                        current
                    )

                return gamestate._replace(
                    searcher = searcher._replace(
                        wildcats = wildcats._replace(**updates)
                    )
                )

            ##

            def record_one(array, slot, value, execute):
                safe_slot = jnp.clip(
                    slot,
                    0,
                    array.shape[1] - 1
                )

                mask = (
                    (jnp.arange(array.shape[1])[None, :] == safe_slot)
                    & execute
                )
                mask = mask.reshape(
                    mask.shape + (1,) * (array.ndim - 2)
                )

                return jnp.where(
                    mask,
                    jnp.asarray(value, dtype=array.dtype),
                    array
                )

            active = get_wi("active")
            on_deck = get_wi("on_deck")
            running = get_wi("running_status")
            position = get_wi("grid_position")
            budget = get_wi("turn_budget")
            endurance = get_wi("endurance")
            ammunition = get_wi("remaining_stingrays")

            available = (
                active
                & (get_wi("afbf_time_left") == 0)
                & (get_wi("resupply_time_left") == 0)
                & (get_wi("etbol") == 0)
            )

            airborne = (
                available
                & ~on_deck
                & running
                & (endurance > 0)
            )

            ## Actions

            def do_afbf(
                _
            ):

                ## Check if legal
                execute = check_action(
                    0,
                    'Selected Wildcat cannot start AF/BF servicing.',
                )

                ## Update gamestate
                return update_wi(
                    execute,
                    running_status = False,
                    afbf_time_left = cfg["AF/BF duration"]
                )

            ##

            def do_launch(
                _
            ):

                ## Check if legal
                valid_load = (
                    (choice_sea >= 0)
                    & (choice_sea <= cfg["maximum ammunition load"])
                    & ((choice_sea <= ammunition))
                )

                host = get_wi("host_ship")
                valid_host = (host >= 0) & (host < self.N_fr)
                safe_host = jnp.clip(host, 0, self.N_fr - 1)

                host_active = jnp.take_along_axis(
                    type_23_frigates.active,
                    safe_host,
                    axis=1
                )
                host_position = jnp.take_along_axis(
                    type_23_frigates.grid_position,
                    safe_host[..., None],
                    axis=1
                )

                execute = check_action(
                    1,
                    'Selected Wildcat cannot launch with this load.',
                )

                ## Resolve launch
                successful = (
                    running
                    | (
                        jax.random.uniform(
                            rng_launch,
                            shape=(B, 1)
                        )
                        < cfg["successful launch probability"]
                    )
                )

                launch = execute & successful
                failed = execute & ~successful

                delays = cfg["failed launch delay"]

                delay_roll = jax.random.uniform(
                    rng_delay,
                    shape=(B, 1)
                )

                delay = jnp.where(
                    delay_roll < delays["big delay"][0],
                    delays["big delay"][1],
                    jnp.where(
                        delay_roll < (
                            delays["big delay"][0]
                            + delays["mid delay"][0]
                        ),
                        delays["mid delay"][1],
                        delays["small delay"][1]
                    )
                )

                load_endurance = jnp.array(
                    [
                        cfg["endurance"][f"{i} ammo"]
                        for i in range(cfg["maximum ammunition load"] + 1)
                    ],
                    dtype=endurance.dtype
                )

                safe_load = jnp.clip(
                    choice_sea,
                    0,
                    cfg["maximum ammunition load"]
                )

                # Launch never restores fuel
                next_endurance = jnp.minimum(endurance, load_endurance[safe_load])

                ## Update gamestate
                return update_wi(
                    execute,
                    on_deck = jnp.where(launch, False, on_deck),
                    running_status = jnp.where(
                        failed,
                        False,
                        running | launch
                    ),
                    grid_position = jnp.where(
                        launch[..., None],
                        host_position,
                        position
                    ),
                    host_ship = jnp.where(
                        launch,
                        self.N_fr + self.N_wa,
                        host
                    ),
                    endurance = jnp.where(
                        launch,
                        next_endurance,
                        endurance
                    ),
                    remaining_stingrays = jnp.where(
                        launch,
                        choice_sea,
                        ammunition
                    ),
                    launched_this_turn = True,
                    has_flown = get_wi("has_flown") | launch,
                    etbol = jnp.where(
                        failed,
                        delay,
                        get_wi("etbol")
                    )
                )

            ##

            def do_move(
                _
            ):

                ## Decode choice
                radius = int(cfg["speed"]["squares"])
                side = 2 * radius + 1
                num_choices = side ** 2
                safe_choice = jnp.clip(choice_sea, 0, num_choices - 1)

                displacement = jnp.stack(
                    [
                        safe_choice // side - radius,
                        safe_choice % side - radius,
                    ],
                    axis=-1
                ) # (B, 1, 2)

                cost = jnp.max(
                    jnp.abs(displacement),
                    axis=-1
                ) # (B, 1)

                destination = (
                    position.astype(jnp.int32)
                    + displacement
                )

                ## Check if legal
                inside_board = jnp.all(
                    (destination >= 0) & (destination < jnp.array([self.width, self.height])),
                    axis=-1
                )

                execute = check_action(
                    2,
                    'Selected Wildcat cannot move to this square.',
                )

                ## Update gamestate
                return update_wi(
                    execute,
                    grid_position = destination,
                    turn_budget = budget - cost
                )

            ##

            def do_dip(
                _
            ):

                ## Check if legal
                check_action(
                    3,
                    'Wildcat cannot use dipping sonar.',
                )

                return gamestate

            ##

            def do_attack(
                _
            ):

                ## Check if legal
                contacts = jnp.concatenate(
                    [
                        type_23_frigates.lfas_contacts.reshape(B, -1, 2),
                        merlin_mk2s.dip_contacts.reshape(B, -1, 2),
                    ],
                    axis=1
                )

                contact_ids = jnp.concatenate(
                    [
                        evader.lfas_contacts_id.reshape(B, -1),
                        evader.dip_contacts_id.reshape(B, -1),
                    ],
                    axis=1
                )

                n_contacts = contacts.shape[1]

                safe_target = jnp.clip(
                    choice_sea,
                    0,
                    n_contacts - 1
                )

                target_position = jnp.take_along_axis(
                    contacts,
                    safe_target[..., None],
                    axis=1
                )
                target_id = jnp.take_along_axis(
                    contact_ids,
                    safe_target,
                    axis=1
                )

                target_known = jnp.all(
                    target_position >= 0,
                    axis=-1
                )
                target_in_range = jnp.all(
                    jnp.abs(
                        target_position.astype(jnp.int32)
                        - position.astype(jnp.int32)
                    ) <= 1,
                    axis=-1
                )

                shots_recorded = jnp.sum(
                    evader.heli_targets != self.N_R,
                    axis=1,
                    keepdims=True,
                    dtype=jnp.int32
                )

                execute = check_action(
                    4,
                    'Selected Wildcat cannot attack this contact.',
                )

                ## Resolve attack
                hit = (
                    execute
                    & (
                        jax.random.uniform(
                            rng_attack,
                            shape=(B, 1)
                        )
                        < self.weapon_configs[cfg["weapon"]]["probability hit"]
                    )
                )

                target_present = jnp.all(red_positions == target_position, axis=-1)
                damage = jnp.where(
                    hit
                    & target_present
                    & (
                        target_id
                        == jnp.arange(self.N_R)[None, :]
                    ),
                    self.weapon_configs[cfg["weapon"]]["damage"],
                    0.0
                )

                ##

                def apply_damage(units, unit_damage):
                    return self._apply_damage(units, unit_damage)

                ## Update BLUE
                selected_rolls = get_wi("stingray_hit_rolls")
                shot_slot = get_wi("stingrays_fired_this_turn")
                shot_mask = jnp.arange(selected_rolls.shape[-1])[None, None, :] == shot_slot[..., None]
                next_gamestate = update_wi(
                    execute,
                    remaining_stingrays = ammunition - 1,
                    stingrays_fired_this_turn = shot_slot + 1,
                    stingray_hit_rolls = jnp.where(shot_mask, hit[..., None], selected_rolls)
                )

                ## Update RED
                next_evader = evader._replace(
                    kilo_ssks = apply_damage(
                        kilo_ssks,
                        damage[:, :self.N_ki]
                    ),
                    akula_ssns = apply_damage(
                        akula_ssns,
                        damage[:, self.N_ki:self.N_ki + self.N_ak]
                    ),
                    nonsubs = apply_damage(
                        nonsubs,
                        damage[:, self.N_ki + self.N_ak:]
                    ),
                    heli_squares = record_one(
                        evader.heli_squares,
                        shots_recorded,
                        position,
                        execute
                    ),
                    heli_target_squares = record_one(
                        evader.heli_target_squares,
                        shots_recorded,
                        target_position,
                        execute
                    ),
                    heli_targets = record_one(
                        evader.heli_targets,
                        shots_recorded,
                        target_id,
                        execute
                    )
                )

                return next_gamestate._replace(
                    evader = next_evader
                )

            ##

            def do_recover(
                _
            ):

                ## Check if legal
                safe_host = jnp.clip(
                    choice_sea,
                    0,
                    self.N_fr - 1
                )

                host_position = jnp.take_along_axis(
                    type_23_frigates.grid_position,
                    safe_host[..., None],
                    axis=1
                )
                host_active = jnp.take_along_axis(
                    type_23_frigates.active,
                    safe_host,
                    axis=1
                )

                merlin_occupancy = (
                    merlin_mk2s.active
                    & merlin_mk2s.on_deck
                    & (merlin_mk2s.host_ship == safe_host)
                )
                wildcat_occupancy = (
                    wildcats.active
                    & wildcats.on_deck
                    & (wildcats.host_ship == safe_host)
                )

                host_occupied = (
                    jnp.any(
                        merlin_occupancy,
                        axis=1,
                        keepdims=True
                    )
                    | jnp.any(
                        wildcat_occupancy,
                        axis=1,
                        keepdims=True
                    )
                )

                same_square = jnp.all(
                    position == host_position,
                    axis=-1
                )

                execute = check_action(
                    5,
                    'Selected Wildcat cannot recover on this frigate.',
                )

                ## Update gamestate
                return update_wi(
                    execute,
                    on_deck = True,
                    host_ship = choice_sea,
                    grid_position = host_position,
                    recovered_this_turn = True,
                    deck_alert_time_left = jnp.maximum(
                        self.GAME_SETTING["termination step"] * self.time_step - gamestate.time, 0
                    ).astype(get_wi("deck_alert_time_left").dtype)
                )

            ##

            def do_resupply(
                _
            ):

                ## Check if legal
                host = get_wi("host_ship")
                safe_host = jnp.clip(host, 0, self.N_fr - 1)

                host_active = jnp.take_along_axis(
                    type_23_frigates.active,
                    safe_host,
                    axis=1
                )

                execute = check_action(
                    6,
                    'Selected Wildcat cannot start resupply.',
                )

                ## Update gamestate
                # Restore fuel and ammunition when resupply completes
                return update_wi(
                    execute,
                    running_status = False,
                    resupply_time_left = cfg["rearm time"]
                )

            ## Select action functions

            def select_action(*states):
                result = states[0]
                shape = (B,) + (1,) * (result.ndim - 1)
                action = action_sea.reshape(shape)

                for i in range(1, len(states)):
                    result = jnp.where(
                        action == i,
                        states[i],
                        result
                    )

                return result

            ## Update gamestate
            checkify.check(
                jnp.all(
                    ~selected
                    | (
                        (action_sea >= 0)
                        & (action_sea < 7)
                    )
                ),
                "Invalid Wildcat action."
            )

            next_gamestate = jax.tree.map(
                select_action,
                do_afbf(None),
                do_launch(None),
                do_move(None),
                do_dip(None),
                do_attack(None),
                do_recover(None),
                do_resupply(None)
            )

            return next_gamestate

        ## Select type functions

        def select_type(fr, me, wi, unchanged):
            shape = (action_group_sea.shape[0],) + (1,) * (fr.ndim - 1)
            action_group = action_group_sea.reshape(shape)

            return jnp.where(
                action_group == 0,
                fr,
                jnp.where(
                    action_group == 1,
                    me,
                    jnp.where(
                        action_group == 2,
                        wi,
                        unchanged
                    )
                )
            )

        ## Update gamestate

        next_gamestate = jax.tree.map(
            select_type,
            type_fr(None),
            type_me(None),
            type_wi(None),
            gamestate
        )

        return self._terminal(next_gamestate), rng_next

    ## ---------------------------------------------------------------------------------------------------------
    ## Searcher finish turn ------------------------------------------------------------------------------------
    ## ---------------------------------------------------------------------------------------------------------    
    
    def finish_turn_sea(
        self,
        gamestate: GameState,
        course_fr,
        speed_fr,
        course_wa,
        speed_wa,
        mask_finish=None
    ):
        """Apply final BLUE ship movements and pass control to RED."""

        if mask_finish is None:
            mask_finish = (gamestate.turn == 0) & ~gamestate.done
        if mask_finish.shape != gamestate.turn.shape:
            raise ValueError("mask_finish must have shape (B, 1).")

        ## Unpack
        searcher = gamestate.searcher

        type_23_frigates = searcher.type_23_frigates
        wave_class_rfas = searcher.wave_class_rfas
        merchant_vessels = searcher.merchant_vessels

        ## Helpers

        def get_movement(vessels, course, speed, allowed_speeds):
            if course.shape != vessels.course.shape or speed.shape != vessels.speed.shape:
                raise ValueError("Movement arrays must match the unit course/speed shapes.")
            position, legal, conditions = self._ship_movement_rules(
                vessels.position, vessels.active, course, speed, allowed_speeds,
            )
            for name, reason in (
                ("course", "choose one of the eight course directions"),
                ("speed", "the selected speed is not configured"),
                ("inside", "the destination is outside the board"),
            ):
                checkify.check(
                    jnp.all(~mask_finish | ~vessels.active | conditions[name]),
                    f"BLUE ship cannot make this movement: {reason}.",
                )
            return position, legal

        ##

        def apply_movement(vessels, course, speed, position, execute):
            move = execute & vessels.active

            next_position = jnp.where(
                move[..., None],
                position,
                vessels.position
            ).astype(vessels.position.dtype)

            return vessels._replace(
                position = next_position,
                grid_position = jnp.where(
                    move[..., None],
                    jnp.floor(next_position + 0.5),
                    vessels.grid_position
                ).astype(vessels.grid_position.dtype),
                course = jnp.where(
                    move[..., None],
                    course,
                    vessels.course
                ).astype(vessels.course.dtype),
                speed = jnp.where(
                    move,
                    speed,
                    vessels.speed
                ).astype(vessels.speed.dtype)
            )

        ## Check if legal
        position_fr, legal_fr = get_movement(
            type_23_frigates,
            course_fr,
            speed_fr,
            self.speeds_fr
        )

        position_wa, legal_wa = get_movement(
            wave_class_rfas,
            course_wa,
            speed_wa,
            self.speeds_wa
        )

        valid_turn = (
            (gamestate.turn == 0)
            & ~gamestate.done
        )

        legal = (
            valid_turn
            & jnp.all(legal_fr, axis=1, keepdims=True)
            & jnp.all(legal_wa, axis=1, keepdims=True)
        )

        checkify.check(
            jnp.all(~mask_finish | legal),
            "BLUE cannot finish its turn with these ship movements."
        )

        execute = mask_finish & legal # (B, 1)

        ## Move frigates
        next_frigates = apply_movement(
            type_23_frigates,
            course_fr,
            speed_fr,
            position_fr,
            execute
        )

        # Readiness follows the selected quiet-cruise speed
        update_fr = execute & type_23_frigates.active
        quiet_cruise = next_frigates.speed == self.Type_23_Frigate_dict["lfas"]["activation speed"]

        next_frigates = next_frigates._replace(
            lfas_ready = jnp.where(
                update_fr,
                quiet_cruise,
                type_23_frigates.lfas_ready
            ),
            lfas_on = jnp.where(
                update_fr,
                type_23_frigates.lfas_on & quiet_cruise,
                type_23_frigates.lfas_on
            )
        )

        ## Move Wave Class RFAs
        next_rfas = apply_movement(
            wave_class_rfas,
            course_wa,
            speed_wa,
            position_wa,
            execute
        )

        ## Move merchant vessels
        merchant_course = jnp.broadcast_to(
            jnp.asarray(self.Merchant_Vessel_dict["course"], dtype=jnp.int32),
            merchant_vessels.course.shape
        )
        merchant_speed = jnp.full_like(
            merchant_vessels.speed,
            self.Merchant_Vessel_dict["speeds"]["detectable"]["fixed speed"]
        )

        merchant_position = jnp.clip(
            merchant_vessels.position + merchant_course * merchant_speed[..., None],
            0,
            23
        )

        next_merchants = apply_movement(
            merchant_vessels,
            merchant_course,
            merchant_speed,
            merchant_position,
            execute
        )

        ## Passive sonar: departure positions, columns odd / rows even
        reports = [self._passive_reports(units.grid_position, units.active, speed, cfg, gamestate.round)
                   for units, speed, cfg in (
                       (type_23_frigates, speed_fr, self.Type_23_Frigate_dict),
                       (wave_class_rfas, speed_wa, self.Wave_Class_RFA_dict),
                       (merchant_vessels, merchant_speed, self.Merchant_Vessel_dict),
                   )]
        ##

        def merge_reports(index):
            values = jnp.sort(jnp.concatenate([r[index] for r in reports], axis=1), axis=1)
            previous = jnp.concatenate([jnp.full((values.shape[0], 1), -1), values[:, :-1]], axis=1)
            return jnp.sort(jnp.where(values != previous, values, 24), axis=1)

        ## Start RED's turn: BLUE has consumed the previous RED announcements
        red = gamestate.evader
        next_ki = red.kilo_ssks._replace(torpedo_hit_rolls = jnp.zeros_like(red.kilo_ssks.torpedo_hit_rolls))
        next_ak = red.akula_ssns._replace(
            torpedo_hit_rolls = jnp.zeros_like(red.akula_ssns.torpedo_hit_rolls),
            cruise_missile_hit_rolls = jnp.zeros_like(red.akula_ssns.cruise_missile_hit_rolls)
        )
        receiver = (
            (jnp.any(red.kilo_ssks.active, axis=1, keepdims=True)
             & self.Kilo_SSK_dict["passive sonar sensor"]["available"])
            | (jnp.any(red.akula_ssns.active, axis=1, keepdims=True)
               & self.Akula_SSN_dict["passive sonar sensor"]["available"])
        )
        next_evader = gamestate.evader._replace(
            kilo_ssks = jax.tree.map(lambda new, old: select_batch(execute, new, old), next_ki, red.kilo_ssks),
            akula_ssns = jax.tree.map(lambda new, old: select_batch(execute, new, old), next_ak, red.akula_ssns),
            rise_contacts_id = jnp.where(execute, self.N_R, red.rise_contacts_id),
            slameye_contacts_id = jnp.where(execute, self.N_R, red.slameye_contacts_id),
            heli_colored_squares = jnp.where(execute[..., None], False, red.heli_colored_squares),
            passive_sonar_rows = jnp.where(execute, jnp.where(receiver, merge_reports(0), 24), gamestate.evader.passive_sonar_rows),
            passive_sonar_cols = jnp.where(execute, jnp.where(receiver, merge_reports(1), 24), gamestate.evader.passive_sonar_cols)
        )

        ## Move decked helicopters with their hosts
        host_positions = jnp.concatenate(
            [
                next_frigates.grid_position,
                next_rfas.grid_position,
            ],
            axis=1
        )
        n_hosts = host_positions.shape[1]

        ##

        def move_decked(aircraft):
            valid_host = (
                (aircraft.host_ship >= 0)
                & (aircraft.host_ship < n_hosts)
            )

            safe_host = jnp.clip(
                aircraft.host_ship,
                0,
                n_hosts - 1
            )

            host_position = jnp.take_along_axis(
                host_positions,
                safe_host[..., None],
                axis=1
            )

            update = (
                execute
                & aircraft.active
                & aircraft.on_deck
                & valid_host
            )

            return aircraft._replace(
                grid_position = jnp.where(
                    update[..., None],
                    host_position,
                    aircraft.grid_position
                ).astype(aircraft.grid_position.dtype)
            )

        ## Update gamestate
        next_gamestate = gamestate._replace(
            searcher = searcher._replace(
                type_23_frigates = next_frigates,
                wave_class_rfas = next_rfas,
                merchant_vessels = next_merchants,
                merlin_mk2s = move_decked(searcher.merlin_mk2s),
                wildcats = move_decked(searcher.wildcats),
                rise_contacts = jnp.where(execute[..., None], -1, searcher.rise_contacts),
                slameye_contacts = jnp.where(execute[..., None], -1, searcher.slameye_contacts),
                rise_contact_detectors = jnp.where(execute[..., None], False, searcher.rise_contact_detectors),
                slameye_contact_detectors = jnp.where(execute[..., None], False, searcher.slameye_contact_detectors),
                sub_colored_squares = jnp.where(execute[..., None], False, searcher.sub_colored_squares)
            ),
            evader = next_evader,
            turn = jnp.where(
                execute,
                jnp.ones_like(gamestate.turn),
                gamestate.turn
            )
        )

        return self._terminal(next_gamestate)
    
    ## ---------------------------------------------------------------------------------------------------------
    ## Evader turn steps ----------------------------------------------------------------------------------------
    ## ---------------------------------------------------------------------------------------------------------

    def step_turn_eva(
        self, 
        gamestate: GameState, 
        action_group_eva,
        unit_id_eva,
        action_eva,
        choice_eva,
        vert_div,
        hori_div,
        shde_div,
        rng_env,
    ): # -> tuple[GameState, jax.Array]
        """Resolve a batched RED action and return (gamestate, rng_env).

        Group 3 preserves that batch entry's game state. The external RNG key
        still advances once per call. rng_env is one key for the whole batch.
        """

        ## Unpack
        round = gamestate.round
        time = gamestate.time
        done = gamestate.done

        searcher = gamestate.searcher
        type_23_frigates = searcher.type_23_frigates
        wave_class_rfas = searcher.wave_class_rfas
        merchant_vessels = searcher.merchant_vessels
        merlin_mk2s = searcher.merlin_mk2s
        wildcats = searcher.wildcats

        evader = gamestate.evader
        kilo_ssks = evader.kilo_ssks
        akula_ssns = evader.akula_ssns
        nonsubs = evader.nonsubs

        B = round.shape[0]
        for array in (action_group_eva, unit_id_eva, action_eva, choice_eva):
            if array.shape != (B, 1) or not jnp.issubdtype(array.dtype, jnp.integer):
                raise ValueError("Action selectors and choices must be integer arrays of shape (B, 1).")
        selected_group = action_group_eva < 3
        checkify.check(jnp.all((action_group_eva >= 0) & (action_group_eva <= 3)),
                       "Invalid action group; 3 is an inactive batch slot.")
        checkify.check(jnp.all(~selected_group | ((gamestate.turn == 1) & ~gamestate.done)),
                       "Action submitted outside the team's active turn.")

        selected_legal = self._selected_action_legal(
            self._legal_choices_eva(gamestate, (vert_div, hori_div, shde_div)),
            action_group_eva, unit_id_eva, action_eva, choice_eva,
        )

        ## RNG
        rng_next, rng_eva = jax.random.split(rng_env)

        ## -- Unit type functions ---------------------------------------------

        def type_ki(
            _
        ):
            """
            value 0: periscope
            value 1: active sonar
            value 2: torpedo; choices: square offset or known contact
            value 3: snort

            Torpedo choices:
            first N_offsets: configured square offsets in torpedo_offsets order
            then: announced frigates
            then: periscope contacts, Kilos first then Akulas
            then: active-sonar contacts, Kilos first then Akulas
            """

            ## Setup
            cfg: dict[str, Any] = dict(self.Kilo_SSK_dict)
            torpedo_options: dict[str, Any] = cfg["torpedo"]
            cfg["torpedo"] = {
                **self.weapon_configs[torpedo_options["weapon"]],
                **torpedo_options,
            }
            n_blue = self.N_fr + self.N_wa + self.N_mv
            shots_per_turn = cfg["torpedo"]["shots per turn"]

            selected = action_group_eva == 0 # (B, 1)

            valid_unit_id = (
                (unit_id_eva >= 0)
                & (unit_id_eva < self.N_ki)
            )
            safe_unit_id = jnp.clip(
                unit_id_eva,
                0,
                self.N_ki - 1
            )

            rng_periscope, rng_sonar, rng_order, rng_mast, rng_slot, rng_hit, rng_target = (
                jax.random.split(rng_eva, 7)
            )

            torpedo_offsets = self._range_offsets(cfg["torpedo"], "3x3")

            blue_positions = jnp.concatenate(
                [
                    type_23_frigates.grid_position,
                    wave_class_rfas.grid_position,
                    merchant_vessels.grid_position,
                ],
                axis=1
            ).astype(jnp.int32)

            blue_active = jnp.concatenate(
                [
                    type_23_frigates.active,
                    wave_class_rfas.active,
                    merchant_vessels.active,
                ],
                axis=1
            )

            blue_classes = jnp.concatenate(
                [
                    jnp.zeros(self.N_fr, dtype=jnp.int32),
                    jnp.ones(self.N_wa, dtype=jnp.int32),
                    jnp.full(self.N_mv, 2, dtype=jnp.int32),
                ]
            )

            board_width, board_height = self.GAME_SETTING["board size"]

            ## Helpers

            def get_ki(name):
                array = getattr(kilo_ssks, name)
                indices = safe_unit_id.reshape(
                    (B, 1) + (1,) * (array.ndim - 2)
                )

                return jnp.take_along_axis(
                    array,
                    indices,
                    axis=1
                )
            
            ##

            def check_action(action: int, message: str) -> jax.Array:
                chosen = selected & (action_eva == action)
                enabled = self.action_permissions["kilo"][action]
                checkify.check(
                    jnp.all(~chosen | enabled),
                    "Selected Kilo action is disabled in its unit configuration.",
                )
                checkify.check(jnp.all(~chosen | selected_legal), message)
                return chosen & selected_legal

            ##

            def update_ki(execute, **changes):
                unit_mask = (
                    (jnp.arange(self.N_ki)[None, :] == safe_unit_id)
                    & execute
                )

                updates = {}

                for name, value in changes.items():
                    current = getattr(kilo_ssks, name)

                    mask = unit_mask.reshape(
                        (B, self.N_ki) + (1,) * (current.ndim - 2)
                    )

                    updates[name] = jnp.where(
                        mask,
                        jnp.asarray(value, dtype=current.dtype),
                        current
                    )

                return gamestate._replace(
                    evader = evader._replace(
                        kilo_ssks = kilo_ssks._replace(**updates)
                    )
                )

            ##

            def get_zone(positions):
                positions = positions.astype(jnp.int32)

                return self.colored_zone_ids[
                    jnp.clip(positions[..., 1], 0, board_height - 1),
                    jnp.clip(positions[..., 0], 0, board_width - 1)
                ]

            ##

            def mark_zone(current, zone, execute):
                marked = (
                    jnp.arange(25)[None, :] == zone
                ) & execute

                return current | marked.reshape(B, 5, 5)


            ##

            def resolve_search(probability, search_rng, order_rng):
                # One successful search roll reveals all active vessels
                # in the submarine's coloured zone.
                successful = (
                    jax.random.uniform(search_rng, shape=(B, 1))
                    < probability
                )

                detected = (
                    successful
                    & blue_active
                    & (get_zone(blue_positions) == submarine_zone)
                )

                contacts = jnp.where(
                    detected[..., None],
                    blue_positions,
                    -1
                )
                ids = jnp.where(
                    detected,
                    jnp.arange(n_blue)[None, :],
                    n_blue
                )
                classes = jnp.where(
                    detected,
                    blue_classes[None, :],
                    -1
                )

                keys = jax.random.split(order_rng, B)

                order = jax.vmap(
                    lambda key: jax.random.permutation(key, n_blue)
                )(keys)

                return self._pack_contacts(
                    jnp.take_along_axis(contacts, order[..., None], axis=1),
                    jnp.take_along_axis(ids, order, axis=1),
                    jnp.take_along_axis(classes, order, axis=1),
                    sentinel=n_blue
                )

            ##

            def update_contact_mapping(current, ids, execute):
                mask = (
                    (jnp.arange(self.N_ki + self.N_ak)[None, :] == safe_unit_id)
                    & execute
                )

                return jnp.where(
                    mask[..., None],
                    ids[:, None, :],
                    current
                ).astype(current.dtype)

            ##

            def expose_mast(state, execute):
                # Only the first mast exposure this turn triggers detection.
                first_exposure = execute & ~get_ki("mast_exposed")

                aircraft_positions = jnp.concatenate(
                    [
                        merlin_mk2s.grid_position,
                        wildcats.grid_position,
                    ],
                    axis=1
                )

                aircraft_eligible = jnp.concatenate(
                    [
                        (
                            merlin_mk2s.active
                            & ~merlin_mk2s.on_deck
                            & merlin_mk2s.running_status
                            & (merlin_mk2s.endurance > 0)
                        ),
                        (
                            wildcats.active
                            & ~wildcats.on_deck
                            & wildcats.running_status
                            & (wildcats.endurance > 0)
                        ),
                    ],
                    axis=1
                )

                eligible = (
                    aircraft_eligible
                    & (get_zone(aircraft_positions) == submarine_zone)
                )

                rolls = jax.random.uniform(
                    rng_mast,
                    shape=eligible.shape
                )

                successful_detectors = first_exposure & eligible & (
                    rolls < self.GAME_SETTING["Submarine commander"]["mast detection probability"]
                )
                detected = jnp.any(successful_detectors, axis=1, keepdims=True)

                # Randomly choose an unused rise-contact slot.
                # Existing contact slots remain stable.
                current_ids = state.evader.rise_contacts_id
                empty = current_ids == self.N_R

                slot_rolls = jax.random.uniform(
                    rng_slot,
                    shape=current_ids.shape
                )

                existing = current_ids == safe_unit_id
                has_existing = jnp.any(existing, axis=1, keepdims=True)
                slot = jnp.where(
                    has_existing,
                    jnp.argmax(existing, axis=1)[:, None],
                    jnp.argmax(jnp.where(empty, slot_rolls, -1.0), axis=1)[:, None]
                )

                has_slot = has_existing | jnp.any(empty, axis=1, keepdims=True)

                checkify.check(
                    jnp.all(~detected | has_slot),
                    "No free mast-contact slot."
                )

                record = detected & has_slot

                slot_mask = (
                    jnp.arange(current_ids.shape[1])[None, :] == slot
                ) & record

                next_searcher = state.searcher._replace(
                    sub_colored_squares = mark_zone(
                        state.searcher.sub_colored_squares,
                        submarine_zone,
                        first_exposure
                    ),
                    rise_contact_detectors = state.searcher.rise_contact_detectors | (
                        slot_mask[..., None] & successful_detectors[:, None, :]
                    ),
                    rise_contacts = jnp.where(
                        slot_mask[..., None],
                        position,
                        state.searcher.rise_contacts
                    )
                )

                next_evader = state.evader._replace(
                    rise_contacts_id = jnp.where(
                        slot_mask,
                        safe_unit_id,
                        current_ids
                    ).astype(current_ids.dtype),
                    heli_colored_squares = mark_zone(
                        state.evader.heli_colored_squares,
                        submarine_zone,
                        (
                            first_exposure
                            & jnp.any(
                                eligible,
                                axis=1,
                                keepdims=True
                            )
                        )
                    )
                )

                packed_positions, packed_ids, packed_detectors = self._pack_exposure_contacts(
                    next_searcher.rise_contacts, next_evader.rise_contacts_id,
                    next_searcher.rise_contact_detectors
                )
                next_searcher = next_searcher._replace(
                    rise_contacts=packed_positions, rise_contact_detectors=packed_detectors
                )
                next_evader = next_evader._replace(rise_contacts_id=packed_ids)

                return state._replace(
                    searcher = next_searcher,
                    evader = next_evader
                )

            position = get_ki("grid_position").astype(jnp.int32)
            submarine_zone = get_zone(position) # (B, 1)
            shallow = get_ki("depth") == 0

            ## Actions

            def do_periscope(
                _
            ):

                ## Check if legal
                execute = check_action(
                    0,
                    'Selected Kilo cannot use its periscope.',
                )

                ## Resolve search
                contacts, ids, classes = resolve_search(
                    cfg["periscope sensor"]["probability hit"],
                    rng_periscope,
                    rng_order
                )

                ## Update RED
                next_gamestate = update_ki(
                    execute,
                    periscope_used = True,
                    mast_exposed = True,
                    periscope_contacts = contacts[:, None, :, :],
                    periscope_classification = classes[:, None, :]
                )

                ## Update BLUE
                next_searcher = next_gamestate.searcher._replace(
                    periscope_contacts_id = update_contact_mapping(
                        searcher.periscope_contacts_id,
                        ids,
                        execute
                    )
                )

                next_gamestate = next_gamestate._replace(
                    searcher = next_searcher
                )

                return expose_mast(next_gamestate, execute)

            ##

            def do_active_sonar(
                _
            ):

                ## Check if legal
                execute = check_action(
                    1,
                    'Selected Kilo cannot use active sonar.',
                )

                ## Resolve search
                contacts, ids, _ = resolve_search(
                    cfg["active sonar sensor"]["probability hit"],
                    rng_sonar,
                    rng_order
                )

                ## Update RED
                next_gamestate = update_ki(
                    execute,
                    active_sonar_used = True,
                    active_sensor_contacts = contacts[:, None, :, :]
                )

                ## Update BLUE
                return next_gamestate._replace(
                    searcher = next_gamestate.searcher._replace(
                        sub_colored_squares = mark_zone(
                            searcher.sub_colored_squares, submarine_zone, execute
                        ),
                        active_sensor_contacts_id = update_contact_mapping(
                            searcher.active_sensor_contacts_id,
                            ids,
                            execute
                        ),
                    )
                )

            ##

            def do_torpedo(
                _
            ):

                ## Decode choice
                known_contacts = jnp.concatenate(
                    [
                        evader.announced_frigates,
                        kilo_ssks.periscope_contacts.reshape(B, -1, 2),
                        akula_ssns.periscope_contacts.reshape(B, -1, 2),
                        kilo_ssks.active_sensor_contacts.reshape(B, -1, 2),
                        akula_ssns.active_sensor_contacts.reshape(B, -1, 2),
                    ],
                    axis=1
                )

                known_ids = jnp.concatenate(
                    [
                        jnp.broadcast_to(
                            jnp.arange(self.N_fr)[None, :],
                            (B, self.N_fr)
                        ),
                        searcher.periscope_contacts_id.reshape(B, -1),
                        searcher.active_sensor_contacts_id.reshape(B, -1),
                    ],
                    axis=1
                )

                n_offsets = torpedo_offsets.shape[0]
                is_square = choice_eva < n_offsets

                safe_square = jnp.clip(choice_eva, 0, n_offsets - 1)
                square_position = (
                    position + torpedo_offsets[safe_square]
                )

                safe_contact = jnp.clip(
                    choice_eva - n_offsets,
                    0,
                    known_contacts.shape[1] - 1
                )

                contact_position = jnp.take_along_axis(
                    known_contacts,
                    safe_contact[..., None],
                    axis=1
                )
                contact_id = jnp.take_along_axis(
                    known_ids,
                    safe_contact,
                    axis=1
                )

                target_position = jnp.where(
                    is_square[..., None],
                    square_position,
                    contact_position
                )

                valid_contact = (
                    jnp.all(contact_position >= 0, axis=-1)
                    & (contact_id >= 0)
                    & (contact_id < n_blue)
                )

                valid_target = (
                    jnp.all(target_position >= 0, axis=-1)
                    & (target_position[..., 0] < board_width)
                    & (target_position[..., 1] < board_height)
                    & jnp.all(
                        jnp.abs(target_position - position) <= 1,
                        axis=-1
                    )
                    & (is_square | valid_contact)
                )

                shot_slot = (
                    shots_per_turn - get_ki("torpedoes_turn_ammo")
                )
                safe_shot_slot = jnp.clip(
                    shot_slot,
                    0,
                    shots_per_turn - 1
                )

                ## Check if legal
                execute = check_action(
                    2,
                    'Selected Kilo cannot fire a torpedo at this target.',
                )

                ## Resolve attack
                # The hit roll is visible to RED even if the square is empty.
                hit_roll = (
                    execute
                    & (
                        jax.random.uniform(rng_hit, shape=(B, 1))
                        < cfg["torpedo"]["probability hit"]
                    )
                )

                occupants = (
                    blue_active
                    & jnp.all(
                        blue_positions == target_position,
                        axis=-1
                    )
                )

                # Uniform random selection among active occupants.
                target_rolls = jax.random.uniform(
                    rng_target,
                    shape=(B, n_blue)
                )
                random_target = jnp.argmax(
                    jnp.where(occupants, target_rolls, -1.0),
                    axis=1
                )[:, None]

                victim_id = jnp.where(
                    is_square,
                    random_target,
                    contact_id
                )

                victim_present = jnp.any(
                    occupants
                    & (
                        jnp.arange(n_blue)[None, :] == victim_id
                    ),
                    axis=1,
                    keepdims=True
                )

                damage = jnp.where(
                    hit_roll
                    & victim_present
                    & (
                        jnp.arange(n_blue)[None, :] == victim_id
                    ),
                    cfg["torpedo"]["damage"],
                    0.0
                )

                ##

                def apply_damage(units, unit_damage):
                    return self._apply_damage(units, unit_damage)

                ## Update RED
                next_gamestate = update_ki(
                    execute,
                    torpedoes_remaining = get_ki("torpedoes_remaining") - 1,
                    torpedoes_turn_ammo = get_ki("torpedoes_turn_ammo") - 1
                )

                shot_mask = (
                    (
                        jnp.arange(self.N_ki)[None, :]
                        == safe_unit_id
                    )[..., None]
                    & (
                        jnp.arange(shots_per_turn)[None, None, :]
                        == safe_shot_slot[..., None]
                    )
                    & execute[..., None]
                )

                next_evader = next_gamestate.evader._replace(
                    kilo_ssks = next_gamestate.evader.kilo_ssks._replace(
                        torpedo_hit_rolls = jnp.where(
                            shot_mask,
                            hit_roll[..., None],
                            evader.kilo_ssks.torpedo_hit_rolls
                        )
                    )
                )

                ## Update BLUE
                next_searcher = searcher._replace(
                    type_23_frigates = apply_damage(
                        type_23_frigates,
                        damage[:, :self.N_fr]
                    ),
                    wave_class_rfas = apply_damage(
                        wave_class_rfas,
                        damage[:, self.N_fr:self.N_fr + self.N_wa]
                    ),
                    merchant_vessels = apply_damage(
                        merchant_vessels,
                        damage[:, self.N_fr + self.N_wa:]
                    )
                )

                ## Update gamestate
                return next_gamestate._replace(
                    searcher = next_searcher,
                    evader = next_evader
                )

            ##

            def do_snort(
                _
            ):

                ## Check if legal
                execute = check_action(
                    3,
                    'Selected Kilo cannot start snorting.',
                )

                ## Update gamestate
                # Battery recharge is applied after RED moves.
                next_gamestate = update_ki(
                    execute,
                    snorting = True,
                    mast_exposed = True
                )

                return expose_mast(next_gamestate, execute)

            ## Select action functions

            def select_action(*states):
                result = states[0]
                shape = (B,) + (1,) * (result.ndim - 1)
                action = action_eva.reshape(shape)

                for i in range(1, len(states)):
                    result = jnp.where(
                        action == i,
                        states[i],
                        result
                    )

                return result

            ## Update gamestate
            checkify.check(
                jnp.all(
                    ~selected
                    | (
                        (action_eva >= 0)
                        & (action_eva < 4)
                    )
                ),
                "Invalid Kilo action."
            )

            next_gamestate = jax.tree.map(
                select_action,
                do_periscope(None),
                do_active_sonar(None),
                do_torpedo(None),
                do_snort(None)
            )

            return next_gamestate

        ##

        def type_ak(
            _
        ):
            """
            value 0: periscope
            value 1: active sonar
            value 2: torpedo; choices: square offset or known contact
            value 3: cruise missile; choices: square offset or known contact

            Weapon choices:
            first N_offsets: square offsets in the weapon's range matrix
            then: announced frigates
            then: periscope contacts, Kilos first then Akulas
            then: active-sonar contacts, Kilos first then Akulas
            """

            ## Setup
            cfg: dict[str, Any] = dict(self.Akula_SSN_dict)
            for weapon_name in ("torpedo", "cruise missile"):
                weapon_options: dict[str, Any] = cfg[weapon_name]
                cfg[weapon_name] = {
                    **self.weapon_configs[weapon_options["weapon"]],
                    **weapon_options,
                }
            n_blue = self.N_fr + self.N_wa + self.N_mv
            n_subs = self.N_ki + self.N_ak

            selected = action_group_eva == 1 # (B, 1)

            valid_unit_id = (
                (unit_id_eva >= 0)
                & (unit_id_eva < self.N_ak)
            )

            safe_unit_id = jnp.clip(
                unit_id_eva,
                0,
                self.N_ak - 1
            )

            sub_id = self.N_ki + safe_unit_id # (B, 1)

            (
                rng_periscope,
                rng_sonar,
                rng_periscope_order,
                rng_sonar_order,
                rng_mast,
                rng_mast_slot,
                rng_torpedo,
                rng_torpedo_target,
                rng_missile,
                rng_missile_target,
                rng_slameye,
                rng_slameye_slot,
            ) = jax.random.split(rng_eva, 12)

            torpedo_offsets = self._range_offsets(cfg["torpedo"], "3x3")

            missile_offsets = self._range_offsets(cfg["cruise missile"], "13x13")

            blue_positions = jnp.concatenate(
                [
                    type_23_frigates.grid_position,
                    wave_class_rfas.grid_position,
                    merchant_vessels.grid_position,
                ],
                axis=1
            ).astype(jnp.int32)

            blue_active = jnp.concatenate(
                [
                    type_23_frigates.active,
                    wave_class_rfas.active,
                    merchant_vessels.active,
                ],
                axis=1
            )

            blue_classes = jnp.concatenate(
                [
                    jnp.zeros(self.N_fr, dtype=jnp.int32),
                    jnp.ones(self.N_wa, dtype=jnp.int32),
                    jnp.full(self.N_mv, 2, dtype=jnp.int32),
                ]
            )

            board_width, board_height = self.GAME_SETTING["board size"]

            ## Helpers

            def get_ak(name):
                array = getattr(akula_ssns, name)

                indices = safe_unit_id.reshape(
                    (B, 1) + (1,) * (array.ndim - 2)
                )

                return jnp.take_along_axis(
                    array,
                    indices,
                    axis=1
                )

            ##

            def check_action(action: int, message: str) -> jax.Array:
                chosen = selected & (action_eva == action)
                enabled = self.action_permissions["akula"][action]
                checkify.check(
                    jnp.all(~chosen | enabled),
                    "Selected Akula action is disabled in its unit configuration.",
                )
                checkify.check(jnp.all(~chosen | selected_legal), message)
                return chosen & selected_legal

            ##

            def update_ak(execute, **changes):
                unit_mask = (
                    (jnp.arange(self.N_ak)[None, :] == safe_unit_id)
                    & execute
                )

                updates = {}

                for name, value in changes.items():
                    current = getattr(akula_ssns, name)

                    mask = unit_mask.reshape(
                        (B, self.N_ak) + (1,) * (current.ndim - 2)
                    )

                    updates[name] = jnp.where(
                        mask,
                        jnp.asarray(value, dtype=current.dtype),
                        current
                    )

                return gamestate._replace(
                    evader = evader._replace(
                        akula_ssns = akula_ssns._replace(**updates)
                    )
                )

            ##

            def get_zone(positions):
                positions = positions.astype(jnp.int32)

                return self.colored_zone_ids[
                    jnp.clip(positions[..., 1], 0, board_height - 1),
                    jnp.clip(positions[..., 0], 0, board_width - 1)
                ]

            ##

            def mark_zone(current, zone, execute):
                marked = (
                    jnp.arange(25)[None, :] == zone
                ) & execute

                return current | marked.reshape(B, 5, 5)

            ##

            def update_contact_mapping(current, ids, execute):
                mask = (
                    (jnp.arange(n_subs)[None, :] == sub_id)
                    & execute
                )

                return jnp.where(
                    mask[..., None],
                    ids[:, None, :],
                    current
                ).astype(current.dtype)

            ##

            def resolve_search(probability, search_rng, order_rng):
                # A successful search reveals all active vessels
                # in the submarine's coloured zone.
                successful = (
                    jax.random.uniform(
                        search_rng,
                        shape=(B, 1)
                    )
                    < probability
                )

                detected = (
                    successful
                    & blue_active
                    & (get_zone(blue_positions) == submarine_zone)
                )

                contacts = jnp.where(
                    detected[..., None],
                    blue_positions,
                    -1
                )

                ids = jnp.where(
                    detected,
                    jnp.arange(n_blue, dtype=jnp.int32)[None, :],
                    n_blue
                )

                classes = jnp.where(
                    detected,
                    blue_classes[None, :],
                    -1
                )

                keys = jax.random.split(order_rng, B)

                order = jax.vmap(
                    lambda key: jax.random.permutation(key, n_blue)
                )(keys)

                return self._pack_contacts(
                    jnp.take_along_axis(contacts, order[..., None], axis=1),
                    jnp.take_along_axis(ids, order, axis=1),
                    jnp.take_along_axis(classes, order, axis=1),
                    sentinel=n_blue
                )

            ##

            def record_sub_contact(
                current_positions,
                current_ids,
                detected,
                slot_rng,
                current_detectors,
                successful_detectors
            ):
                # Reuse the existing contact slot if this Akula
                # has already been detected by this modality.
                existing = current_ids == sub_id

                has_existing = jnp.any(
                    existing,
                    axis=1,
                    keepdims=True
                )

                existing_slot = jnp.argmax(
                    existing,
                    axis=1
                )[:, None]

                empty = current_ids == self.N_R

                has_empty = jnp.any(
                    empty,
                    axis=1,
                    keepdims=True
                )

                slot_rolls = jax.random.uniform(
                    slot_rng,
                    shape=current_ids.shape
                )

                empty_slot = jnp.argmax(
                    jnp.where(empty, slot_rolls, -1.0),
                    axis=1
                )[:, None]

                slot = jnp.where(
                    has_existing,
                    existing_slot,
                    empty_slot
                )

                has_slot = has_existing | has_empty

                checkify.check(
                    jnp.all(~detected | has_slot),
                    "No free submarine-contact slot."
                )

                mask = (
                    (
                        jnp.arange(current_ids.shape[1])[None, :]
                        == slot
                    )
                    & detected
                    & has_slot
                )

                return self._pack_exposure_contacts(
                    jnp.where(
                        mask[..., None],
                        position,
                        current_positions
                    ).astype(current_positions.dtype),
                    jnp.where(
                        mask,
                        sub_id,
                        current_ids
                    ).astype(current_ids.dtype),
                    current_detectors | (mask[..., None] & successful_detectors[:, None, :])
                )

            position = get_ak("grid_position").astype(jnp.int32)
            submarine_zone = get_zone(position) # (B, 1)
            shallow = get_ak("depth") == 0

            aircraft_positions = jnp.concatenate(
                [
                    merlin_mk2s.grid_position,
                    wildcats.grid_position,
                ],
                axis=1
            )

            aircraft_airborne = jnp.concatenate(
                [
                    (
                        merlin_mk2s.active
                        & ~merlin_mk2s.on_deck
                        & merlin_mk2s.running_status
                        & (merlin_mk2s.endurance > 0)
                    ),
                    (
                        wildcats.active
                        & ~wildcats.on_deck
                        & wildcats.running_status
                        & (wildcats.endurance > 0)
                    ),
                ],
                axis=1
            )

            eligible_aircraft = (
                aircraft_airborne
                & (
                    get_zone(aircraft_positions)
                    == submarine_zone
                )
            )

            helicopter_present = jnp.any(
                eligible_aircraft,
                axis=1,
                keepdims=True
            )

            ##

            def expose_mast(state, execute):
                # Use the pre-action mast state to avoid rerolling.
                first_exposure = (
                    execute & ~get_ak("mast_exposed")
                )

                successful_detectors = first_exposure & eligible_aircraft & (
                    jax.random.uniform(rng_mast, shape=eligible_aircraft.shape)
                    < self.GAME_SETTING["Submarine commander"]["mast detection probability"]
                )
                detected = jnp.any(successful_detectors, axis=1, keepdims=True)

                contacts, ids, detectors = record_sub_contact(
                    state.searcher.rise_contacts,
                    state.evader.rise_contacts_id,
                    detected,
                    rng_mast_slot,
                    state.searcher.rise_contact_detectors,
                    successful_detectors
                )

                return state._replace(
                    searcher = state.searcher._replace(
                        sub_colored_squares = mark_zone(
                            state.searcher.sub_colored_squares,
                            submarine_zone,
                            first_exposure
                        ),
                        rise_contacts = contacts,
                        rise_contact_detectors = detectors
                    ),
                    evader = state.evader._replace(
                        rise_contacts_id = ids,
                        heli_colored_squares = mark_zone(
                            state.evader.heli_colored_squares,
                            submarine_zone,
                            first_exposure & helicopter_present
                        )
                    )
                )

            ##

            def resolve_weapon(
                action,
                weapon_cfg,
                offsets,
                remaining_field,
                allowance_field,
                hit_field,
                hit_rng,
                target_rng
            ):

                ## Decode choice
                known_contacts = jnp.concatenate(
                    [
                        evader.announced_frigates,
                        kilo_ssks.periscope_contacts.reshape(B, -1, 2),
                        akula_ssns.periscope_contacts.reshape(B, -1, 2),
                        kilo_ssks.active_sensor_contacts.reshape(B, -1, 2),
                        akula_ssns.active_sensor_contacts.reshape(B, -1, 2),
                    ],
                    axis=1
                )

                known_ids = jnp.concatenate(
                    [
                        jnp.broadcast_to(
                            jnp.arange(self.N_fr, dtype=jnp.int32)[None, :],
                            (B, self.N_fr)
                        ),
                        searcher.periscope_contacts_id.reshape(B, -1),
                        searcher.active_sensor_contacts_id.reshape(B, -1),
                    ],
                    axis=1
                )

                n_offsets = offsets.shape[0]
                n_contacts = known_contacts.shape[1]

                is_square = choice_eva < n_offsets

                safe_square = jnp.clip(
                    choice_eva,
                    0,
                    n_offsets - 1
                )

                square_position = (
                    position + offsets[safe_square]
                )

                safe_contact = jnp.clip(
                    choice_eva - n_offsets,
                    0,
                    n_contacts - 1
                )

                contact_position = jnp.take_along_axis(
                    known_contacts,
                    safe_contact[..., None],
                    axis=1
                )

                contact_id = jnp.take_along_axis(
                    known_ids,
                    safe_contact,
                    axis=1
                )

                target_position = jnp.where(
                    is_square[..., None],
                    square_position,
                    contact_position
                )

                valid_contact = (
                    jnp.all(contact_position >= 0, axis=-1)
                    & (contact_id >= 0)
                    & (contact_id < n_blue)
                )

                inside_board = (
                    (target_position[..., 0] >= 0)
                    & (target_position[..., 0] < board_width)
                    & (target_position[..., 1] >= 0)
                    & (target_position[..., 1] < board_height)
                )

                difference = target_position - position

                in_range = jnp.any(
                    jnp.all(
                        difference[..., None, :]
                        == offsets[None, None, :, :],
                        axis=-1
                    ),
                    axis=-1
                )

                remaining = get_ak(remaining_field)
                allowance = get_ak(allowance_field)
                previous_rolls = get_ak(hit_field)

                shots_per_turn = weapon_cfg["shots per turn"]
                shot_slot = shots_per_turn - allowance

                safe_shot_slot = jnp.clip(
                    shot_slot,
                    0,
                    previous_rolls.shape[-1] - 1
                )

                ## Check if legal
                execute = check_action(
                    action,
                    'Selected Akula cannot fire this weapon at this target.',
                )

                ## Resolve attack
                # RED observes this roll, even if no vessel is present.
                hit_roll = (
                    execute
                    & (
                        jax.random.uniform(
                            hit_rng,
                            shape=(B, 1)
                        )
                        < weapon_cfg["probability hit"]
                    )
                )

                occupants = (
                    blue_active
                    & jnp.all(
                        blue_positions == target_position,
                        axis=-1
                    )
                )

                # Speculative square attacks select uniformly among
                # active surface vessels occupying that square.
                target_rolls = jax.random.uniform(
                    target_rng,
                    shape=(B, n_blue)
                )

                random_target = jnp.argmax(
                    jnp.where(
                        occupants,
                        target_rolls,
                        -1.0
                    ),
                    axis=1
                )[:, None]

                victim_id = jnp.where(
                    is_square,
                    random_target,
                    contact_id
                )

                victim_present = jnp.any(
                    occupants
                    & (
                        jnp.arange(n_blue)[None, :]
                        == victim_id
                    ),
                    axis=1,
                    keepdims=True
                )

                damage = jnp.where(
                    hit_roll
                    & victim_present
                    & (
                        jnp.arange(n_blue)[None, :]
                        == victim_id
                    ),
                    weapon_cfg["damage"],
                    0.0
                )

                ##

                def apply_damage(units, unit_damage):
                    return self._apply_damage(units, unit_damage)

                ## Update RED
                shot_mask = (
                    jnp.arange(previous_rolls.shape[-1])[None, None, :]
                    == safe_shot_slot[..., None]
                )

                next_rolls = jnp.where(
                    shot_mask,
                    hit_roll[..., None],
                    previous_rolls
                )

                next_gamestate = update_ak(
                    execute,
                    **{
                        remaining_field: remaining - 1,
                        allowance_field: allowance - 1,
                        hit_field: next_rolls,
                    }
                )

                ## Update BLUE
                next_searcher = next_gamestate.searcher._replace(
                    type_23_frigates = apply_damage(
                        type_23_frigates,
                        damage[:, :self.N_fr]
                    ),
                    wave_class_rfas = apply_damage(
                        wave_class_rfas,
                        damage[:, self.N_fr:self.N_fr + self.N_wa]
                    ),
                    merchant_vessels = apply_damage(
                        merchant_vessels,
                        damage[:, self.N_fr + self.N_wa:]
                    )
                )

                return (
                    next_gamestate._replace(
                        searcher = next_searcher
                    ),
                    execute,
                    target_position,
                )

            ## Actions

            def do_periscope(
                _
            ):

                ## Check if legal
                execute = check_action(
                    0,
                    'Selected Akula cannot use its periscope.',
                )

                ## Resolve search
                contacts, ids, classes = resolve_search(
                    cfg["periscope sensor"]["probability hit"],
                    rng_periscope,
                    rng_periscope_order
                )

                ## Update RED
                next_gamestate = update_ak(
                    execute,
                    periscope_used = True,
                    mast_exposed = True,
                    periscope_contacts = contacts[:, None, :, :],
                    periscope_classification = classes[:, None, :]
                )

                ## Update BLUE
                next_gamestate = next_gamestate._replace(
                    searcher = next_gamestate.searcher._replace(
                        periscope_contacts_id = update_contact_mapping(
                            searcher.periscope_contacts_id,
                            ids,
                            execute
                        )
                    )
                )

                return expose_mast(
                    next_gamestate,
                    execute
                )

            ##

            def do_active_sonar(
                _
            ):

                ## Check if legal
                execute = check_action(
                    1,
                    'Selected Akula cannot use active sonar.',
                )

                ## Resolve search
                contacts, ids, _ = resolve_search(
                    cfg["active sonar sensor"]["probability hit"],
                    rng_sonar,
                    rng_sonar_order
                )

                ## Update RED
                next_gamestate = update_ak(
                    execute,
                    active_sonar_used = True,
                    active_sensor_contacts = contacts[:, None, :, :]
                )

                ## Update BLUE
                return next_gamestate._replace(
                    searcher = next_gamestate.searcher._replace(
                        sub_colored_squares = mark_zone(
                            searcher.sub_colored_squares, submarine_zone, execute
                        ),
                        active_sensor_contacts_id = update_contact_mapping(
                            searcher.active_sensor_contacts_id,
                            ids,
                            execute
                        )
                    )
                )

            ##

            def do_torpedo(
                _
            ):

                next_gamestate, _, _ = resolve_weapon(
                    action = 2,
                    weapon_cfg = cfg["torpedo"],
                    offsets = torpedo_offsets,
                    remaining_field = "torpedoes_remaining",
                    allowance_field = "torpedoes_turn_ammo",
                    hit_field = "torpedo_hit_rolls",
                    hit_rng = rng_torpedo,
                    target_rng = rng_torpedo_target
                )

                return next_gamestate

            ##

            def do_cruise_missile(
                _
            ):

                ## Resolve attack
                next_gamestate, execute, target_position = resolve_weapon(
                    action = 3,
                    weapon_cfg = cfg["cruise missile"],
                    offsets = missile_offsets,
                    remaining_field = "cruise_missiles_remaining",
                    allowance_field = "cruise_missiles_turn_ammo",
                    hit_field = "cruise_missile_hit_rolls",
                    hit_rng = rng_missile,
                    target_rng = rng_missile_target
                )

                ## Resolve SLAMEYE detection
                # Eligibility uses the announced target square's zone,
                # independently of the Akula's own coloured zone.
                target_zone = get_zone(target_position[:, 0, :])[:, None]
                slameye_eligible = (
                    aircraft_airborne
                    & (get_zone(aircraft_positions) == target_zone)
                )
                target_helicopter_present = jnp.any(
                    slameye_eligible, axis=1, keepdims=True,
                )
                successful_detectors = execute & slameye_eligible & (
                    jax.random.uniform(rng_slameye, shape=slameye_eligible.shape)
                    < cfg["cruise missile"]["slameye detection probability"]
                )
                detected = jnp.any(successful_detectors, axis=1, keepdims=True)

                contacts, ids, detectors = record_sub_contact(
                    next_gamestate.searcher.slameye_contacts,
                    next_gamestate.evader.slameye_contacts_id,
                    detected,
                    rng_slameye_slot,
                    next_gamestate.searcher.slameye_contact_detectors,
                    successful_detectors
                )

                ## Update gamestate
                return next_gamestate._replace(
                    searcher = next_gamestate.searcher._replace(
                        slameye_contacts = contacts,
                        slameye_contact_detectors = detectors,
                        sub_colored_squares = mark_zone(
                            next_gamestate.searcher.sub_colored_squares,
                            submarine_zone,
                            detected
                        )
                    ),
                    evader = next_gamestate.evader._replace(
                        slameye_contacts_id = ids,
                        heli_colored_squares = mark_zone(
                            next_gamestate.evader.heli_colored_squares,
                            target_zone,
                            execute & target_helicopter_present
                        )
                    )
                )

            ## Select action functions

            def select_action(*states):
                result = states[0]
                shape = (B,) + (1,) * (result.ndim - 1)
                action = action_eva.reshape(shape)

                for i in range(1, len(states)):
                    result = jnp.where(
                        action == i,
                        states[i],
                        result
                    )

                return result

            ## Update gamestate
            checkify.check(
                jnp.all(
                    ~selected
                    | (
                        (action_eva >= 0)
                        & (action_eva < 4)
                    )
                ),
                "Invalid Akula action."
            )

            next_gamestate = jax.tree.map(
                select_action,
                do_periscope(None),
                do_active_sonar(None),
                do_torpedo(None),
                do_cruise_missile(None)
            )

            return next_gamestate
        
        ##
        
        def type_shared(
            _
        ):
            """Resolve comms broadcast and apply the chosen WSM amendment."""

            ## Unpack
            searcher = gamestate.searcher
            evader = gamestate.evader
            wsm = evader

            B = gamestate.turn.shape[0]
            n_subs = self.N_ki + self.N_ak
            width, height = self.GAME_SETTING["board size"]

            selected = action_group_eva == 2 # (B, 1)

            active = jnp.concatenate(
                [
                    evader.kilo_ssks.active,
                    evader.akula_ssns.active,
                ],
                axis=1
            )

            positions = jnp.concatenate(
                [
                    evader.kilo_ssks.grid_position,
                    evader.akula_ssns.grid_position,
                ],
                axis=1
            ).astype(jnp.int32)

            depth = jnp.concatenate(
                [
                    evader.kilo_ssks.depth,
                    evader.akula_ssns.depth,
                ],
                axis=1
            )

            mast_exposed = jnp.concatenate(
                [
                    evader.kilo_ssks.mast_exposed,
                    evader.akula_ssns.mast_exposed,
                ],
                axis=1
            )

            ## Check input structure
            n_vert = wsm.vert_div.shape[1]
            n_hori = wsm.hori_div.shape[1]
            n_regions = (n_vert + 1) * (n_hori + 1)

            if vert_div.shape != (B, n_vert):
                raise ValueError("Invalid vert_div shape.")

            if hori_div.shape != (B, n_hori):
                raise ValueError("Invalid hori_div shape.")

            if shde_div.shape != (B, n_regions, 2):
                raise ValueError("Invalid shde_div shape.")

            if not all(
                jnp.issubdtype(array.dtype, jnp.integer)
                for array in (vert_div, hori_div, shde_div)
            ):
                raise TypeError("WSM inputs must contain integer indices.")

            ## Validate waterspace
            # Boundary 10 separates coordinates 0..9 from 10..23.
            valid_vert = (
                jnp.all(
                    (vert_div > 0) & (vert_div < width),
                    axis=1,
                    keepdims=True
                )
                & jnp.all(
                    jnp.diff(vert_div, axis=1) > 0,
                    axis=1,
                    keepdims=True
                )
            )

            valid_hori = (
                jnp.all(
                    (hori_div > 0) & (hori_div < height),
                    axis=1,
                    keepdims=True
                )
                & jnp.all(
                    jnp.diff(hori_div, axis=1) > 0,
                    axis=1,
                    keepdims=True
                )
            )

            valid_allocation = jnp.all(
                (shde_div >= 0) & (shde_div <= n_subs),
                axis=(1, 2)
            )[:, None]

            region_x = jnp.sum(
                positions[..., 0, None] >= vert_div[:, None, :],
                axis=-1
            )

            region_y = jnp.sum(
                positions[..., 1, None] >= hori_div[:, None, :],
                axis=-1
            )

            region = region_y * (n_vert + 1) + region_x

            allocation = jnp.take_along_axis(
                shde_div,
                region[..., None],
                axis=1
            ) # (B, N_subs, 2)

            assigned = (
                allocation
                == jnp.arange(n_subs)[None, :, None]
            )

            # Every active submarine needs exactly one depth
            # allocation in the region it currently occupies.
            valid_depth = jnp.all(
                ~active | (jnp.sum(assigned, axis=-1) == 1),
                axis=1,
                keepdims=True
            )

            next_depth = jnp.argmax(
                assigned,
                axis=-1
            ) # (B, N_subs)

            ## Check if legal
            can_broadcast = (
                self._broadcast_legal(gamestate, vert_div, hori_div, shde_div)
                & selected_legal
            )

            checkify.check(
                jnp.all(~selected | can_broadcast),
                "RED cannot broadcast or apply this WSM amendment."
            )

            execute = selected & can_broadcast # (B, 1)

            ## Resolve mast exposure
            # Exposure occurs before applying the new depth allocations.
            first_exposure = (
                execute
                & active
                & ~mast_exposed
            ) # (B, N_subs)

            ##

            def get_zone(position):
                return self.colored_zone_ids[
                    jnp.clip(
                        position[..., 1].astype(jnp.int32),
                        0,
                        height - 1
                    ),
                    jnp.clip(
                        position[..., 0].astype(jnp.int32),
                        0,
                        width - 1
                    )
                ]

            submarine_zones = get_zone(positions)

            aircraft_positions = jnp.concatenate(
                [
                    searcher.merlin_mk2s.grid_position,
                    searcher.wildcats.grid_position,
                ],
                axis=1
            )

            aircraft_eligible = jnp.concatenate(
                [
                    (
                        searcher.merlin_mk2s.active
                        & ~searcher.merlin_mk2s.on_deck
                        & searcher.merlin_mk2s.running_status
                        & (searcher.merlin_mk2s.endurance > 0)
                    ),
                    (
                        searcher.wildcats.active
                        & ~searcher.wildcats.on_deck
                        & searcher.wildcats.running_status
                        & (searcher.wildcats.endurance > 0)
                    ),
                ],
                axis=1
            )

            aircraft_zones = get_zone(aircraft_positions)

            eligible = (
                first_exposure[..., None]
                & aircraft_eligible[:, None, :]
                & (
                    submarine_zones[..., None]
                    == aircraft_zones[:, None, :]
                )
            ) # (B, N_subs, N_me + N_wi)

            rng_detection, rng_slots = jax.random.split(rng_eva)

            rolls = jax.random.uniform(
                rng_detection,
                shape=eligible.shape
            )

            successful_detectors = eligible & (
                rolls < self.GAME_SETTING["Submarine commander"]["mast detection probability"]
            )
            detected = jnp.any(successful_detectors, axis=-1)

            ## Update BLUE contacts
            rise_contacts = searcher.rise_contacts
            rise_contacts_id = evader.rise_contacts_id
            rise_detectors = searcher.rise_contact_detectors

            slot_keys = jax.random.split(
                rng_slots,
                n_subs
            )

            for sub in range(n_subs):

                existing = rise_contacts_id == sub
                empty = rise_contacts_id == self.N_R

                has_existing = jnp.any(
                    existing,
                    axis=1
                )
                has_empty = jnp.any(
                    empty,
                    axis=1
                )

                slot_rolls = jax.random.uniform(
                    slot_keys[sub],
                    shape=rise_contacts_id.shape
                )

                slot = jnp.where(
                    has_existing,
                    jnp.argmax(existing, axis=1),
                    jnp.argmax(
                        jnp.where(empty, slot_rolls, -1.0),
                        axis=1
                    )
                )

                has_slot = has_existing | has_empty

                checkify.check(
                    jnp.all(~detected[:, sub] | has_slot),
                    "No free mast-contact slot."
                )

                record = (
                    (
                        jnp.arange(rise_contacts_id.shape[1])[None, :]
                        == slot[:, None]
                    )
                    & detected[:, sub, None]
                    & has_slot[:, None]
                )

                rise_contacts = jnp.where(
                    record[..., None],
                    positions[:, sub:sub + 1, :],
                    rise_contacts
                ).astype(rise_contacts.dtype)

                rise_detectors = rise_detectors | (
                    record[..., None] & successful_detectors[:, sub:sub + 1, :]
                )
                rise_contacts_id = jnp.where(
                    record,
                    sub,
                    rise_contacts_id
                ).astype(rise_contacts_id.dtype)

            rise_contacts, rise_contacts_id, rise_detectors = self._pack_exposure_contacts(
                rise_contacts, rise_contacts_id, rise_detectors
            )

            ## Update announced zones
            zone_ids = jnp.arange(25)[None, None, :]

            announced_submarines = jnp.any(
                first_exposure[..., None]
                & (
                    submarine_zones[..., None]
                    == zone_ids
                ),
                axis=1
            ).reshape(B, 5, 5)

            announced_helicopters = jnp.any(
                jnp.any(eligible, axis=-1)[..., None]
                & (
                    submarine_zones[..., None]
                    == zone_ids
                ),
                axis=1
            ).reshape(B, 5, 5)

            ## Update waterspace
            next_wsm = wsm._replace(
                vert_div = jnp.where(
                    execute,
                    vert_div,
                    wsm.vert_div
                ).astype(wsm.vert_div.dtype),
                hori_div = jnp.where(
                    execute,
                    hori_div,
                    wsm.hori_div
                ).astype(wsm.hori_div.dtype),
                shde_div = jnp.where(
                    execute[..., None],
                    shde_div,
                    wsm.shde_div
                ).astype(wsm.shde_div.dtype)
            )

            ## Update submarines
            exposed = mast_exposed | (execute & active)

            next_kilos = evader.kilo_ssks._replace(
                mast_exposed = exposed[:, :self.N_ki],
                depth = jnp.where(
                    execute & evader.kilo_ssks.active,
                    next_depth[:, :self.N_ki],
                    evader.kilo_ssks.depth
                ).astype(evader.kilo_ssks.depth.dtype)
            )

            next_akulas = evader.akula_ssns._replace(
                mast_exposed = exposed[:, self.N_ki:],
                depth = jnp.where(
                    execute & evader.akula_ssns.active,
                    next_depth[:, self.N_ki:],
                    evader.akula_ssns.depth
                ).astype(evader.akula_ssns.depth.dtype)
            )

            ## Update gamestate
            next_gamestate = gamestate._replace(
                searcher = searcher._replace(
                    rise_contacts = rise_contacts,
                    rise_contact_detectors = rise_detectors,
                    sub_colored_squares = (
                        searcher.sub_colored_squares
                        | announced_submarines
                    )
                ),
                evader = evader._replace(
                    kilo_ssks = next_kilos,
                    akula_ssns = next_akulas,
                    vert_div = next_wsm.vert_div,
                    hori_div = next_wsm.hori_div,
                    shde_div = next_wsm.shde_div,
                    comms_broadcast_done = (
                        evader.comms_broadcast_done | execute
                    ),
                    rise_contacts_id = rise_contacts_id,
                    heli_colored_squares = (
                        evader.heli_colored_squares
                        | announced_helicopters
                    )
                )
            )

            return next_gamestate
        
        ## Select type functions

        def select_type(ki, ak, shared, unchanged):
            shape = (action_group_eva.shape[0],) + (1,) * (ki.ndim - 1)
            unit_type = action_group_eva.reshape(shape)

            return jnp.where(
                unit_type == 0,
                ki,
                jnp.where(
                    unit_type == 1,
                    ak,
                    jnp.where(
                        unit_type == 2,
                        shared,
                        unchanged
                    )
                )
            )

        ## Update gamestate

        next_gamestate = jax.tree.map(
            select_type,
            type_ki(None),
            type_ak(None),
            type_shared(None),
            gamestate
        )

        return self._terminal(next_gamestate), rng_next
    
    ## ---------------------------------------------------------------------------------------------------------
    ## Evader finish turn --------------------------------------------------------------------------------------
    ## ---------------------------------------------------------------------------------------------------------
     
    def finish_turn_eva(
        self,
        gamestate: GameState,
        course_ki,
        speed_ki,
        course_ak,
        speed_ak,
        mask_finish=None
    ):
        """Move submarines, resolve round-end bookkeeping and pass control to BLUE.

        Announcements describe departure positions. All clocks decrease here,
        after RED moves. Event/contact records remain readable until their
        team's next turn begins; consumption counters reset at round-end.
        """

        ## Unpack
        if mask_finish is None:
            mask_finish = (gamestate.turn == 1) & ~gamestate.done
        if mask_finish.shape != gamestate.turn.shape:
            raise ValueError("mask_finish must have shape (B, 1).")
        searcher = gamestate.searcher
        evader = gamestate.evader
        ki = evader.kilo_ssks
        ak = evader.akula_ssns
        wsm = evader
        minutes = self.time_step

        ## Helpers
        def get_movement(
            units, course, speed, options, cfg, ids, label: str,
            battery=None, snorting=None,
        ):
            if course.shape != units.course.shape or speed.shape != units.speed.shape:
                raise ValueError("Movement arrays must match the unit course/speed shapes.")
            position, grid, depth, legal, conditions = self._submarine_movement_rules(
                evader,
                position=units.position, active=units.active, health=units.health,
                depth=units.depth, course=course, speed=speed, options=options,
                config=cfg, ids=ids, battery=battery, snorting=snorting,
            )
            reasons = {
                "course": "choose one of the eight directions when moving",
                "speed": "the selected speed is not configured",
                "damage": "damage limits the submarine's maximum speed",
                "inside": "the destination is outside the board",
                "allocated": "the destination has no valid WSM allocation for this submarine",
                "battery": "insufficient battery for the selected speed",
                "snort": "snorting requires shallow depth and a permitted speed",
            }
            for name, condition in conditions.items():
                checkify.check(
                    jnp.all(~mask_finish | ~units.active | condition),
                    f"{label} cannot make this movement: {reasons[name]}.",
                )
            return position, grid, depth, legal

        ## Check if legal
        position_ki, grid_ki, depth_ki, legal_ki = get_movement(
            ki, course_ki, speed_ki, self.speeds_ki, self.Kilo_SSK_dict,
            jnp.arange(self.N_ki), "Kilo", battery=ki.battery, snorting=ki.snorting,
        )
        position_ak, grid_ak, depth_ak, legal_ak = get_movement(
            ak, course_ak, speed_ak, self.speeds_ak, self.Akula_SSN_dict,
            self.N_ki + jnp.arange(self.N_ak), "Akula"
        )

        battery_cfg = self.Kilo_SSK_dict["battery"]
        discharge = jnp.where(speed_ki > 0.5, battery_cfg["depletion"], 0)
        legal = ((gamestate.turn == 1) & ~gamestate.done
                 & jnp.all(legal_ki, axis=1, keepdims=True)
                 & jnp.all(legal_ak, axis=1, keepdims=True))
        checkify.check(jnp.all(~mask_finish | legal),
                       "RED cannot finish its turn with these submarine movements.")
        execute = mask_finish & legal

        ## Move submarines
        def move(units, course, speed, position, grid, depth):
            update = execute & units.active
            return units._replace(
                position = jnp.where(update[..., None], position, units.position).astype(units.position.dtype),
                grid_position = jnp.where(update[..., None], grid, units.grid_position).astype(units.grid_position.dtype),
                course = jnp.where(update[..., None], course, units.course).astype(units.course.dtype),
                speed = jnp.where(update, speed, units.speed).astype(units.speed.dtype),
                depth = jnp.where(update, depth, units.depth).astype(units.depth.dtype)
            )

        next_ki = move(ki, course_ki, speed_ki, position_ki, grid_ki, depth_ki)
        next_ak = move(ak, course_ak, speed_ak, position_ak, grid_ak, depth_ak)
        battery = jnp.where(
            ki.snorting,
            jnp.minimum(ki.battery + battery_cfg["snort recharge"], battery_cfg["full charge"]),
            ki.battery - discharge
        )
        next_ki = next_ki._replace(
            battery = jnp.where(execute & ki.active, battery, ki.battery).astype(ki.battery.dtype)
        )

        ## Passive sonar: report the squares moved from
        rows_ki, cols_ki = self._passive_reports(
            ki.grid_position, ki.active, speed_ki, self.Kilo_SSK_dict, gamestate.round
        )
        rows_ak, cols_ak = self._passive_reports(
            ak.grid_position, ak.active, speed_ak, self.Akula_SSN_dict, gamestate.round
        )
        ##

        def merge(first, second):
            values = jnp.sort(jnp.concatenate([first, second], axis=1), axis=1)
            previous = jnp.concatenate([jnp.full((values.shape[0], 1), -1), values[:, :-1]], axis=1)
            return jnp.sort(jnp.where(values != previous, values, 24), axis=1)

        receiver = (jnp.any(searcher.type_23_frigates.active, axis=1, keepdims=True)
                    & self.Type_23_Frigate_dict.get("passive sonar sensor", {}).get("available", True))
        next_searcher = searcher._replace(
            passive_sonar_rows = jnp.where(execute, jnp.where(receiver, merge(rows_ki, rows_ak), 24), searcher.passive_sonar_rows),
            passive_sonar_cols = jnp.where(execute, jnp.where(receiver, merge(cols_ki, cols_ak), 24), searcher.passive_sonar_cols)
        )

        ## Aircraft clocks and service completion
        def update_aircraft(aircraft, cfg, budget):
            ##

            def decrease(timer):
                return jnp.maximum(timer - minutes, 0).astype(timer.dtype)

            afbf = decrease(aircraft.afbf_time_left)
            resupply = decrease(aircraft.resupply_time_left)
            afbf_complete = (aircraft.afbf_time_left > 0) & (afbf == 0)
            resupply_complete = (aircraft.resupply_time_left > 0) & (resupply == 0)
            endurance = jnp.maximum(
                aircraft.endurance - jnp.where(aircraft.running_status, minutes, 0), 0
            )
            endurance = jnp.where(resupply_complete, cfg["endurance"]["0 ammo"], endurance)
            fuel_lost = ~aircraft.on_deck & (endurance <= 0)
            host_ids = jnp.clip(aircraft.host_ship, 0, self.N_fr + self.N_wa - 1)
            host_active = jnp.take_along_axis(
                jnp.concatenate([searcher.type_23_frigates.active, searcher.wave_class_rfas.active], axis=1),
                host_ids, axis=1
            )
            host_lost = aircraft.on_deck & ~host_active
            active = aircraft.active & ~fuel_lost & ~host_lost
            waiting = (aircraft.on_deck & ~aircraft.running_status & ~aircraft.has_flown
                       & (aircraft.afbf_time_left == 0) & (aircraft.resupply_time_left == 0))
            alert = jnp.where(
                afbf_complete, cfg["maximum time at deck alert"],
                jnp.where(waiting, decrease(aircraft.deck_alert_time_left), aircraft.deck_alert_time_left)
            )
            changes = dict(
                active = active,
                endurance = endurance.astype(aircraft.endurance.dtype),
                running_status = aircraft.running_status & active,
                afbf_time_left = afbf,
                deck_alert_time_left = alert.astype(aircraft.deck_alert_time_left.dtype),
                resupply_time_left = resupply,
                etbol = decrease(aircraft.etbol),
                remaining_stingrays = jnp.where(resupply_complete, cfg["maximum ammunition load"], aircraft.remaining_stingrays),
                turn_budget = jnp.full_like(aircraft.turn_budget, budget),
                launched_this_turn = jnp.zeros_like(aircraft.launched_this_turn),
                recovered_this_turn = jnp.zeros_like(aircraft.recovered_this_turn),
                stingrays_fired_this_turn = jnp.zeros_like(aircraft.stingrays_fired_this_turn),
                stingray_hit_rolls = jnp.zeros_like(aircraft.stingray_hit_rolls)
            )
            if hasattr(aircraft, "dips_this_turn"):
                changes["dips_this_turn"] = jnp.zeros_like(aircraft.dips_this_turn)
            updated = aircraft._replace(**changes)
            return jax.tree.map(lambda new, old: select_batch(execute, new, old), updated, aircraft)

        sea_cfg = self.GAME_SETTING["ASW commander"]
        next_searcher = next_searcher._replace(
            merlin_mk2s = update_aircraft(searcher.merlin_mk2s, self.Merlin_Mk2_dict, sea_cfg["merlin square budget"]),
            wildcats = update_aircraft(searcher.wildcats, self.Wildcat_dict, sea_cfg["wildcat square budget"])
        )

        ## Retain only confirmed stationary NonSubs across round boundaries
        me = next_searcher.merlin_mk2s
        retained = me.dip_classification == 2
        contacts, contact_ids, classifications = self._pack_contacts(
            jnp.where(retained[..., None], me.dip_contacts, -1),
            jnp.where(retained, evader.dip_contacts_id, self.N_R),
            jnp.where(retained, me.dip_classification, -1)
        )
        next_searcher = next_searcher._replace(
            merlin_mk2s = me._replace(dip_contacts=contacts, dip_classification=classifications)
        )

        ## Reset per-round allowances and flags
        def reset_sub(units, cfg):
            changes = dict(
                mast_exposed = jnp.zeros_like(units.mast_exposed),
                periscope_used = jnp.zeros_like(units.periscope_used),
                active_sonar_used = jnp.zeros_like(units.active_sonar_used),
                torpedoes_turn_ammo = jnp.full_like(units.torpedoes_turn_ammo, cfg["torpedo"]["shots per turn"])
            )
            if hasattr(units, "snorting"):
                changes["snorting"] = jnp.zeros_like(units.snorting)
            if hasattr(units, "cruise_missiles_turn_ammo"):
                changes["cruise_missiles_turn_ammo"] = jnp.full_like(
                    units.cruise_missiles_turn_ammo, cfg["cruise missile"]["shots per turn"]
                )
            return units._replace(**changes)

        next_ki = reset_sub(next_ki, self.Kilo_SSK_dict)
        next_ak = reset_sub(next_ak, self.Akula_SSN_dict)
        next_evader = evader._replace(
            kilo_ssks = next_ki,
            akula_ssns = next_ak,
            comms_broadcast_done = jnp.zeros_like(evader.comms_broadcast_done),
            dip_contacts_id = contact_ids,
            lfas_contacts_id = jnp.full_like(evader.lfas_contacts_id, self.N_R),
            announced_frigates = jnp.full_like(evader.announced_frigates, -1),
            mtls_squares = jnp.full_like(evader.mtls_squares, -1),
            mtls_targets = jnp.full_like(evader.mtls_targets, self.N_R),
            merlin_squares = jnp.full_like(evader.merlin_squares, -1),
            heli_squares = jnp.full_like(evader.heli_squares, -1),
            heli_target_squares = jnp.full_like(evader.heli_target_squares, -1),
            heli_targets = jnp.full_like(evader.heli_targets, self.N_R)
        )
        fr = next_searcher.type_23_frigates
        next_searcher = next_searcher._replace(
            type_23_frigates = fr._replace(
                lfas_on = jnp.zeros_like(fr.lfas_on),
                lfas_contacts = jnp.full_like(fr.lfas_contacts, -1),
                mtls_hit_rolls = jnp.zeros_like(fr.mtls_hit_rolls),
                mtls_turn_ammo = jnp.full_like(fr.mtls_turn_ammo, self.Type_23_Frigate_dict["mtls"]["attacks per turn"])
            )
        )

        ## Advance round and time
        updated = gamestate._replace(
            searcher = next_searcher,
            evader = next_evader,
            time = (gamestate.time + minutes).astype(gamestate.time.dtype),
            round = gamestate.round + 1,
            turn = jnp.zeros_like(gamestate.turn)
        )
        updated = self._terminal(
            updated,
            deadline = gamestate.round >= self.GAME_SETTING["termination step"]
        )
        return jax.tree.map(lambda new, old: select_batch(execute, new, old), updated, gamestate)

#####################################################################################################    
