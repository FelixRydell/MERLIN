
############################################################################################################################
## Observations
############################################################################################################################

############################################################################################################################
## Imports
#

import jax
import jax.numpy as jnp

############################################################################################################################
## Get observations
#

def make_get_observations(env, team: str, *, full_info: bool = False):
    """Build observations with independently selected information access.

    Full information uses nine occupancy channels in fixed order:
    frigate, RFA, merchant, Merlin, Wildcat, MEU, Kilo, Akula, NonSub.
    Numeric features contain game values once, then BLUE and RED features.
    """
    if team not in ("BLUE", "RED"):
        raise ValueError(f"Unknown team: {team}")
    if type(full_info) is not bool:
        raise ValueError("full_info must be a boolean.")

    if full_info:
        get_board = make_get_board_full(env)
        get_numeric = make_get_numeric_full(env)
    elif team == "BLUE":
        get_board = make_get_board_B(env)
        get_numeric = make_get_numeric_B(env)
    else:
        get_board = make_get_board_R(env)
        get_numeric = make_get_numeric_R(env)

    ##

    def get_observations(gamestate):
        return {
            "board": jnp.asarray(get_board(gamestate), dtype=jnp.float32),
            "numeric": jnp.asarray(get_numeric(gamestate), dtype=jnp.float32),
        }

    return get_observations

############################################################################################################################
## Full information
#

def make_get_board_full(env):
    """Create true occupancy channels without sensor or announcement layers."""
    get_blue = make_get_board_B(env, occupancy_only=True)
    get_red = make_get_board_R(env, occupancy_only=True)

    ##

    def get_board(gamestate):
        return jnp.concatenate(
            (get_blue(gamestate), get_red(gamestate)),
            axis=-1,
        )  # (B, 24, 24, 9)

    return get_board

##

def make_get_numeric_full(env):
    """Include game values once, BLUE unit features and RED unit/shared features.

    Uses the same feature selection and normalization as partial observations.
    This exposes all currently encoded unit values, not every GameState field.
    """
    get_blue = make_get_numeric_B(env)
    get_red = make_get_numeric_R(env, include_game=False)

    ##

    def get_numeric(gamestate):
        return jnp.concatenate(
            (get_blue(gamestate), get_red(gamestate)),
            axis=-1,
        )

    return get_numeric

############################################################################################################################
## BLUE Helpers
#

def make_get_board_B(env, *, occupancy_only: bool = False):
    """Create BLUE occupancy (6 channels) or its partial observation (21 channels)."""
    meu_type = env.sea["mission essential unit"]

    if meu_type not in ("wave class rfa", "type 23 frigate"):
        raise ValueError(f"Unsupported mission essential unit: {meu_type}")

    ##

    def occupancy_channel(positions, active):
        batch_size = positions.shape[0]
        valid = active & jnp.all(
            (positions >= 0) & (positions < 24),
            axis=-1,
        )
        positions = jnp.clip(positions, 0, 23).astype(jnp.int32)
        batch = jnp.arange(batch_size)[:, None]

        return jnp.zeros(
            (batch_size, 24, 24), dtype=jnp.float32,
        ).at[
            batch, positions[..., 1], positions[..., 0],
        ].add(valid.astype(jnp.float32))

    ##

    def get_team_channels(gamestate):
        searcher = gamestate.searcher
        frigates = searcher.type_23_frigates
        rfas = searcher.wave_class_rfas

        positions_fr = frigates.grid_position
        active_fr = frigates.active
        positions_wa = rfas.grid_position
        active_wa = rfas.active

        if meu_type == "wave class rfa":
            positions_meu = positions_wa[:, :1, :]
            active_meu = active_wa[:, :1]
            positions_wa = positions_wa[:, 1:, :]
            active_wa = active_wa[:, 1:]
        else:
            positions_meu = positions_fr[:, :1, :]
            active_meu = active_fr[:, :1]
            positions_fr = positions_fr[:, 1:, :]
            active_fr = active_fr[:, 1:]

        merchants = searcher.merchant_vessels
        merlins = searcher.merlin_mk2s
        wildcats = searcher.wildcats

        board_team = jnp.stack(
            (
                occupancy_channel(positions_fr, active_fr),
                occupancy_channel(positions_wa, active_wa),
                occupancy_channel(merchants.grid_position, merchants.active),
                occupancy_channel(merlins.grid_position, merlins.active),
                occupancy_channel(wildcats.grid_position, wildcats.active),
            ),
            axis=-1,
        )
        board_meu = occupancy_channel(positions_meu, active_meu)

        return board_team, board_meu

    ##

    if occupancy_only:

        def get_occupancy(gamestate):
            board_team, board_meu = get_team_channels(gamestate)
            return jnp.concatenate(
                (board_team, board_meu[..., None]),
                axis=-1,
            )

        return get_occupancy

    colored_zone_ids = jnp.asarray(env.colored_zones, dtype=jnp.int32)
    indices = jnp.arange(24)

    ##

    def point_channel(positions, reported=None):
        batch_size = positions.shape[0]
        positions = positions.reshape(batch_size, -1, 2)

        valid = jnp.all(
            (positions >= 0) & (positions < 24),
            axis=-1,
        )
        if reported is not None:
            valid &= reported.reshape(batch_size, -1)

        positions = jnp.clip(positions, 0, 23).astype(jnp.int32)
        batch = jnp.arange(batch_size)[:, None]

        return jnp.zeros(
            (batch_size, 24, 24), dtype=jnp.float32,
        ).at[
            batch, positions[..., 1], positions[..., 0],
        ].max(valid.astype(jnp.float32))

    ##

    def get_contact_channels(gamestate):
        searcher = gamestate.searcher
        merlins = searcher.merlin_mk2s
        frigates = searcher.type_23_frigates

        # Dip classifications: 0 = PossSub, 1 = Sub, 2 = NonSub.
        dip_channels = tuple(
            point_channel(
                merlins.dip_contacts,
                merlins.dip_classification == classification,
            )
            for classification in range(3)
        )

        batch_size = searcher.passive_sonar_rows.shape[0]
        shape = (batch_size, 24, 24)

        reported_rows = jnp.any(
            searcher.passive_sonar_rows[..., None] == indices,
            axis=1,
        )
        channel_rows = jnp.broadcast_to(
            reported_rows[:, :, None], shape,
        ).astype(jnp.float32)

        reported_cols = jnp.any(
            searcher.passive_sonar_cols[..., None] == indices,
            axis=1,
        )
        channel_cols = jnp.broadcast_to(
            reported_cols[:, None, :], shape,
        ).astype(jnp.float32)

        channel_zones = searcher.sub_colored_squares.reshape(
            batch_size, 25,
        )[:, colored_zone_ids].astype(jnp.float32)

        return jnp.stack(
            (
                *dip_channels,
                point_channel(frigates.lfas_contacts),
                channel_rows,
                channel_cols,
                channel_zones,
                point_channel(searcher.rise_contacts),
                point_channel(searcher.slameye_contacts),
            ),
            axis=-1,
        )

    ## Search configuration: offsets use (dx, dy).
    dip_offsets = jnp.concatenate(
        (
            jnp.asarray(env.area_3x3, dtype=jnp.int32),
            jnp.zeros((1, 2), dtype=jnp.int32),
        ),
        axis=0,
    )
    lfas_offsets = jnp.asarray(env.lfas, dtype=jnp.int32)

    dip_config = env.Merlin_Mk2_dict["sonar"]["detection probability"]
    lfas_config = env.Type_23_Frigate_dict["lfas"]["detection probability"]

    dip_probabilities = jnp.where(
        jnp.all(dip_offsets == 0, axis=-1),
        dip_config["same square"],
        dip_config["adjacent square"],
    ).astype(jnp.float32)

    lfas_stationary_probabilities = jnp.full(
        (lfas_offsets.shape[0],),
        lfas_config["stationary target"],
        dtype=jnp.float32,
    )
    lfas_moving_probabilities = jnp.full(
        (lfas_offsets.shape[0],),
        lfas_config["moving target"],
        dtype=jnp.float32,
    )

    ##

    def coverage(search_positions, offsets, probabilities):
        batch_size = search_positions.shape[0]
        origins = search_positions.reshape(batch_size, -1, 2)

        valid_origins = jnp.all(
            (origins >= 0) & (origins < 24),
            axis=-1,
        )
        squares = origins[:, :, None, :] + offsets[None, None, :, :]
        valid = valid_origins[..., None] & jnp.all(
            (squares >= 0) & (squares < 24),
            axis=-1,
        )

        values = jnp.where(valid, probabilities[None, None, :], 0.0)
        squares = jnp.clip(squares, 0, 23).astype(jnp.int32)
        batch = jnp.arange(batch_size)[:, None, None]

        return jnp.zeros(
            (batch_size, 24, 24), dtype=jnp.float32,
        ).at[
            batch, squares[..., 1], squares[..., 0],
        ].max(values)

    ##

    def get_search_channels(gamestate):
        # Recorded dip locations, including unsuccessful searches.
        dip_positions = gamestate.evader.merlin_squares

        # Current active LFAS coverage.
        frigates = gamestate.searcher.type_23_frigates
        lfas_positions = jnp.where(
            (frigates.active & frigates.lfas_on)[..., None],
            frigates.grid_position,
            -1,
        )

        return jnp.stack(
            (
                coverage(dip_positions, dip_offsets, dip_probabilities),
                coverage(
                    lfas_positions,
                    lfas_offsets,
                    lfas_stationary_probabilities,
                ),
                coverage(
                    lfas_positions,
                    lfas_offsets,
                    lfas_moving_probabilities,
                ),
            ),
            axis=-1,
        )

    ##

    def get_announced_heli_channels(gamestate):
        evader = gamestate.evader
        batch_size = evader.heli_colored_squares.shape[0]

        channel_zones = evader.heli_colored_squares.reshape(
            batch_size, 25,
        )[:, colored_zone_ids].astype(jnp.float32)

        return jnp.stack(
            (
                point_channel(evader.merlin_squares),
                point_channel(evader.heli_squares),
                channel_zones,
            ),
            axis=-1,
        )

    ##

    def get_board(gamestate):
        board_team, board_meu = get_team_channels(gamestate)

        return jnp.concatenate(
            (
                board_team,
                board_meu[..., None],
                get_contact_channels(gamestate),
                get_search_channels(gamestate),
                get_announced_heli_channels(gamestate),
            ),
            axis=-1,
        )  # (B, 24, 24, 21)

    return get_board

##

def make_get_numeric_B(env):
    """Create BLUE's numeric observation function: (B, F), float32."""
    game = env.game_setting
    sea = env.sea

    max_rounds = game["termination step"]
    max_time = max_rounds * game["step time"]
    position_scale = jnp.maximum(
        jnp.asarray(game["board size"], dtype=jnp.float32) - 1,
        1,
    )
    host_categories = env.N_fr + env.N_wa + 1

    ##

    def surface_scales(config):
        return (
            ("health", config["health"]),
            (
                "speed",
                max(
                    value
                    for category in config["speeds"].values()
                    for value in category.values()
                ),
            ),
        )

    ##

    def helicopter_scales(config, budget, *, merlin=False):
        scales = (
            ("turn_budget", budget),
            ("endurance", max(config["endurance"].values())),
            ("remaining_stingrays", config["maximum ammunition load"]),
            ("stingrays_fired_this_turn", config["maximum ammunition load"]),
            ("afbf_time_left", config["AF/BF duration"]),
            ("deck_alert_time_left", config["maximum time at deck alert"]),
            ("resupply_time_left", config["rearm time"]),
            (
                "etbol",
                max(delay[1] for delay in config["failed launch delay"].values()),
            ),
        )
        if merlin:
            scales += (
                ("dips_this_turn", budget // config["sonar"]["dip cost"]),
            )
        return scales

    ## Normalization scales, prepared once.
    frigate_scales = surface_scales(env.Type_23_Frigate_dict) + (
        ("mtls_turn_ammo", env.Type_23_Frigate_dict["mtls"]["attacks per turn"]),
    )
    rfa_scales = surface_scales(env.Wave_Class_RFA_dict)
    merchant_scales = surface_scales(env.Merchant_Vessel_dict)

    merlin_scales = helicopter_scales(
        env.Merlin_Mk2_dict,
        sea["merlin square budget"],
        merlin=True,
    )
    wildcat_scales = helicopter_scales(
        env.Wildcat_dict,
        sea["wildcat square budget"],
    )

    helicopter_flags = (
        "active",
        "on_deck",
        "running_status",
        "has_flown",
        "launched_this_turn",
        "recovered_this_turn",
    )

    ##

    def unit_values(unit, scales, flags, *, aircraft=False):
        batch_size = unit.active.shape[0]
        features = [
            unit.grid_position.astype(jnp.float32) / position_scale,
        ]

        for name, scale in scales:
            divisor = float(scale) if scale > 0 else 1.0
            features.append(
                getattr(unit, name).astype(jnp.float32)[..., None] / divisor
            )

        for name in flags:
            features.append(
                getattr(unit, name).astype(jnp.float32)[..., None]
            )

        if aircraft:
            features.append(
                jax.nn.one_hot(
                    unit.host_ship,
                    host_categories,
                    dtype=jnp.float32,
                )
            )
        else:
            features.append(unit.course.astype(jnp.float32))

        # Preserve unit order, with each unit's features grouped together.
        return jnp.concatenate(features, axis=-1).reshape(batch_size, -1)

    ##

    def get_game_values(gamestate):
        batch_size = gamestate.round.shape[0]

        return jnp.concatenate(
            (
                gamestate.round.reshape(batch_size, -1) / max_rounds,
                gamestate.time.reshape(batch_size, -1) / max_time,
                gamestate.turn.reshape(batch_size, -1),
            ),
            axis=-1,
        ).astype(jnp.float32)

    ##

    def get_frigate_values(gamestate):
        return unit_values(
            gamestate.searcher.type_23_frigates,
            frigate_scales,
            ("active", "lfas_ready", "lfas_on"),
        )

    ##

    def get_rfa_values(gamestate):
        return unit_values(
            gamestate.searcher.wave_class_rfas,
            rfa_scales,
            ("active",),
        )

    ##

    def get_merchant_values(gamestate):
        return unit_values(
            gamestate.searcher.merchant_vessels,
            merchant_scales,
            ("active",),
        )

    ##

    def get_merlin_values(gamestate):
        return unit_values(
            gamestate.searcher.merlin_mk2s,
            merlin_scales,
            helicopter_flags,
            aircraft=True,
        )

    ##

    def get_wildcat_values(gamestate):
        return unit_values(
            gamestate.searcher.wildcats,
            wildcat_scales,
            helicopter_flags,
            aircraft=True,
        )

    ##

    def get_numeric(gamestate):
        return jnp.concatenate(
            (
                get_game_values(gamestate),
                get_frigate_values(gamestate),
                get_rfa_values(gamestate),
                get_merchant_values(gamestate),
                get_merlin_values(gamestate),
                get_wildcat_values(gamestate),
            ),
            axis=-1,
        )

    return get_numeric

############################################################################################################################
## RED Helpers
#

def make_get_board_R(env, *, occupancy_only: bool = False):
    """Create RED occupancy (3 channels) or partial observation (15 channels)."""

    ##

    def position_channel(positions, reported=None, *, count=False):
        batch_size = positions.shape[0]
        positions = positions.reshape(batch_size, -1, 2)

        valid = jnp.all(
            (positions >= 0) & (positions < 24),
            axis=-1,
        )
        if reported is not None:
            valid &= reported.reshape(batch_size, -1).astype(jnp.bool_)

        positions = jnp.clip(positions, 0, 23).astype(jnp.int32)
        batch = jnp.arange(batch_size)[:, None]
        values = valid.astype(jnp.float32)

        channel = jnp.zeros(
            (batch_size, 24, 24),
            dtype=jnp.float32,
        )
        updates = channel.at[
            batch, positions[..., 1], positions[..., 0],
        ]

        if count:
            return updates.add(values)

        return updates.max(values)

    ##

    def get_team_channels(gamestate):
        evader = gamestate.evader

        return jnp.stack(
            (
                position_channel(
                    evader.kilo_ssks.grid_position,
                    evader.kilo_ssks.active,
                    count=True,
                ),
                position_channel(
                    evader.akula_ssns.grid_position,
                    evader.akula_ssns.active,
                    count=True,
                ),
                position_channel(
                    evader.nonsubs.grid_position,
                    evader.nonsubs.active,
                    count=True,
                ),
            ),
            axis=-1,
        )

    ##

    if occupancy_only:
        return get_team_channels

    colored_zone_ids = jnp.asarray(env.colored_zones, dtype=jnp.int32)
    indices = jnp.arange(24)

    ##

    def get_contact_channels(gamestate):
        evader = gamestate.evader
        kilos = evader.kilo_ssks
        akulas = evader.akula_ssns

        # Combine reports without exposing BLUE's true positions or IDs.
        periscope_positions = jnp.concatenate(
            (kilos.periscope_contacts, akulas.periscope_contacts),
            axis=1,
        )
        periscope_classes = jnp.concatenate(
            (
                kilos.periscope_classification,
                akulas.periscope_classification,
            ),
            axis=1,
        )
        sonar_positions = jnp.concatenate(
            (
                kilos.active_sensor_contacts,
                akulas.active_sensor_contacts,
            ),
            axis=1,
        )

        # Reported classes: 0 = frigate, 1 = RFA, 2 = merchant.
        periscope_channels = tuple(
            position_channel(
                periscope_positions,
                periscope_classes == classification,
            )
            for classification in range(3)
        )

        batch_size = evader.passive_sonar_rows.shape[0]
        shape = (batch_size, 24, 24)

        # Row and column reports remain independent.
        # Padding value 24 matches no board index.
        reported_rows = jnp.any(
            evader.passive_sonar_rows[..., None] == indices,
            axis=1,
        )
        channel_rows = jnp.broadcast_to(
            reported_rows[:, :, None],
            shape,
        ).astype(jnp.float32)

        reported_cols = jnp.any(
            evader.passive_sonar_cols[..., None] == indices,
            axis=1,
        )
        channel_cols = jnp.broadcast_to(
            reported_cols[:, None, :],
            shape,
        ).astype(jnp.float32)

        return jnp.stack(
            (
                *periscope_channels,
                position_channel(sonar_positions),
                channel_rows,
                channel_cols,
            ),
            axis=-1,
        )

    ##

    def get_announced_activity_channels(gamestate):
        evader = gamestate.evader
        batch_size = evader.heli_colored_squares.shape[0]

        channel_heli_zones = evader.heli_colored_squares.reshape(
            batch_size, 25,
        )[:, colored_zone_ids].astype(jnp.float32)

        return jnp.stack(
            (
                # Helicopter positions announced during dips.
                position_channel(evader.merlin_squares),

                # Helicopter positions announced during weapon drops.
                position_channel(evader.heli_squares),

                # Coloured zones containing announced helicopter activity.
                channel_heli_zones,

                # Frigate positions announced through LFAS use.
                position_channel(evader.announced_frigates),

                # Announced MTLS target squares.
                position_channel(evader.mtls_squares),

                # Announced Stingray target squares.
                position_channel(evader.heli_target_squares),
            ),
            axis=-1,
        )

    ##

    def get_board(gamestate):
        return jnp.concatenate(
            (
                get_team_channels(gamestate),                # 3 channels
                get_contact_channels(gamestate),             # 6 channels
                get_announced_activity_channels(gamestate),  # 6 channels
            ),
            axis=-1,
        )

    return get_board

##

def make_get_numeric_R(env, *, include_game: bool = True):
    """Create RED numeric features, optionally including the shared game values."""
    game = env.GAME_SETTING

    board_width, board_height = game["board size"]
    max_rounds = game["termination step"]
    max_time = max_rounds * game["step time"]

    position_scale = jnp.asarray(
        (max(board_width - 1, 1), max(board_height - 1, 1)),
        dtype=jnp.float32,
    )
    submarine_categories = env.N_ki + env.N_ak + 1

    ##

    def maximum_speed(config):
        return max(
            value
            for category in config["speeds"].values()
            for value in category.values()
        )

    ## Normalization scales, prepared once.
    kilo_config = env.Kilo_SSK_dict
    akula_config = env.Akula_SSN_dict

    kilo_scales = (
        ("health", kilo_config["health"]),
        ("speed", maximum_speed(kilo_config)),
        ("battery", kilo_config["battery"]["full charge"]),
        ("torpedoes_remaining", kilo_config["torpedo"]["ammunition"]),
        ("torpedoes_turn_ammo", kilo_config["torpedo"]["shots per turn"]),
    )

    akula_scales = (
        ("health", akula_config["health"]),
        ("speed", maximum_speed(akula_config)),
        ("torpedoes_remaining", akula_config["torpedo"]["ammunition"]),
        ("torpedoes_turn_ammo", akula_config["torpedo"]["shots per turn"]),
        (
            "cruise_missiles_remaining",
            akula_config["cruise missile"]["ammunition"],
        ),
        (
            "cruise_missiles_turn_ammo",
            akula_config["cruise missile"]["shots per turn"],
        ),
    )

    nonsub_scales = (
        ("health", env.NonSub_dict["health"]),
    )

    ##

    def flatten(value):
        return value.astype(jnp.float32).reshape(value.shape[0], -1)

    ##

    def unit_values(unit, scales, flags, *, submarine=False):
        batch_size = unit.active.shape[0]

        features = [
            unit.grid_position.astype(jnp.float32) / position_scale,
        ]

        for name, scale in scales:
            divisor = float(scale) if scale > 0 else 1.0
            features.append(
                getattr(unit, name).astype(jnp.float32)[..., None] / divisor
            )

        for name in flags:
            features.append(
                getattr(unit, name).astype(jnp.float32)[..., None]
            )

        if submarine:
            features.extend(
                (
                    unit.course.astype(jnp.float32),
                    unit.depth.astype(jnp.float32)[..., None],
                )
            )

        # Fixed unit order; each unit's features stay together.
        return jnp.concatenate(features, axis=-1).reshape(batch_size, -1)

    ##

    def get_game_values(gamestate):
        return jnp.concatenate(
            (
                flatten(gamestate.round) / max_rounds,
                flatten(gamestate.time) / max_time,
                flatten(gamestate.turn),
            ),
            axis=-1,
        )

    ##

    def get_kilo_values(gamestate):
        return unit_values(
            gamestate.evader.kilo_ssks,
            kilo_scales,
            (
                "active",
                "snorting",
                "mast_exposed",
                "periscope_used",
                "active_sonar_used",
            ),
            submarine=True,
        )

    ##

    def get_akula_values(gamestate):
        return unit_values(
            gamestate.evader.akula_ssns,
            akula_scales,
            (
                "active",
                "mast_exposed",
                "periscope_used",
                "active_sonar_used",
            ),
            submarine=True,
        )

    ##

    def get_nonsub_values(gamestate):
        return unit_values(
            gamestate.evader.nonsubs,
            nonsub_scales,
            ("active",),
        )

    ##

    def get_shared_values(gamestate):
        evader = gamestate.evader

        allocations = jax.nn.one_hot(
            evader.shde_div,
            submarine_categories,
            dtype=jnp.float32,
        )

        return jnp.concatenate(
            (
                flatten(evader.comms_broadcast_done),
                flatten(evader.vert_div) / board_width,
                flatten(evader.hori_div) / board_height,
                flatten(allocations),
            ),
            axis=-1,
        )

    ##

    def get_numeric(gamestate):
        return jnp.concatenate(
            (
                *((get_game_values(gamestate),) if include_game else ()),
                get_kilo_values(gamestate),
                get_akula_values(gamestate),
                get_nonsub_values(gamestate),
                get_shared_values(gamestate),
            ),
            axis=-1,
        )

    return get_numeric

############################################################################################################################
