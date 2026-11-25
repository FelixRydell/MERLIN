
####################################################################################################
## Infer deployment
####################################################################################################

####################################################################################################
## Shared helpers
#

import jax
import jax.numpy as jnp

## Local

from source.project.environment.classes import Deployment_Searcher, Deployment_Evader

####################################################################################################
## Shared helpers
####################################################################################################

def _initial_placement_state(batch_size, num_units, num_heads):
    return {
        "choices": jnp.full(
            (batch_size, num_units, num_heads),
            -1,
            dtype=jnp.int32,
        ),
        "placed": jnp.zeros(
            (batch_size, num_units), dtype=jnp.bool_,
        ),
        "current_unit": jnp.zeros((batch_size,), dtype=jnp.int32),
    }

##

def _dummy_mask(batch_size, size):
    return jnp.broadcast_to(
        jnp.arange(size) == 0,
        (batch_size, size),
    )

##

def _advance_placement(state, choices, index):
    return {
        "choices": state["choices"].at[:, index, :].set(
            jnp.stack(choices, axis=-1)
        ),
        "placed": state["placed"].at[:, index].set(True),
        "current_unit": jnp.full_like(
            state["current_unit"], index + 1,
        ),
    }

##

def _placement_record(state, choices, masks, log_prob, value):
    return {
        "placement_state": state,
        "choices": choices,
        "masks": masks,
        "log_prob": log_prob,
        "value": value,
    }

##

def _stack_placement_records(records):
    return jax.tree.map(
        lambda *values: jnp.stack(values, axis=0),
        *records,
    )

##

def sample_deployment(policy, variables, placement_state, rng, get_mask):
    shared = policy.apply(
        variables,
        placement_state,
        method=policy.encode,
    )

    choices, masks = (), ()
    log_prob = jnp.zeros((shared.shape[0],), dtype=jnp.float32)

    for _ in policy.head_sizes:
        mask = get_mask(choices)

        logits = policy.apply(
            variables,
            shared,
            choices,
            mask,
            method=policy.get_logits,
        )

        rng, sample_rng = jax.random.split(rng)
        choice = jax.random.categorical(
            sample_rng,
            logits,
            axis=-1,
        ).astype(jnp.int32)

        log_prob += jnp.take_along_axis(
            jax.nn.log_softmax(logits, axis=-1),
            choice[:, None],
            axis=-1,
        )[:, 0]

        choices += (choice,)
        masks += (mask,)

    value = policy.apply(
        variables,
        shared,
        method=policy.get_value,
    )

    return choices, masks, log_prob, value, rng

####################################################################################################
## BLUE deployment
####################################################################################################

def make_sample_sea_dep(env, policy):
    """Create BLUE's complete deployment sampler."""
    game = env.game_setting
    sea = env.sea
    width, _ = game["board size"]

    starting_rows = jnp.asarray(
        sea["starting rows"], dtype=jnp.int32,
    ) - 1

    num_ships = env.N_fr + env.N_wa + env.N_mv
    num_hosts = env.N_fr + env.N_wa
    num_units = num_ships + env.N_wi + env.N_me

    expected_sizes = (
        len(sea["starting rows"]),
        width,
        max(1, num_hosts),
    )
    if tuple(policy.head_sizes) != expected_sizes:
        raise ValueError(f"BLUE deployment head sizes must be {expected_sizes}.")
    if num_units < 1:
        raise ValueError("BLUE must have at least one deployment unit.")

    fr_host = env.Type_23_Frigate_dict["host"]
    wa_host = env.Wave_Class_RFA_dict["host"]

    fr_total = min(
        fr_host["aircraft"],
        sea.get("max total helis on frigate", fr_host["aircraft"]),
    )
    wa_total = min(
        wa_host["aircraft"],
        sea.get("max total helis on wave class", wa_host["aircraft"]),
    )

    total_caps = [fr_total] * env.N_fr + [wa_total] * env.N_wa

    merlin_caps = [
        min(fr_total, sea.get("max merlins per frigate", fr_total))
        if fr_host["merlin"] else 0
    ] * env.N_fr + [
        min(wa_total, sea.get("max merlins per wave class", wa_total))
        if wa_host["merlin"] else 0
    ] * env.N_wa

    # Wildcat deployment IDs refer only to frigates.
    wildcat_caps = [
        min(fr_total, sea.get("max wildcats per frigate", fr_total))
        if fr_host["wildcat"] else 0
    ] * env.N_fr + [0] * env.N_wa

    combined_capacity = sum(
        min(total, merlin + wildcat)
        for total, merlin, wildcat in zip(
            total_caps, merlin_caps, wildcat_caps,
        )
    )
    if (
        env.N_me > sum(merlin_caps)
        or env.N_wi > sum(wildcat_caps)
        or env.N_me + env.N_wi > combined_capacity
    ):
        raise ValueError("Insufficient aircraft hosting capacity.")

    total_caps = jnp.asarray(total_caps, dtype=jnp.int32)
    merlin_caps = jnp.asarray(merlin_caps, dtype=jnp.int32)
    wildcat_caps = jnp.asarray(wildcat_caps, dtype=jnp.int32)

    ##

    def infer_sample(train_state, rng, batch_size):
        # Fixed order: frigates, RFAs, merchants, Wildcats, Merlins.
        state = _initial_placement_state(batch_size, num_units, 3)
        records = []

        for index in range(num_units):
            is_ship = index < num_ships
            is_wildcat = (
                num_ships <= index < num_ships + env.N_wi
            )

            ##

            def get_mask(prefix):
                head = len(prefix)
                size = policy.head_sizes[head]

                if is_ship:
                    if head < 2:
                        return jnp.ones(
                            (batch_size, size), dtype=jnp.bool_,
                        )
                    return _dummy_mask(batch_size, size)

                # Helicopter positions are derived from the selected host.
                if head < 2:
                    return _dummy_mask(batch_size, size)

                host_choices = state["choices"][:, num_ships:, 2]
                placed = state["placed"][:, num_ships:]

                matches = (
                    host_choices[..., None] == jnp.arange(num_hosts)
                ) & placed[..., None]

                used_wi = jnp.sum(matches[:, :env.N_wi, :], axis=1)
                used_me = jnp.sum(matches[:, env.N_wi:, :], axis=1)
                used_total = used_wi + used_me

                type_used = used_wi if is_wildcat else used_me
                type_caps = wildcat_caps if is_wildcat else merlin_caps

                allowed = (
                    (used_total < total_caps)
                    & (type_used < type_caps)
                )

                # Evaluate every candidate host while preserving enough
                # capacity for all helicopters still to be placed.
                candidate = jnp.eye(num_hosts, dtype=jnp.int32)[None, :, :]
                next_total = used_total[:, None, :] + candidate
                next_wi = used_wi[:, None, :] + (
                    candidate if is_wildcat else 0
                )
                next_me = used_me[:, None, :] + (
                    0 if is_wildcat else candidate
                )

                free_total = jnp.maximum(total_caps - next_total, 0)
                free_wi = jnp.minimum(
                    free_total,
                    jnp.maximum(wildcat_caps - next_wi, 0),
                )
                free_me = jnp.minimum(
                    free_total,
                    jnp.maximum(merlin_caps - next_me, 0),
                )

                remaining_wi = (
                    num_ships + env.N_wi - index - 1
                    if is_wildcat else 0
                )
                remaining_me = (
                    env.N_me
                    if is_wildcat else num_units - index - 1
                )

                feasible = (
                    (jnp.sum(free_wi, axis=-1) >= remaining_wi)
                    & (jnp.sum(free_me, axis=-1) >= remaining_me)
                    & (
                        jnp.sum(
                            jnp.minimum(free_total, free_wi + free_me),
                            axis=-1,
                        )
                        >= remaining_wi + remaining_me
                    )
                )

                return allowed & feasible

            choices, masks, log_prob, value, rng = sample_deployment(
                policy,
                {"params": train_state.params},
                state,
                rng,
                get_mask,
            )

            records.append(
                _placement_record(state, choices, masks, log_prob, value)
            )
            state = _advance_placement(state, choices, index)

        choices = state["choices"]

        positions = jnp.stack(
            (
                choices[:, :num_ships, 1],
                starting_rows[choices[:, :num_ships, 0]],
            ),
            axis=-1,
        )

        fr_end = env.N_fr
        wa_end = fr_end + env.N_wa
        wi_start = num_ships
        me_start = wi_start + env.N_wi

        deployment = Deployment_Searcher(
            sample_pos_fr=positions[:, :fr_end, :],
            sample_pos_wa=positions[:, fr_end:wa_end, :],
            sample_pos_mv=positions[:, wa_end:, :],
            sample_host_me=choices[:, me_start:, 2],
            sample_host_wi=choices[:, wi_start:me_start, 2],
        )

        return deployment, _stack_placement_records(records), rng

        ##

    def infer_evaluate(train_state, trajectory):
        """Evaluate recorded deployment choices using current parameters."""

        ##

        def evaluate_step(step):
            return policy.apply(
                {"params": train_state.params},
                step["placement_state"],
                step["choices"],
                step["masks"],
                method=policy.evaluate_actions,
            )

        # Evaluate every recorded placement.
        logits, log_prob, value = jax.vmap(evaluate_step)(trajectory)

        return logits, log_prob, value

    return infer_sample, infer_evaluate


####################################################################################################
## Fixed RED waterspace plan
####################################################################################################

def _make_fixed_waterspace(env):
    game = env.game_setting
    config = game["Submarine commander"]
    width, height = game["board size"]

    num_submarines = env.N_ki + env.N_ak
    n_vert = config["num vertical divisions"]
    n_hori = config["num horizontal divisions"]

    if not (0 <= n_vert < width and 0 <= n_hori < height):
        raise ValueError("Invalid number of waterspace boundaries.")

    vert = [
        i * width // (n_vert + 1)
        for i in range(1, n_vert + 1)
    ]
    hori = [
        i * height // (n_hori + 1)
        for i in range(1, n_hori + 1)
    ]

    num_regions = (n_vert + 1) * (n_hori + 1)
    allocations = [
        [num_submarines, num_submarines]
        for _ in range(num_regions)
    ]

    starting_bands = {
        sum(row - 1 >= boundary for boundary in hori)
        for row in config["starting rows"]
    }
    eligible_regions = [
        region
        for region in range(num_regions)
        if region // (n_vert + 1) in starting_bands
    ]

    if num_submarines > 2 * len(eligible_regions):
        raise ValueError(
            "Fixed waterspace plan has too few starting-region depth slots."
        )

    if num_submarines:
        other_regions = [
            region
            for region in range(num_regions)
            if region not in eligible_regions
        ]

        next_id = 0
        for region in eligible_regions + other_regions:
            for depth in range(min(2, num_submarines)):
                allocations[region][depth] = next_id % num_submarines
                next_id += 1

    return (
        jnp.asarray(vert, dtype=jnp.int32),
        jnp.asarray(hori, dtype=jnp.int32),
        jnp.asarray(allocations, dtype=jnp.int32),
    )


####################################################################################################
## RED deployment
####################################################################################################

def make_sample_eva_dep(env, policy):
    """Create RED's complete deployment sampler with fixed waterspace."""
    game = env.game_setting
    width, height = game["board size"]

    num_submarines = env.N_ki + env.N_ak
    num_units = num_submarines + env.N_no

    if tuple(policy.head_sizes) != (height, width):
        raise ValueError(
            f"RED deployment head sizes must be {(height, width)}."
        )
    if num_units < 1:
        raise ValueError("RED must have at least one deployment unit.")

    vert, hori, allocations = _make_fixed_waterspace(env)

    starting_rows = jnp.asarray(
        game["Submarine commander"]["starting rows"],
        dtype=jnp.int32,
    ) - 1

    allowed_rows = jnp.any(
        jnp.arange(height)[:, None] == starting_rows[None, :],
        axis=-1,
    )

    region_x = jnp.sum(
        jnp.arange(width)[:, None] >= vert[None, :],
        axis=-1,
    )
    region_y = jnp.sum(
        jnp.arange(height)[:, None] >= hori[None, :],
        axis=-1,
    )
    region_ids = (
        region_y[:, None] * (vert.shape[0] + 1)
        + region_x[None, :]
    )
    square_allocations = allocations[region_ids]

    ##

    def infer_sample(train_state, rng, batch_size):
        # Fixed order: Kilos, Akulas, NonSubs.
        state = _initial_placement_state(batch_size, num_units, 2)
        records = []

        for index in range(num_units):
            if index < num_submarines:
                permitted = allowed_rows[:, None] & (
                    jnp.sum(square_allocations == index, axis=-1) == 1
                )
            else:
                permitted = jnp.ones(
                    (height, width), dtype=jnp.bool_,
                )

            ##

            def get_mask(prefix):
                if not prefix:
                    return jnp.broadcast_to(
                        jnp.any(permitted, axis=-1),
                        (batch_size, height),
                    )

                return permitted[prefix[0], :]

            choices, masks, log_prob, value, rng = sample_deployment(
                policy,
                {"params": train_state.params},
                state,
                rng,
                get_mask,
            )

            records.append(
                _placement_record(state, choices, masks, log_prob, value)
            )
            state = _advance_placement(state, choices, index)

        choices = state["choices"]
        positions = jnp.stack(
            (choices[..., 1], choices[..., 0]),
            axis=-1,
        )

        deployment = Deployment_Evader(
            sample_pos_ki=positions[:, :env.N_ki, :],
            sample_pos_ak=positions[:, env.N_ki:num_submarines, :],
            sample_pos_no=positions[:, num_submarines:, :],
            vert_div=jnp.broadcast_to(
                vert, (batch_size, vert.shape[0]),
            ),
            hori_div=jnp.broadcast_to(
                hori, (batch_size, hori.shape[0]),
            ),
            shde_div=jnp.broadcast_to(
                allocations,
                (batch_size, allocations.shape[0], 2),
            ),
        )

        return deployment, _stack_placement_records(records), rng

    ##
    
    def infer_evaluate(train_state, trajectory):
        """Evaluate recorded deployment choices using current parameters."""

        ##

        def evaluate_step(step):
            return policy.apply(
                {"params": train_state.params},
                step["placement_state"],
                step["choices"],
                step["masks"],
                method=policy.evaluate_actions,
            )

        # Evaluate every recorded placement.
        logits, log_prob, value = jax.vmap(evaluate_step)(trajectory)

        return logits, log_prob, value

    return infer_sample, infer_evaluate

####################################################################################################
