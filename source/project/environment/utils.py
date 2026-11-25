
#########################################################################################################################
## Utilities
#########################################################################################################################

#########################################################################################################################
## Imports
#

import jax
import yaml
import jax.numpy as jnp

## Local

#########################################################################################################################
## Sensor hits 
#

def get_sensor_hit(
    sensor_position,
    target_positions,
    target_active,
    detection_probability,
    rolls,
    sensor_offsets,
    slope_directions
):
    """Resolve detection using configured coverage and slope modifiers."""

    ## Sensor coverage
    sensor_position = sensor_position.astype(jnp.int32)
    target_positions = target_positions.astype(jnp.int32)

    difference = target_positions - sensor_position # (B, N_targets, 2)

    in_range = jnp.any(
        jnp.all(
            difference[..., None, :] == sensor_offsets[None, None, :, :],
            axis=-1
        ),
        axis=-1
    ) # (B, N_targets)

    ## Continental shelf
    # Sample the grid path, including sensor and target squares
    height, width = slope_directions.shape[:2]
    max_steps = max(height, width) - 1

    distance = jnp.max(
        jnp.abs(difference),
        axis=-1
    ) # (B, N_targets)

    steps = jnp.arange(max_steps + 1)

    fraction = (
        steps[None, None, :]
        / jnp.maximum(distance[..., None], 1)
    )

    path = jnp.floor(
        sensor_position[:, :, None, :]
        + fraction[..., None] * difference[:, :, None, :]
        + 0.5
    ).astype(jnp.int32) # (B, N_targets, max_steps + 1, 2)

    valid_path = (
        (steps[None, None, :] <= distance[..., None])
        & (path[..., 0] >= 0)
        & (path[..., 0] < width)
        & (path[..., 1] >= 0)
        & (path[..., 1] < height)
    )

    path_x = jnp.clip(path[..., 0], 0, width - 1)
    path_y = jnp.clip(path[..., 1], 0, height - 1)

    path_slopes = slope_directions[
        path_y,
        path_x
    ].astype(jnp.int32)

    # Positive alignment means searching down-slope
    alignment = jnp.sum(
        path_slopes * difference[:, :, None, :],
        axis=-1
    )

    slope_direction = jnp.sign(
        jnp.sum(
            jnp.where(
                valid_path,
                jnp.sign(alignment),
                0
            ),
            axis=-1
        )
    ) # (B, N_targets)

    probability = jnp.clip(
        detection_probability + 0.10 * slope_direction,
        0.0,
        1.0
    )

    ## Detection
    return (
        target_active
        & in_range
        & (rolls < probability)
    )

#########################################################################################################################
## Other 
#
def load_act_config_from_yaml(scenario_path: str):

    from source.project.environment.merlin import Merlin_Env

    with open(scenario_path, "r") as f:
        data = yaml.safe_load(f)

    return Merlin_Env(**data)

##

def select_batch(mask, reset_object, object):

    def pick(reset_tensor, tensor):
        extended_mask = mask.reshape((mask.shape[0], ) + (1, ) * (reset_tensor.ndim - 1))
        return jnp.where(extended_mask, reset_tensor, tensor)
    
    return jax.tree.map(pick, reset_object, object)

#########################################################################################################################

