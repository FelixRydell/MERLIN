############################################################################################################################
## Transformer deployment policy
############################################################################################################################

"""Deployment (setup) policy with a Transformer over the units, inspired by the
Ataraxos setup network (Sokota et al. 2025). Units are placed one at a time; the
policy sees every unit as a token: which unit it is, whether it is placed, its
chosen placement, and which unit is placed next. The baseline's autoregressive
placement heads and value head are reused, so sampling and PPO replay
(ppo_baseline/policies/infer_deploy.py) work unchanged.

Differences from the paper's setup network: an encoder over unit tokens instead
of a decoder over board squares, a scalar value instead of outcome
probabilities, and no conditional-entropy head (MERLIN regularizes deployment
with the uniform-magnet KL in update.py instead).
"""

############################################################################################################################
## Imports
#

from collections.abc import Mapping, Sequence
from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from source.project.methods.ppo_baseline.policies.deployment import (
    DeploymentPolicy as BaselineDeploymentPolicy,
    create_deployment_policy as create_baseline_deployment_policy,
)

from .encoder import EncoderBlock, resolve_compute_dtype

############################################################################################################################
## Policy
#

_MAX_UNITS = 128

class DeploymentPolicy(BaselineDeploymentPolicy):
    """Baseline placement heads on a Transformer encoding of the unit tokens."""

    model_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dtype: Any = jnp.bfloat16

    ##

    def setup(self):
        super().setup()
        init = nn.initializers.normal(stddev=0.02)
        self.choice_projection = nn.Dense(self.model_dim, dtype=self.dtype, name="choice_projection")
        self.placed_token = self.param("placed_token", init, (self.model_dim,))
        self.current_token = self.param("current_token", init, (self.model_dim,))
        self.summary_token = self.param("summary_token", init, (self.model_dim,))
        self.unit_position = nn.Embed(
            _MAX_UNITS, self.model_dim, embedding_init=nn.initializers.normal(stddev=0.1), name="unit_position",
        )
        self.blocks = tuple(
            EncoderBlock(self.model_dim, self.num_heads, self.dtype, name=f"block_{index}")
            for index in range(self.num_layers)
        )
        self.final_norm = nn.LayerNorm(dtype=self.dtype, name="final_norm")

    ##

    def encode(self, placement_state):
        """(B, 2 * model_dim): the summary token and the token of the unit placed next."""
        choices = placement_state["choices"]
        placed = placement_state["placed"].astype(jnp.bool_)
        batch_size, num_units, num_heads = choices.shape
        if num_heads != len(self.head_sizes):
            raise ValueError("Placement choices must match the number of heads.")
        current = jnp.clip(placement_state["current_unit"], 0, num_units - 1)

        ## One token per unit: unit identity + placement (if placed) + "placed next" marker.
        embedded = []
        for index, embedding in enumerate(self.embeddings):
            safe = jnp.clip(choices[..., index], 0, self.head_sizes[index] - 1)
            embedded.append(jnp.where(placed[..., None], embedding(safe), 0.0))
        tokens = self.choice_projection(jnp.concatenate(embedded, axis=-1).astype(self.dtype))
        if num_units > _MAX_UNITS:
            raise ValueError(f"At most {_MAX_UNITS} units per team are supported.")
        unit_position = self.unit_position(jnp.arange(num_units))
        is_current = jax.nn.one_hot(current, num_units, dtype=jnp.float32)[..., None]
        tokens = tokens + (
            unit_position[None]
            + placed[..., None].astype(jnp.float32) * self.placed_token
            + is_current * self.current_token
        ).astype(self.dtype)
        summary = jnp.broadcast_to(self.summary_token.astype(self.dtype), (batch_size, 1, self.model_dim))
        tokens = jnp.concatenate((summary, tokens), axis=1)

        mask = jnp.ones((batch_size, 1, num_units + 1, num_units + 1), dtype=jnp.bool_)
        for block in self.blocks:
            tokens = block(tokens, mask)
        tokens = self.final_norm(tokens).astype(jnp.float32)
        next_unit = jnp.take_along_axis(tokens[:, 1:], current[:, None, None], axis=1)[:, 0]
        return jnp.concatenate((tokens[:, 0], next_unit), axis=-1)

############################################################################################################################
## Factory
#

def create_deployment_policy(
    config: Mapping[str, Any],
    *,
    deployment_sizes: Sequence[int],
    model_dim: int = 128,
    num_heads: int = 4,
    num_layers: int = 2,
    compute_dtype: str = "bfloat16",
) -> DeploymentPolicy:
    """Transformer settings come from the "transformer" section of params_deploy.yml."""
    for name, value in (("model_dim", model_dim), ("num_heads", num_heads), ("num_layers", num_layers)):
        if type(value) is not int or value < 1:
            raise ValueError(f"deployment transformer {name} must be a positive integer.")
    if model_dim % num_heads:
        raise ValueError("deployment transformer model_dim must be divisible by num_heads.")
    baseline = create_baseline_deployment_policy(config, deployment_sizes=deployment_sizes)
    return DeploymentPolicy(
        head_sizes=baseline.head_sizes,
        hidden_dims=baseline.hidden_dims,
        embedding_dim=baseline.embedding_dim,
        head_hidden_dim=baseline.head_hidden_dim,
        value_hidden_dim=baseline.value_hidden_dim,
        model_dim=model_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dtype=resolve_compute_dtype(compute_dtype),
    )

############################################################################################################################
