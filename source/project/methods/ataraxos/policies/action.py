
############################################################################################################################
## In-game Transformer policy
############################################################################################################################

"""In-game Transformer policy with the baseline PPO action interface."""

############################################################################################################################
## Imports
#

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from source.project.methods.ppo_baseline.policies.action import (
    ActionPolicy as BaselineActionPolicy,
    Actions,
    Observation,
    create_action_policy as create_baseline_action_policy,
)

from .encoder import TransformerEncoder, board_patches, resolve_compute_dtype

############################################################################################################################
## In-game policy and history updates
#

class ActionPolicy(BaselineActionPolicy):
    """Reuse the baseline action heads and replace its encoder and history."""

    history_length: int = 8
    patch_size: int = 4
    model_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2

    ##

    def setup(self):
        super().setup()
        self.transformer = TransformerEncoder(
            self.model_dim, self.num_heads, self.num_layers, self.action_sizes,
            dtype=self.dtype,
        )

    ##

    def initial_history(self, obs: Observation) -> jax.Array:
        """Allocate a zero-padded history from the batched observation shapes."""
        batch, height, width, channels = obs["board"].shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Patch size must divide both board dimensions.")
        patch_count = (height // self.patch_size) * (width // self.patch_size)
        width = patch_count * channels + obs["numeric"].shape[-1] + len(self.action_sizes) + 1
        return jnp.zeros((batch, self.history_length, width), dtype=jnp.float32)

    ##

    def encode(self, obs: Observation, hist_emb: jax.Array) -> jax.Array:
        patches = board_patches(obs["board"].astype(jnp.float32), self.patch_size)
        numeric = obs["numeric"].astype(jnp.float32)
        pooled_board = patches.mean(axis=2).reshape(patches.shape[0], -1)
        observation = jnp.concatenate((pooled_board, numeric), axis=-1)
        expected = (
            patches.shape[0], self.history_length,
            observation.shape[-1] + len(self.action_sizes) + 1,
        )
        if hist_emb.shape != expected:
            raise ValueError(f"History must have shape {expected}, got {hist_emb.shape}.")
        encoded = self.transformer(patches, numeric, hist_emb)
        # The PPO callbacks pass this array to both the heads and the history update.
        return jnp.concatenate((encoded, observation), axis=-1)

    ##

    def get_logits(
        self, shared: jax.Array, previous_actions: Actions = (), mask: jax.Array | None = None,
    ) -> jax.Array:
        return super().get_logits(shared[:, :self.model_dim], previous_actions, mask)

    ##

    def get_value(self, shared: jax.Array) -> jax.Array:
        return super().get_value(shared[:, :self.model_dim])

    ##

    def update_hist_emb(
        self, shared: jax.Array, actions: Actions, hist_emb: jax.Array,
    ) -> jax.Array:
        if len(actions) != len(self.action_sizes):
            raise ValueError("Provide one action ID array per head.")
        action_ids = jnp.stack(actions, axis=-1).astype(jnp.float32)
        valid = jnp.ones((shared.shape[0], 1), dtype=jnp.float32)
        entry = jnp.concatenate((shared[:, self.model_dim:], action_ids, valid), axis=-1)
        return jnp.concatenate((hist_emb[:, 1:], entry[:, None, :]), axis=1)

############################################################################################################################
## Policy factory and configuration validation
#

def create_action_policy(
    config: Mapping[str, Any] | str | Path,
    *,
    action_sizes: Sequence[int],
    movement_sizes: Sequence[int],
    history_length: int = 8,
    patch_size: int = 4,
    model_dim: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    compute_dtype: str = "bfloat16",
) -> ActionPolicy:
    """Build the Transformer with the baseline head and action configuration."""
    transformer = {
        "history_length": history_length,
        "patch_size": patch_size,
        "model_dim": model_dim,
        "num_heads": num_heads,
        "num_layers": num_layers,
    }
    for name, value in transformer.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if model_dim % num_heads:
        raise ValueError("model_dim must be divisible by num_heads.")

    baseline = create_baseline_action_policy(
        config, action_sizes=action_sizes, movement_sizes=movement_sizes,
    )
    return ActionPolicy(
        action_sizes=baseline.action_sizes,
        history_dim=baseline.history_dim,
        cnn_channels=baseline.cnn_channels,
        cnn_kernel_size=baseline.cnn_kernel_size,
        cnn_strides=baseline.cnn_strides,
        cnn_padding=baseline.cnn_padding,
        board_dim=baseline.board_dim,
        numeric_dims=baseline.numeric_dims,
        fusion_dims=baseline.fusion_dims,
        embedding_dim=baseline.embedding_dim,
        head_hidden_dim=baseline.head_hidden_dim,
        value_hidden_dim=baseline.value_hidden_dim,
        action_encoding_dim=baseline.action_encoding_dim,
        dtype=resolve_compute_dtype(compute_dtype),
        history_length=history_length,
        patch_size=patch_size,
        model_dim=model_dim,
        num_heads=num_heads,
        num_layers=num_layers,
    )

############################################################################################################################
