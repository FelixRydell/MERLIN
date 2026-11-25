
############################################################################################################################
## Transformer encoder
############################################################################################################################

"""Observation and history tokens for the in-game Transformer."""

############################################################################################################################
## Imports
#

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

############################################################################################################################
## Board patch construction
#

def board_patches(board: jax.Array, patch_size: int) -> jax.Array:
    """Split a channel-last board into (batch, patches, cells, channels)."""
    batch, height, width, channels = board.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Patch size must divide both board dimensions.")
    rows, cols = height // patch_size, width // patch_size
    patches = board.reshape(batch, rows, patch_size, cols, patch_size, channels)
    return patches.transpose(0, 1, 3, 2, 4, 5).reshape(
        batch, rows * cols, patch_size**2, channels,
    )

############################################################################################################################
## Transformer blocks
#

class EncoderBlock(nn.Module):
    model_dim: int
    num_heads: int
    dtype: Any = jnp.bfloat16

    ##

    @nn.compact
    def __call__(self, tokens: jax.Array, mask: jax.Array) -> jax.Array:
        x = nn.LayerNorm(dtype=self.dtype)(tokens)
        x = nn.MultiHeadDotProductAttention(
            self.num_heads, dtype=self.dtype, param_dtype=jnp.float32,
            force_fp32_for_softmax=True,
        )(x, mask=mask)
        tokens = tokens + x
        x = nn.LayerNorm(dtype=self.dtype)(tokens)
        x = nn.gelu(nn.Dense(4 * self.model_dim, dtype=self.dtype)(x))
        return tokens + nn.Dense(self.model_dim, dtype=self.dtype)(x)

##

class TransformerEncoder(nn.Module):
    model_dim: int
    num_heads: int
    num_layers: int
    action_sizes: tuple[int, ...]
    dtype: Any = jnp.bfloat16

    ##

    @nn.compact
    def __call__(
        self, patches: jax.Array, numeric: jax.Array, history: jax.Array,
    ) -> jax.Array:
        batch, patch_count, cells, channels = patches.shape
        board_tokens = nn.Dense(self.model_dim, dtype=self.dtype, name="board")(
            patches.reshape(batch, patch_count, cells * channels),
        )
        numeric_token = nn.Dense(self.model_dim, dtype=self.dtype, name="numeric")(numeric)[:, None]
        valid_history = history[..., -1] > 0
        history = jnp.where(valid_history[..., None], history, 0)
        action_start = history.shape[-1] - 1 - len(self.action_sizes)
        history_tokens = nn.Dense(
            self.model_dim, dtype=self.dtype, name="history",
        )(history[..., :action_start])
        for index, size in enumerate(self.action_sizes):
            action = history[..., action_start + index].astype(jnp.int32)
            action_token = nn.Embed(
                size, self.model_dim, dtype=self.dtype, name=f"past_action_{index}",
            )(action)
            history_tokens += action_token / len(self.action_sizes)**0.5

        init = nn.initializers.normal(stddev=0.02)
        summary = self.param("summary_token", init, (1, 1, self.model_dim)).astype(self.dtype)
        tokens = jnp.concatenate(
            (jnp.broadcast_to(summary, (batch, 1, self.model_dim)),
             numeric_token, board_tokens, history_tokens),
            axis=1,
        )
        tokens += self.param("position", init, (1, tokens.shape[1], self.model_dim)).astype(self.dtype)
        valid = jnp.concatenate(
            (jnp.ones((batch, patch_count + 2), dtype=bool), valid_history), axis=1,
        )
        # Every query has at least one valid key, including padded history queries.
        mask = valid[:, None, None, :]
        for _ in range(self.num_layers):
            tokens = EncoderBlock(self.model_dim, self.num_heads, self.dtype)(tokens, mask)
        return nn.LayerNorm(dtype=self.dtype)(tokens[:, 0])

##

def resolve_compute_dtype(name: str) -> Any:
    dtypes = {"bfloat16": jnp.bfloat16, "float32": jnp.float32}
    if name not in dtypes:
        raise ValueError("compute_dtype must be bfloat16 or float32.")
    return dtypes[name]

############################################################################################################################
