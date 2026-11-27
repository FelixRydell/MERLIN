############################################################################################################################
## Baseline Policy
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import flax.linen as nn
import jax
import jax.numpy as jnp
import yaml

############################################################################################################################
## Action format
############################################################################################################################

# Heads 0..3: group -> unit -> action -> choice.
# Group 3 is the existing inactive no-op. Group 4 finishes the team's turn.
# For finish, heads 1..3 use dummy ID 0, followed by speed -> course per unit.
# For ordinary actions/no-op, all movement heads use dummy ID 0.
# BLUE movement order: frigates, then RFAs. RED: Kilos, then Akulas.
# Each speed head indexes the corresponding unit type's configured speed array.
# Course IDs follow COURSE_DIRECTIONS below. Stationary movement should have
# exactly one legal course ID (0), enforced by the environment movement mask.
#
# action_sizes on the constructed policy contains ALL heads. This preserves
# the existing inference loop: `for _ in policy.action_sizes`.
# All legality masks remain external. The policy only forces irrelevant heads
# to their dummy choice. The observation and history interfaces are unchanged.

Actions = tuple[jax.Array, ...]
Observation = Mapping[str, jax.Array]
Masks = tuple[jax.Array | None, ...]

NOOP_GROUP = 3
FINISH_GROUP = 4
COURSE_DIRECTIONS = (
    (0, 1), (1, 1), (1, 0), (1, -1),
    (0, -1), (-1, -1), (-1, 0), (-1, 1),
)

############################################################################################################################
## Encoders
############################################################################################################################

class Basic_MLP(nn.Module):
    hidden_dims: tuple[int, ...]
    dtype: Any = jnp.float32

    ##

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        for width in self.hidden_dims:
            x = nn.Dense(width, dtype=self.dtype, param_dtype=jnp.float32)(x)
            x = nn.relu(x)
        return x

##

class Basic_CNN(nn.Module):
    channels: tuple[int, ...]
    output_dim: int
    kernel_size: tuple[int, int]
    strides: tuple[int, int]
    padding: str
    dtype: Any = jnp.float32
    # Optional stride per layer (overrides `strides`); downsampling before the
    # flatten keeps the final Dense small (24x24x64 -> 256 alone is 9.4M weights).
    layer_strides: tuple[int, ...] | None = None

    ##

    @nn.compact
    def __call__(self, board: jax.Array) -> jax.Array:
        x = board.astype(self.dtype)
        for index, channels in enumerate(self.channels):
            strides = self.strides if self.layer_strides is None else (self.layer_strides[index],) * 2
            x = nn.Conv(
                channels, kernel_size=self.kernel_size, strides=strides,
                padding=self.padding, dtype=self.dtype, param_dtype=jnp.float32,
            )(x)
            x = nn.relu(x)
        x = x.reshape(x.shape[0], -1)
        return nn.relu(nn.Dense(
            self.output_dim, dtype=self.dtype, param_dtype=jnp.float32,
        )(x))

##

class SharedEncoder(nn.Module):
    cnn_channels: tuple[int, ...]
    cnn_kernel_size: tuple[int, int]
    cnn_strides: tuple[int, int]
    cnn_padding: str
    board_dim: int
    numeric_dims: tuple[int, ...]
    fusion_dims: tuple[int, ...]
    dtype: Any = jnp.float32
    cnn_layer_strides: tuple[int, ...] | None = None

    ##

    @nn.compact
    def __call__(self, obs: Observation, hist_emb: jax.Array) -> jax.Array:
        z_board = Basic_CNN(
            channels=self.cnn_channels, output_dim=self.board_dim,
            kernel_size=self.cnn_kernel_size, strides=self.cnn_strides,
            padding=self.cnn_padding, dtype=self.dtype, name="board_encoder",
            layer_strides=self.cnn_layer_strides,
        )(obs["board"])
        z_numeric = Basic_MLP(
            self.numeric_dims, self.dtype, name="numeric_encoder",
        )(obs["numeric"].astype(self.dtype))
        z_board = nn.LayerNorm(dtype=self.dtype)(z_board)
        z_numeric = nn.LayerNorm(dtype=self.dtype)(z_numeric)
        z_history = nn.LayerNorm(dtype=self.dtype)(hist_emb)
        z = jnp.concatenate((z_board, z_numeric, z_history), axis=-1)
        return Basic_MLP(self.fusion_dims, self.dtype, name="fusion")(z)

############################################################################################################################
## Autoregressive heads
############################################################################################################################

class AutoregressiveHeads(nn.Module):
    sizes: tuple[int, ...]
    embedding_dim: int
    hidden_dim: int
    action_encoding_dim: int
    dtype: Any = jnp.float32

    ##

    def setup(self):
        if not self.sizes or any(size < 1 for size in self.sizes):
            raise ValueError("Head sizes must be a nonempty tuple of positive integers.")
        self.embeddings = tuple(
            nn.Embed(size, self.embedding_dim, dtype=self.dtype,
                     param_dtype=jnp.float32, name=f"embedding_{i}")
            for i, size in enumerate(self.sizes)
        )
        self.hidden = tuple(
            nn.Dense(self.hidden_dim, dtype=self.dtype,
                     param_dtype=jnp.float32, name=f"hidden_{i}")
            for i in range(len(self.sizes))
        )
        self.outputs = tuple(
            nn.Dense(size, dtype=jnp.float32, param_dtype=jnp.float32,
                     name=f"logits_{i}")
            for i, size in enumerate(self.sizes)
        )
        self.action_projection = nn.Dense(
            self.action_encoding_dim, dtype=jnp.float32, param_dtype=jnp.float32,
        )

    ##

    def get_logits(
        self,
        shared: jax.Array,
        previous_actions: Actions = (),
        mask: jax.Array | None = None,
    ) -> jax.Array:
        index = len(previous_actions)
        if index >= len(self.sizes):
            raise ValueError("The prefix already contains every action head.")
        features = [shared]
        for i, action in enumerate(previous_actions):
            features.append(self.embeddings[i](action))
        x = jnp.concatenate(features, axis=-1)
        logits = self.outputs[index](nn.relu(self.hidden[index](x)))
        if mask is not None:
            if mask.shape != logits.shape:
                raise ValueError("Mask must have the same shape as logits.")
            logits = jnp.where(mask, logits, -jnp.inf)
        return logits

    ##

    def encode_action(self, actions: Actions) -> jax.Array:
        if len(actions) != len(self.sizes):
            raise ValueError("Provide one action ID array for every head.")
        embeddings = [embed(action) for embed, action in zip(self.embeddings, actions)]
        return nn.relu(self.action_projection(jnp.concatenate(embeddings, axis=-1)))

############################################################################################################################
## Action policy
############################################################################################################################

class ActionPolicy(nn.Module):
    """Unit actions and finish-turn movements share encoder, value and GRU."""

    action_sizes: tuple[int, ...]
    history_dim: int
    cnn_channels: tuple[int, ...]
    cnn_kernel_size: tuple[int, int]
    cnn_strides: tuple[int, int]
    cnn_padding: str
    board_dim: int
    numeric_dims: tuple[int, ...]
    fusion_dims: tuple[int, ...]
    embedding_dim: int
    head_hidden_dim: int
    value_hidden_dim: int
    action_encoding_dim: int
    dtype: Any = jnp.float32
    cnn_layer_strides: tuple[int, ...] | None = None

    ##

    def setup(self):
        if len(self.action_sizes) < 6 or (len(self.action_sizes) - 4) % 2:
            raise ValueError("Provide four action heads followed by speed/course pairs.")
        if self.action_sizes[0] != 5:
            raise ValueError("The group head must include no-op 3 and finish-turn 4.")
        if any(size != 8 for size in self.action_sizes[5::2]):
            raise ValueError("Each course head must have eight directions.")
        self.encoder = SharedEncoder(
            cnn_channels=self.cnn_channels, cnn_kernel_size=self.cnn_kernel_size,
            cnn_strides=self.cnn_strides, cnn_padding=self.cnn_padding,
            board_dim=self.board_dim, numeric_dims=self.numeric_dims,
            fusion_dims=self.fusion_dims, dtype=self.dtype,
            cnn_layer_strides=self.cnn_layer_strides,
        )
        self.action_heads = AutoregressiveHeads(
            sizes=self.action_sizes, embedding_dim=self.embedding_dim,
            hidden_dim=self.head_hidden_dim, action_encoding_dim=self.action_encoding_dim,
            dtype=self.dtype,
        )
        self.value_hidden = nn.Dense(
            self.value_hidden_dim, dtype=self.dtype, param_dtype=jnp.float32,
        )
        self.value_out = nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32)
        self.gru = nn.GRUCell(
            features=self.history_dim, dtype=jnp.float32, param_dtype=jnp.float32,
        )

    ##

    def encode(self, obs: Observation, hist_emb: jax.Array) -> jax.Array:
        return self.encoder(obs, hist_emb)

    ##

    def get_head_mask(
        self,
        shared: jax.Array,
        previous_actions: Actions = (),
        mask: jax.Array | None = None,
    ) -> jax.Array:
        """Force irrelevant heads to dummy 0; retain external legality elsewhere.

        Active rows must have at least one legal choice in the supplied mask.
        The environment adapter must support the complete prefix, including
        all appended movement heads. This method does not infer game legality.
        """
        index = len(previous_actions)
        if index >= len(self.action_sizes):
            raise ValueError("The prefix already contains every head.")
        shape = (shared.shape[0], self.action_sizes[index])
        if mask is None:
            mask = jnp.ones(shape, dtype=jnp.bool_)
        elif mask.shape != shape:
            raise ValueError(f"Head {index} mask must have shape {shape}; got {mask.shape}.")
        elif mask.dtype != jnp.bool_:
            raise TypeError("Action masks must be boolean arrays.")
        if index == 0:
            return mask
        group = previous_actions[0]
        if group.shape != (shared.shape[0],):
            raise ValueError("Action IDs must have shape (B,).")
        relevant = (
            (group != FINISH_GROUP) & (group != NOOP_GROUP)
            if index < 4 else group == FINISH_GROUP
        )
        dummy = jnp.arange(self.action_sizes[index])[None, :] == 0
        return jnp.where(relevant[:, None], mask, dummy)

    ##

    def get_logits(
        self,
        shared: jax.Array,
        previous_actions: Actions = (),
        mask: jax.Array | None = None,
    ) -> jax.Array:
        mask = self.get_head_mask(shared, previous_actions, mask)
        return self.action_heads.get_logits(shared, previous_actions, mask)

    ##

    def get_value(self, shared: jax.Array) -> jax.Array:
        return self.value_out(nn.relu(self.value_hidden(shared))).squeeze(-1)

    ##

    def update_hist_emb(
        self,
        shared: jax.Array,
        actions: Actions,
        hist_emb: jax.Array,
    ) -> jax.Array:
        action_encoding = self.action_heads.encode_action(actions)
        inputs = jnp.concatenate((shared, action_encoding), axis=-1).astype(jnp.float32)
        hist_next, _ = self.gru(hist_emb.astype(jnp.float32), inputs)
        return hist_next

    ##

    def evaluate_actions(
        self,
        obs: Observation,
        hist_emb: jax.Array,
        actions: Actions,
        masks: Masks | None = None,
    ) -> tuple[tuple[jax.Array, ...], jax.Array, jax.Array, jax.Array]:
        """Teacher-force every recorded head; update history once per decision."""
        if len(actions) != len(self.action_sizes):
            raise ValueError("Provide one action ID array per head, including movement heads.")
        if masks is None:
            masks = (None,) * len(actions)
        if len(masks) != len(actions):
            raise ValueError("Provide one mask per head.")
        shared = self.encode(obs, hist_emb)
        logits = tuple(
            self.get_logits(shared, actions[:i], masks[i])
            for i in range(len(actions))
        )
        log_prob = jnp.zeros((shared.shape[0],), dtype=jnp.float32)
        for head_logits, action in zip(logits, actions):
            log_prob += jnp.take_along_axis(
                jax.nn.log_softmax(head_logits, axis=-1), action[:, None], axis=-1,
            )[:, 0]
        value = self.get_value(shared)
        hist_next = self.update_hist_emb(shared, actions, hist_emb)
        return logits, log_prob, value, hist_next

    ##

    def __call__(self, obs: Observation, hist_emb: jax.Array) -> dict[str, Any]:
        """Touch all parameters, including movement heads, during initialization."""
        shared = self.encode(obs, hist_emb)
        actions = tuple(
            jnp.zeros((shared.shape[0],), dtype=jnp.int32)
            for _ in self.action_sizes
        )
        return {
            "logits": tuple(self.get_logits(shared, actions[:i]) for i in range(len(actions))),
            "value": self.get_value(shared),
            "history": self.update_hist_emb(shared, actions, hist_emb),
        }

############################################################################################################################
## Sampling and movement decoding
############################################################################################################################

def sample_action(
    policy: ActionPolicy,
    variables: Mapping[str, Any],
    obs: Observation,
    history: jax.Array,
    rng: jax.Array,
    get_mask: Callable[[Actions], jax.Array],
) -> tuple[Actions, tuple[jax.Array, ...], jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sample all heads; record effective masks for identical PPO evaluation."""
    ##

    def apply_array(method: Callable[..., jax.Array], *args: Any) -> jax.Array:
        # These methods return arrays, and mutable=False excludes state tuples.
        return cast(jax.Array, policy.apply(
            variables, *args, method=method, mutable=False,
        ))

    ##

    shared = apply_array(policy.encode, obs, history)
    actions: Actions = ()
    masks: tuple[jax.Array, ...] = ()
    log_prob = jnp.zeros((shared.shape[0],), dtype=jnp.float32)
    for _ in policy.action_sizes:
        mask = apply_array(policy.get_head_mask, shared, actions, get_mask(actions))
        logits = apply_array(policy.get_logits, shared, actions, mask)
        rng, sample_rng = jax.random.split(rng)
        action = jax.random.categorical(sample_rng, logits, axis=-1).astype(jnp.int32)
        log_prob += jnp.take_along_axis(
            jax.nn.log_softmax(logits, axis=-1), action[:, None], axis=-1,
        )[:, 0]
        actions += (action,)
        masks += (mask,)
    value = apply_array(policy.get_value, shared)
    next_history = apply_array(policy.update_hist_emb, shared, actions, history)
    return actions, masks, log_prob, value, next_history, rng


##

def decode_finish_movements(
    actions: Actions,
    speed_options: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array]:
    """Decode fixed-order finish heads into courses (B, N, 2), speeds (B, N).

    Pass one configured speed array per unit in movement order. The caller
    applies these outputs only for batch rows whose group is FINISH_GROUP.
    """
    if not speed_options or len(actions) != 4 + 2 * len(speed_options):
        raise ValueError("Provide one speed array per speed/course pair.")
    directions = jnp.asarray(COURSE_DIRECTIONS, dtype=jnp.int32)
    courses = jnp.stack(
        tuple(directions[actions[5 + 2 * i]] for i in range(len(speed_options))), axis=1,
    )
    speeds = jnp.stack(
        tuple(jnp.asarray(options)[actions[4 + 2 * i]] for i, options in enumerate(speed_options)), axis=1,
    ).astype(jnp.float32)
    return courses, speeds

############################################################################################################################
## Factory
############################################################################################################################

def load_architecture(path: str | Path) -> dict[str, Any]:
    """Load YAML during setup, outside JAX tracing."""
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Architecture configuration must be a mapping.")
    return config

##

def create_action_policy(
    config: Mapping[str, Any] | str | Path,
    *,
    action_sizes: Sequence[int],
    movement_sizes: Sequence[int],
) -> ActionPolicy:
    """Append speed/course heads to the four supplied action heads.

    action_sizes[0] must be 5 (finish-turn ID 4). movement_sizes is a flat
    sequence: speed_count_0, 8, speed_count_1, 8, ... . Architecture YAML keys
    are unchanged; unit counts and legal speed counts come from environment.
    """
    if isinstance(config, (str, Path)):
        config = load_architecture(config)
    if not isinstance(config, Mapping):
        raise ValueError("Architecture configuration must be a mapping.")

    ##

    def positive_int(value: Any, name: str) -> int:
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    ##

    def dimensions(value: Any, name: str) -> tuple[int, ...]:
        if not isinstance(value, (list, tuple)) or not value:
            raise ValueError(f"{name} must be a nonempty list or tuple.")
        return tuple(positive_int(v, name) for v in value)

    ##

    def pair(value: Any, name: str) -> tuple[int, int]:
        result = dimensions(value, name)
        if len(result) != 2:
            raise ValueError(f"{name} must contain two entries.")
        return result[0], result[1]

    ##

    scalar_fields = (
        "history_dim", "board_dim", "embedding_dim", "head_hidden_dim",
        "action_encoding_dim", "value_hidden_dim",
    )
    sequence_fields = ("cnn_channels", "numeric_dims", "fusion_dims")
    required = set(scalar_fields + sequence_fields) | {
        "cnn_kernel_size", "cnn_strides", "cnn_padding", "dtype",
    }
    missing = required - config.keys()
    unknown = config.keys() - required - {"deployment", "cnn_layer_strides"}
    if missing or unknown:
        raise ValueError(
            f"Architecture keys: missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    sizes = dimensions(tuple(action_sizes), "action_sizes")
    movements = dimensions(tuple(movement_sizes), "movement_sizes")
    if len(sizes) != 4 or sizes[0] != 5:
        raise ValueError("action_sizes must have four entries, with group size 5.")
    if len(movements) % 2 or any(size != 8 for size in movements[1::2]):
        raise ValueError("movement_sizes must contain speed-count/eight-direction pairs.")
    kwargs: dict[str, Any] = {
        name: positive_int(config[name], name) for name in scalar_fields
    }
    kwargs.update({name: dimensions(config[name], name) for name in sequence_fields})
    kwargs["cnn_kernel_size"] = pair(config["cnn_kernel_size"], "cnn_kernel_size")
    kwargs["cnn_strides"] = pair(config["cnn_strides"], "cnn_strides")
    if config.get("cnn_layer_strides") is not None:
        layer_strides = dimensions(config["cnn_layer_strides"], "cnn_layer_strides")
        if len(layer_strides) != len(kwargs["cnn_channels"]):
            raise ValueError("cnn_layer_strides needs one stride per cnn_channels entry.")
        kwargs["cnn_layer_strides"] = layer_strides
    if config["cnn_padding"] not in ("SAME", "VALID"):
        raise ValueError("cnn_padding must be SAME or VALID.")
    dtypes = {"float32": jnp.float32, "bfloat16": jnp.bfloat16}
    if config["dtype"] not in dtypes:
        raise ValueError("dtype must be float32 or bfloat16.")
    return ActionPolicy(
        action_sizes=sizes + movements,
        cnn_padding=config["cnn_padding"],
        dtype=dtypes[config["dtype"]],
        **kwargs,
    )

############################################################################################################################
