
############################################################################################################################
## Baseline Policy
############################################################################################################################

############################################################################################################################
## Imports
#

import jax
import jax.numpy as jnp
import flax.linen as nn
import yaml

############################################################################################################################
## Deployment
#

class DeploymentPolicy(nn.Module):
    head_sizes: tuple[int, ...]
    hidden_dims: tuple[int, ...]
    embedding_dim: int
    head_hidden_dim: int
    value_hidden_dim: int

    ##

    def setup(self):
        if not self.head_sizes or any(size < 1 for size in self.head_sizes):
            raise ValueError("Head sizes must be positive.")

        self.embeddings = tuple(
            nn.Embed(
                num_embeddings=size,
                features=self.embedding_dim,
                name=f"embedding_{i}",
            )
            for i, size in enumerate(self.head_sizes)
        )

        self.shared_layers = tuple(
            nn.Dense(width, name=f"shared_{i}")
            for i, width in enumerate(self.hidden_dims)
        )

        self.head_hidden = tuple(
            nn.Dense(self.head_hidden_dim, name=f"head_hidden_{i}")
            for i in range(len(self.head_sizes))
        )
        self.head_outputs = tuple(
            nn.Dense(size, name=f"head_output_{i}")
            for i, size in enumerate(self.head_sizes)
        )

        self.value_hidden = nn.Dense(self.value_hidden_dim)
        self.value_output = nn.Dense(1)

        self.initial_embedding = self.param(
            "initial_embedding",
            nn.initializers.normal(stddev=0.02),
            (self.embedding_dim,),
        )

    ##

    def encode(self, placement_state):
        """
        placement_state:
            choices:      (B, U, K), previous placement IDs
            placed:       (B, U), whether each unit has been placed
            current_unit: (B,), current unit's index

        U is the fixed number of units.
        K equals len(head_sizes).
        Unplaced choices may contain -1; they are masked out.
        """
        choices = placement_state["choices"]
        placed = placement_state["placed"].astype(jnp.bool_)
        current_unit = placement_state["current_unit"]

        batch_size, num_units, num_heads = choices.shape

        if num_heads != len(self.head_sizes):
            raise ValueError("Placement choices must match the number of heads.")

        features = [
            jnp.broadcast_to(
                self.initial_embedding,
                (batch_size, self.embedding_dim),
            ),
            placed.astype(jnp.float32),
            jax.nn.one_hot(
                current_unit,
                num_units,
                dtype=jnp.float32,
            ),
        ]

        for i, embedding in enumerate(self.embeddings):
            safe_ids = jnp.clip(choices[..., i], 0, self.head_sizes[i] - 1)
            encoded = embedding(safe_ids)
            encoded = jnp.where(placed[..., None], encoded, 0.0)
            features.append(encoded.reshape(batch_size, -1))

        shared = jnp.concatenate(features, axis=-1)

        for layer in self.shared_layers:
            shared = nn.relu(layer(shared))

        return shared

    ##

    def get_logits(self, shared, previous_choices=(), mask=None):
        """Predict the next head, conditioned on earlier choices."""
        index = len(previous_choices)

        if index >= len(self.head_sizes):
            raise ValueError("Every placement head has already been chosen.")

        features = [shared]
        for i, choice in enumerate(previous_choices):
            features.append(self.embeddings[i](choice))

        features = jnp.concatenate(features, axis=-1)
        hidden = nn.relu(self.head_hidden[index](features))
        logits = self.head_outputs[index](hidden)

        if mask is not None:
            if mask.shape != logits.shape:
                raise ValueError("Mask must have the same shape as logits.")
            logits = jnp.where(mask, logits, -jnp.inf)

        return logits

    ##

    def get_value(self, shared):
        hidden = nn.relu(self.value_hidden(shared))
        return self.value_output(hidden).squeeze(-1)

    ##

    def evaluate_actions(self, placement_state, choices, masks):
        """Evaluate recorded placement choices for PPO."""
        if len(choices) != len(self.head_sizes):
            raise ValueError("Provide one choice array per head.")
        if len(masks) != len(choices):
            raise ValueError("Provide one legal-action mask per head.")

        shared = self.encode(placement_state)

        logits = tuple(
            self.get_logits(shared, choices[:i], masks[i])
            for i in range(len(choices))
        )

        log_prob = jnp.zeros((shared.shape[0],), dtype=jnp.float32)
        for head_logits, choice in zip(logits, choices):
            log_prob += jnp.take_along_axis(
                jax.nn.log_softmax(head_logits, axis=-1),
                choice[:, None],
                axis=-1,
            )[:, 0]

        return logits, log_prob, self.get_value(shared)

    ##

    def __call__(self, placement_state):
        """Initialization pass touching every head and the value network."""
        shared = self.encode(placement_state)
        batch_size = shared.shape[0]

        dummy_choices = tuple(
            jnp.zeros((batch_size,), dtype=jnp.int32)
            for _ in self.head_sizes
        )

        return {
            "logits": tuple(
                self.get_logits(shared, dummy_choices[:i])
                for i in range(len(self.head_sizes))
            ),
            "value": self.get_value(shared),
        }

##

def create_deployment_policy(config, *, deployment_sizes):
   
    config = config.get("deployment", config)

    return DeploymentPolicy(
        head_sizes=tuple(deployment_sizes),
        hidden_dims=tuple(config["hidden_dims"]),
        embedding_dim=config["embedding_dim"],
        head_hidden_dim=config["head_hidden_dim"],
        value_hidden_dim=config["value_hidden_dim"],
    )

##

def sample_deployment(policy, variables, placement_state, rng, get_mask):
    """
    get_mask(prefix) returns (B, next_head_size), True = legal.
    It captures the current placement state and environment constraints.
    Every mask row must contain at least one legal choice.
    """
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
            sample_rng, logits,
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

############################################################################################################################
