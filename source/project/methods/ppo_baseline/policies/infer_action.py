############################################################################################################################
## Infer action
############################################################################################################################

############################################################################################################################
## Imports
#
import jax
import jax.numpy as jnp

## Local


############################################################################################################################
## Action inference
############################################################################################################################

def make_infer_action(policy, get_action_mask):
    """Create action sampling and evaluation functions for either team."""

    ##

    def infer_sample(train_state, gamestate, observation, history, rng):
        """Sample one autoregressive action for each batch entry."""
        variables = {"params": train_state.params}

        shared = policy.apply(
            variables,
            observation,
            history,
            method=policy.encode,
        )

        actions, masks = (), ()
        log_prob = jnp.zeros(
            (shared.shape[0],),
            dtype=jnp.float32,
        )

        for _ in policy.action_sizes:
            mask = get_action_mask(gamestate, actions)

            logits = policy.apply(
                variables,
                shared,
                actions,
                mask,
                method=policy.get_logits,
            ).astype(jnp.float32)

            rng, sample_rng = jax.random.split(rng)

            action = jax.random.categorical(
                sample_rng,
                logits,
                axis=-1,
            ).astype(jnp.int32)

            log_prob += jnp.take_along_axis(
                jax.nn.log_softmax(logits, axis=-1),
                action[:, None],
                axis=-1,
            )[:, 0]

            actions += (action,)
            masks += (mask,)

        value = policy.apply(
            variables,
            shared,
            method=policy.get_value,
        )

        next_history = policy.apply(
            variables,
            shared,
            actions,
            history,
            method=policy.update_hist_emb,
        )

        transition = {
            "observation": observation,
            "history": history,
            "actions": actions,
            "masks": masks,
            "log_prob": log_prob,
            "value": value,
        }

        return actions, transition, next_history, rng

    ##

    def infer_evaluate(train_state, transition, history):
        """Evaluate recorded actions using current parameters and history."""
        return policy.apply(
            {"params": train_state.params},
            transition["observation"],
            history,
            transition["actions"],
            transition["masks"],
            method=policy.evaluate_actions,
        )

    ##

    return infer_sample, infer_evaluate

#############################################################################################################################