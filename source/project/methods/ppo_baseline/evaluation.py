
############################################################################################################################
## PPO reference-agent evaluation adapter
############################################################################################################################

############################################################################################################################
## Imports
##

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp

from source.project.training.evaluation import make_evaluate_agents
from source.project.methods.ppo_baseline.rollout_adapter import make_ppo_rollout_callbacks

############################################################################################################################
## Snapshots
##

def snapshot_agents(trainer: Any) -> dict[str, Any]:
    """Freeze action AND deployment parameters on CPU, without optimizer state."""
    return jax.device_get({
        "action": {team: state.params for team, state in trainer.train_states_action.items()},
        "deploy": {team: state.params for team, state in trainer.train_states_deploy.items()},
    })

##

def make_test_reference_agents(trainer: Any):
    """Build once after setup. No inference RNG or main rollout state is changed.

    test(epoch=..., initial_agents=..., prior_agents=..., run_initial=...,
         run_prior=..., prior_epoch=...) returns scalar metrics.
    initial_agents and prior_agents are parameter snapshots from snapshot_agents.
    An original-run initial snapshot must be restored when resuming training.
    Caller explicitly selects tests; printing and scheduling are external.
    """
    settings = trainer.config["evaluation"]
    callbacks = make_ppo_rollout_callbacks(
        trainer.env, trainer.get_obs_B, trainer.get_obs_R,
        top_p=settings.get("top p", 1.0),
    )

    ##

    def terminal_reward(new_game, old_game):
        blue_won, _ = trainer.env._terminal_status(new_game)
        ended = new_game.done & ~old_game.done
        return jnp.where(ended, jnp.where(blue_won, 1.0, -1.0), 0.0).astype(jnp.float32)

    ##

    evaluate = make_evaluate_agents(
        env=trainer.env,
        infer_sample_act_B=callbacks["infer_sample_act_B"],
        infer_sample_act_R=callbacks["infer_sample_act_R"],
        infer_sample_dep_B=trainer.infer_sample_dep_B,
        infer_sample_dep_R=trainer.infer_sample_dep_R,
        get_dummy_hist_B=trainer.get_dummy_hist_B,
        get_dummy_hist_R=trainer.get_dummy_hist_R,
        get_reward=terminal_reward,
        config=settings,
    )
    seed = settings.get("seed", trainer.config["seed"])
    root_key = jax.random.fold_in(jax.random.PRNGKey(seed), 0x524546)

    ##

    def inference_states(blue, red):
        templates = {"action": trainer.train_states_action, "deploy": trainer.train_states_deploy}
        # Optimizer leaves are not needed by inference; do not transfer/copy them.
        return {kind: {
            team: templates[kind][team].replace(
                params=jax.device_put(source[kind][team]),
                opt_state=(), step=jnp.asarray(0, dtype=jnp.int32),
            )
            for team, source in (("BLUE", blue), ("RED", red))
        } for kind in ("action", "deploy")}

    ##

    def test(
        *, epoch: int, initial_agents: Mapping[str, Any],
        prior_agents: Mapping[str, Any] | None = None,
        run_initial: bool = False, run_prior: bool = False,
        prior_epoch: int | None = None,
    ):
        current = snapshot_agents(trainer)
        metrics: dict[str, Any] = {}
        for label, enabled, reference in (
            ("initial", run_initial, initial_agents),
            ("prior", run_prior, prior_agents),
        ):
            if not enabled or reference is None:
                continue
            if label == "prior" and prior_epoch is not None and prior_epoch >= epoch:
                raise ValueError("Prior reference must precede the current epoch.")
            # Fixed evaluation seeds allow comparisons over training. The two
            # orientations share seeds; they are complementary only when the
            # current and reference agents are identical, e.g. at epoch zero.
            key = jax.random.fold_in(root_key, 0 if label == "initial" else 1)
            blue_match = evaluate(inference_states(current, reference), key)
            red_match = evaluate(inference_states(reference, current), key)
            metrics[label] = {"BLUE": blue_match["BLUE"], "RED": red_match["RED"]}
            if label == "initial":
                metrics[label]["reference_epoch"] = 0
            elif prior_epoch is not None:
                metrics[label]["reference_epoch"] = prior_epoch
        return metrics

    ##

    return test

############################################################################################################################
