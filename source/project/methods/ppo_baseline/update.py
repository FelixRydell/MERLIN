
############################################################################################################################
## PPO updates
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
from functools import partial
from typing import Any, cast
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

Trajectory = dict[str, Any]
TeamStates = dict[str, TrainState]
TrainStates = dict[str, TeamStates]


############################################################################################################################
## Configuration
############################################################################################################################

def team_entropy_coefficients(value: Any, *, name: str = "entropy_coefficient") -> dict[str, float]:
    """Return {"BLUE": c, "RED": c}; a single number applies to both teams."""
    if not isinstance(value, Mapping):
        value = {"BLUE": value, "RED": value}
    if set(value) != {"BLUE", "RED"}:
        raise ValueError(f"{name} must be a number or a BLUE/RED mapping.")
    result = {}
    for team, coefficient in value.items():
        if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
                or not math.isfinite(coefficient) or coefficient < 0):
            raise ValueError(f"{name}/{team} must be a finite nonnegative number.")
        result[team] = float(coefficient)
    return result

##

def validate_target_kl(value: Any) -> float | None:
    """target_kl is None (no early stop) or a finite positive number."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("target_kl must be null or a finite positive number.")
    return float(value)

##

# Ataraxos-style regularization (Sokota et al. 2025), all off by default:
#   data_kl_coefficient      * KL(pi || pi_data) (per team), sampled: r log r - (r - 1) on the recorded actions
#   magnet_coefficient       / epoch**magnet_exponent * KL(pi || uniform over legal options), action policy
#   magnet_deploy_coefficient / epoch**magnet_exponent * the same, deployment policy
REGULARIZATION_DEFAULTS = {
    "data_kl_coefficient": 0.0,
    "magnet_coefficient": 0.0,
    "magnet_deploy_coefficient": 0.0,
    "magnet_exponent": 0.3,
}

def validate_regularization(settings: dict[str, Any]) -> None:
    """Fill in and check the regularization keys in place."""
    for name, default in REGULARIZATION_DEFAULTS.items():
        settings.setdefault(name, default)
    for name in ("data_kl_coefficient", "magnet_coefficient", "magnet_deploy_coefficient"):
        settings[name] = team_entropy_coefficients(settings[name], name=name)
    value = settings["magnet_exponent"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("magnet_exponent must be a finite nonnegative number.")
    settings["magnet_exponent"] = float(value)

##

def magnet_weight(coefficient: float, exponent: float, epoch: int | None) -> float:
    """coefficient / epoch**exponent; epoch None (or below 1) means no annealing yet."""
    if epoch is None or epoch < 1:
        return coefficient
    return coefficient / float(epoch) ** exponent

##

def load_ppo_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate already loaded PPO settings; perform no file reading."""

    settings = dict(config)
    settings.setdefault("target_kl", None)
    validate_regularization(settings)
    required = {
        "gae_lambda", "clip_epsilon", "value_clip_epsilon", "value_coefficient",
        "entropy_coefficient", "normalize_advantages", "epochs", "sequence_length",
        "minibatch_sequences", "deployment_epochs", "deployment_minibatch_games", "target_kl",
        *REGULARIZATION_DEFAULTS,
    }
    if settings.keys() != required:
        raise ValueError(
            f"PPO keys: missing={sorted(required - settings.keys())}, "
            f"unknown={sorted(settings.keys() - required)}"
        )
    settings["entropy_coefficient"] = team_entropy_coefficients(settings["entropy_coefficient"])
    settings["target_kl"] = validate_target_kl(settings["target_kl"])
    for name in ("epochs", "sequence_length", "minibatch_sequences", "deployment_epochs", "deployment_minibatch_games"):
        if type(settings[name]) is not int or settings[name] < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name in ("gae_lambda", "clip_epsilon", "value_clip_epsilon", "value_coefficient"):
        value = settings[name]
        if name == "value_clip_epsilon" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")
        settings[name] = float(value)
        if name == "gae_lambda":
            if not 0 <= value <= 1:
                raise ValueError("gae_lambda must be between zero and one.")
        elif value < 0 or (name in ("clip_epsilon", "value_clip_epsilon") and value == 0):
            raise ValueError(f"Invalid {name}.")
    if type(settings["normalize_advantages"]) is not bool:
        raise ValueError("normalize_advantages must be boolean.")
    return settings

############################################################################################################################
## Minibatches and PPO kernels
############################################################################################################################

def _select_rows(mask: jax.Array, selected: jax.Array, other: jax.Array) -> jax.Array:
    """Select batch rows of an ordinary game/history array."""
    shaped = mask.reshape((mask.shape[0],) + (1,) * (selected.ndim - 1))
    return jnp.where(shaped, selected, other)
##

def _masked_sum(values: jax.Array, mask: jax.Array) -> jax.Array:
    return jnp.sum(jnp.where(mask, values, 0.0))
##

def _prepare_action_sequences(
    record: Trajectory,
    sequence_length: int,
    minibatch_sequences: int,
    *,
    keep_history: bool = False,
) -> Trajectory:
    """Chunk each environment chronologically; padding has no actor/critic loss."""
    time, batch_size = record["value"].shape
    if time < 1 or batch_size < 1:
        raise ValueError("Action training requires a nonempty (T, B) rollout.")
    pad_time = (-time) % sequence_length
    blocks = (time + pad_time) // sequence_length
    keep = (
        "history", "actions", "masks", "log_prob", "value",
        "valid", "value_valid", "episode_start", "advantage", "target",
    )
    data = {name: record[name] for name in keep}
    observation_key = "observation_state" if "observation_state" in record else "observation"
    data["observation"] = record[observation_key]

    ##

    def chunk(value: jax.Array) -> jax.Array:
        # Repeat a real frame so padded masks never become all-False.
        padding = ((0, pad_time),) + ((0, 0),) * (value.ndim - 1)
        value = jnp.pad(value, padding, mode="edge")
        value = value.reshape((blocks, sequence_length, batch_size) + value.shape[2:])
        value = jnp.swapaxes(value, 1, 2)
        return value.reshape((blocks * batch_size, sequence_length) + value.shape[3:])

    ##

    data = jax.tree.map(chunk, data)
    real_time = jnp.broadcast_to(
        (jnp.arange(time + pad_time) < time)[:, None], (time + pad_time, batch_size),
    )
    real_time = jnp.swapaxes(
        real_time.reshape(blocks, sequence_length, batch_size), 1, 2,
    ).reshape(blocks * batch_size, sequence_length)
    data["valid"] &= real_time
    data["value_valid"] &= real_time
    data["episode_start"] &= real_time
    data["initial_history"] = data["history"][:, 0]
    if not keep_history:
        data.pop("history")
    count = blocks * batch_size
    extra = (-count) % minibatch_sequences
    indices = jnp.concatenate((jnp.arange(count), jnp.zeros(extra, dtype=jnp.int32)))
    data = jax.tree.map(lambda value: value[indices], data)
    real_sequence = (jnp.arange(count + extra) < count)[:, None]
    data["valid"] &= real_sequence
    data["value_valid"] &= real_sequence
    return jax.tree.map(jax.lax.stop_gradient, data)

##

def _prepare_filtered_actions(
    record: Trajectory, fraction: float, minibatch_size: int, *, keep_history: bool,
    min_advantage: float = 0.0,
) -> Trajectory:
    """Gather high-magnitude gameplay decisions with their recorded history windows.

    Keeps the `fraction` of valid decisions with the largest |raw advantage|,
    but only those with |raw advantage| >= min_advantage (Ataraxos: top 25%
    and at least 0.01).
    """
    valid = record["valid"].reshape(-1)
    if not valid.size:
        raise ValueError("Action training requires a nonempty (T, B) rollout.")
    raw_advantage = (
        record["raw_advantage"] if "raw_advantage" in record else record["target"] - record["value"]
    )
    magnitude = jnp.abs(raw_advantage).reshape(-1)
    valid_count = int(jax.device_get(jnp.sum(valid)))
    above = int(jax.device_get(jnp.sum(valid & ~(magnitude < min_advantage))))
    kept = min(math.ceil(fraction * valid_count), above)
    # Limit the number of distinct JIT shapes as the count changes between rollouts.
    minibatches = max(1, math.ceil(kept / minibatch_size))
    capacity = (1 << (minibatches - 1).bit_length()) * minibatch_size
    priority = jnp.where(valid, jnp.where(jnp.isfinite(magnitude), magnitude, jnp.inf), -jnp.inf)
    _, selected = jax.lax.top_k(priority, min(capacity, valid.size))
    real = jnp.arange(capacity) < kept
    indices = jnp.pad(selected, (0, capacity - selected.size))
    indices = jnp.where(real, indices, selected[0])
    keep = (
        "history", "actions", "masks", "log_prob", "value",
        "valid", "value_valid", "episode_start", "advantage", "target",
    )
    observation_key = "observation_state" if "observation_state" in record else "observation"
    selected_record = {name: record[name] for name in (*keep, observation_key)}
    selected_record = jax.tree.map(
        lambda value: value.reshape((valid.size, *value.shape[2:]))[indices][None],
        selected_record,
    )
    for name in ("valid", "value_valid", "episode_start"):
        selected_record[name] &= real[None, :]
    return _prepare_action_sequences(
        selected_record, 1, minibatch_size, keep_history=keep_history,
    )
##

def _prepare_deployment_games(
    record: Trajectory,
    minibatch_games: int,
) -> tuple[Trajectory | None, int]:
    """Pad host-compacted games (game, placement, ...) to whole minibatches."""
    count = int(record["games"])
    if count == 0:
        return None, 0
    extra = (-count) % minibatch_games
    indices = np.concatenate((np.arange(count), np.zeros(extra, dtype=np.int64)))

    ##

    def gather(value: Any) -> jax.Array:
        return jnp.asarray(np.asarray(value)[indices])

    ##

    return jax.tree.map(jax.lax.stop_gradient, {
        "trajectory": jax.tree.map(gather, record["trajectory"]),
        "advantage": gather(record["advantage"]),
        "target": gather(record["target"]),
        "valid": jnp.arange(count + extra) < count,
    }), count
##

def _categorical_entropy(logits: tuple[jax.Array, ...]) -> jax.Array:
    """Sum conditional head entropies without computing 0 * -inf."""
    entropy = jnp.zeros(logits[0].shape[:-1], dtype=jnp.float32)
    for head in logits:
        log_prob = jax.nn.log_softmax(head, axis=-1)
        safe_log_prob = jnp.where(jnp.isfinite(log_prob), log_prob, 0.0)
        entropy -= jnp.sum(jnp.exp(log_prob) * safe_log_prob, axis=-1)
    return entropy
##

def _uniform_kl(logits: tuple[jax.Array, ...]) -> jax.Array:
    """KL(pi || uniform over the legal options), summed over the conditional heads.

    Per head this is log(number of legal options) - entropy, so its gradient is
    an entropy bonus; the magnet is "pick each choice uniformly among the legal
    ones", as Ataraxos' uniform magnet picks a piece and then a move uniformly.
    """
    total = jnp.zeros(logits[0].shape[:-1], dtype=jnp.float32)
    for head in logits:
        log_prob = jax.nn.log_softmax(head, axis=-1)
        legal = jnp.isfinite(log_prob)
        safe_log_prob = jnp.where(legal, log_prob, 0.0)
        count = jnp.maximum(jnp.sum(legal, axis=-1), 1).astype(jnp.float32)
        total += jnp.sum(jnp.exp(log_prob) * safe_log_prob, axis=-1) + jnp.log(count)
    return total
##

def _empty_update_stats() -> dict[str, jax.Array]:
    result = {name: jnp.array(0.0, dtype=jnp.float32) for name in (
        "policy_sum", "value_sum", "entropy_sum", "kl_sum", "clip_sum",
        "magnet_kl_sum", "data_kl_sum",
        "actor_count", "value_count", "grad_sum", "optimizer_steps",
    )}
    result["finite"] = jnp.array(True)
    result["kl_stopped"] = jnp.array(False)
    return result
##

def _finish_update_stats(stats: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    actors = jnp.maximum(stats["actor_count"], 1.0)
    values = jnp.maximum(stats["value_count"], 1.0)
    updates = jnp.maximum(stats["optimizer_steps"], 1.0)
    return {
        "policy_loss": stats["policy_sum"] / actors,
        "value_loss": stats["value_sum"] / values,
        "entropy": stats["entropy_sum"] / actors,
        "approx_kl": stats["kl_sum"] / actors,
        "clip_fraction": stats["clip_sum"] / actors,
        "magnet_kl": stats["magnet_kl_sum"] / actors,
        "data_kl": stats["data_kl_sum"] / actors,
        "grad_norm": stats["grad_sum"] / updates,
        "optimizer_steps": stats["optimizer_steps"].astype(jnp.int32),
        "finite": stats["finite"],
        "kl_stopped": stats["kl_stopped"],
    }
##

def _merge_update_stats(total: Mapping[str, jax.Array], stats: Mapping[str, jax.Array]) -> dict[str, jax.Array]:
    """Combine raw (unfinished) statistics from separate update calls."""
    return {
        name: (
            total[name] & value if name == "finite"
            else total[name] | value if name == "kl_stopped"
            else total[name] + value
        )
        for name, value in stats.items()
    }
##

_ACTION_FIELDS = (
    "history", "actions", "masks", "log_prob", "value",
    "valid", "value_valid", "episode_start", "advantage", "target",
)

def _action_subset(record: Trajectory, start: int | None = None, stop: int | None = None) -> Trajectory:
    """Select PPO fields (optionally a time slice) and move them to the device."""
    observation_key = "observation_state" if "observation_state" in record else "observation"
    names = (*_ACTION_FIELDS, observation_key)
    if "raw_advantage" in record:
        names += ("raw_advantage",)
    return jax.tree.map(
        lambda value: jnp.asarray(np.asarray(value)[start:stop]),
        {name: record[name] for name in names},
    )
##

def _tree_all_finite(tree: Any) -> jax.Array:
    result = jnp.array(True)
    for leaf in jax.tree.leaves(tree):
        result &= jnp.all(jnp.isfinite(leaf))
    return result
##

def _make_ppo_updater(
    settings: Mapping[str, Any],
    *,
    recurrent: bool,
    reconstruct_observation: Callable[..., Any] | None = None,
    compact_actions: bool = False,
    evaluate_deployment: Callable[..., Any] | None = None,
    target_kl: float | None = None,
    team: str,
) -> Callable[..., Any]:
    epochs = settings["epochs"] if recurrent else settings["deployment_epochs"]
    minibatch_size = settings["minibatch_sequences"] if recurrent else settings["deployment_minibatch_games"]
    clip = float(settings["clip_epsilon"])
    value_clip = settings["value_clip_epsilon"]
    value_coefficient = float(settings["value_coefficient"])
    entropy_coefficient = team_entropy_coefficients(settings["entropy_coefficient"])[team]
    data_kl_coefficient = team_entropy_coefficients(
        settings.get("data_kl_coefficient", 0.0), name="data_kl_coefficient",
    )[team]
    if not recurrent and evaluate_deployment is None:
        raise ValueError("Deployment updates require an evaluation function.")

    ##

    def loss(
        params: Any, state: TrainState, batch: Trajectory, magnet: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        candidate = state.replace(params=params)
        if recurrent:
            initial_history = jax.lax.stop_gradient(batch["initial_history"])
            time_batch = jax.tree.map(
                lambda value: jnp.swapaxes(value, 0, 1),
                {name: value for name, value in batch.items() if name != "initial_history"},
            )

            ##

            def evaluate_step(history, transition):
                history = _select_rows(
                    transition["episode_start"], jnp.zeros_like(history), history,
                )
                observation = transition["observation"]
                if reconstruct_observation is not None:
                    observation = reconstruct_observation(observation)
                logits, log_prob, value, next_history = candidate.apply_fn(
                    {"params": params}, observation, history,
                    transition["actions"], transition["masks"],
                    method="evaluate_actions", mutable=False,
                )
                next_history = _select_rows(transition["valid"], next_history, history)
                return next_history, (log_prob, value, _categorical_entropy(logits), _uniform_kl(logits))

            ##

            _, (log_prob, value, entropy, magnet_kl) = jax.lax.scan(evaluate_step, initial_history, time_batch)
            old_log_prob, old_value = time_batch["log_prob"], time_batch["value"]
            advantage, target = time_batch["advantage"], time_batch["target"]
            actor_mask, value_mask = time_batch["valid"], time_batch["value_valid"]
        else:
            trace = jax.tree.map(lambda value: jnp.swapaxes(value, 0, 1), batch["trajectory"])
            # The factory guard above guarantees this callback is present.
            evaluate = cast(Callable[..., Any], evaluate_deployment)
            logits, log_prob, value = evaluate(candidate, trace)
            entropy = _categorical_entropy(logits)
            magnet_kl = _uniform_kl(logits)
            old_log_prob, old_value = trace["log_prob"], trace["value"]
            advantage, target = batch["advantage"].T, batch["target"].T
            actor_mask = jnp.broadcast_to(batch["valid"][None, :], value.shape)
            value_mask = actor_mask
        log_ratio = log_prob - old_log_prob
        ratio = jnp.exp(log_ratio)
        surrogate = jnp.minimum(
            ratio * advantage, jnp.clip(ratio, 1.0 - clip, 1.0 + clip) * advantage,
        )
        policy_sum = -_masked_sum(surrogate, actor_mask)
        squared_error = jnp.square(value - target)
        if value_clip is not None:
            clipped_value = old_value + jnp.clip(value - old_value, -value_clip, value_clip)
            squared_error = jnp.maximum(squared_error, jnp.square(clipped_value - target))
        value_sum = 0.5 * _masked_sum(squared_error, value_mask)
        entropy_sum = _masked_sum(entropy, actor_mask)
        magnet_kl_sum = _masked_sum(magnet_kl, actor_mask)
        # Sampled KL(pi || pi_data): the recorded actions come from pi_data, so
        # E[r log r - (r - 1)] is that KL; each term is >= 0.
        data_kl_sum = _masked_sum(ratio * log_ratio - (ratio - 1.0), actor_mask)
        actors = jnp.sum(actor_mask, dtype=jnp.float32)
        values = jnp.sum(value_mask, dtype=jnp.float32)
        total = (
            policy_sum / jnp.maximum(actors, 1.0)
            + value_coefficient * value_sum / jnp.maximum(values, 1.0)
            - entropy_coefficient * entropy_sum / jnp.maximum(actors, 1.0)
            + magnet * magnet_kl_sum / jnp.maximum(actors, 1.0)
            + data_kl_coefficient * data_kl_sum / jnp.maximum(actors, 1.0)
        )
        stats = _empty_update_stats()
        stats.update({
            "policy_sum": policy_sum, "value_sum": value_sum,
            "entropy_sum": entropy_sum, "magnet_kl_sum": magnet_kl_sum, "data_kl_sum": data_kl_sum,
            "kl_sum": _masked_sum((ratio - 1.0) - log_ratio, actor_mask),
            "clip_sum": _masked_sum((jnp.abs(ratio - 1.0) > clip).astype(jnp.float32), actor_mask),
            "actor_count": actors, "value_count": values,
        })
        return total, stats

    ##

    @jax.jit
    def update(
        state: TrainState,
        dataset: Trajectory,
        rng: jax.Array,
        magnet: jax.Array | float = 0.0,
    ) -> tuple[TrainState, jax.Array, dict[str, jax.Array]]:
        """Return the updated state, RNG and RAW statistic sums (see _finish_update_stats)."""
        count = dataset["valid"].shape[0]
        if count % minibatch_size:
            raise ValueError("Prepared data must be padded to a whole number of minibatches.")

        ##

        def minibatch_step(carry, indices):
            current, total_stats = carry
            batch = jax.tree.map(lambda value: value[indices], dataset)
            has_data = (jnp.any(batch["value_valid"]) | jnp.any(batch["valid"])) if recurrent else jnp.any(batch["valid"])

            ##

            def take_step(current_state):
                (objective, stats), gradients = jax.value_and_grad(loss, has_aux=True)(
                    current_state.params, current_state, batch, jnp.asarray(magnet, dtype=jnp.float32),
                )
                candidate_state = current_state.apply_gradients(grads=gradients)
                gradient_norm = optax.global_norm(gradients)
                finite = jnp.isfinite(objective) & jnp.isfinite(gradient_norm) & _tree_all_finite(candidate_state.params)
                # Check the current minibatch before applying another gradient.
                # This stops remaining updates; it is not a hard bound on final KL.
                too_far = jnp.array(False)
                if target_kl is not None:
                    too_far = (stats["actor_count"] > 0) & (
                        stats["kl_sum"] / jnp.maximum(stats["actor_count"], 1.0) > target_kl
                    )
                apply_step = finite & ~too_far
                updated = jax.lax.cond(apply_step, lambda _: candidate_state, lambda _: current_state, None)
                stats["grad_sum"] = jnp.where(apply_step, gradient_norm, 0.0)
                stats["optimizer_steps"] = apply_step.astype(jnp.float32)
                stats["finite"] = finite
                stats["kl_stopped"] = too_far
                return updated, stats

            ##

            updated, stats = jax.lax.cond(
                has_data & ~total_stats["kl_stopped"],
                take_step, lambda current_state: (current_state, _empty_update_stats()), current,
            )
            total_stats = _merge_update_stats(total_stats, stats)
            return (updated, total_stats), None

        ##

        def epoch_step(carry, _):
            current, key, stats = carry
            key, shuffle_key = jax.random.split(key)
            indices = jax.random.permutation(shuffle_key, count)
            if compact_actions:
                # Put bucket padding at the end so whole empty minibatches skip the model.
                order = jnp.argsort(~dataset["valid"][indices, 0], stable=True)
                indices = indices[order]
            indices = indices.reshape(-1, minibatch_size)
            (current, stats), _ = jax.lax.scan(minibatch_step, (current, stats), indices)
            return (current, key, stats), None

        ##

        (updated, key, stats), _ = jax.lax.scan(
            epoch_step, (state, rng, _empty_update_stats()), None, length=epochs,
        )
        return updated, key, stats

    ##

    return update

############################################################################################################################
## Update factory
############################################################################################################################

@partial(jax.jit, static_argnames=("reconstruct_observation",))
def _action_probability_diagnostics(state, batch, reconstruct_observation=None):
    """Separate sampling/evaluation error from recurrent-history replay error."""
    names = ("observation", "history", "actions", "masks", "log_prob", "valid", "episode_start")
    transitions = jax.tree.map(
        lambda value: jnp.swapaxes(value, 0, 1),
        {name: batch[name] for name in names},
    )

    ##

    def step(history, transition):
        history = _select_rows(transition["episode_start"], jnp.zeros_like(history), history)
        observation = transition["observation"]
        if reconstruct_observation is not None:
            observation = reconstruct_observation(observation)
        _, direct_log_prob, _, _ = state.apply_fn(
            {"params": state.params}, observation, transition["history"],
            transition["actions"], transition["masks"], method="evaluate_actions", mutable=False,
        )
        _, replay_log_prob, _, next_history = state.apply_fn(
            {"params": state.params}, observation, history,
            transition["actions"], transition["masks"], method="evaluate_actions", mutable=False,
        )
        history_error = jnp.max(
            jnp.abs(history - transition["history"]), axis=tuple(range(1, history.ndim)), initial=0.0,
        )
        errors = jnp.stack((
            jnp.abs(direct_log_prob - transition["log_prob"]),
            jnp.abs(replay_log_prob - transition["log_prob"]),
            history_error,
        ), axis=-1)
        errors = jnp.where(jnp.isfinite(errors), errors, jnp.inf)
        errors = jnp.where(transition["valid"][:, None], errors, 0.0)
        next_history = _select_rows(transition["valid"], next_history, history)
        return next_history, jnp.max(errors, axis=0)

    ##

    _, errors = jax.lax.scan(step, batch["initial_history"], transitions)
    return jnp.max(errors, axis=0)

##

def make_update_agents(
    settings: Mapping[str, Any],
    infer_evaluate_dep_B: Callable[..., Any],
    infer_evaluate_dep_R: Callable[..., Any],
    *,
    teams: tuple[str, ...] = ("BLUE", "RED"),
    update_deployment: bool = True,
    verify_action_probabilities: bool = False,
    target_kl: float | None = None,
    observation_reconstructors: Mapping[str, Callable[..., Any]] | None = None,
    action_keep_fractions: Mapping[str, float] | None = None,
    action_min_advantages: Mapping[str, float] | None = None,
    time_chunk: int | None = None,
) -> Callable[[TrainStates, Trajectory, jax.Array], tuple[TrainStates, dict[str, Any], jax.Array]]:
    """Create pure training-state updates; return updated states, metrics, RNG.

    Recurrent chunks are shuffled as whole sequences. Their initial histories
    are rollout boundary states, with truncated BPTT inside each sequence.
    Empty deployment batches perform no optimizer or moment update.
    Restrict teams to train a response while keeping the opponent frozen.
    Optional target_kl stops further action minibatches when their estimated
    divergence exceeds the threshold; the default preserves normal training.
    Probability diagnostics compare recorded histories and recurrent replay
    separately. Small errors are reported as metrics, not assumed harmless.

    time_chunk (run config "optimization step length") streams the host-side
    rollout to the device in time slices of that many decisions. Each PPO epoch
    visits every slice once in a fresh random order; minibatches are shuffled
    within a slice. Advantages are normalized over the WHOLE rollout before
    slicing, so chunking changes memory use and minibatch composition only.
    """
    if time_chunk is not None:
        if type(time_chunk) is not int or time_chunk < 1:
            raise ValueError("time_chunk must be a positive integer or None.")
        if time_chunk % settings["sequence_length"]:
            raise ValueError("optimization step length must be a multiple of ppo sequence_length.")
    if not teams or len(set(teams)) != len(teams) or any(team not in ("BLUE", "RED") for team in teams):
        raise ValueError("teams must contain BLUE and/or RED, without duplicates.")
    if target_kl is not None:
        if isinstance(target_kl, bool) or not isinstance(target_kl, (int, float)):
            raise ValueError("target_kl must be None or a finite positive number.")
        if not math.isfinite(target_kl) or target_kl <= 0:
            raise ValueError("target_kl must be None or a finite positive number.")
    reconstructors = dict(observation_reconstructors or {})
    keep_fractions = dict(action_keep_fractions or {})
    min_advantages = dict(action_min_advantages or {})
    magnet_settings = {
        name: team_entropy_coefficients(settings.get(name, 0.0), name=name)
        for name in ("magnet_coefficient", "magnet_deploy_coefficient")
    }
    magnet_exponent = float(settings.get("magnet_exponent", 0.3))
    for fraction in keep_fractions.values():
        if isinstance(fraction, bool) or not isinstance(fraction, (float, int)) or not 0 < fraction <= 1:
            raise ValueError("Action keep fractions must be in (0, 1].")
    update_action = {
        team: _make_ppo_updater(
            settings, recurrent=True, target_kl=target_kl, team=team,
            reconstruct_observation=reconstructors.get(team),
            compact_actions=keep_fractions.get(team, 1.0) < 1.0,
        )
        for team in teams
    }
    # One-pass updater applied to each time slice when streaming chunks.
    update_action_slice = {
        team: _make_ppo_updater(
            {**settings, "epochs": 1}, recurrent=True, target_kl=target_kl, team=team,
            reconstruct_observation=reconstructors.get(team),
        )
        for team in teams
    } if time_chunk is not None else {}
    update_deploy_B = _make_ppo_updater(
        settings, recurrent=False, evaluate_deployment=infer_evaluate_dep_B, team="BLUE",
    )
    update_deploy_R = _make_ppo_updater(
        settings, recurrent=False, evaluate_deployment=infer_evaluate_dep_R, team="RED",
    )

    ##

    def update_agents(
        train_states: TrainStates,
        batch: Trajectory,
        rng_update: jax.Array,
        *,
        epoch: int | None = None,
    ) -> tuple[TrainStates, dict[str, Any], jax.Array]:
        """epoch: the training epoch, for annealing the magnet weights (None = no annealing)."""
        key = rng_update
        magnets = {
            team: magnet_weight(magnet_settings["magnet_coefficient"][team], magnet_exponent, epoch)
            for team in ("BLUE", "RED")
        }
        deploy_magnets = {
            team: magnet_weight(magnet_settings["magnet_deploy_coefficient"][team], magnet_exponent, epoch)
            for team in ("BLUE", "RED")
        }
        action_states: TeamStates = dict(train_states["action"])
        deployment_states: TeamStates = dict(train_states["deploy"])
        metrics: dict[str, Any] = {"action": {}, "deploy": {}}
        finite = jnp.array(True)
        for team in teams:
            record = batch["action"][team]
            fraction = keep_fractions.get(team, 1.0)
            horizon = int(np.shape(record["value"])[0])
            # Stream the rollout in time slices (see time_chunk) unless filtering or verifying.
            chunk = time_chunk if (
                time_chunk is not None and fraction == 1.0
                and not verify_action_probabilities and horizon > time_chunk
            ) else None
            if chunk is not None:
                if horizon % chunk:
                    raise ValueError("rollout steps must be a multiple of optimization step length.")
                raw = _empty_update_stats()
                actor_samples = value_samples = 0
                for epoch in range(settings["epochs"]):
                    key, order_key = jax.random.split(key)
                    order = np.asarray(jax.device_get(
                        jax.random.permutation(order_key, horizon // chunk)
                    ))
                    for index in order:
                        start = int(index) * chunk
                        dataset = _prepare_action_sequences(
                            _action_subset(record, start, start + chunk),
                            settings["sequence_length"], settings["minibatch_sequences"],
                        )
                        if epoch == 0:
                            actor_samples += int(jnp.sum(dataset["valid"]))
                            value_samples += int(jnp.sum(dataset["value_valid"]))
                        state = action_states[team]
                        state, key, stats = update_action_slice[team](state, dataset, key, magnets[team])
                        action_states[team] = state
                        raw = _merge_update_stats(raw, stats)
                        del dataset
                        if bool(jax.device_get(raw["kl_stopped"])):
                            break
                    if bool(jax.device_get(raw["kl_stopped"])):
                        break
                stats = {
                    **_finish_update_stats(raw),
                    "actor_samples": jnp.asarray(actor_samples, dtype=jnp.int32),
                    "value_samples": jnp.asarray(value_samples, dtype=jnp.int32),
                }
                stats["magnet_weight"] = jnp.asarray(magnets[team], dtype=jnp.float32)
                metrics["action"][team] = stats
                finite &= stats["finite"]
            else:
                if fraction < 1.0:
                    dataset = _prepare_filtered_actions(
                        _action_subset(record), fraction, settings["minibatch_sequences"],
                        keep_history=verify_action_probabilities, min_advantage=min_advantages.get(team, 0.0),
                    )
                else:
                    dataset = _prepare_action_sequences(
                        _action_subset(record), settings["sequence_length"], settings["minibatch_sequences"],
                        keep_history=verify_action_probabilities,
                    )
                ## Check the old policy before applying any gradient.
                probability_stats = {}
                if verify_action_probabilities:
                    maxima = np.zeros(3, dtype=np.float64)
                    size = settings["minibatch_sequences"]
                    for start in range(0, dataset["valid"].shape[0], size):
                        minibatch = jax.tree.map(lambda value: value[start:start + size], dataset)
                        errors = jax.device_get(_action_probability_diagnostics(
                            action_states[team], minibatch, reconstructors.get(team),
                        ))
                        maxima = np.maximum(maxima, np.asarray(errors, dtype=np.float64))
                    if not np.isfinite(maxima).all() or np.max(maxima[:2]) > 1e-2:
                        raise RuntimeError(
                            f"{team}: pre-update log-probability mismatch: "
                            f"recorded history={maxima[0]:.6g}, replayed history={maxima[1]:.6g}, "
                            f"history difference={maxima[2]:.6g}. No update was applied."
                        )
                    probability_stats = {
                        "pre_update_direct_error": jnp.asarray(maxima[0], dtype=jnp.float32),
                        "pre_update_replay_error": jnp.asarray(maxima[1], dtype=jnp.float32),
                        "pre_update_history_error": jnp.asarray(maxima[2], dtype=jnp.float32),
                    }
                state, key, raw = update_action[team](train_states["action"][team], dataset, key, magnets[team])
                stats = {
                    **_finish_update_stats(raw), **probability_stats,
                    "actor_samples": jnp.sum(dataset["valid"], dtype=jnp.int32),
                    "value_samples": jnp.sum(dataset["value_valid"], dtype=jnp.int32),
                    "magnet_weight": jnp.asarray(magnets[team], dtype=jnp.float32),
                }
                del dataset
                action_states[team] = state
                metrics["action"][team] = stats
                finite &= stats["finite"]
            ## Deployment update
            if update_deployment:
                deploy_dataset, game_count = _prepare_deployment_games(
                    batch["deployment"][team],
                    settings["deployment_minibatch_games"],
                )

                if deploy_dataset is None:
                    state = train_states["deploy"][team]
                    stats = _finish_update_stats(_empty_update_stats())
                else:
                    update = (
                        update_deploy_B
                        if team == "BLUE"
                        else update_deploy_R
                    )
                    state, key, stats = update(
                        train_states["deploy"][team],
                        deploy_dataset,
                        key,
                        deploy_magnets[team],
                    )
                    stats = _finish_update_stats(stats)

                deployment_states[team] = state
                metrics["deploy"][team] = {
                    **stats,
                    "magnet_weight": jnp.asarray(deploy_magnets[team], dtype=jnp.float32),
                    "games": jnp.array(game_count, dtype=jnp.int32),
                }
                finite &= stats["finite"]
        missing = [team for team in teams if team not in metrics["action"]]
        if missing:
            raise RuntimeError(f"No action-policy update was made for {missing}; trainer states were not replaced.")
        if not bool(jax.device_get(finite)):
            raise FloatingPointError("Non-finite PPO loss, gradient or parameter; trainer states were not replaced.")
        return {"action": action_states, "deploy": deployment_states}, metrics, key

    ##

    return update_agents

############################################################################################################################
