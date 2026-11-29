
############################################################################################################################
## Checkpoint best-response experiments
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

## Local

from source.project.training.rollout import make_collect_rollout
from source.project.methods.ppo_baseline.update import make_update_agents
from source.project.methods.ppo_baseline.rollout_adapter import make_ppo_rollout_callbacks

############################################################################################################################
## Helpers
############################################################################################################################

def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"best response/{name} must be a positive integer.")
    return value

##

def _win_metrics(outcomes: np.ndarray) -> dict[str, Any]:
    games = int(outcomes.size)
    wins = int(np.count_nonzero(outcomes > 0))
    rate = wins / games
    z = 1.959963984540054
    denominator = 1.0 + z * z / games
    center = (rate + z * z / (2 * games)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / denominator
    return {
        "games": games,
        "completed_games": games,
        "unfinished_games": 0,
        "wins": wins,
        "win_rate": rate,
        "win_rate_ci_low": max(0.0, center - radius),
        "win_rate_ci_high": min(1.0, center + radius),
    }

##

@jax.jit
def _parameter_change(old_params: Any, new_params: Any) -> jax.Array:
    differences = jax.tree.map(
        lambda old, new: jnp.sum(jnp.square(new.astype(jnp.float32) - old.astype(jnp.float32))),
        old_params,
        new_params,
    )
    return jnp.sqrt(sum(jax.tree.leaves(differences)))

############################################################################################################################
## Factory
############################################################################################################################

def make_test_best_response(trainer: Any) -> Callable[..., dict[str, Any]]:
    """Train an isolated action-policy response against a fixed opponent.

    Every update uses fresh complete games and exact terminal +/-1 targets.
    Both deployment policies and the opponent's entire TrainState are frozen.
    Validation selects a candidate, including the unchanged starting policy.
    A separate test seed measures the selected candidate only after selection.
    No main-training state, history, parameter or random stream is modified.
    """
    settings = dict(trainer.config.get("best response", {}))
    cycles = _positive_int(settings.get("epochs", 20), "epochs")
    training_games = _positive_int(
        settings.get("training games", trainer.config["batch size"]), "training games",
    )
    games = _positive_int(settings.get("evaluation games", 64), "evaluation games")
    test_games = _positive_int(settings.get("test games", games), "test games")
    chunk_steps = _positive_int(settings.get("evaluation chunk steps", 32), "evaluation chunk steps")
    max_steps = _positive_int(settings.get("evaluation max steps", 8192), "evaluation max steps")
    target_kl = float(settings.get("target KL", 0.02))
    # The full-history probability check needs each whole game on the GPU at once; without it,
    # updates stream in time slices like main training, so memory does not grow with game length.
    verify = settings.get("verify probabilities", False)
    if type(verify) is not bool:
        raise ValueError("best response/verify probabilities must be true or false.")
    sequence_length = _positive_int(trainer.config["ppo"]["sequence_length"], "ppo sequence_length")
    time_chunk = settings.get("optimization step length", trainer.config.get("optimization step length"))
    if time_chunk is None:
        time_chunk = sequence_length * max(1, 128 // sequence_length)
    time_chunk = _positive_int(time_chunk, "optimization step length")
    if not math.isfinite(target_kl) or target_kl <= 0:
        raise ValueError("best response/target KL must be finite and positive.")
    # Validation checkpoints (candidates for selection); the unchanged policy (cycle 0) and
    # the last cycle are always measured. Default: halfway and at the end.
    requested = settings.get("evaluation cycles", [cycles // 2, cycles])
    if not isinstance(requested, (list, tuple)) or not all(type(cycle) is int and 0 <= cycle <= cycles for cycle in requested):
        raise ValueError("best response/evaluation cycles must be a list of integers between 0 and epochs.")
    evaluation_cycles = {0, cycles, *requested}
    env = trainer.env
    reset = jax.jit(checkify.checkify(env.reset))
    seed = settings.get("seed", trainer.config["seed"])
    root_key = jax.random.fold_in(jax.random.PRNGKey(seed), 0x4252)

    ##

    def terminal_reward(new_game, old_game):
        blue_won, _ = env._terminal_status(new_game)
        ended = new_game.done & ~old_game.done
        return jnp.where(ended, jnp.where(blue_won, 1.0, -1.0), 0.0).astype(jnp.float32)

    ##

    def make_collector(top_p: float):
        callbacks = make_ppo_rollout_callbacks(
            env, trainer.get_obs_B, trainer.get_obs_R, top_p=top_p,
        )
        return make_collect_rollout(
            env=env,
            infer_sample_act_B=callbacks["infer_sample_act_B"],
            infer_sample_act_R=callbacks["infer_sample_act_R"],
            infer_sample_dep_B=trainer.infer_sample_dep_B,
            infer_sample_dep_R=trainer.infer_sample_dep_R,
            get_reward=terminal_reward,
            gamma=1.0,
        )

    ##

    collect_training = make_collector(1.0)
    evaluation_top_p = trainer.config.get("evaluation", {}).get("top p", 1.0)
    collect_evaluation = make_collector(evaluation_top_p)
    response_ppo = {
        **trainer.config["ppo"],
        "epochs": 1,
        "entropy_coefficient": 0.0,
        # A best response is unregularized, also for Ataraxos agents.
        "data_kl_coefficient": 0.0,
        "magnet_coefficient": 0.0,
        "magnet_deploy_coefficient": 0.0,
        "value_clip_epsilon": None,
    }
    update_response = {
        team: make_update_agents(
            response_ppo,
            trainer.infer_evaluate_dep_B,
            trainer.infer_evaluate_dep_R,
            teams=(team,),
            update_deployment=False,
            verify_action_probabilities=verify,
            time_chunk=None if verify else time_chunk,
            target_kl=target_kl,
        )
        for team in ("BLUE", "RED")
    }

    ##

    def initialize(states, rng, batch_size):
        rng_env, rng_infer = jax.random.split(rng)
        sea, trace_B, rng_infer = trainer.infer_sample_dep_B(
            states["deploy"]["BLUE"], rng_infer, batch_size,
        )
        eva, trace_R, rng_infer = trainer.infer_sample_dep_R(
            states["deploy"]["RED"], rng_infer, batch_size,
        )
        error, game = reset(sea, eva)
        error.throw()
        if bool(jax.device_get(jnp.any(game.done))):
            raise ValueError("A best-response deployment starts in a terminal state.")
        return {
            "gamestate": game,
            "history_B": jnp.asarray(trainer.get_dummy_hist_B(batch_size), dtype=jnp.float32),
            "history_R": jnp.asarray(trainer.get_dummy_hist_R(batch_size), dtype=jnp.float32),
            "rng_env": rng_env,
            "rng_infer": rng_infer,
            "episode_start": jnp.ones((batch_size,), dtype=jnp.bool_),
            "episode_id": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_length": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discounted_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discount": jnp.ones((batch_size,), dtype=jnp.float32),
            "deployment_B": trace_B,
            "deployment_R": trace_R,
        }

    ##

    def collect_games(states, rng, batch_size, team, *, retain_actions):
        """Keep exactly the first complete game per slot; later resets are ignored.

        Only the responding side's training records are retained, on the CPU.
        Collection uses small chunks, not a full-game scan allocation.
        An unfinished game is an error, never an implicit loss or excluded game.
        """
        collect = collect_training if retain_actions else collect_evaluation
        carry = initialize(states, rng, batch_size)
        completed = np.zeros(batch_size, dtype=np.bool_)
        outcomes = np.zeros(batch_size, dtype=np.float32)
        records = []
        steps = 0
        training_fields = (
            "observation", "history", "actions", "masks", "log_prob", "value",
            "valid", "value_valid", "episode_start",
        )
        while not completed.all() and steps < max_steps:
            count = min(chunk_steps, max_steps - steps)
            error, result = collect(states["action"], states["deploy"], carry, num_steps=count)
            error.throw()
            carry, trajectories, _ = result
            record = trajectories["action"][team]
            names = (*training_fields, "episode_id", "done", "objective_reward") if retain_actions else (
                "episode_id", "done", "objective_reward",
            )
            host = jax.device_get({name: record[name] for name in names})
            first_game = np.asarray(host["episode_id"]) == 0
            terminal = first_game & np.asarray(host["done"], dtype=np.bool_)
            ended = terminal.any(axis=0)
            rewards = np.asarray(host["objective_reward"], dtype=np.float32)
            outcome = np.sum(np.where(terminal, rewards, 0.0), axis=0)
            newly_completed = ended & ~completed
            outcomes[newly_completed] = outcome[newly_completed]
            completed |= ended
            if retain_actions:
                selected = {name: host[name] for name in training_fields}
                selected["valid"] = np.asarray(selected["valid"], dtype=np.bool_) & first_game
                selected["value_valid"] = np.asarray(selected["value_valid"], dtype=np.bool_) & first_game
                records.append(selected)
            steps += count
        if not completed.all():
            raise RuntimeError(
                f"{team}: {int((~completed).sum())} games did not finish within {max_steps} decisions. "
                "Increase best response/evaluation max steps; no update was made from incomplete games."
            )
        if not np.all(np.isclose(np.abs(outcomes), 1.0)):
            raise RuntimeError("Completed response games must have terminal rewards +1 or -1.")
        if not retain_actions:
            return outcomes, None
        combined = jax.tree.map(lambda *parts: np.concatenate(parts, axis=0), *records)
        return outcomes, combined

    ##

    def make_training_batch(record, outcomes, team):
        """Monte Carlo outcome minus the recorded baseline; no critic bootstrap."""
        valid = np.asarray(record["valid"], dtype=np.bool_)
        target = np.broadcast_to(outcomes[None, :], record["value"].shape).copy()
        raw_advantage = target - np.asarray(record["value"], dtype=np.float32)
        advantage = np.where(valid, raw_advantage, 0.0)
        if response_ppo["normalize_advantages"] and valid.any():
            samples = raw_advantage[valid]
            advantage = np.where(valid, (raw_advantage - samples.mean()) / (samples.std() + 1e-8), 0.0)
        result = {
            **record,
            "raw_advantage": raw_advantage,
            "advantage": advantage.astype(np.float32),
            "target": np.where(record["value_valid"], target, 0.0).astype(np.float32),
        }
        if not verify:
            # Pad time to whole slices (one compiled slice shape for any game length). Padding
            # repeats the last frame so masks stay legal, and has no actor or critic loss.
            pad = (-valid.shape[0]) % time_chunk
            if pad:
                # Fields may be nested (observation dicts, per-head masks): pad every leaf.
                result = jax.tree.map(
                    lambda value: np.pad(
                        np.asarray(value), ((0, pad),) + ((0, 0),) * (np.ndim(value) - 1), mode="edge",
                    ),
                    result,
                )
                for name in ("valid", "value_valid"):
                    result[name][-pad:] = False
        # Host arrays: the update moves one time slice at a time to the device.
        return {"action": {team: result}}

    ##

    def evaluate(states, rng, team, number_games):
        outcomes, _ = collect_games(states, rng, number_games, team, retain_actions=False)
        return _win_metrics(outcomes)

    ##

    def check_frozen(states, snapshot, team):
        opponent = "RED" if team == "BLUE" else "BLUE"
        if states["action"][opponent] is not snapshot["action"][opponent]:
            raise RuntimeError(f"{opponent}'s action TrainState changed during the {team} response.")
        for side in ("BLUE", "RED"):
            if states["deploy"][side] is not snapshot["deploy"][side]:
                raise RuntimeError(f"{side}'s deployment TrainState changed during the {team} response.")

    ##

    def test_best_response(*, epoch: int) -> dict[str, Any]:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer.")
        snapshot = {
            "action": dict(trainer.train_states_action),
            "deploy": dict(trainer.train_states_deploy),
        }
        team_keys = jax.random.split(jax.random.fold_in(root_key, epoch), 2)
        metrics: dict[str, Any] = {}
        for team, team_key in zip(("BLUE", "RED"), team_keys):
            validation_rng, test_rng, training_rng, update_rng = jax.random.split(team_key, 4)
            print(
                f"Epoch {epoch}: testing {team} action response ({cycles} cycles, "
                f"{training_games} complete training games per cycle)", flush=True,
            )
            before_validation = evaluate(snapshot, validation_rng, team, games)
            learning_curve = {"0": before_validation}
            update_curve = {}
            states = {name: dict(values) for name, values in snapshot.items()}
            action_state = states["action"][team]
            states["action"][team] = action_state.replace(opt_state=action_state.tx.init(action_state.params))
            best_states = snapshot
            best_cycle = 0
            best_wins = before_validation["wins"]
            print(
                f"{team} response | cycle 0 | validation win rate={before_validation['win_rate']:.1%}",
                flush=True,
            )
            for cycle in range(1, cycles + 1):
                training_rng, game_rng = jax.random.split(training_rng)
                outcomes, record = collect_games(states, game_rng, training_games, team, retain_actions=True)
                if record is None:
                    raise RuntimeError("Response collection returned no action records.")
                batch = make_training_batch(record, outcomes, team)
                previous = states["action"][team]
                states, update_metrics, update_rng = update_response[team](states, batch, update_rng)
                check_frozen(states, snapshot, team)
                stats = dict(jax.device_get(update_metrics["action"][team]))
                change = float(jax.device_get(_parameter_change(previous.params, states["action"][team].params)))
                if not math.isfinite(change):
                    raise FloatingPointError("Nonfinite response parameter change.")
                stats["parameter_change_l2"] = change
                stats["training_win_rate"] = float(np.mean(outcomes > 0))
                update_curve[str(cycle)] = stats
                if int(stats["optimizer_steps"]) > 0 and change == 0.0:
                    raise RuntimeError(f"{team}: optimizer steps were recorded but parameters did not change.")
                if cycle in evaluation_cycles:
                    measured = evaluate(states, validation_rng, team, games)
                    learning_curve[str(cycle)] = measured
                    if measured["wins"] > best_wins:
                        best_wins = measured["wins"]
                        best_states = {name: dict(values) for name, values in states.items()}
                        best_cycle = cycle
                    print(
                        f"{team} response | cycle {cycle} | validation win rate={measured['win_rate']:.1%} | "
                        f"change={measured['win_rate'] - before_validation['win_rate']:+.1%}\n"
                        f"  response update | KL={float(stats['approx_kl']):.4g} | "
                        f"clip={float(stats['clip_fraction']):.4g} | "
                        f"entropy={float(stats['entropy']):.4g} | "
                        f"steps={int(stats['optimizer_steps'])} | "
                        f"KL stop={bool(stats['kl_stopped'])} | parameter change={change:.4g}"
                        + (
                            f"\n  probability check | recorded history={float(stats['pre_update_direct_error']):.3g} | "
                            f"replayed history={float(stats['pre_update_replay_error']):.3g} | "
                            f"history difference={float(stats['pre_update_history_error']):.3g}"
                            if verify else ""
                        ),
                        flush=True,
                    )
                del batch, record
            before_test = evaluate(snapshot, test_rng, team, test_games)
            after_test = before_test if best_cycle == 0 else evaluate(best_states, test_rng, team, test_games)
            improvement = after_test["win_rate"] - before_test["win_rate"]
            metrics[team] = {
                "training_cycles": cycles,
                "training_games": cycles * training_games,
                "selected_cycle": best_cycle,
                "before": before_test,
                "after": after_test,
                "win_rate_improvement": improvement,
                "validation_before": before_validation,
                "validation_selected": learning_curve[str(best_cycle)],
                "learning_curve": learning_curve,
                "updates": update_curve,
            }
        return metrics

    ##

    return test_best_response

############################################################################################################################
