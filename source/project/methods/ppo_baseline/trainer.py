
############################################################################################################################
## PPO trainer
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
from functools import partial
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import yaml
from flax.training.train_state import TrainState
from jax.experimental import checkify

## Local

from source.project.environment.classes import Deployment_Searcher, Deployment_Evader, GameState
from source.project.environment.merlin import Merlin_Env
from source.project.training.rollout import make_collect_rollout
from source.project.methods.ppo_baseline.rollout_adapter import (
    make_ppo_rollout_callbacks,
    reconstruct_observation,
)
from source.project.methods.ppo_baseline.advantages import make_compute_advantages
from source.project.methods.ppo_baseline.update import make_update_agents


############################################################################################################################
## Contracts
############################################################################################################################

Actions = tuple[jax.Array, ...]
Trajectory = dict[str, Any]
RolloutState = dict[str, Any]
TeamStates = dict[str, TrainState]
TrainStates = dict[str, TeamStates]
ObservationFunction = Callable[[GameState], Mapping[str, jax.Array]]
RewardFunction = Callable[[GameState, GameState], Any]
HeuristicRewardFunction = Callable[
    [GameState, GameState, Mapping[str, Actions], Any],
    tuple[Mapping[str, Any], Any, Mapping[str, Any]],
]
SampleSeaDeployment = Callable[
    [TrainState, jax.Array, int], tuple[Deployment_Searcher, Trajectory, jax.Array]
]
SampleEvaDeployment = Callable[
    [TrainState, jax.Array, int], tuple[Deployment_Evader, Trajectory, jax.Array]
]


############################################################################################################################
## Trainer
############################################################################################################################

@dataclass(init=False)
class PPOTrainer:
    """Own setup, compiled rollout collection and the current training data."""

    env: Merlin_Env
    config: dict[str, Any]
    rng: jax.Array
    train_states_deploy: TeamStates
    train_states_action: TeamStates
    get_obs_B: ObservationFunction
    get_obs_R: ObservationFunction
    get_dummy_hist_B: Callable[[int], jax.Array]
    get_dummy_hist_R: Callable[[int], jax.Array]
    infer_sample_dep_B: SampleSeaDeployment
    infer_sample_dep_R: SampleEvaDeployment
    infer_evaluate_dep_B: Callable[..., Any]
    infer_evaluate_dep_R: Callable[..., Any]
    get_reward: RewardFunction
    get_reward_heuristics: HeuristicRewardFunction
    initialize_heuristic_state: Callable[[GameState], Any]
    heuristic_annealing: dict[str, Any]
    _collect: Callable[..., Any] = field(init=False, repr=False)
    _ppo_settings: dict[str, Any] = field(init=False, repr=False)
    _compute_advantages: Callable[[Trajectory], Trajectory] = field(init=False, repr=False)
    _update: Callable[..., Any] = field(init=False, repr=False)
    rollout_state: RolloutState | None = field(default=None, init=False)
    rollout: Trajectory | None = field(default=None, init=False)
    advantages: Any = field(default=None, init=False)

    ##

    def setup(self, setup_dict: Mapping[str, Any]) -> None:
        """Start a fresh rollout from the supplied current policy parameters.

        Initial deployments are sampled here, so setup_dict does not need a
        gamestate. To resume a rollout exactly, restore the complete returned
        rollout_state after setup, along with the matching training states.
        """
        self.env = setup_dict["env"]
        self.config = dict(setup_dict["config"])
        self.train_states_deploy = setup_dict["train_states_deploy"]
        self.train_states_action = setup_dict["train_states_action"]
        self.get_obs_B = setup_dict["get_obs_B"]
        self.get_obs_R = setup_dict["get_obs_R"]
        self.get_dummy_hist_B = setup_dict["get_dummy_hist_B"]
        self.get_dummy_hist_R = setup_dict["get_dummy_hist_R"]
        self.infer_sample_dep_B = setup_dict["infer_sample_dep_B"]
        self.infer_sample_dep_R = setup_dict["infer_sample_dep_R"]
        self.infer_evaluate_dep_B = setup_dict["infer_evaluate_dep_B"]
        self.infer_evaluate_dep_R = setup_dict["infer_evaluate_dep_R"]
        self.get_reward = setup_dict["get_reward"]
        self.get_reward_heuristics = setup_dict["get_reward_heuristics"]
        self.initialize_heuristic_state = setup_dict["initialize_heuristic_state"]
        self._setup_heuristic_annealing()

        ## Separate update, environment and policy/deployment RNG streams.
        setup_rng = setup_dict.get("rng", setup_dict.get("rng_env"))
        if setup_rng is None:
            raise ValueError("setup_dict must contain an unused 'rng' or 'rng_env' key.")
        self.rng, rng_env, rng_infer = jax.random.split(setup_rng, 3)
        batch_size = self.config["batch size"]
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch size must be a positive integer.")
        self.config.setdefault("gamma", 0.99)
        gamma = float(self.config["gamma"])
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between zero and one.")
        ataraxos_teams = tuple(
            team for team in ("BLUE", "RED") if self.config.get(f"{team} method") == "ataraxos"
        )
        self._setup_optimization(ataraxos_teams)
        sea, deployment_B, rng_infer = self.infer_sample_dep_B(
            self.train_states_deploy["BLUE"], rng_infer, batch_size,
        )
        eva, deployment_R, rng_infer = self.infer_sample_dep_R(
            self.train_states_deploy["RED"], rng_infer, batch_size,
        )
        error, gamestate = checkify.checkify(self.env.reset)(sea, eva)
        error.throw()
        if bool(jnp.any(gamestate.done)):
            raise ValueError("A sampled deployment starts in a terminal state.")
        history_B = jnp.asarray(self.get_dummy_hist_B(batch_size), dtype=jnp.float32)
        history_R = jnp.asarray(self.get_dummy_hist_R(batch_size), dtype=jnp.float32)
        if any(history.ndim < 2 or history.shape[0] != batch_size for history in (history_B, history_R)):
            raise ValueError("Dummy histories must be batch-first arrays with at least one history dimension.")

        ## Carry completed episodes until the next decision resets them.
        self.rollout_state = {
            "gamestate": gamestate,
            "history_B": history_B,
            "history_R": history_R,
            "heuristic_state": self.initialize_heuristic_state(gamestate),
            # One ordinary rollout collection per outer training epoch.
            "training_epochs_completed": jnp.asarray(0, dtype=jnp.int32),
            "rng_env": rng_env,
            "rng_infer": rng_infer,
            "episode_start": jnp.ones((batch_size,), dtype=jnp.bool_),
            "episode_id": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_length": jnp.zeros((batch_size,), dtype=jnp.int32),
            "episode_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discounted_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discounted_return_R": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_heuristic_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_heuristic_return_R": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_weighted_heuristic_return_B": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_weighted_heuristic_return_R": jnp.zeros((batch_size,), dtype=jnp.float32),
            "episode_discount": jnp.ones((batch_size,), dtype=jnp.float32),
            "deployment_B": deployment_B,
            "deployment_R": deployment_R,
        }
        ## Build actual action-inference callbacks, not observation callbacks.
        callbacks = make_ppo_rollout_callbacks(
            self.env, self.get_obs_B, self.get_obs_R, reconstruct_teams=ataraxos_teams,
        )
        self._collect = make_collect_rollout(
            env=self.env,
            infer_sample_act_B=callbacks["infer_sample_act_B"],
            infer_sample_act_R=callbacks["infer_sample_act_R"],
            infer_sample_dep_B=self.infer_sample_dep_B,
            infer_sample_dep_R=self.infer_sample_dep_R,
            get_reward=self.get_reward,
            get_reward_heuristics=self.get_reward_heuristics,
            initialize_heuristic_state=self.initialize_heuristic_state,
            gamma=gamma,
            bootstrap_B=callbacks["bootstrap_B"],
            bootstrap_R=callbacks["bootstrap_R"],
        )
        self.rollout = None
        self.advantages = None

    ##

    def collect_rollout(
        self,
        train_states: TrainStates | None = None,
        rollout_state: RolloutState | None = None,
        num_steps: int | None = None,
        rng_infer: jax.Array | None = None,
        *,
        commit: bool = True,
    ) -> tuple[RolloutState, Trajectory, dict[str, jax.Array]]:
        """Collect individual decisions, returning updated state/data/metrics.

        train_states has keys deploy/action, each containing BLUE/RED states.
        rng_infer is an optional compatibility override; its updated value is
        always returned inside rollout_state rather than as a fourth output.
        Set commit=False to measure a rollout without advancing training state.
        """
        if self.rollout_state is None:
            raise RuntimeError("Call setup() before collecting rollout data.")
        if train_states is None:
            train_states = {"deploy": self.train_states_deploy, "action": self.train_states_action}
        if rollout_state is None:
            rollout_state = self.rollout_state
        if num_steps is None:
            num_steps = self.config["rollout steps"]
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer.")
        if rng_infer is not None:
            rollout_state = {**rollout_state, "rng_infer": rng_infer}
        epoch = jnp.asarray(rollout_state["training_epochs_completed"], dtype=jnp.int32) + 1
        schedule = self.heuristic_annealing
        progress = jnp.clip(
            (epoch.astype(jnp.float32) - schedule["start epoch"])
            / (schedule["end epoch"] - schedule["start epoch"]),
            0.0, 1.0,
        )
        heuristic_weight = (
            schedule["initial weight"]
            + progress * (schedule["final weight"] - schedule["initial weight"])
        )
        error, result = self._collect(
            train_states["action"], train_states["deploy"], rollout_state,
            num_steps=num_steps,
            heuristic_weight=jnp.asarray(heuristic_weight, dtype=jnp.float32),
        )
        error.throw()
        next_state, trajectories, metrics = cast(
            tuple[RolloutState, Trajectory, dict[str, jax.Array]], result,
        )
        next_state = {**next_state, "training_epochs_completed": epoch}
        if commit:
            self.train_states_action = train_states["action"]
            self.train_states_deploy = train_states["deploy"]
            self.rollout_state = next_state
            self.rollout = trajectories
            self.advantages = None
        return next_state, trajectories, metrics

    ##

    def _setup_heuristic_annealing(self) -> None:
        """Read the method-owned schedule once, outside JAX tracing."""
        config_dir = Path(__file__).resolve().parent / "configs"
        with (config_dir / "reward_heuristics.yml").open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)
        if not isinstance(loaded, Mapping):
            raise ValueError("reward_heuristics.yml must contain a mapping.")
        schedule = loaded.get("annealing")
        if not isinstance(schedule, Mapping):
            raise ValueError("reward_heuristics.yml requires an 'annealing' mapping.")
        required = {"initial weight", "final weight", "start epoch", "end epoch"}
        if set(schedule) != required:
            raise ValueError(f"Annealing must contain exactly {sorted(required)}.")
        for name in ("start epoch", "end epoch"):
            if type(schedule[name]) is not int or schedule[name] < 1:
                raise ValueError(f"Annealing '{name}' must be a positive integer.")
        if schedule["end epoch"] <= schedule["start epoch"]:
            raise ValueError("Annealing end epoch must exceed start epoch.")
        for name in ("initial weight", "final weight"):
            value = schedule[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Annealing '{name}' must be finite and nonnegative.")
        if schedule["final weight"] > schedule["initial weight"]:
            raise ValueError("Annealing final weight cannot exceed initial weight.")
        self.heuristic_annealing = dict(schedule)

    ##

    def _setup_optimization(self, ataraxos_teams: tuple[str, ...] = ()) -> None:
        """Create advantage and update functions once during setup."""
        config_dir = Path(__file__).resolve().parent / "configs"
        with (config_dir / "ppo.yml").open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)
        if not isinstance(loaded, Mapping):
            raise ValueError("ppo.yml must contain a mapping.")
        overrides = self.config.get("ppo", {})
        if not isinstance(overrides, Mapping):
            raise ValueError("config['ppo'] must be a mapping.")
        settings = {**loaded, **overrides}
        required = {
            "gamma", "gae_lambda", "clip_epsilon", "value_clip_epsilon",
            "value_coefficient", "entropy_coefficient", "normalize_advantages",
            "epochs", "sequence_length", "minibatch_sequences",
            "deployment_epochs", "deployment_minibatch_games",
        }
        if set(settings) != required:
            raise ValueError(
                f"PPO keys: missing={sorted(required - set(settings))}, "
                f"unknown={sorted(set(settings) - required)}"
            )
        for name in ("epochs", "sequence_length", "minibatch_sequences", "deployment_epochs", "deployment_minibatch_games"):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in (
            "gamma", "gae_lambda", "clip_epsilon", "value_clip_epsilon",
            "value_coefficient", "entropy_coefficient",
        ):
            value = settings[name]
            if name == "value_clip_epsilon" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
            if name in ("gamma", "gae_lambda") and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one.")
            if value < 0 or (name in ("clip_epsilon", "value_clip_epsilon") and value == 0):
                raise ValueError(f"Invalid {name}.")
            settings[name] = float(value)
        if type(settings["normalize_advantages"]) is not bool:
            raise ValueError("normalize_advantages must be boolean.")
        self._ppo_settings = dict(settings)
        self.config["ppo"] = dict(self._ppo_settings)
        self._compute_advantages = make_compute_advantages(
            gamma=float(self.config["gamma"]),
            gae_lambda=float(self._ppo_settings["gae_lambda"]),
            normalize_advantages=bool(self._ppo_settings["normalize_advantages"]),
        )
        get_observations = {"BLUE": self.get_obs_B, "RED": self.get_obs_R}
        keep_fraction = self.config.get("ataraxos action keep fraction", 0.5)
        self._update = make_update_agents(
            self._ppo_settings, self.infer_evaluate_dep_B, self.infer_evaluate_dep_R,
            observation_reconstructors={
                team: partial(reconstruct_observation, get_observations[team])
                for team in ataraxos_teams
            },
            action_keep_fractions={team: keep_fraction for team in ataraxos_teams},
        )

    ##

    def compute_advantages(self, trajectories: Trajectory | None = None) -> Trajectory:
        """Build and store the PPO batch using advantages.py."""
        if not hasattr(self, "_compute_advantages"):
            raise RuntimeError("Call setup() before computing advantages.")
        if trajectories is None:
            trajectories = self.rollout
        if trajectories is None:
            raise RuntimeError("Collect a rollout or provide trajectories first.")
        self.advantages = self._compute_advantages(trajectories)
        return cast(Trajectory, self.advantages)

    ##

    def update_agents(
        self,
        train_states: TrainStates | None = None,
        batch: Trajectory | None = None,
        rng_update: jax.Array | None = None,
    ) -> tuple[TrainStates, dict[str, Any]]:
        """Run update.py, then commit the returned states and shuffle RNG."""
        if not hasattr(self, "_update"):
            raise RuntimeError("Call setup() before updating agents.")
        if batch is None:
            batch = self.advantages
        if batch is None:
            raise RuntimeError("Call compute_advantages() or provide its returned batch.")
        if train_states is None:
            train_states = {"action": self.train_states_action, "deploy": self.train_states_deploy}
        key = self.rng if rng_update is None else rng_update
        updated, metrics, key = self._update(train_states, batch, key)
        self.train_states_action = updated["action"]
        self.train_states_deploy = updated["deploy"]
        self.rng = key
        return updated, metrics

############################################################################################################################
