
############################################################################################################################
## Ataraxos setup
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
import yaml
from flax.training.train_state import TrainState

## Local

from source.project.environment.merlin import Merlin_Env
from source.project.environment.rewards import make_get_reward
from source.project.methods.ppo_baseline.input.observations import make_get_observations
from source.project.methods.ppo_baseline.reward_heuristics import make_get_reward_heuristics
from source.project.methods.ppo_baseline.setup import team_optimizer_config

from .policies.action import create_action_policy
from .policies.deployment import DeploymentPolicy, create_deployment_policy
from .policies.infer_deploy import make_sample_eva_dep, make_sample_sea_dep

############################################################################################################################
## Load settings and initialize model state
#

def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a mapping.")
    return config

##

def _load_architecture(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = _load_config(path)
    transformer = config.pop("transformer", {})
    if not isinstance(transformer, dict):
        raise ValueError(f"The transformer settings in {path} must be a mapping.")
    return config, transformer

##

def _make_optimizer(config: Mapping[str, Any]) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(config["max_grad_norm"]),
        optax.adam(learning_rate=config["learning_rate"], eps=config["adam_eps"]),
    )

##

def _initialize_deployment(
    policy: DeploymentPolicy,
    num_units: int,
    rng: jax.Array,
    optimizer: optax.GradientTransformation,
) -> TrainState:
    dummy_placement = {
        "choices": jnp.full((1, num_units, len(policy.head_sizes)), -1, dtype=jnp.int32),
        "placed": jnp.zeros((1, num_units), dtype=jnp.bool_),
        "current_unit": jnp.zeros((1,), dtype=jnp.int32),
    }
    variables = policy.init(rng, dummy_placement)
    return TrainState.create(apply_fn=policy.apply, params=variables["params"], tx=optimizer)

##

def _make_get_dummy_history(example: jax.Array) -> Callable[[int], jax.Array]:
    history_shape = example.shape[1:]

    ##

    def get_dummy_history(batch_size: int) -> jax.Array:
        return jnp.zeros((batch_size, *history_shape), dtype=example.dtype)

    return get_dummy_history

############################################################################################################################
## Construct the environment and initialize both teams
#

def create_environment(*, config_dir: Path | None = None) -> Merlin_Env:
    env = Merlin_Env()
    if config_dir is None:
        env.setup()
    else:
        env.setup(config_dir=config_dir)
    return env

##

def setup_agents(
    env: Merlin_Env,
    agents_config: Mapping[str, Any],
    checkpoint_path: str | Path | None,
    rng_env: jax.Array,
    config_dir: Path | None = None,
    *,
    build_reward_heuristics: bool = True,
) -> dict[str, Any]:
    """Build the agent state and callbacks expected by PPOTrainer.

    config_dir: the ataraxos configs (default: this method's configs folder). A
    file missing there is read from the PPO baseline configs; for a run's saved
    snapshot (configs/methods/ataraxos) that is configs/methods/ppo_baseline.
    """

    ## Read method-specific policy and optimizer settings, with PPO defaults.
    method = Path(__file__).resolve().parent
    if config_dir is None:
        config_dir = method / "configs"
        baseline_config_dir = method.parent / "ppo_baseline" / "configs"
    else:
        config_dir = Path(config_dir)
        baseline_config_dir = config_dir.parent / "ppo_baseline"

    ##

    def config_path(name: str) -> Path:
        local = config_dir / name
        return local if local.exists() else baseline_config_dir / name

    config_action, action_transformer = _load_architecture(config_path("params_action.yml"))
    config_deploy, deploy_transformer = _load_architecture(config_path("params_deploy.yml"))
    config_opt_action = _load_config(config_path("opt_action.yml"))
    opt_action = {
        team: _make_optimizer(team_optimizer_config(config_opt_action, team)) for team in ("BLUE", "RED")
    }
    opt_deploy = _make_optimizer(_load_config(config_path("opt_deploy.yml")))

    ## Match the reward implementation and annealing config used by PPOTrainer.
    get_reward = make_get_reward(env)
    get_reward_heuristics = initialize_heuristic_state = None
    if build_reward_heuristics:
        get_reward_heuristics, initialize_heuristic_state = make_get_reward_heuristics(
            env, _load_config(config_path("reward_heuristics.yml")),
            blue_full_info=agents_config["BLUE full info"],
            red_full_info=agents_config["RED full info"],
        )

    get_obs_B = make_get_observations(env, "BLUE", full_info=agents_config["BLUE full info"])
    get_obs_R = make_get_observations(env, "RED", full_info=agents_config["RED full info"])

    rng_env, rng_deploy_B, rng_deploy_R, rng_action_B, rng_action_R, rng_sample_B, rng_sample_R = (
        jax.random.split(rng_env, 7)
    )

    ## Initialize deployment policies and their sampling and replay callbacks.
    width, height = env.game_setting["board size"]
    policy_deploy_B = create_deployment_policy(
        config_deploy,
        deployment_sizes=(len(env.sea["starting rows"]), width, max(1, env.N_fr + env.N_wa)),
        **deploy_transformer,
    )
    policy_deploy_R = create_deployment_policy(
        config_deploy,
        deployment_sizes=(height, width),
        **deploy_transformer,
    )
    state_deploy_B = _initialize_deployment(
        policy_deploy_B, env.N_fr + env.N_wa + env.N_mv + env.N_me + env.N_wi, rng_deploy_B, opt_deploy,
    )
    state_deploy_R = _initialize_deployment(
        policy_deploy_R, env.N_ki + env.N_ak + env.N_no, rng_deploy_R, opt_deploy,
    )
    train_states_deploy = {"BLUE": state_deploy_B, "RED": state_deploy_R}

    infer_sample_dep_B, infer_evaluate_dep_B = make_sample_sea_dep(env, policy_deploy_B)
    infer_sample_dep_R, infer_evaluate_dep_R = make_sample_eva_dep(env, policy_deploy_R)

    ## Use a valid starting game to obtain the actual input shapes.
    sampled_sea_dep, _, _ = infer_sample_dep_B(state_deploy_B, rng_sample_B, batch_size=1)
    sampled_eva_dep, _, _ = infer_sample_dep_R(state_deploy_R, rng_sample_R, batch_size=1)
    gamestate = env.reset(sampled_sea_dep, sampled_eva_dep)
    dummy_obs_B = get_obs_B(gamestate)
    dummy_obs_R = get_obs_R(gamestate)

    ## Initialize action policies with their own fixed-length history buffers.
    policy_action_B = create_action_policy(
        config_action,
        action_sizes=env.get_action_mask_sizes_sea(),
        movement_sizes=env.get_movement_mask_sizes_sea(),
        **action_transformer,
    )
    policy_action_R = create_action_policy(
        config_action,
        action_sizes=env.get_action_mask_sizes_eva(),
        movement_sizes=env.get_movement_mask_sizes_eva(),
        **action_transformer,
    )
    dummy_history_B = policy_action_B.initial_history(dummy_obs_B)
    dummy_history_R = policy_action_R.initial_history(dummy_obs_R)
    get_dummy_hist_B = _make_get_dummy_history(dummy_history_B)
    get_dummy_hist_R = _make_get_dummy_history(dummy_history_R)

    variables_action_B = policy_action_B.init(rng_action_B, dummy_obs_B, dummy_history_B)
    variables_action_R = policy_action_R.init(rng_action_R, dummy_obs_R, dummy_history_R)
    train_states_action = {
        "BLUE": TrainState.create(
            apply_fn=policy_action_B.apply, params=variables_action_B["params"], tx=opt_action["BLUE"],
        ),
        "RED": TrainState.create(
            apply_fn=policy_action_R.apply, params=variables_action_R["params"], tx=opt_action["RED"],
        ),
    }

    ## Restore into parameter and optimizer templates with the expected shapes.
    if checkpoint_path is not None:
        target = {
            "train_states_deploy": train_states_deploy,
            "train_states_action": train_states_action,
        }
        path = Path(checkpoint_path).expanduser().resolve()
        checkpointer = ocp.PyTreeCheckpointer()
        try:
            restored = checkpointer.restore(
                path,
                args=ocp.args.PyTreeRestore(item=target, partial_restore=True),
            )
        finally:
            checkpointer.close()
        train_states_deploy = restored["train_states_deploy"]
        train_states_action = restored["train_states_action"]

    return {
        "env": env,
        "config": agents_config,
        "rng": rng_env,
        "train_states_deploy": train_states_deploy,
        "train_states_action": train_states_action,
        "get_obs_B": get_obs_B,
        "get_obs_R": get_obs_R,
        "get_dummy_hist_B": get_dummy_hist_B,
        "get_dummy_hist_R": get_dummy_hist_R,
        "infer_sample_dep_B": infer_sample_dep_B,
        "infer_sample_dep_R": infer_sample_dep_R,
        "infer_evaluate_dep_B": infer_evaluate_dep_B,
        "infer_evaluate_dep_R": infer_evaluate_dep_R,
        "get_reward": get_reward,
        "get_reward_heuristics": get_reward_heuristics,
        "initialize_heuristic_state": initialize_heuristic_state,
    }

############################################################################################################################
