
############################################################################################################################
## Training loop
############################################################################################################################

############################################################################################################################
## Imports
#

import jax
from typing import Any
import yaml
import jax.numpy as jnp
import optax
from pathlib import Path
from flax.training.train_state import TrainState
import orbax.checkpoint as ocp

## Local

from source.project.environment.merlin import Merlin_Env
from source.project.methods.ppo_baseline.policies.deployment import create_deployment_policy
from source.project.methods.ppo_baseline.policies.action import create_action_policy
from source.project.methods.ppo_baseline.policies.infer_deploy import make_sample_sea_dep, make_sample_eva_dep
from source.project.methods.ppo_baseline.input.observations import make_get_observations
from source.project.methods.ppo_baseline.input.history import make_get_dummy_history
from source.project.environment.rewards import make_get_reward
from source.project.methods.ppo_baseline.reward_heuristics import make_get_reward_heuristics

############################################################################################################################
## Initialize
#

def team_optimizer_config(config: dict[str, Any], team: str) -> dict[str, Any]:
    """Resolve a per-team learning_rate: a number, or a {BLUE: .., RED: ..} mapping."""
    rate = config["learning_rate"]
    if isinstance(rate, dict):
        if set(rate) != {"BLUE", "RED"}:
            raise ValueError("learning_rate must be a number or a BLUE/RED mapping.")
        rate = rate[team]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not rate > 0:
        raise ValueError(f"learning_rate for {team} must be a positive number.")
    return {**config, "learning_rate": float(rate)}

##

def create_environment(*, config_dir: Path | None = None) -> Merlin_Env:
    """Construct the environment and initialize its static rule data."""

    env = Merlin_Env()
    if config_dir is None:
        env.setup()
    else:
        env.setup(config_dir=config_dir)

    return env

##

def setup_agents(
    env, 
    agents_config, 
    checkpoint_path,
    rng_env,
    config_dir: Path | None = None,
    *,
    build_reward_heuristics: bool = True,
):
    """."""
        
    ## Read
    if config_dir is None:
        config_dir = Path(__file__).resolve().parent / "configs"    
    
    with (config_dir / "opt_deploy.yml").open("r") as file:
        config_opt_deploy_B = yaml.safe_load(file)
    with (config_dir / "opt_deploy.yml").open("r") as file:
        config_opt_deploy_R = yaml.safe_load(file)
    with (config_dir / "params_deploy.yml").open("r") as file:
        config_deploy_B = yaml.safe_load(file)
    with (config_dir / "params_deploy.yml").open("r") as file:
        config_deploy_R = yaml.safe_load(file)
    with (config_dir / "opt_action.yml").open("r") as file:
        config_opt_action_B = team_optimizer_config(yaml.safe_load(file), "BLUE")
    with (config_dir / "opt_action.yml").open("r") as file:
        config_opt_action_R = team_optimizer_config(yaml.safe_load(file), "RED")
    with (config_dir / "params_action.yml").open("r") as file:
        config_action_B = yaml.safe_load(file)
    with (config_dir / "params_action.yml").open("r") as file:
        config_action_R = yaml.safe_load(file)
    
    ## Make 
    get_obs_B = make_get_observations(
        env,
        "BLUE",
        full_info=agents_config["BLUE full info"],
    )

    get_obs_R = make_get_observations(
        env,
        "RED",
        full_info=agents_config["RED full info"],
    )
    get_dummy_hist_B = make_get_dummy_history(
        config_action_B
    )   
    get_dummy_hist_R = make_get_dummy_history(
        config_action_R
    )  
    get_reward = make_get_reward(env)
    get_reward_heuristics = None
    initialize_heuristic_state = None

    if build_reward_heuristics:
        with (config_dir / "reward_heuristics.yml").open(encoding="utf-8") as file:
            config_reward_heuristics = yaml.safe_load(file)

        get_reward_heuristics, initialize_heuristic_state = make_get_reward_heuristics(
            env,
            config_reward_heuristics,
            blue_full_info=agents_config["BLUE full info"],
            red_full_info=agents_config["RED full info"],
        )
    
    ## RNG
    rng_env, rng_deploy_B, rng_deploy_R, rng_action_B, rng_action_R = jax.random.split(rng_env, 5)   

    ## Deployment init: BLUE.
    # 
    deployment_sizes_B = (
        len(env.sea["starting rows"]),
        env.game_setting["board size"][0],
        env.N_fr + env.N_wa,
    )
    # Deployment policy
    policy_deploy_B = create_deployment_policy(
        config_deploy_B,
        deployment_sizes=deployment_sizes_B,
    )
    # Construct BLUE policy from config.
    opt_deploy_B = optax.chain(
        optax.clip_by_global_norm(config_opt_deploy_B["max_grad_norm"]),
        optax.adam(
            learning_rate=config_opt_deploy_B["learning_rate"],
            eps=config_opt_deploy_B["adam_eps"],
        ),
    ) # Construct Optax optimizer.
    # 

    ## Initial deployment input
    num_units_B = env.N_fr + env.N_wa + env.N_mv + env.N_me + env.N_wi

    dummy_placement_B = {
        "choices": jnp.full(
            (1, num_units_B, len(deployment_sizes_B)),
            -1,
            dtype=jnp.int32,
        ),
        "placed": jnp.zeros(
            (1, num_units_B),
            dtype=jnp.bool_,
        ),
        "current_unit": jnp.zeros((1,), dtype=jnp.int32),
    }

    ## Init deployment
    variables_deploy_B = policy_deploy_B.init(
        rng_deploy_B,
        dummy_placement_B
    )

    state_deploy_B = TrainState.create(
        apply_fn=policy_deploy_B.apply,
        params=variables_deploy_B["params"],
        tx=opt_deploy_B,
    )

    ## Deployment init: RED
    deployment_sizes_R = (
        env.game_setting["board size"][1],  # All rows
        env.game_setting["board size"][0],  # All columns
    )

    policy_deploy_R = create_deployment_policy(
        config_deploy_R,
        deployment_sizes=deployment_sizes_R,
    )

    opt_deploy_R = optax.chain(
        optax.clip_by_global_norm(config_opt_deploy_R["max_grad_norm"]),
        optax.adam(
            learning_rate=config_opt_deploy_R["learning_rate"],
            eps=config_opt_deploy_R["adam_eps"],
        ),
    )

    ## Initial deployment input
    num_units_R = env.N_ki + env.N_ak + env.N_no

    dummy_placement_R = {
        "choices": jnp.full(
            (1, num_units_R, len(deployment_sizes_R)),
            -1,
            dtype=jnp.int32,
        ),
        "placed": jnp.zeros(
            (1, num_units_R),
            dtype=jnp.bool_,
        ),
        "current_unit": jnp.zeros((1,), dtype=jnp.int32),
    }

    ## Initialize deployment
    variables_deploy_R = policy_deploy_R.init(
        rng_deploy_R,
        dummy_placement_R,
    )

    state_deploy_R = TrainState.create(
        apply_fn=policy_deploy_R.apply,
        params=variables_deploy_R["params"],
        tx=opt_deploy_R,
    )

    ## Collect deployment training states
    train_states_deploy = {
        "BLUE": state_deploy_B,
        "RED": state_deploy_R,
    }

    ## Action sizes
    num_red_units = env.N_ki + env.N_ak + env.N_no
    num_blue_vessels = env.N_fr + env.N_wa + env.N_mv
    num_submarines = env.N_ki + env.N_ak

    # BLUE contact-target slots: frigate LFAS and two dips per Merlin.
    blue_contact_choices = (
        env.N_fr + 2 * env.N_me
    ) * num_red_units

    # RED weapon choices include offsets followed by reported contacts.
    red_contact_choices = (
        env.N_fr
        + 2 * num_submarines * num_blue_vessels
    )

    ## Primary action heads: group, unit, action, choice.
    action_sizes_B = env.get_action_mask_sizes_sea()
    action_sizes_R = env.get_action_mask_sizes_eva()

    ## Construct action policies from already loaded configs
    policy_action_B = create_action_policy(
        config_action_B,
        action_sizes=action_sizes_B,
        movement_sizes=env.get_movement_mask_sizes_sea(),
    )

    policy_action_R = create_action_policy(
        config_action_R,
        action_sizes=action_sizes_R,
        movement_sizes=env.get_movement_mask_sizes_eva(),
    )

    ## Construct optimizers
    ## BLUE action optimizer
    opt_action_B = optax.chain(
        optax.clip_by_global_norm(config_opt_action_B["max_grad_norm"]),
        optax.adamw(
            learning_rate=config_opt_action_B["learning_rate"],
            eps=config_opt_action_B["adam_eps"],
            weight_decay=float(config_opt_action_B.get("weight_decay", 0.0)),
        ),
    )

    ## RED action optimizer
    opt_action_R = optax.chain(
        optax.clip_by_global_norm(config_opt_action_R["max_grad_norm"]),
        optax.adamw(
            learning_rate=config_opt_action_R["learning_rate"],
            eps=config_opt_action_R["adam_eps"],
            weight_decay=float(config_opt_action_R.get("weight_decay", 0.0)),
        ),
    )

    ## Valid example game state
    infer_sample_dep_B, infer_evaluate_dep_B = make_sample_sea_dep(
        env, policy_deploy_B
    )
    infer_sample_dep_R, infer_evaluate_dep_R = make_sample_eva_dep(
        env, policy_deploy_R
    )

    ## Fresh sampling keys
    rng_env, rng_sample_B, rng_sample_R = jax.random.split(rng_env, 3)

    ## Sample complete deployments
    sampled_sea_dep, trajectory_dep_B, rng_sample_B = infer_sample_dep_B(
        state_deploy_B,
        rng_sample_B,
        batch_size=1,
    )

    sampled_eva_dep, trajectory_dep_R, rng_sample_R = infer_sample_dep_R(
        state_deploy_R,
        rng_sample_R,
        batch_size=1,
    )
    
    gamestate = env.reset(
        sampled_sea_dep,
        sampled_eva_dep
    )

    ## Example observations and recurrent histories
    dummy_obs_B = get_obs_B(gamestate)
    dummy_obs_R = get_obs_R(gamestate)

    dummy_history_B = get_dummy_hist_B(batch_size=1)
    dummy_history_R = get_dummy_hist_R(batch_size=1)

    ## Initialize action parameters
    variables_action_B = policy_action_B.init(
        rng_action_B,
        dummy_obs_B,
        dummy_history_B,
    )

    variables_action_R = policy_action_R.init(
        rng_action_R,
        dummy_obs_R,
        dummy_history_R,
    )

    ## Create action training states
    state_action_B = TrainState.create(
        apply_fn=policy_action_B.apply,
        params=variables_action_B["params"],
        tx=opt_action_B,
    )

    state_action_R = TrainState.create(
        apply_fn=policy_action_R.apply,
        params=variables_action_R["params"],
        tx=opt_action_R,
    )

    ## Collect action training states
    train_states_action = {
        "BLUE": state_action_B,
        "RED": state_action_R,
    }

    ## Restore saved values into initialized state structures
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()

        target = {
            "train_states_deploy": train_states_deploy,
            "train_states_action": train_states_action,
        }

        checkpointer = ocp.PyTreeCheckpointer()

        try:
            restored = checkpointer.restore(
                checkpoint_path,
                args=ocp.args.PyTreeRestore(item=target),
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
