
############################################################################################################################
## Training loop
############################################################################################################################

############################################################################################################################
## Imports
##

import shutil
import time
from pathlib import Path

import jax
import yaml

from source.project.methods.ppo_baseline.trainer import PPOTrainer
from source.project.methods.ppo_baseline.best_response import make_test_best_response
from source.project.methods.ppo_baseline.evaluation import make_test_reference_agents, snapshot_agents
from source.project.training.checkpoints import create_run_folder, select_checkpoint, restore_checkpoint, save_checkpoint
from source.project.training.metrics import make_log_metrics

############################################################################################################################
## Select and combine team setups
##

def _method_setup(method):
    if method == "ataraxos":
        from source.project.methods.ataraxos.setup import create_environment, setup_agents
    else:
        from source.project.methods.ppo_baseline.setup import create_environment, setup_agents
    return create_environment, setup_agents

##

def _setup_match(agents_config, blue_method, red_method):
    create_environment, setup_blue = _method_setup(blue_method)
    env = create_environment()
    rng = jax.random.PRNGKey(agents_config["seed"])
    if blue_method == red_method:
        return setup_blue(env, agents_config, None, rng)

    ## Build both setups against one environment and keep each team's own policies and callbacks.
    _, setup_red = _method_setup(red_method)
    rng, blue_rng, red_rng = jax.random.split(rng, 3)
    blue = setup_blue(env, agents_config, None, blue_rng)
    red = setup_red(env, agents_config, None, red_rng)
    setup = dict(blue)
    for key in ("train_states_deploy", "train_states_action"):
        setup[key] = {"BLUE": blue[key]["BLUE"], "RED": red[key]["RED"]}
    for key in ("get_obs_R", "get_dummy_hist_R", "infer_sample_dep_R", "infer_evaluate_dep_R"):
        setup[key] = red[key]
    setup["rng"] = rng
    return setup

############################################################################################################################
## Train
##

def train(run_config: dict):
    """Train the selected BLUE and RED policies using the PPO trainer.

    Common run configuration comes from scripts/train_agents.py. Each method
    owns architecture/optimizer/algorithm YAML and inference. Shared logging
    and evaluation contain no PPO losses.
    Original initial parameters are restored from checkpoints, not regenerated.
    New checkpoints include initial_agents; older formats need migration.
    """
    ## Use full float32 multiplication precision for collection and updates.
    jax.config.update("jax_default_matmul_precision", "highest")
    run_config = dict(run_config)
    blue_method = run_config.get("BLUE method", "ppo_baseline")
    red_method = run_config.get("RED method", "ppo_baseline")
    supported = {"ppo_baseline", "ataraxos"}
    if blue_method not in supported or red_method not in supported:
        raise ValueError("Unknown method; expected ppo_baseline or ataraxos.")
    run_method = blue_method if blue_method == red_method else f"blue_{blue_method}__red_{red_method}"
    agents_config = run_config
    flags = agents_config["print dictionary"]
    print_interval = flags["interval"]
    save_interval = agents_config["checkpoint dictionary"]["interval"]
    tests = agents_config["test dictionary"]
    initial_interval = tests["against initial"]["interval"]
    prior_interval = tests["against prior"]["interval"]
    response_interval = tests["best response"]["interval"]
    for name, value in (("print interval", print_interval), ("checkpoint interval", save_interval)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    for name, value in (("against initial", initial_interval), ("against prior", prior_interval),
                        ("best response", response_interval)):
        if type(value) is not int or value < 0:
            raise ValueError(f"test dictionary/{name}/interval must be a nonnegative integer.")
    final_epoch = agents_config["epochs"]
    if type(final_epoch) is not int or final_epoch < 1:
        raise ValueError("epochs must be a positive integer.")
    # Resolve latest BEFORE creating this run and saving epoch zero.
    checkpoint_path = select_checkpoint(agents_config, method=run_method)
    checkpoint_folder = create_run_folder(run_method)

    ## Snapshot the effective run settings and configuration files before epoch zero.
    with (checkpoint_folder / "run_config.yml").open("x", encoding="utf-8") as file:
        yaml.safe_dump(agents_config, file, sort_keys=False)

    project_dir = Path(__file__).resolve().parents[1]
    config_snapshot = checkpoint_folder / "configs"
    shutil.copytree(project_dir / "environment" / "configs", config_snapshot / "environment")
    method_configs = project_dir / "methods"
    shutil.copytree(
        method_configs / "ppo_baseline" / "configs",
        config_snapshot / "methods" / "ppo_baseline",
    )
    ataraxos_configs = method_configs / "ataraxos" / "configs"
    if "ataraxos" in (blue_method, red_method) and ataraxos_configs.is_dir():
        shutil.copytree(
            ataraxos_configs,
            config_snapshot / "methods" / "ataraxos",
        )

    setup_dict = _setup_match(agents_config, blue_method, red_method)
    trainer = PPOTrainer()
    trainer.setup(setup_dict)
    initial_agents = snapshot_agents(trainer)
    start_epoch = 1
    if checkpoint_path is not None:
        checkpoint = restore_checkpoint(checkpoint_path, target={
            "epoch": 0,
            "train_states_deploy": trainer.train_states_deploy,
            "train_states_action": trainer.train_states_action,
            "rollout_state": trainer.rollout_state,
            "rng": trainer.rng,
            "initial_agents": initial_agents,
        })
        trainer.train_states_deploy = checkpoint["train_states_deploy"]
        trainer.train_states_action = checkpoint["train_states_action"]
        trainer.rollout_state = checkpoint["rollout_state"]
        trainer.rng = checkpoint["rng"]
        initial_agents = jax.device_get(checkpoint["initial_agents"])
        start_epoch = int(checkpoint["epoch"]) + 1
        ## Weight average saved next to the checkpoint (if any); else it starts from these weights.
        saved_average = Path(checkpoint_path).parent / "ema_agents.msgpack"
        if (agents_config.get("weight averaging") or {}).get("decay") is not None and saved_average.is_file():
            from flax import serialization
            trainer.ema_agents = jax.device_put(serialization.from_bytes(
                jax.device_get(trainer.current_agents()), saved_average.read_bytes(),
            ))
    prior_agents = snapshot_agents(trainer)
    prior_epoch = start_epoch - 1
    log_metrics = make_log_metrics(log_dir=checkpoint_folder, print_config=flags)
    enabled_references = initial_interval > 0 or prior_interval > 0
    test_references = make_test_reference_agents(trainer) if enabled_references else None
    test_response = make_test_best_response(trainer) if response_interval else None

    ##

    def save(epoch):
        path = save_checkpoint(
            epoch=epoch, checkpoint_folder=checkpoint_folder,
            train_states_deploy=trainer.train_states_deploy,
            train_states_action=trainer.train_states_action,
            rollout_state=trainer.rollout_state, rng=trainer.rng,
            initial_agents=initial_agents,
        )
        if getattr(trainer, "ema_agents", None) is not None:
            from flax import serialization
            (path.parent / "ema_agents.msgpack").write_bytes(serialization.to_bytes(jax.device_get(trainer.ema_agents)))
        return path

    ## Initial metrics: configured rollout length; no optimizer updates.
    if checkpoint_path is None:
        save(0)
        _, _, initial_metrics = trainer.collect_rollout(
            num_steps=agents_config["rollout steps"], commit=False,
        )
        reference_metrics = test_references(
            epoch=0, initial_agents=initial_agents, run_initial=initial_interval > 0,
            run_prior=False,
        ) if test_references is not None and initial_interval > 0 else {}
        log_metrics(epoch=0, rollout_metrics=initial_metrics, update_metrics={}, evaluation_metrics=reference_metrics)

    ## One ordinary collect/update cycle per epoch.
    for epoch in range(start_epoch, final_epoch + 1):
        start = time.perf_counter()
        _, trajectories, rollout_metrics = trainer.collect_rollout(
            num_steps=agents_config["rollout steps"],
        )
        if flags.get("rollout and training time", False):
            jax.block_until_ready(rollout_metrics)
        collected = time.perf_counter()
        batch = trainer.compute_advantages(trajectories=trajectories)
        _, update_metrics = trainer.update_agents(batch=batch)
        if flags.get("rollout and training time", False):
            jax.block_until_ready(update_metrics)
        updated = time.perf_counter()
        save_now = epoch % save_interval == 0 or epoch == final_epoch
        test_initial_now = initial_interval > 0 and epoch % initial_interval == 0
        test_prior_now = prior_interval > 0 and epoch % prior_interval == 0
        evaluation_metrics = {}
        evaluation_start = time.perf_counter()
        if test_references is not None and (test_initial_now or test_prior_now):
            evaluation_metrics = test_references(
                epoch=epoch, initial_agents=initial_agents, prior_agents=prior_agents,
                run_initial=test_initial_now, run_prior=test_prior_now,
                prior_epoch=prior_epoch,
            )
        references_finished = time.perf_counter()
        if test_response is not None and epoch % response_interval == 0:
            update_metrics["best_response"] = test_response(epoch=epoch)
        timing_metrics = {}
        if flags.get("rollout and training time", False):
            timing_metrics = {
                "rollout": collected - start,
                "advantages and update": updated - collected,
                "reference tests": references_finished - evaluation_start,
                "best response": time.perf_counter() - references_finished,
            }
        log_metrics(
            epoch=epoch, rollout_metrics=rollout_metrics, update_metrics=update_metrics,
            evaluation_metrics=evaluation_metrics, timing_metrics=timing_metrics,
        )
        if save_now:
            save(epoch)
            # Update reference ONLY after evaluation and successful save.
            prior_agents = snapshot_agents(trainer)
            prior_epoch = epoch
    ## Population search: hand the final agents to the cross-play evaluator.
    # Run config "weight averaging": {"evaluate": true} hands over the averaged weights instead.
    if agents_config.get("pbt snapshot"):
        from flax import serialization
        averaging = agents_config.get("weight averaging") or {}
        agents = snapshot_agents(trainer)
        if averaging.get("evaluate", False):
            if getattr(trainer, "ema_agents", None) is None:
                raise ValueError("weight averaging/evaluate needs weight averaging/decay.")
            agents = jax.device_get(trainer.ema_agents)
        Path(agents_config["pbt snapshot"]).write_bytes(serialization.to_bytes(agents))
    return {"deploy": trainer.train_states_deploy, "action": trainer.train_states_action}

############################################################################################################################
