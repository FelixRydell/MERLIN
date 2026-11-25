############################################################################################################################
## PPO baseline replay adapter
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import yaml
from flax import serialization
import jax

## Local

from source.project.methods.ppo_baseline.setup import create_environment, setup_agents
from source.project.training.checkpoints import select_checkpoint, restore_checkpoint
from source.project.methods.ppo_baseline.replay.collect_game import make_collect_game

############################################################################################################################
## Replay factory
############################################################################################################################

def make_replay(vis_config: Mapping[str, Any]) -> dict[str, Any]:
    """Restore PPO parameters for inference without training configuration.

    The existing setup code reads the policy/optimizer YAMLs internally; those
    architecture files and the scenario must match the saved parameters.
    Only model parameters are needed for replay. Training rollout state,
    optimizer moments and training RNGs are not resumed.
    """
    search = vis_config.get("test time search", {})
    if not isinstance(search, Mapping):
        raise ValueError("test time search must be a mapping.")
    if any(bool(value) for value in search.values()):
        raise NotImplementedError("PPO replay does not implement test time search.")
    if "probability cutoff" in vis_config:
        raise NotImplementedError("PPO replay currently samples the full masked distribution; omit probability cutoff.")

    requested = vis_config.get("checkpoint path")
    path = select_checkpoint({"checkpoint": "latest" if requested is None else requested})
    if path is None:
        raise ValueError("Visualization requires an existing checkpoint.")
    path = Path(path).expanduser().resolve()

    ## Read the checkpoint without a training-rollout template. Its stored batch
    # size is irrelevant because visualization starts fresh games and histories.
    checkpoint = restore_checkpoint(path, target=None)
        ## Load the configuration saved with this run.
    run_dir = path.parents[1]
    with (run_dir / "run_config.yml").open(encoding="utf-8") as file:
        runtime_config = yaml.safe_load(file)

    if not isinstance(runtime_config, dict):
        raise ValueError(f"Expected a mapping in {run_dir / 'run_config.yml'}")

    runtime_config["batch size"] = 1
    seed = int(vis_config.get("seed", 123))

    ## Build the environment and policy templates from the saved configs.
    env = create_environment(config_dir=run_dir / "configs" / "environment")
    setup = setup_agents(
        env,
        runtime_config,
        None,
        jax.random.PRNGKey(seed),
        config_dir=run_dir / "configs" / "methods" / "ppo_baseline",
        build_reward_heuristics=False,
    )

    ##

    def restore_parameters(template, saved, *, team: str, kind: str):
        raw_params = saved["params"] if isinstance(saved, Mapping) else saved.params
        expected = serialization.to_state_dict(template.params)

        def shapes(tree):
            return {
                jax.tree_util.keystr(key): tuple(value.shape)
                for key, value in jax.tree_util.tree_leaves_with_path(tree)
            }

        expected_shapes = shapes(expected)
        saved_shapes = shapes(raw_params)
        differences = [
            f"  {key}: saved={saved_shapes.get(key)}, current={expected_shapes.get(key)}"
            for key in sorted(expected_shapes.keys() | saved_shapes.keys())
            if saved_shapes.get(key) != expected_shapes.get(key)
        ]

        if differences:
            raise ValueError(
                f"{team} {kind} policy mismatch in {path}\n" + "\n".join(differences)
            )

        params = serialization.from_state_dict(template.params, raw_params)
        return template.replace(params=jax.device_put(params))
    
    ##

    train_states = {
        kind: {
            team: restore_parameters(
                setup[key][team], checkpoint[key][team], team=team, kind=kind
            )
            for team in ("BLUE", "RED")
        }
        for kind, key in (
            ("action", "train_states_action"),
            ("deploy", "train_states_deploy"),
        )
    }
    epoch = int(checkpoint["epoch"])
    del checkpoint
    collect_game = make_collect_game(
        env=env,
        get_obs_B=setup["get_obs_B"],
        get_obs_R=setup["get_obs_R"],
        get_dummy_hist_B=setup["get_dummy_hist_B"],
        get_dummy_hist_R=setup["get_dummy_hist_R"],
        infer_sample_dep_B=setup["infer_sample_dep_B"],
        infer_sample_dep_R=setup["infer_sample_dep_R"],
        top_p=vis_config.get("top p", 1.0),
    )

    ##

    def collect_games(*, seed: int, num_games: int, max_steps: int):
        trajectories, _ = collect_game(
            train_states=train_states,
            rng=jax.random.PRNGKey(seed),
            batch_size=num_games,
            max_steps=max_steps,
        )
        for trajectory in trajectories:
            labels: list[str] = []
            for index in range(trajectory["num_steps"]):
                team_id = int(trajectory["actions"]["team"][index, 0])
                team = "BLUE" if team_id == 0 else "RED"
                action = trajectory["actions"][team][index, 0]
                group, unit, action_id, choice = map(int, action[:4])
                if group == 4:
                    label = f"{team}: finish turn / move vessels"
                elif group == 3:
                    label = f"{team}: no-op"
                elif team == "RED" and group == 2:
                    label = "RED: communications broadcast"
                else:
                    if team == "BLUE":
                        unit_type = ("Frigate", "Merlin", "Wildcat")[group]
                        names = (("LFAS", "MTLS") if group == 0 else (
                            "AF/BF", "launch", "move", "dip", "loiter", "attack", "recover", "resupply",
                        ))
                    else:
                        unit_type = ("Kilo", "Akula")[group]
                        names = ("periscope", "active sonar", "torpedo", "snort" if group == 0 else "cruise missile")
                    label = f"{team}: {unit_type} {unit + 1} / {names[action_id]} / choice {choice}"
                labels.append(label)
            trajectory["action_labels"] = labels
        return trajectories

    ##

    return {
        "env": env,
        "checkpoint_path": path,
        "epoch": epoch,
        "collect_games": collect_games,
    }

############################################################################################################################
