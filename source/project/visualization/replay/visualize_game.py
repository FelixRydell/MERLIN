############################################################################################################################
## Visualize Merlin games
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Mapping
from importlib import import_module
import math
from pathlib import Path
from typing import Any
import yaml

## Local
## Import only the shared renderer here; no policy or trainer imports.
from source.project.visualization.replay.animated_replay import make_create_animated_replay

############################################################################################################################
## Method-specific replay adapters
############################################################################################################################

REPLAY_MODULES = {
    "PPO": "source.project.methods.ppo_baseline.replay.replay",
}

############################################################################################################################
## Main function
############################################################################################################################

def visualize_game(vis_config: Mapping[str, Any]) -> list[Path]:
    """Select a replay adapter, collect fresh games and render MP4 files.

    No training configuration is required in vis_config. Each method's replay
    adapter owns policy construction and checkpoint loading. The shared
    renderer receives environment states and readable action labels.
    checkpoint path=None means the latest checkpoint for the selected method.
    """
    method = str(vis_config.get("method", "PPO")).upper()
    if method == "PPO_BASELINE":
        method = "PPO"
    if method not in REPLAY_MODULES:
        raise ValueError(f"Unknown replay method {method!r}; available: {tuple(REPLAY_MODULES)}")

    count = vis_config.get("num of animations", 1)
    max_steps = vis_config.get("max steps", 1440)
    if type(count) is not int or count < 1:
        raise ValueError("num of animations must be a positive integer.")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max steps must be a positive integer.")
    if vis_config.get("num of static plots", 0) != 0:
        raise NotImplementedError("The static replay renderer has not been implemented yet.")

    config_dir = Path(__file__).resolve().parent / "configs"

    with (config_dir / "animation.yml").open("r", encoding="utf-8") as file:
        spec = yaml.safe_load(file)
    
    if not isinstance(spec, Mapping):
        raise ValueError("animation spec must be a mapping.")
    animation_spec = dict(spec)
    if "time between frames" in animation_spec:
        seconds = float(animation_spec["time between frames"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("time between frames must be positive and finite.")
        animation_spec["fps"] = 1.0 / seconds
    else:
        fps = float(animation_spec.get("fps", 4))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps must be positive and finite.")
        animation_spec["fps"] = fps

    ## The adapter returns env, checkpoint_path, epoch and collect_games.
    adapter = import_module(REPLAY_MODULES[method])
    replay = adapter.make_replay(vis_config)
    checkpoint_path = Path(replay["checkpoint_path"]).resolve()
    epoch = int(replay["epoch"])
    seed = vis_config.get("seed", 123)
    output_folder = Path(vis_config.get(
        "output folder", checkpoint_path.parent / "replay",
    )).expanduser().resolve()
    output_folder.mkdir(parents=True, exist_ok=True)

    create_replay = make_create_animated_replay(
        env=replay["env"],
        anim_config=animation_spec,
        animation_folder=output_folder,
    )
    trajectories = replay["collect_games"](
        seed=seed,
        num_games=count,
        max_steps=max_steps,
    )

    ## The collector already recorded the actual terminal states.
    videos: list[Path] = []
    for index, trajectory in enumerate(trajectories, start=1):
        suffix = "_truncated" if trajectory["truncated"] else ""
        filename = f"epoch_{epoch}_seed_{seed}_game_{index:03d}{suffix}.mp4"
        create_replay(trajectory, filename=filename)
        output_path = output_folder / filename
        videos.append(output_path)
        print(f"Saved replay: {output_path} | decisions={trajectory['num_steps']}", flush=True)

    return videos

############################################################################################################################
