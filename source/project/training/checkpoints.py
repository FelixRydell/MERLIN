
############################################################################################################################
## Checkpoints and run folders
############################################################################################################################

############################################################################################################################
## Imports
##

from datetime import datetime
from pathlib import Path
from typing import Any

import orbax.checkpoint as ocp

############################################################################################################################
## Run folders
##

def create_run_folder(method: str, root: str | Path = "runs") -> Path:
    now = datetime.now().astimezone()
    year, week, _ = now.isocalendar()
    weekdays = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
    parent = Path(root).expanduser().resolve() / method / f"y{year % 100:02}_w{week:02}" / f"{now.weekday():02}_{weekdays[now.weekday()]}"
    parent.mkdir(parents=True, exist_ok=True)
    index = 0
    while True:
        folder = parent / f"{index:03}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            index += 1

############################################################################################################################
## Save and restore
##

def save_checkpoint(
    *, epoch, checkpoint_folder, train_states_deploy, train_states_action,
    rollout_state, rng, initial_agents,
):
    """Preserve the original-run initial parameters in every resumable checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "train_states_deploy": train_states_deploy,
        "train_states_action": train_states_action,
        "rollout_state": rollout_state,
        "rng": rng,
        "initial_agents": initial_agents,
    }
    epoch_folder = Path(checkpoint_folder) / f"epoch_{epoch}"
    epoch_folder.mkdir(parents=True, exist_ok=True)
    path = (epoch_folder / "checkpoint").resolve()
    with ocp.PyTreeCheckpointer() as checkpointer:
        checkpointer.save(path, checkpoint, force=True)
    return path

##

def select_checkpoint(config, *, method: str = "ppo_baseline"):
    choice = config["checkpoint"]
    if choice == "fresh":
        return None
    if choice == "latest":
        candidates = [path for path in (Path("runs") / method).glob("*/*/*/epoch_*/checkpoint")
                      if path.is_dir() and path.parent.name.removeprefix("epoch_").isdigit()]
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found in runs/{method}.")
        path = max(candidates, key=lambda item: item.stat().st_mtime_ns)
    else:
        path = Path(choice).expanduser()
    path = path.resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return path

##

def restore_checkpoint(checkpoint_path, *, target: Any):
    """Restore the supplied template, including explicit target sharding."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    with ocp.PyTreeCheckpointer() as checkpointer:
        if target is None:
            return checkpointer.restore(path)
        restore_args = ocp.checkpoint_utils.construct_restore_args(target)
        return checkpointer.restore(path, args=ocp.args.PyTreeRestore(item=target, restore_args=restore_args))

############################################################################################################################
