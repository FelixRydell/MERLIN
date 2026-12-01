############################################################################################################################
## Best responses to frozen agents of a normal (non-PBT) PPO run
############################################################################################################################
#
# For each epoch E and each team T: both teams' agents of epoch E are frozen,
# then T alone continues normal PPO training (action AND deployment policy,
# from the epoch-E checkpoint, with the run's own configs) for `response
# epochs` epochs against the frozen other team. Before and after, T plays the
# frozen opponent; both measurements use the same evaluation key, so the
# difference is not muddied by different game seeds.
#
# Every response is its own process (as in the population search), so several
# can share the GPU. Output in <run>/best_response/:
#   epoch_EEEEE_TEAM/     one response: train.log, its checkpoints, agents.msgpack
#   settings.json         the settings; a rerun must use the same ones
#   best_response.csv     one row per (epoch, team), before and after
#   best_response.json    the same rows
#   best_response_values.tex  the same as \val{br.BLUE.1000.after.score} macros (rates in %),
#                         plus the run's settings as br.run.*, br.ppo.*, ...
# A rerun skips finished responses and continues unfinished ones from their
# newest checkpoint.

import csv
import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from source.project.training.learning_curve import TEAMS, _checkpoints, _resolve_runs, evaluation_settings
from source.project.training.population import (
    _GPU_CONTEXT_GIB, _concurrent_members, _parallel_gpu_env, _train_parallel,
)

_WORKER = (
    "import yaml\n"
    "from pathlib import Path\n"
    "from source.project.training.train import train\n"
    "train(yaml.safe_load(Path('trial.yml').read_text()))\n"
)

##

def _latest_checkpoint(folder: Path) -> tuple[int, Path] | None:
    found = [
        (int(path.parent.name.removeprefix("epoch_")), path)
        for path in (folder / "runs").rglob("epoch_*/checkpoint")
        if path.is_dir() and path.parent.name.removeprefix("epoch_").isdigit()
    ]
    return max(found) if found else None

##

def _outcome(match: Mapping[str, int], team: str) -> dict[str, Any]:
    """Wins, ties (games unfinished within max steps) and losses of `team`; score = wins + ties / 2."""
    blue = match["blue_wins"]
    wins, losses = (blue, match["completed"] - blue) if team == "BLUE" else (match["completed"] - blue, blue)
    ties = match["unfinished"]
    score = wins + ties / 2
    games = match["games"]
    return {
        "games": games, "wins": wins, "ties": ties, "losses": losses,
        "win_rate": wins / games, "tie_rate": ties / games, "loss_rate": losses / games,
        "score": score, "score_rate": score / games,
    }

##

def _write_response_tex(path: Path, rows, settings, epochs, run_dir: Path, run_config) -> None:
    """br.<TEAM>.<epoch>.before.wins etc.; rates in %, score_rate_change in percentage points."""
    from source.project.training.learning_curve import fixed_values
    from source.project.training.paper_values import method_tag, tex_key, write_values_tex

    values = fixed_values("br", run_dir, run_config)
    values.update({tex_key("br", key): value for key, value in settings.items() if key != "runs"})
    values.update({f"br.epochs.{index}": epoch for index, epoch in enumerate(epochs)})
    for row in rows:
        prefix = tex_key("br", row["team"], row["epoch"])
        for phase in ("before", "after"):
            for name in ("games", "wins", "ties", "losses", "score"):
                values[f"{prefix}.{phase}.{name}"] = row[f"{phase}_{name}"]
            for name in ("win_rate", "tie_rate", "loss_rate", "score_rate"):
                values[f"{prefix}.{phase}.{name}"] = 100 * row[f"{phase}_{name}"]
        values[f"{prefix}.score_rate_change"] = 100 * row["score_rate_change"]
    write_values_tex(path, values, method=method_tag(run_config), header=(
        f"Best responses for {', '.join(settings['runs'])}\n"
        "br.<TEAM>.<epoch>.before|after.wins/ties/losses/score (score = wins + ties / 2) against the frozen\n"
        "epoch-<epoch> opponent; *_rate in %; br.<TEAM>.<epoch>.score_rate_change in percentage points."
    ))

##

def best_response(config: Mapping[str, Any]) -> Path:
    """Train and evaluate best responses to frozen agents; returns the output folder."""
    root = Path(__file__).resolve().parents[3]
    folders = _resolve_runs(config.get("run"), root, config.get("method"))
    output = folders[-1] / config.get("output folder", "best_response")
    epochs = sorted({int(epoch) for epoch in config["epochs"]})
    teams = [team for team in TEAMS if team in config.get("teams", TEAMS)]
    response_epochs = int(config["response epochs"])
    interval = int(config.get("checkpoint interval", 100))
    if not epochs or min(epochs) < 0 or response_epochs < 1 or interval < 1 or not teams:
        raise ValueError("Use nonnegative epochs, positive response epochs and checkpoint interval, and a team.")

    available = _checkpoints(folders)
    missing = [epoch for epoch in epochs if epoch not in available]
    if missing:
        raise FileNotFoundError(
            f"No checkpoint for epochs {missing} in {[str(f) for f in folders]} "
            f"(saved: {sorted(available)[:3]} ... {sorted(available)[-3:]})."
        )
    run_config = yaml.safe_load((folders[0] / "run_config.yml").read_text(encoding="utf-8"))
    settings = {
        "runs": [str(folder) for folder in folders], "response epochs": response_epochs,
        **evaluation_settings(config, run_config),
    }
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "settings.json"
    if settings_path.is_file():
        previous = json.loads(settings_path.read_text())
        if previous != settings:
            raise ValueError(
                f"{settings_path} has other settings:\n  saved:   {previous}\n  current: {settings}\n"
                "Delete that folder, or set a different 'output folder'."
            )
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n")

    ## One training job per (epoch, team).
    source = root / "source"
    jobs = {(epoch, team): output / f"epoch_{epoch:05}_{team}" for epoch in epochs for team in teams}

    def prepare(job: Path) -> None:
        """Copy the code with the configs of the run that saved the checkpoint; continue from the newest checkpoint."""
        epoch, team = next(key for key, folder in jobs.items() if folder == job)
        start = available[epoch]
        origin = start.parents[1]
        if not (job / "source").is_dir():
            job.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, job / "source.tmp", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            pairs = [(origin / "configs" / "environment", job / "source.tmp/project/environment/configs")]
            pairs += [
                (saved, job / "source.tmp/project/methods" / saved.name / "configs")
                for saved in sorted((origin / "configs" / "methods").iterdir()) if saved.is_dir()
            ]
            for saved, target in pairs:
                shutil.rmtree(target, ignore_errors=True)
                shutil.copytree(saved, target)
            (job / "source.tmp").rename(job / "source")
        latest = _latest_checkpoint(job)
        trained = yaml.safe_load((origin / "run_config.yml").read_text(encoding="utf-8"))
        trained.update({
            "checkpoint": str(latest[1] if latest else start),
            "epochs": epoch + response_epochs,
            "train teams": [team],
            "population based training": {"apply": False},
            "pbt snapshot": str(job / "agents.msgpack"),
            # The responder plays the opponent's current (not averaged) weights, so
            # before and after are measured with current weights too.
            "weight averaging": {"decay": None, "evaluate": False},
            "checkpoint dictionary": {"interval": interval},
            "test dictionary": {
                "against initial": {"interval": 0}, "against prior": {"interval": 0},
                "best response": {"interval": 0},
            },
        })
        (job / "trial.yml").write_text(yaml.safe_dump(trained), encoding="utf-8")
        if latest:
            print(f"Epoch {epoch} {team} response continues from its epoch {latest[0]} checkpoint.", flush=True)

    todo = [key for key, job in jobs.items() if not (job / "agents.msgpack").is_file()]
    print(f"Best responses for {', '.join(str(f) for f in folders)}", flush=True)
    print(f"Epochs {epochs}, teams {teams}, {response_epochs} response epochs each: "
          f"{len(jobs)} responses, {len(jobs) - len(todo)} already trained.", flush=True)
    print(f"Results in {output}", flush=True)

    if todo:
        index = {key: number for number, key in enumerate(todo)}
        for key in todo:
            prepare(jobs[key])
        gpu_gib = float(config.get("member gpu memory gib", 3.5))
        concurrent = _concurrent_members(
            int(config.get("parallel", 1)), len(todo), float(config.get("member memory gib", 9.0)), gpu_gib,
        )
        _train_parallel(
            [(index[key], jobs[key]) for key in todo],
            command=[sys.executable, "-c", _WORKER], concurrent=concurrent,
            extra_env=_parallel_gpu_env(gpu_gib) if concurrent > 1 else {},
            member_memory_gib=float(config.get("member memory gib", 9.0)),
            member_gpu_gib=gpu_gib + _GPU_CONTEXT_GIB if gpu_gib > 0 else 0,
            label="Best response", names={index[key]: f"epoch {key[0]} {key[1]}" for key in todo},
            before_retry=prepare,
        )

    ## Keep only each response's final checkpoint (each is ~300 MB).
    if not config.get("keep checkpoints", False):
        for (epoch, _), job in jobs.items():
            for path in (job / "runs").rglob("epoch_*/checkpoint"):
                if path.parent.name != f"epoch_{epoch + response_epochs}":
                    shutil.rmtree(path.parent)

    ## Before and after, against the same frozen opponent and evaluation key.
    import jax
    import numpy as np
    from source.project.training.learning_curve import MatchEvaluator

    evaluator = MatchEvaluator(folders[0], run_config, settings)
    root_key = jax.random.fold_in(jax.random.PRNGKey(settings["seed"]), 0x425253)
    rows = []
    for epoch in epochs:
        frozen = evaluator.checkpoint_agents(available[epoch], epoch=epoch)
        key = jax.random.fold_in(root_key, epoch)
        before = evaluator.play(frozen, frozen, key)
        for team in teams:
            other = "RED" if team == "BLUE" else "BLUE"
            trained = evaluator.snapshot_agents(jobs[(epoch, team)] / "agents.msgpack")
            for kind in ("action", "deploy"):
                same = jax.tree.map(np.array_equal, trained[kind][other], frozen[kind][other])
                if not all(jax.tree.leaves(same)):
                    raise RuntimeError(f"Epoch {epoch} {team} response: the frozen {other} {kind} policy changed.")
            after = evaluator.play(trained, frozen, key) if team == "BLUE" else evaluator.play(frozen, trained, key)
            was, now = _outcome(before, team), _outcome(after, team)
            rows.append({
                "epoch": epoch, "team": team, "response_epochs": response_epochs,
                **{f"before_{name}": value for name, value in was.items()},
                **{f"after_{name}": value for name, value in now.items()},
                "score_rate_change": now["score_rate"] - was["score_rate"],
            })
            print(
                f"Epoch {epoch:>5} {team:>4} response: W/T/L {was['wins']}/{was['ties']}/{was['losses']} -> "
                f"{now['wins']}/{now['ties']}/{now['losses']}, score {was['score']:g} -> {now['score']:g} "
                f"of {now['games']} ({was['score_rate']:.1%} -> {now['score_rate']:.1%})",
                flush=True,
            )

    with (output / "best_response.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "best_response.json").write_text(json.dumps({**settings, "rows": rows}, indent=2) + "\n")
    _write_response_tex(output / "best_response_values.tex", rows, settings, epochs, folders[0], run_config)
    print(f"Wrote {output / 'best_response.csv'}, best_response.json and best_response_values.tex", flush=True)
    return output

############################################################################################################################
