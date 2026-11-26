
############################################################################################################################
## Population-based PPO hyperparameter search
############################################################################################################################

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml


##

def _get_parameter(settings: dict[str, Any], key: str) -> Any:
    """Read a possibly nested key; "entropy_coefficient.RED" means settings["entropy_coefficient"]["RED"]."""
    *parents, leaf = key.split(".")
    for part in parents:
        settings = settings[part]
    return settings[leaf]

##

def _set_parameter(config_dir: Path, filename: str, key: str, value: float) -> None:
    path = config_dir / filename
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    *parents, leaf = key.split(".")
    node = settings
    for part in parents:
        if not isinstance(node.get(part), dict):
            raise KeyError(f"{path} has no mapping {part!r} for {key!r}")
        node = node[part]
    if leaf not in node:
        raise KeyError(f"{path} has no key {key!r}")
    node[leaf] = value
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


##

def _run_logged(
    command: list[str], *, cwd: Path, pythonpath: Path, log_path: Path,
    echo: bool = True, extra_env: dict[str, str] | None = None,
) -> None:
    """Run a subprocess, writing its output to log_path (and to stdout when echo)."""
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        with subprocess.Popen(
            command, cwd=cwd,
            env={**os.environ, "PYTHONPATH": str(pythonpath), "PYTHONUNBUFFERED": "1", **(extra_env or {})},
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                if echo:
                    print(line, end="", flush=True)
            if process.wait() != 0:
                raise RuntimeError(f"Subprocess failed. See {log_path}")

##

def _available_memory_gib() -> float | None:
    """MemAvailable from /proc/meminfo (Linux/WSL); None where unavailable."""
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return None

##

def _concurrent_members(requested: int, members: int, member_memory_gib: float) -> int:
    """Cap parallel trials by member count and by the RAM available now."""
    count = min(requested, members)
    available = _available_memory_gib()
    if available is not None and member_memory_gib > 0:
        fits = max(1, int(available // member_memory_gib))
        if fits < count:
            print(
                f"parallel members: {count} requested, but only {available:.1f} GiB RAM is available "
                f"({member_memory_gib:g} GiB per member), so running {fits} at a time.",
                flush=True,
            )
            count = fits
    return count

##

def train_population(
    run_config: dict[str, Any],
    *,
    members: int = 4,
    generations: int = 4,
    epochs_per_generation: int = 50,
    search_seed: int = 123,
    evaluation_games: int = 128,
    league_size: int = 3,
) -> Path:
    """Run PPO trials, up to population.yml "parallel members" at a time.

    The population budget overrides run_config['epochs']. Parallel trials share
    the GPU, so each is started with XLA_PYTHON_CLIENT_PREALLOCATE=false, and
    the concurrency is capped by available RAM ("member memory GiB" each).
    Selection after each generation uses CROSS-PLAY plus fixed anchors, run by
    population_eval.py in a separate process:
      * every member's BLUE vs every other member's RED (and vice versa);
      * anchors: the epoch-0 agents, a scripted drive-north BLUE, and the
        winners of the last `league_size` generations;
      * a separate, reproducible evaluation key for every match;
      * score = min(mean BLUE win rate, mean RED win rate), so a setting
        cannot win by letting one side collapse.
    """
    if members < 2 or generations < 1 or epochs_per_generation < 1:
        raise ValueError("Use at least two members and positive generation and epoch counts.")
    if any(run_config.get(key, "ppo_baseline") != "ppo_baseline" for key in ("BLUE method", "RED method")):
        raise ValueError("This search expects two PPO baseline agents.")
    if run_config.get("checkpoint", "fresh") == "latest":
        raise ValueError("Use fresh or an explicit shared starting checkpoint for population training.")

    root = Path(__file__).resolve().parents[3]
    source = root / "source"
    configs = source / "project/methods/ppo_baseline/configs"
    with (configs / "population.yml").open(encoding="utf-8") as file:
        population_config = yaml.safe_load(file) or {}
    if not isinstance(population_config, dict):
        raise ValueError("population.yml must contain a mapping.")
    evaluation_games = int(population_config.get("evaluation games", evaluation_games))
    league_size = int(population_config.get("league size", league_size))
    if evaluation_games < 1 or league_size < 0:
        raise ValueError("population.yml: evaluation games >= 1 and league size >= 0 required.")
    parallel = population_config.get("parallel members", 1)
    member_memory = population_config.get("member memory GiB", 9)
    if type(parallel) is not int or parallel < 1:
        raise ValueError("population.yml: parallel members must be a positive integer.")
    if isinstance(member_memory, bool) or not isinstance(member_memory, (int, float)) or member_memory < 0:
        raise ValueError("population.yml: member memory GiB must be a nonnegative number.")
    parameters = {
        "learning_rate": "opt_action.yml",
        "entropy_coefficient.BLUE": "ppo.yml",
        "entropy_coefficient.RED": "ppo.yml",
    }
    baseline = {
        key: float(_get_parameter(yaml.safe_load((configs / filename).read_text()), key))
        for key, filename in parameters.items()
    }
    if any(not math.isfinite(v) or v <= 0 for v in baseline.values()):
        raise ValueError("Multiplicative search requires positive finite starting parameters.")

    initial = run_config.get("checkpoint", "fresh")
    initial_epoch = 0
    if initial != "fresh":
        path = Path(initial).expanduser().resolve()
        if not path.is_dir() or path.name != "checkpoint":
            raise ValueError("Expected an epoch_N/checkpoint directory.")
        initial_epoch = int(path.parent.name.removeprefix("epoch_"))
        initial = str(path)

    parent = root / "runs" / "pbt"
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="population_", dir=parent))
    rng = random.Random(search_seed)
    settings = [baseline.copy()] + [
        {key: value * 2 ** rng.uniform(-1, 1) for key, value in baseline.items()}
        for _ in range(members - 1)
    ]
    checkpoints = [initial] * members
    winners: list[dict[str, Any]] = []
    history = output / "population.jsonl"
    print(f"Population results in {output}", flush=True)

    for generation in range(1, generations + 1):
        epoch = initial_epoch + generation * epochs_per_generation
        trials = []
        for member in range(members):
            trial = output / f"generation_{generation:03}" / f"member_{member:02}"
            trial.mkdir(parents=True)
            # Each subprocess resolves __file__ and relative YAML paths inside its own copy.
            shutil.copytree(source, trial / "source", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for key, filename in parameters.items():
                _set_parameter(trial / configs.relative_to(root), filename, key, settings[member][key])

            config = {
                **run_config,
                "checkpoint": checkpoints[member],
                "epochs": epoch,
                "pbt snapshot": str(trial / "agents.msgpack"),
                "checkpoint dictionary": {"interval": epoch},
                "test dictionary": {
                    "against initial": {"interval": 0},
                    "against prior": {"interval": 0},
                    "best response": {"interval": 0},
                },
            }
            (trial / "trial.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
            worker = (
                "import yaml\n"
                "from pathlib import Path\n"
                "from source.project.training.train import train\n"
                "train(yaml.safe_load(Path('trial.yml').read_text()))\n"
            )
            trials.append((member, trial))

        ## Train the generation's members, up to `concurrent` at a time.
        concurrent = _concurrent_members(parallel, members, member_memory)
        extra_env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"} if concurrent > 1 else {}

        def run_trial(member: int, trial: Path) -> None:
            print(f"Generation {generation} member {member} epoch {epoch}: {settings[member]}", flush=True)
            _run_logged(
                [sys.executable, "-c", worker], cwd=trial, pythonpath=trial, log_path=trial / "train.log",
                echo=concurrent == 1, extra_env=extra_env,
            )
            if concurrent > 1:
                print(f"Generation {generation} member {member} finished (log: {trial / 'train.log'})", flush=True)

        if concurrent == 1:
            for member, trial in trials:
                run_trial(member, trial)
        else:
            with ThreadPoolExecutor(max_workers=concurrent) as pool:
                futures = [pool.submit(run_trial, member, trial) for member, trial in trials]
                for future in as_completed(futures):
                    if future.exception() is not None:
                        for pending in futures:
                            pending.cancel()   # running trials finish; queued ones never start
                        raise future.exception()

        results = []
        for member, trial in trials:
            saved = list((trial / "runs").rglob(f"epoch_{epoch}/checkpoint"))
            if len(saved) != 1:
                raise RuntimeError(f"Expected one epoch {epoch} checkpoint under {trial}")
            results.append(dict(
                generation=generation, member=member, epoch=epoch,
                parent_checkpoint=checkpoints[member], checkpoint=str(saved[0]),
                snapshot=str(trial / "agents.msgpack"), parameters=settings[member].copy(),
            ))

        ## Cross-play and anchor evaluation for the whole generation.
        generation_dir = output / f"generation_{generation:03}"
        spec = {
            "run_config": {**run_config, "checkpoint": "fresh"},
            "members": [{"name": f"member_{row['member']:02}", "snapshot": row["snapshot"]} for row in results],
            "anchors": [{"name": f"winner_g{w['generation']:03}", "snapshot": w["snapshot"]}
                        for w in winners[-league_size:]] if league_size else [],
            "games": evaluation_games,
            "max steps": run_config["evaluation"]["max steps"],
            "seed": search_seed,
            "output": str(generation_dir / "crossplay.json"),
        }
        (generation_dir / "crossplay_spec.json").write_text(json.dumps(spec, indent=2))
        print(f"Generation {generation}: cross-play evaluation", flush=True)
        _run_logged(
            [sys.executable, "-m", "source.project.training.population_eval", str(generation_dir / "crossplay_spec.json")],
            cwd=root, pythonpath=root, log_path=generation_dir / "crossplay.log",
        )
        crossplay = json.loads((generation_dir / "crossplay.json").read_text())
        for row in results:
            score = crossplay["scores"][f"member_{row['member']:02}"]
            row["win_rates"] = {"BLUE": score["BLUE"], "RED": score["RED"]}
            row["score"] = score["score"]
            with history.open("a") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")

        # Shuffle ties reproducibly before ranking.
        rng.shuffle(results)
        # min(BLUE, RED) first; the mean breaks ties (e.g. while every BLUE still loses).
        results.sort(key=lambda row: (row["score"], sum(row["win_rates"].values())), reverse=True)
        best = results[0]
        (output / "best.json").write_text(json.dumps(best, indent=2) + "\n")
        print(f"Generation {generation}: best member {best['member']}, score {best['score']:.3f}", flush=True)
        print("Rank  Member   Score   Gap to best   BLUE win   RED win", flush=True)
        for rank, row in enumerate(results, start=1):
            gap = 100 * (best["score"] - row["score"])
            print(
                f"{rank:4d}  {row['member']:6d}  {row['score']:.4f}  {gap:8.2f} pp"
                f"  {row['win_rates']['BLUE']:9.1%}  {row['win_rates']['RED']:8.1%}",
                flush=True,
            )
        if generation == generations:
            break
        winners.append({"generation": generation, "epoch": epoch, "member": best["member"],
                        "snapshot": best["snapshot"]})
        for row in results:
            checkpoints[row["member"]] = row["checkpoint"]
        count = max(1, members // 4)
        for loser in results[-count:]:
            donor = rng.choice(results[:count])
            index = loser["member"]
            checkpoints[index] = donor["checkpoint"]
            settings[index] = {
                key: min(4 * baseline[key], max(baseline[key] / 4, value * rng.choice((0.8, 1.25))))
                for key, value in donor["parameters"].items()
            }

    return output
