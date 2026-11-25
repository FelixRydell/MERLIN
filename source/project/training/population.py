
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
from pathlib import Path
from typing import Any

import yaml


##

def _set_parameter(config_dir: Path, filename: str, key: str, value: float) -> None:
    path = config_dir / filename
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    if key not in settings:
        raise KeyError(f"{path} has no key {key!r}")
    settings[key] = value
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


##

def evaluate_population_history(trainer, test_references, epoch: int, settings: dict) -> None:
    """Evaluate one candidate against the same frozen winners as its peers."""
    from flax import serialization
    from source.project.methods.ppo_baseline.evaluation import snapshot_agents

    current = snapshot_agents(trainer)
    trial = Path(settings["trial"])
    scores = []
    for ref in settings["winners"]:
        frozen = serialization.from_bytes(current, Path(ref["snapshot"]).read_bytes())
        result = test_references(
            epoch=epoch, initial_agents=frozen, prior_agents=frozen,
            run_prior=True, prior_epoch=ref["epoch"],
        )["prior"]
        rates = {team: float(result[team]["win_rate"]) for team in ("BLUE", "RED")}
        scores.append({**ref, "win_rates": rates})
    (trial / "panel.json").write_text(json.dumps(scores, allow_nan=False))
    if settings["save snapshot"]:
        (trial / "agents.msgpack").write_bytes(serialization.to_bytes(current))


##

def train_population(
    run_config: dict[str, Any],
    *,
    members: int = 4,
    generations: int = 4,
    epochs_per_generation: int = 50,
    search_seed: int = 123,
) -> Path:
    """Run sequential PPO trials. The population budget overrides run_config['epochs']."""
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
        population_config = yaml.safe_load(file)
    if not isinstance(population_config, dict) or "decay" not in population_config:
        raise ValueError("population.yml must define decay.")
    decay = population_config["decay"]
    if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < decay <= 1:
        raise ValueError("population.yml decay must be a number in (0, 1].")
    reference_decay = float(decay)
    parameters = {
        "learning_rate": "opt_action.yml",
        "entropy_coefficient": "ppo.yml",
    }
    baseline = {
        key: float(yaml.safe_load((configs / filename).read_text())[key])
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
        results = []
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
                "pbt panel": {"trial": str(trial), "winners": list(winners),
                              "save snapshot": generation < generations},
                "checkpoint dictionary": {"interval": epoch},
                "test dictionary": {
                    "against initial": {"interval": epoch},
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
            print(f"Generation {generation} member {member} epoch {epoch}: {settings[member]}", flush=True)
            log_path = trial / "train.log"
            with log_path.open("w", encoding="utf-8", buffering=1) as log:
                with subprocess.Popen(
                    [sys.executable, "-c", worker],
                    cwd=trial,
                    env={**os.environ, "PYTHONPATH": str(trial), "PYTHONUNBUFFERED": "1"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    encoding="utf-8",
                    errors="replace",
                ) as process:
                    assert process.stdout is not None
                    for line in process.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                    if process.wait() != 0:
                        raise RuntimeError(f"Member failed. See {log_path}")
            saved = list((trial / "runs").rglob(f"epoch_{epoch}/checkpoint"))
            if len(saved) != 1:
                raise RuntimeError(f"Expected one epoch {epoch} checkpoint under {trial}")
            logs = saved[0].parents[1] / "metrics.jsonl"
            with logs.open() as file:
                record = next(row for line in file if (row := json.loads(line))["epoch"] == epoch)
            rates = {team: float(record[f"evaluation/initial/{team}/win_rate"]) for team in ("BLUE", "RED")}
            if any(not 0 <= rate <= 1 for rate in rates.values()):
                raise ValueError(f"Incomplete reference evaluation in {logs}")
            panel_file = trial / "panel.json"
            if not panel_file.is_file():
                raise RuntimeError("Missing PBT evaluation hook in source/project/training/train.py")
            references = [{"epoch": 0, "win_rates": rates}, *json.loads(panel_file.read_text())]
            weights = [reference_decay ** age for age in reversed(range(len(references)))]
            total_weight = sum(weights)
            for ref, weight in zip(references, weights):
                ref["weight"] = weight / total_weight
            rates = {
                team: sum(ref["weight"] * ref["win_rates"][team] for ref in references)
                for team in ("BLUE", "RED")
            }
            result = dict(generation=generation, member=member, epoch=epoch,
                          parent_checkpoint=checkpoints[member], checkpoint=str(saved[0]),
                          parameters=settings[member].copy(), win_rates=rates, references=references,
                          score=sum(rates.values()) / 2)
            results.append(result)
            print(f"Generation {generation} | member {member} | score={result['score']:.4f}", flush=True)
            with history.open("a") as file:
                file.write(json.dumps(result, allow_nan=False) + "\n")

        # Shuffle ties reproducibly before ranking.
        rng.shuffle(results)
        results.sort(key=lambda row: row["score"], reverse=True)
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
        winner_dir = output / f"generation_{generation:03}" / f"member_{best['member']:02}"
        winners.append({"epoch": epoch, "member": best["member"],
                        "snapshot": str(winner_dir / "agents.msgpack")})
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
