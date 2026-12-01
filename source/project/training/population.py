
############################################################################################################################
## Population-based PPO hyperparameter search
############################################################################################################################

import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import yaml

from source.project.training.checkpoints import create_run_folder
from source.project.training.paper_values import flatten, tex_key, write_values_tex


##

def _write_paper_values(
    path: Path, output: Path, best: dict[str, Any], lineage: list[dict[str, Any]], fixed: dict[str, Any],
    generation_bests: list[dict[str, Any]],
) -> None:
    """pbt.* = the current best member and its ancestry; the rest are the run's fixed settings.

    Win rates are percentages. pbt.gNNN.* is the winner's checkpoint chain at
    generation NNN: the member slot it trained in and that slot's settings. That
    ancestor need not have ranked first in generation NNN; pbt.best.gNNN.* is the
    member that did.
    """
    values = dict(fixed)
    values.update({tex_key("pbt", key): value for key, value in best["parameters"].items()})
    values.update({
        "pbt.score": best["score"],
        "pbt.win_rate.BLUE": 100 * best["win_rates"]["BLUE"],
        "pbt.win_rate.RED": 100 * best["win_rates"]["RED"],
        "pbt.generation": best["generation"], "pbt.epoch": best["epoch"], "pbt.member": best["member"],
    })
    records = [(f"pbt.g{record['generation']:03}", record) for record in lineage]
    records += [(f"pbt.best.g{record['generation']:03}", record) for record in generation_bests]
    for prefix, record in records:
        values.update({tex_key(prefix, key): value for key, value in record["parameters"].items()})
        values.update({
            f"{prefix}.member": record["member"], f"{prefix}.score": record["score"],
            f"{prefix}.win_rate.BLUE": 100 * record["win_rates"]["BLUE"],
            f"{prefix}.win_rate.RED": 100 * record["win_rates"]["RED"],
        })
    write_values_tex(path, values, header=f"Population run: {output}\nBest after generation {best['generation']}.")

##

def _get_parameter(settings: dict[str, Any], key: str) -> Any:
    """Read a possibly nested key; "entropy_coefficient.RED" means settings["entropy_coefficient"]["RED"]."""
    *parents, leaf = key.split(".")
    for part in parents:
        settings = settings[part]
    return settings[leaf]

##

def _set_parameter(path: Path, key: str, value: float) -> None:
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

def _gpu_query_gib(field: str) -> float | None:
    """A memory field of GPU 0 from nvidia-smi (the coordinator never imports JAX); None if unknown."""
    try:
        output = subprocess.run(
            ["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        return float(output.split()[0]) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _gpu_memory_gib() -> float | None:
    return _gpu_query_gib("memory.total")

##

# Each JAX process also holds a CUDA context and libraries outside its allocator cap.
_GPU_CONTEXT_GIB = 0.5
_GPU_USABLE = 0.9

def _concurrent_members(requested: int, members: int, member_memory_gib: float, member_gpu_memory_gib: float) -> int:
    """Cap parallel trials by member count, by the RAM available now and by GPU memory."""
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
    gpu = _gpu_memory_gib()
    if count > 1 and gpu is not None and member_gpu_memory_gib > 0:
        fits = max(1, int(_GPU_USABLE * gpu // (member_gpu_memory_gib + _GPU_CONTEXT_GIB)))
        if fits < count:
            print(
                f"parallel members: {count} requested, but the GPU has {gpu:.1f} GiB "
                f"({member_gpu_memory_gib:g} GiB cap + {_GPU_CONTEXT_GIB:g} GiB CUDA context per member), "
                f"so running {fits} at a time.",
                flush=True,
            )
            count = fits
    return count

##

def _parallel_gpu_env(member_gpu_memory_gib: float) -> dict[str, str]:
    """Grow on demand, but never past a fixed share, so a member that starts late still fits."""
    env = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    gpu = _gpu_memory_gib()
    if gpu is not None and member_gpu_memory_gib > 0:
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{min(0.95, member_gpu_memory_gib / gpu):.4f}"
    return env

##

_START_INTERVAL_S = 20.0     # spread the start-up (compile) load
_WAIT_NOTE_S = 60.0          # repeat "waiting to start" at most this often
_START_RETRIES = 2           # a member that fails is restarted this many times
_POLL_S = 2.0


def _log_tail(path: Path, lines: int = 25) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return "(no log)"


def _exit_reason(code: int) -> str:
    if code >= 0:
        return f"exit code {code}"
    try:
        name = signal.Signals(-code).name
    except ValueError:
        name = f"signal {-code}"
    hint = " (often the Linux/WSL out-of-memory killer: too little RAM)" if -code == signal.SIGKILL else ""
    return f"killed by {name}{hint}"


def _duration(seconds: float) -> str:
    minutes = max(0, round(seconds / 60))
    return f"{minutes // 60}h{minutes % 60:02d}m" if minutes >= 60 else f"{minutes}m"


class _Progress:
    """Follows a member's train.log and reports each new epoch summary line ("Epoch N | ...")."""

    def __init__(self, trial: Path, started: float):
        self.log = trial / "train.log"
        self.position = 0
        self.started = started
        self.first: tuple[int, float] | None = None
        try:
            self.target = int(yaml.safe_load((trial / "trial.yml").read_text(encoding="utf-8"))["epochs"])
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
            self.target = None

    def report(self, prefix: str) -> None:
        try:
            with self.log.open("rb") as file:
                file.seek(self.position)
                chunk = file.read()
        except OSError:
            return
        end = chunk.rfind(b"\n") + 1  # leave a partly written last line for the next poll
        self.position += end
        latest = None
        for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
            head, _, rest = line.partition(" | ")
            if head.startswith("Epoch ") and head[6:].isdigit():
                latest = (int(head[6:]), rest)
        if latest is None:
            return
        epoch, rest = latest
        now = time.monotonic()
        if self.first is None:
            self.first = (epoch, now)
        parts = [f"epoch {epoch}" + (f"/{self.target}" if self.target is not None else "")]
        parts.append(f"{_duration(now - self.started)} elapsed")
        first_epoch, first_time = self.first
        if self.target is not None and epoch > first_epoch:
            parts.append(f"~{_duration((self.target - epoch) * (now - first_time) / (epoch - first_epoch))} left")
        if rest:
            parts.append(rest)
        print(f"{prefix}: " + " | ".join(parts), flush=True)


def _reset_member(trial: Path) -> None:
    """Start a failed member over from its parent checkpoint."""
    shutil.rmtree(trial / "runs", ignore_errors=True)
    (trial / "agents.msgpack").unlink(missing_ok=True)


def _train_parallel(
    trials: list[tuple[int, Path]], *, command: list[str], concurrent: int, extra_env: dict[str, str],
    member_memory_gib: float, member_gpu_gib: float, label: str,
    names: dict[int, str] | None = None, before_retry: Callable[[Path], None] = _reset_member,
) -> None:
    """Train members as separate processes, at most `concurrent` at a time.

    `concurrent` (see _concurrent_members) already keeps every running member's
    RAM and GPU share within the machine. On top of that, a member starts only
    when RAM and GPU memory for one member are free right now (memory used by
    other programs) and at least _START_INTERVAL_S after the previous start. A
    member that fails is reported at once,
    `before_retry(trial)` runs, and it is restarted (up to _START_RETRIES times);
    after that the remaining members are stopped and the generation fails.
    names: how the log names each member (default "member N").
    """
    name = lambda member: (names or {}).get(member, f"member {member}")
    pending: deque[tuple[int, Path, int]] = deque((member, trial, 1) for member, trial in trials)
    running: dict[int, tuple[subprocess.Popen, Path, int, Any, float]] = {}
    progress: dict[int, _Progress] = {}
    last_start = -math.inf
    last_note = -math.inf
    env = {**os.environ, "PYTHONUNBUFFERED": "1", **extra_env}

    def room() -> str | None:
        """None if one more member fits now, else why not."""
        free_ram = _available_memory_gib()
        if free_ram is not None and member_memory_gib > 0 and free_ram < member_memory_gib:
            return f"{free_ram:.1f} GiB RAM free, {member_memory_gib:g} GiB needed"
        free_gpu = _gpu_query_gib("memory.free")
        if free_gpu is not None and member_gpu_gib > 0 and free_gpu < member_gpu_gib:
            return f"{free_gpu:.1f} GiB GPU memory free, {member_gpu_gib:g} GiB needed"
        return None

    try:
        while pending or running:
            for member, (process, trial, attempt, log, _) in list(running.items()):
                code = process.poll()
                progress[member].report(f"{label} {name(member)}")
                if code is None:
                    continue
                log.close()
                del running[member], progress[member]
                if code == 0:
                    print(f"{label} {name(member)} finished (log: {trial / 'train.log'})", flush=True)
                    continue
                failed = trial / f"train_failed_{attempt}.log"
                (trial / "train.log").replace(failed)
                print(
                    f"{label} {name(member)} FAILED on attempt {attempt}: {_exit_reason(code)}. "
                    f"Last lines of {failed}:\n{_log_tail(failed)}",
                    flush=True,
                )
                if attempt > _START_RETRIES:
                    raise RuntimeError(f"{label} {name(member)} failed {attempt} times. See {failed}")
                before_retry(trial)
                pending.appendleft((member, trial, attempt + 1))
                print(f"{label} {name(member)} will be restarted when there is room.", flush=True)

            if pending and len(running) < concurrent and time.monotonic() - last_start >= _START_INTERVAL_S:
                reason = room()
                if reason is not None and running:
                    if time.monotonic() - last_note >= _WAIT_NOTE_S:
                        print(f"{label}: waiting to start {name(pending[0][0])}: {reason}", flush=True)
                        last_note = time.monotonic()
                else:
                    if reason is not None:
                        print(f"{label}: starting {name(pending[0][0])} anyway (none of this run's members "
                              f"is running, so waiting cannot help): {reason}", flush=True)
                    last_note = -math.inf
                    member, trial, attempt = pending.popleft()
                    log = (trial / "train.log").open("w", encoding="utf-8")
                    process = subprocess.Popen(
                        command, cwd=trial, env={**env, "PYTHONPATH": str(trial)},
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                    last_start = time.monotonic()
                    running[member] = (process, trial, attempt, log, last_start)
                    progress[member] = _Progress(trial, last_start)
                    retry = f" (attempt {attempt})" if attempt > 1 else ""
                    print(f"{label} {name(member)} started{retry}, pid {process.pid}, "
                          f"{len(running)} running", flush=True)
            time.sleep(_POLL_S)
    finally:
        # On failure or Ctrl+C, do not leave members running on the GPU.
        for process, _, _, log, _ in running.values():
            process.terminate()
        for process, _, _, log, _ in running.values():
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()

##

# run_config["population based training"]: {"apply": bool, <setting>: value, ...}.
PBT_KEY = "population based training"
_PBT_SETTINGS = {
    "members": 4, "generations": 4, "epochs per generation": 50, "search seed": 123,
    "parallel members": 1, "member memory gib": 9.0, "member gpu memory gib": 3.5, "resume": None,
}


def population_settings(run_config: Mapping[str, Any]) -> dict[str, Any]:
    """The run config's PBT block with defaults filled in; unknown keys raise."""
    block = run_config.get(PBT_KEY) or {}
    if not isinstance(block, Mapping):
        raise ValueError(f"run_config[{PBT_KEY!r}] must be a mapping.")
    unknown = set(block) - set(_PBT_SETTINGS) - {"apply"}
    if unknown:
        raise ValueError(f"run_config[{PBT_KEY!r}]: unknown keys {sorted(unknown)}; known: apply, {', '.join(_PBT_SETTINGS)}.")
    return {"apply": False, **_PBT_SETTINGS, **block}


def train_population(run_config: dict[str, Any]) -> Path:
    """Population search with the settings in run_config["population based training"].

    Keys (defaults in _PBT_SETTINGS): members, generations, epochs per
    generation, search seed, parallel members, member memory gib, member gpu
    memory gib, resume. See _train_population.
    """
    settings = population_settings(run_config)
    return _train_population(
        run_config,
        members=settings["members"],
        generations=settings["generations"],
        epochs_per_generation=settings["epochs per generation"],
        search_seed=settings["search seed"],
        parallel_members=settings["parallel members"],
        member_memory_gib=settings["member memory gib"],
        member_gpu_memory_gib=settings["member gpu memory gib"],
        resume=settings["resume"],
    )


def rewrite_paper_values(run: str | Path) -> Path:
    """Rewrite pbt_values.tex and best.json of a population run from its population.jsonl.

    run: the run folder, relative to runs/pbt ("y26_w48/06_Sunday/000") or absolute.
    Nothing is trained. The search is replayed exactly as resume does, with the
    settings the run itself recorded: run config and starting checkpoint from
    generation 1, members from its member folders, and the fixed settings from
    member 0's copy of the configs (generation 1, member 0 trained with the
    untouched baseline values). Run it on the machine that ran the search, since
    population.jsonl stores absolute checkpoint paths.
    """
    root = Path(__file__).resolve().parents[3]
    requested = Path(run).expanduser()
    output = (requested if requested.is_absolute() else root / "runs/pbt" / requested).resolve()
    first = output / "generation_001"
    if not (output / "population.jsonl").is_file() or not first.is_dir():
        raise ValueError(f"{output} is not a population run with a finished first generation.")
    spec = json.loads((first / "crossplay_spec.json").read_text(encoding="utf-8"))
    trial = yaml.safe_load((first / "member_00" / "trial.yml").read_text(encoding="utf-8"))
    run_config = {**spec["run_config"], "checkpoint": trial["checkpoint"]}
    settings = population_settings(run_config)
    initial_epoch = 0
    if trial["checkpoint"] != "fresh":
        initial_epoch = int(Path(trial["checkpoint"]).parent.name.removeprefix("epoch_"))
    started = max(
        int(path.name.removeprefix("generation_")) for path in output.glob("generation_[0-9][0-9][0-9]")
    )
    # The recorded generation count; without a PBT block, the generations that were started.
    recorded = (run_config.get(PBT_KEY) or {}).get("generations", started)
    return _train_population(
        run_config,
        members=len(list(first.glob("member_[0-9][0-9]"))),
        generations=max(recorded, started),
        epochs_per_generation=int(trial["epochs"]) - initial_epoch,
        search_seed=settings["search seed"],
        parallel_members=settings["parallel members"],
        member_memory_gib=settings["member memory gib"],
        member_gpu_memory_gib=settings["member gpu memory gib"],
        resume=output,
        rewrite_only=True,
        code_source=first / "member_00" / "source",
    )

##

def _train_population(
    run_config: dict[str, Any],
    *,
    members: int = 4,
    generations: int = 4,
    epochs_per_generation: int = 50,
    search_seed: int = 123,
    evaluation_games: int = 128,
    league_size: int = 3,
    parallel_members: int = 1,
    member_memory_gib: float = 9.0,
    member_gpu_memory_gib: float = 3.5,
    resume: str | Path | None = None,
    rewrite_only: bool = False,
    code_source: Path | None = None,
) -> Path:
    """Run PPO trials, up to `parallel_members` at a time.

    rewrite_only (with resume): replay the finished generations, rewrite
    pbt_values.tex and best.json for the last of them, and stop; nothing is
    trained, moved or appended. code_source: the source folder whose configs
    are read (default: this checkout's); see rewrite_paper_values.

    resume: an existing run folder, relative to runs/pbt
    ("y26_w48/03_Thursday/000") or absolute. Its finished generations (all
    members in population.jsonl) are replayed, not retrained: the same ranking
    and the same random replacements restore the state after the last finished
    generation, and training continues with the next one in the same folder. An
    unfinished generation folder is renamed to generation_NNN_failed. Use the
    same run config, method configs, members, epochs_per_generation and
    search_seed as the original run; mismatching settings or checkpoints raise.

    The population budget overrides run_config['epochs']. Parallel trials share
    the GPU, so each is started with XLA_PYTHON_CLIENT_PREALLOCATE=false, and
    the concurrency is capped by available RAM (`member_memory_gib` each)
    and GPU memory. Each parallel member's JAX allocator is capped at
    `member_gpu_memory_gib` (XLA_PYTHON_CLIENT_MEM_FRACTION), so members that
    start later in a generation still find GPU memory. Parallel members start
    staggered, only when the GPU and RAM have room, and a failed member is
    restarted (see _train_parallel).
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
    method = run_config.get("BLUE method", "ppo_baseline")
    if method not in ("ppo_baseline", "ataraxos") or run_config.get("RED method", "ppo_baseline") != method:
        raise ValueError("The population search expects both teams on ppo_baseline or both on ataraxos.")
    if run_config.get("checkpoint", "fresh") == "latest":
        raise ValueError("Use fresh or an explicit shared starting checkpoint for population training.")

    root = Path(__file__).resolve().parents[3]
    source = code_source if code_source is not None else root / "source"
    if rewrite_only and resume is None:
        raise ValueError("rewrite_only needs resume (the run folder to rewrite).")
    configs = source / "project/methods/ppo_baseline/configs"
    method_configs = source / "project/methods" / method / "configs"

    def config_file(filename: str) -> Path:
        """The method's config file, or the PPO baseline's where the method has none (as setup does)."""
        own = method_configs / filename
        return own if own.is_file() else configs / filename

    with (configs / "population.yml").open(encoding="utf-8") as file:
        population_config = yaml.safe_load(file) or {}
    if not isinstance(population_config, dict):
        raise ValueError("population.yml must contain a mapping.")
    evaluation_games = int(population_config.get("evaluation games", evaluation_games))
    league_size = int(population_config.get("league size", league_size))
    if evaluation_games < 1 or league_size < 0:
        raise ValueError("population.yml: evaluation games >= 1 and league size >= 0 required.")
    parallel = parallel_members
    member_memory = member_memory_gib
    if type(parallel) is not int or parallel < 1:
        raise ValueError("parallel_members must be a positive integer.")
    if isinstance(member_memory, bool) or not isinstance(member_memory, (int, float)) or member_memory < 0:
        raise ValueError("member_memory_gib must be a nonnegative number.")
    if isinstance(member_gpu_memory_gib, bool) or not isinstance(member_gpu_memory_gib, (int, float)) \
            or not math.isfinite(member_gpu_memory_gib) or member_gpu_memory_gib < 0:
        raise ValueError("member_gpu_memory_gib must be a nonnegative number (0 = no GPU cap).")
    # Tuned settings -> config file. Ataraxos has no entropy bonus; its uniform-magnet
    # coefficient plays that role (KL to uniform = -entropy + const), so it is tuned instead.
    # data_kl_coefficient stays fixed: PPO clipping and target_kl already bound each step.
    regularizer = "magnet_coefficient" if method == "ataraxos" else "entropy_coefficient"
    parameters = {
        "learning_rate.BLUE": config_file("opt_action.yml"),
        "learning_rate.RED": config_file("opt_action.yml"),
        f"{regularizer}.BLUE": config_file("ppo.yml"),
        f"{regularizer}.RED": config_file("ppo.yml"),
    }
    baseline = {
        key: float(_get_parameter(yaml.safe_load(path.read_text()), key))
        for key, path in parameters.items()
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

    if resume is None:
        # Same layout as single runs: runs/pbt/yYY_wWW/NN_Weekday/NNN
        output = create_run_folder("pbt", root=root / "runs")
    else:
        # A relative path counts from runs/pbt ("y26_w48/03_Thursday/000"); a path
        # from the current folder ("runs/pbt/...") or an absolute one also works.
        requested = Path(resume).expanduser()
        output = (requested if requested.is_absolute() else root / "runs/pbt" / requested).resolve()
        if not output.is_dir() and requested.is_dir():
            output = requested.resolve()
        if not (output / "population.jsonl").is_file():
            raise ValueError(f"resume: {output} has no population.jsonl (no finished generation).")
    # Fixed settings for the paper values file, read once so later edits to the
    # configs do not leak into this run's report. Tuned keys are reported under pbt.*.
    tuned: dict[str, set[str]] = {}
    for key, path in parameters.items():
        tuned.setdefault(path.name, set()).add(key.split(".")[0])
    fixed_values = {
        **flatten("run", run_config, skip=(
            "print dictionary", "checkpoint dictionary", "test dictionary", "best response",
            "checkpoint", "pbt snapshot", "epochs", PBT_KEY, "population training",
        )),
        **{
            key: value
            for filename in ("ppo.yml", "opt_action.yml", "opt_deploy.yml", "params_action.yml", "params_deploy.yml")
            if config_file(filename).is_file()
            for key, value in flatten(
                filename.removesuffix(".yml"), yaml.safe_load(config_file(filename).read_text()) or {},
                skip=tuple(tuned.get(filename, ())),
            ).items()
        },
        **{tex_key("pbt.base", key): value for key, value in baseline.items()},
        "pbt.members": members, "pbt.generations": generations,
        "pbt.epochs_per_generation": epochs_per_generation, "pbt.evaluation_games": evaluation_games,
        "pbt.league_size": league_size, "pbt.search_seed": search_seed, "pbt.parallel_members": parallel,
    }
    # ancestry[m]: one record per generation of the checkpoint chain member m continues from.
    ancestry: list[list[dict[str, Any]]] = [[] for _ in range(members)]
    rng = random.Random(search_seed)
    settings = [baseline.copy()] + [
        {key: value * 2 ** rng.uniform(-1, 1) for key, value in baseline.items()}
        for _ in range(members - 1)
    ]
    checkpoints = [initial] * members
    winners: list[dict[str, Any]] = []
    # The first-ranked row of every finished generation (for pbt.best.gNNN.*).
    generation_bests: list[dict[str, Any]] = []
    history = output / "population.jsonl"

    def rank_results(results: list[dict[str, Any]], generation: int) -> tuple[dict[str, Any], dict[int, list[dict[str, Any]]]]:
        """Sort results best first (in place); return the best row and every member's lineage."""
        # Shuffle ties reproducibly before ranking.
        rng.shuffle(results)
        # min(BLUE, RED) first; the mean breaks ties (e.g. while every BLUE still loses).
        results.sort(key=lambda row: (row["score"], sum(row["win_rates"].values())), reverse=True)
        lineage = {
            row["member"]: ancestry[row["member"]] + [{
                "generation": generation, "member": row["member"], "parameters": row["parameters"],
                "score": row["score"], "win_rates": row["win_rates"],
            }]
            for row in results
        }
        return results[0], lineage

    def advance(results: list[dict[str, Any]], best: dict[str, Any], lineage: dict[int, list[dict[str, Any]]],
                generation: int, epoch: int) -> None:
        """Truncation selection: the bottom quarter copies a top-quarter member and perturbs its settings."""
        winners.append({"generation": generation, "epoch": epoch, "member": best["member"],
                        "snapshot": best["snapshot"]})
        for row in results:
            checkpoints[row["member"]] = row["checkpoint"]
        ancestry[:] = [lineage[member] for member in range(members)]
        count = max(1, members // 4)
        for loser in results[-count:]:
            donor = rng.choice(results[:count])
            index = loser["member"]
            checkpoints[index] = donor["checkpoint"]
            ancestry[index] = list(lineage[donor["member"]])
            settings[index] = {
                key: min(4 * baseline[key], max(baseline[key] / 4, value * rng.choice((0.8, 1.25))))
                for key, value in donor["parameters"].items()
            }

    start = 1
    if resume is not None:
        recorded: dict[int, list[dict[str, Any]]] = {}
        for line in history.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                recorded.setdefault(int(row["generation"]), []).append(row)
        found = {generation: len(rows) for generation, rows in sorted(recorded.items())}
        while len(recorded.get(start, [])) == members:
            epoch = initial_epoch + start * epochs_per_generation
            # Rows were written in member order, which is the order ranking started from.
            results = sorted(recorded.pop(start), key=lambda row: row["member"])
            for row in results:
                member = row["member"]
                if (row["epoch"], row["parent_checkpoint"], row["parameters"]) != (epoch, checkpoints[member], settings[member]):
                    raise ValueError(
                        f"resume: generation {start} member {member} does not match this call "
                        "(members, epochs_per_generation, search_seed, starting checkpoint or tuned configs differ)."
                    )
            best, lineage = rank_results(results, start)
            generation_bests.append(best)
            if start == generations:
                if rewrite_only:
                    start += 1
                    break
                raise ValueError(f"resume: all {generations} generations of {output} are already finished.")
            advance(results, best, lineage, start, epoch)
            start += 1
        if start == 1 or recorded:
            raise ValueError(
                f"resume: population.jsonl of {output} needs complete generations 1..N "
                f"({members} rows each, members={members}) and nothing after them. "
                f"Rows found per generation: {found}. If every generation has the same "
                "other count, set members to that count."
            )
        if rewrite_only:
            (output / "best.json").write_text(json.dumps({**best, "lineage": lineage[best["member"]]}, indent=2) + "\n")
            _write_paper_values(
                output / "pbt_values.tex", output, best, lineage[best["member"]], fixed_values, generation_bests,
            )
            print(f"Rewrote {output / 'pbt_values.tex'} and best.json from generations 1-{start - 1} "
                  f"(best member {best['member']}, score {best['score']:.3f}).", flush=True)
            return output
        unfinished = output / f"generation_{start:03}"
        if unfinished.exists():
            target = output / f"generation_{start:03}_failed"
            suffix = 1
            while target.exists():
                suffix += 1
                target = output / f"generation_{start:03}_failed{suffix}"
            unfinished.rename(target)
            print(f"Moved the unfinished generation to {target}", flush=True)
        print(f"Resuming at generation {start} (replayed generations 1-{start - 1}).", flush=True)
    print(f"Population results in {output}", flush=True)

    # Each member process trains from the trial.yml in its own folder.
    worker = (
        "import yaml\n"
        "from pathlib import Path\n"
        "from source.project.training.train import train\n"
        "train(yaml.safe_load(Path('trial.yml').read_text()))\n"
    )

    for generation in range(start, generations + 1):
        epoch = initial_epoch + generation * epochs_per_generation
        trials = []
        for member in range(members):
            trial = output / f"generation_{generation:03}" / f"member_{member:02}"
            trial.mkdir(parents=True)
            # Each subprocess resolves __file__ and relative YAML paths inside its own copy.
            shutil.copytree(source, trial / "source", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            for key, path in parameters.items():
                _set_parameter(trial / path.relative_to(root), key, settings[member][key])

            config = {
                **run_config,
                PBT_KEY: {"apply": False},   # a member is one normal training run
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
            trials.append((member, trial))

        ## Train the generation's members, up to `concurrent` at a time.
        concurrent = _concurrent_members(parallel, members, member_memory, member_gpu_memory_gib)
        extra_env = _parallel_gpu_env(member_gpu_memory_gib) if concurrent > 1 else {}

        for member, _ in trials:
            print(f"Generation {generation} member {member} epoch {epoch}: {settings[member]}", flush=True)
        if concurrent == 1:
            for member, trial in trials:
                _run_logged(
                    [sys.executable, "-c", worker], cwd=trial, pythonpath=trial, log_path=trial / "train.log",
                )
        else:
            _train_parallel(
                trials, command=[sys.executable, "-c", worker], concurrent=concurrent, extra_env=extra_env,
                member_memory_gib=member_memory,
                member_gpu_gib=member_gpu_memory_gib + _GPU_CONTEXT_GIB if member_gpu_memory_gib > 0 else 0,
                label=f"Generation {generation}",
            )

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

        best, lineage = rank_results(results, generation)
        generation_bests.append(best)
        (output / "best.json").write_text(json.dumps({**best, "lineage": lineage[best["member"]]}, indent=2) + "\n")
        _write_paper_values(
            output / "pbt_values.tex", output, best, lineage[best["member"]], fixed_values, generation_bests,
        )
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
        advance(results, best, lineage, generation, epoch)

    return output
