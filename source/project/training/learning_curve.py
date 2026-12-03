############################################################################################################################
## Learning curves of a normal (non-PBT) PPO run
############################################################################################################################
#
# Frozen agents from a few epochs of one run play the other team's agents from
# every `opponent interval` epochs (0, 100, 200, ...). For frozen BLUE at epoch E
# and opponent epoch e the match is BLUE(E) vs RED(e); for frozen RED at E it is
# BLUE(e) vs RED(E). A match that appears in both lists is played once. Each
# match gets its own evaluation key, folded from the seed and both epochs, so a
# match always gives the same result no matter which other matches run.
#
# Output in <run>/learning_curve/:
#   settings.json      the evaluation settings; a rerun must use the same ones
#   matches.jsonl      one row per finished match, appended as matches finish;
#                      a rerun skips matches already in it
#   learning_curve.csv one row per (frozen team, frozen epoch, opponent epoch),
#                      win rate from the frozen team's point of view
#   learning_curve.json the same, nested as curves[team][frozen epoch]
#   learning_curve_values.tex  the same as \val{curve.BLUE.1000.400.win_rate} macros
#                      (rates in %), plus the run's settings as curve.run.*, curve.ppo.*, ...

import csv
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import yaml
from flax import serialization

TEAMS = ("BLUE", "RED")

##

def _method_folder(run_config: Mapping[str, Any]) -> str:
    blue, red = run_config.get("BLUE method", "ppo_baseline"), run_config.get("RED method", "ppo_baseline")
    return blue if blue == red else f"blue_{blue}__red_{red}"

##

def _resolve_runs(
    run: str | Path | Sequence[str | Path] | None, root: Path, method: str | None = None,
) -> list[Path]:
    """Training run folders; "latest" (or None) = the run with the newest checkpoint.

    method: the method folder under runs/ ("ppo_baseline", "ataraxos", or e.g.
    "blue_ataraxos__red_ppo_baseline" for a mixed pairing) that a relative path counts
    from, and that "latest" searches. None: a relative path is looked up under
    runs/ppo_baseline, runs/ataraxos and runs/ (an error if it exists in several), and
    "latest" searches every method. An absolute path is used as it is.
    """
    runs = root / "runs"
    if method is not None:
        if not isinstance(method, str) or not method or method == "pbt" or not (runs / method).is_dir():
            available = sorted(path.name for path in runs.iterdir()
                               if path.is_dir() and path.name not in ("pbt", "method_cross_play")) \
                if runs.is_dir() else []
            raise FileNotFoundError(f"method {method!r}: no folder runs/{method}. Run folders exist for {available}.")
    if run is None or (isinstance(run, str) and run.strip().lower() == "latest"):
        # runs/<method>/yYY_wWW/NN_Day/NNN/epoch_N: not population members or response jobs.
        pattern = f"{method}/*/*/*/epoch_*/checkpoint" if method is not None else "*/*/*/*/epoch_*/checkpoint"
        candidates = [path for path in runs.glob(pattern)
                      if path.is_dir() and path.parents[4].name != "pbt"]
        if not candidates:
            raise FileNotFoundError(f"No checkpoints found under {runs / method if method else runs}.")
        return [max(candidates, key=lambda path: path.stat().st_mtime_ns).parents[1]]
    folders = []
    for item in ([run] if isinstance(run, (str, Path)) else run):
        requested = Path(item).expanduser()
        if requested.is_absolute():
            options = [requested]
        elif method is not None:
            options = [runs / method / requested]
        else:
            options = [runs / "ppo_baseline" / requested, runs / "ataraxos" / requested, runs / requested, requested]
        found = [option.resolve() for option in options if (option / "run_config.yml").is_file()]
        if not found:
            raise FileNotFoundError(f"{item}: no training run folder (with run_config.yml) at {[str(o) for o in options]}.")
        if len(set(found)) > 1:
            raise ValueError(
                f"{item} matches several runs {sorted(set(map(str, found)))}; "
                'set "method" (e.g. "ataraxos") or give the path from runs/, e.g. "ataraxos/' + str(requested) + '".'
            )
        folders.append(found[0])
    if not folders:
        raise ValueError("run: give at least one run folder.")
    return folders

##

def _checkpoints(folders: list[Path]) -> dict[int, Path]:
    """epoch -> checkpoint; a later folder (a resumed continuation) wins over an earlier one."""
    found: dict[int, Path] = {}
    for folder in folders:
        for path in folder.glob("epoch_*/checkpoint"):
            epoch = path.parent.name.removeprefix("epoch_")
            if path.is_dir() and epoch.isdigit():
                found[int(epoch)] = path
    return found

##

def _wilson(wins: int, games: int) -> tuple[float, float]:
    if games == 0:
        return float("nan"), float("nan")
    z = 1.959963984540054
    rate = wins / games
    divisor = 1 + z * z / games
    centre = (rate + z * z / (2 * games)) / divisor
    radius = z * math.sqrt(rate * (1 - rate) / games + z * z / (4 * games * games)) / divisor
    return max(0.0, centre - radius), min(1.0, centre + radius)

##

def _params(saved):
    """A restored TrainState is a dict without a restore target."""
    return saved["params"] if isinstance(saved, Mapping) else saved.params

##

def _terminal_reward(env):
    def reward(new_game, old_game):
        blue_won, _ = env._terminal_status(new_game)
        ended = new_game.done & ~old_game.done
        return jnp.where(ended, jnp.where(blue_won, 1.0, -1.0), 0.0).astype(jnp.float32)
    return reward

##

def _curve_rows(matches: dict[tuple[int, int], dict[str, Any]], frozen_epochs, opponent_epochs) -> list[dict[str, Any]]:
    rows = []
    for team in TEAMS:
        for frozen in frozen_epochs:
            for opponent in opponent_epochs:
                blue, red = (frozen, opponent) if team == "BLUE" else (opponent, frozen)
                match = matches[(blue, red)]
                wins = match["blue_wins"] if team == "BLUE" else match["completed"] - match["blue_wins"]
                low, high = _wilson(wins, match["completed"])
                rows.append({
                    "frozen_team": team, "frozen_epoch": frozen, "opponent_epoch": opponent,
                    # Over finished games; unfinished games are counted separately, never as losses.
                    "win_rate": wins / match["completed"] if match["completed"] else None,
                    "ci_low": None if math.isnan(low) else low, "ci_high": None if math.isnan(high) else high,
                    "wins": wins, "completed": match["completed"], "unfinished": match["unfinished"],
                    "games": match["games"],
                })
    return rows

##

def fixed_values(prefix: str, run_dir: Path, run_config: Mapping[str, Any]) -> dict[str, Any]:
    """<prefix>.run.* and <prefix>.ppo.*, .opt_action.*, ...: the run's settings, from its saved configs."""
    from source.project.training.paper_values import flatten, tex_key

    values = flatten(tex_key(prefix, "run"), run_config, skip=(
        "print dictionary", "checkpoint dictionary", "test dictionary", "best response",
        "checkpoint", "pbt snapshot", "population based training", "population training",
    ))
    # The files each method actually loaded (see train.py and the methods' setup): an ataraxos
    # team reads its own file where it has one and the ppo_baseline file otherwise; ppo.yml
    # is ataraxos' only when both teams are ataraxos (PPOTrainer._setup_optimization).
    methods_dir = run_dir / "configs" / "methods"
    blue, red = run_config.get("BLUE method", "ppo_baseline"), run_config.get("RED method", "ppo_baseline")

    def load(method: str, filename: str) -> Mapping[str, Any] | None:
        for folder in (method, "ppo_baseline"):
            path = methods_dir / folder / filename
            if path.is_file():
                return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return None

    ppo = load(blue if blue == red else "ppo_baseline", "ppo.yml")
    if ppo is not None:
        values.update(flatten(tex_key(prefix, "ppo"), ppo))
    for filename in ("opt_action.yml", "opt_deploy.yml", "params_action.yml", "params_deploy.yml"):
        name = filename.removesuffix(".yml")
        # Mixed pairings: one set per team (<prefix>.params_action.BLUE.*), as the teams differ.
        for team, method in (((None, blue),) if blue == red else (("BLUE", blue), ("RED", red))):
            loaded = load(method, filename)
            if loaded is not None:
                values.update(flatten(tex_key(prefix, name, *((team,) if team else ())), loaded))
    return values

##

def _percent(value: float | None) -> float | None:
    return None if value is None else 100 * value

##

def _write_curve_tex(path: Path, rows, settings, frozen_epochs, interval, run_dir, run_config) -> None:
    """curve.<TEAM>.<frozen epoch>.<opponent epoch>.win_rate etc.; rates in %."""
    from source.project.training.paper_values import method_tag, tex_key, write_values_tex

    values = fixed_values("curve", run_dir, run_config)
    values.update({tex_key("curve", key): value for key, value in settings.items() if key != "runs"})
    values["curve.opponent_interval"] = interval
    values.update({f"curve.frozen_epochs.{index}": epoch for index, epoch in enumerate(frozen_epochs)})
    for row in rows:
        prefix = tex_key("curve", row["frozen_team"], row["frozen_epoch"], row["opponent_epoch"])
        values.update({
            f"{prefix}.win_rate": _percent(row["win_rate"]),
            f"{prefix}.ci_low": _percent(row["ci_low"]), f"{prefix}.ci_high": _percent(row["ci_high"]),
            f"{prefix}.wins": row["wins"], f"{prefix}.completed": row["completed"],
            f"{prefix}.unfinished": row["unfinished"],
        })
    for team in TEAMS:
        for frozen in frozen_epochs:
            rates = [row["win_rate"] for row in rows
                     if row["frozen_team"] == team and row["frozen_epoch"] == frozen and row["win_rate"] is not None]
            values[tex_key("curve", team, frozen, "mean_win_rate")] = _percent(sum(rates) / len(rates)) if rates else None
    write_values_tex(path, values, method=method_tag(run_config), header=(
        f"Learning curve of {', '.join(settings['runs'])}\n"
        "curve.<TEAM>.<frozen epoch>.<opponent epoch>.win_rate: the frozen team's win rate in % over finished\n"
        "games (ci_low/ci_high: 95% Wilson interval); curve.<TEAM>.<frozen epoch>.mean_win_rate: over all opponents."
    ))

##

def mixed_setup(blue: Mapping[str, Any], red: Mapping[str, Any]) -> dict[str, Any]:
    """BLUE's agents and callbacks (and everything shared) from one setup, RED's from another."""
    setup = dict(blue)
    for key in ("train_states_deploy", "train_states_action"):
        setup[key] = {"BLUE": blue[key]["BLUE"], "RED": red[key]["RED"]}
    for key in ("get_obs_R", "get_dummy_hist_R", "infer_sample_dep_R", "infer_evaluate_dep_R"):
        setup[key] = red[key]
    return setup

##

def setup_from_run(run_dir: Path, run_config: Mapping[str, Any]) -> dict[str, Any]:
    """Agent templates and callbacks of a run's methods, from the run's saved configs (no reward heuristics)."""
    from source.project.training.train import _method_setup

    blue, red = run_config.get("BLUE method", "ppo_baseline"), run_config.get("RED method", "ppo_baseline")
    config = {**run_config, "batch size": 1}
    create_environment, setup_blue = _method_setup(blue)
    env = create_environment(config_dir=run_dir / "configs" / "environment")

    def build(setup_agents, method):
        return setup_agents(
            env, config, None, jax.random.PRNGKey(0),
            config_dir=run_dir / "configs" / "methods" / method, build_reward_heuristics=False,
        )

    setup = build(setup_blue, blue)
    if red != blue:
        setup = mixed_setup(setup, build(_method_setup(red)[1], red))
    return {**setup, "env": env}

##

def use_weight_average(config: Mapping[str, Any], run_config: Mapping[str, Any]) -> bool:
    """config "weights": "average", "current" or "auto" (= the run's weight averaging/evaluate)."""
    choice = str(config.get("weights", "auto")).lower()
    if choice not in ("auto", "average", "current"):
        raise ValueError('weights must be "auto", "average" or "current".')
    if choice == "auto":
        return bool((run_config.get("weight averaging") or {}).get("evaluate", False))
    return choice == "average"

##

def evaluation_settings(config: Mapping[str, Any], run_config: Mapping[str, Any]) -> dict[str, Any]:
    """Match settings: config keys first, then the run's "evaluation" settings."""
    evaluation = run_config.get("evaluation", {})
    return {
        "games": int(config["games"]),
        "seed": int(config.get("seed", evaluation.get("seed", 123))),
        "batch size": int(config.get("batch size", evaluation.get("batch size", 64))),
        "chunk steps": int(config.get("chunk steps", evaluation.get("chunk steps", 16))),
        "max steps": int(config.get("max steps", evaluation.get("max steps", 1440))),
        "top p": float(config.get("top p", evaluation.get("top p", 1.0))),
    }

##

class MatchEvaluator:
    """Plays BLUE agents against RED agents of one run, built from the run's own saved configs.

    Agents are {"action": {team: params}, "deploy": {team: params}} on the CPU.
    setup: use this one instead of building the run's own (mixed_setup, for teams from two runs).
    """

    def __init__(
        self, run_dir: Path, run_config: Mapping[str, Any], settings: Mapping[str, Any],
        *, setup: Mapping[str, Any] | None = None,
    ):
        from source.project.methods.ppo_baseline.rollout_adapter import make_ppo_rollout_callbacks
        from source.project.training.evaluation import make_evaluate_agents

        jax.config.update("jax_default_matmul_precision", "highest")
        if setup is None:
            setup = setup_from_run(run_dir, run_config)
        env = setup["env"]
        self.setup = setup  # env, callbacks and templates, for other collectors (game_statistics.py)
        self.templates ={"action": setup["train_states_action"], "deploy": setup["train_states_deploy"]}
        callbacks = make_ppo_rollout_callbacks(env, setup["get_obs_B"], setup["get_obs_R"], top_p=settings["top p"])
        self._evaluate = make_evaluate_agents(
            env=env,
            infer_sample_act_B=callbacks["infer_sample_act_B"],
            infer_sample_act_R=callbacks["infer_sample_act_R"],
            infer_sample_dep_B=setup["infer_sample_dep_B"],
            infer_sample_dep_R=setup["infer_sample_dep_R"],
            get_dummy_hist_B=setup["get_dummy_hist_B"],
            get_dummy_hist_R=setup["get_dummy_hist_R"],
            get_reward=_terminal_reward(env),
            config={key: settings[key] for key in ("games", "batch size", "chunk steps", "max steps")},
        )

    def _to_params(self, saved, kind: str, team: str, where: Path):
        template = self.templates[kind][team].params
        shapes = lambda tree: {jax.tree_util.keystr(k): tuple(v.shape) for k, v in jax.tree_util.tree_leaves_with_path(tree)}
        if shapes(saved) != shapes(serialization.to_state_dict(template)):
            raise ValueError(f"{team} {kind} parameters in {where} do not match the run's saved architecture configs.")
        return serialization.from_state_dict(template, saved)

    def checkpoint_agents(self, path: Path, *, epoch: int | None = None, initial: bool = False, average: bool = False):
        """Both teams' agents from an epoch_N/checkpoint; initial=True takes its stored epoch-0 agents.

        average=True takes the weight average saved next to it (ema_agents.msgpack).
        """
        from source.project.training.checkpoints import restore_checkpoint

        if average and not initial:
            saved = Path(path).parent / "ema_agents.msgpack"
            if not saved.is_file():
                raise FileNotFoundError(f"{saved} is missing; the run did not use weight averaging/decay.")
            return self.snapshot_agents(saved)

        checkpoint = restore_checkpoint(path, target=None)
        if epoch is not None and not initial and int(checkpoint["epoch"]) != epoch:
            raise ValueError(f"{path} holds epoch {checkpoint['epoch']}, not {epoch}.")
        return {
            kind: {
                team: self._to_params(
                    checkpoint["initial_agents"][kind][team] if initial else _params(checkpoint[key][team]),
                    kind, team, path,
                )
                for team in TEAMS
            }
            for kind, key in (("action", "train_states_action"), ("deploy", "train_states_deploy"))
        }

    def snapshot_agents(self, path: Path):
        """Both teams' agents from an agents.msgpack written by train() ("pbt snapshot")."""
        template = {kind: {team: self.templates[kind][team].params for team in TEAMS} for kind in ("action", "deploy")}
        return jax.device_get(serialization.from_bytes(template, Path(path).read_bytes()))

    def play(self, blue_agents, red_agents, key) -> dict[str, int]:
        """BLUE from blue_agents vs RED from red_agents; counts over settings["games"] games."""
        states = {kind: {
            team: self.templates[kind][team].replace(
                params=jax.device_put(agents[kind][team]), opt_state=(), step=jnp.asarray(0, dtype=jnp.int32),
            )
            for team, agents in (("BLUE", blue_agents), ("RED", red_agents))
        } for kind in ("action", "deploy")}
        result = self._evaluate(states, key)["BLUE"]
        return {
            "games": result["games"], "completed": result["completed_games"],
            "unfinished": result["unfinished_games"], "blue_wins": result["wins"],
        }

##

def learning_curve(config: Mapping[str, Any]) -> Path:
    """Evaluate frozen agents against the other team's agents over training; returns the output folder."""
    root = Path(__file__).resolve().parents[3]
    folders = _resolve_runs(config.get("run"), root, config.get("method"))
    run_dir = folders[0]
    output = folders[-1] / config.get("output folder", "learning_curve")
    run_config = yaml.safe_load((run_dir / "run_config.yml").read_text(encoding="utf-8"))

    frozen_epochs = sorted({int(epoch) for epoch in config["frozen epochs"]})
    interval = int(config["opponent interval"])
    last = config.get("last opponent epoch")
    last = max(frozen_epochs) if last is None else int(last)
    if interval < 1 or last < 0 or not frozen_epochs or min(frozen_epochs) < 0:
        raise ValueError("Use nonnegative epochs and a positive opponent interval.")
    opponent_epochs = list(range(0, last + 1, interval))

    settings = {
        "runs": [str(folder) for folder in folders], **evaluation_settings(config, run_config),
        "weights": "average" if use_weight_average(config, run_config) else "current",
    }

    ## Every agent needed must have a checkpoint; epoch 0 can also come from any checkpoint's initial agents.
    available = _checkpoints(folders)
    needed = sorted(set(frozen_epochs) | set(opponent_epochs))
    missing = [epoch for epoch in needed if epoch not in available and not (epoch == 0 and available)]
    if missing:
        saved = sorted(available)
        shown = ", ".join(map(str, saved)) if len(saved) <= 12 else \
            ", ".join(map(str, saved[:6])) + ", ..., " + ", ".join(map(str, saved[-6:]))
        raise FileNotFoundError(
            f"No checkpoint for epochs {missing} in {[str(f) for f in folders]}. Saved epochs: {shown}. "
            "Lower the frozen epochs / last opponent epoch, add the folder of a resumed continuation to run, "
            "or train with a checkpoint interval that divides the opponent interval."
        )

    ## Resume: settings must match the earlier call.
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
    matches_path = output / "matches.jsonl"
    matches: dict[tuple[int, int], dict[str, Any]] = {}
    if matches_path.is_file():
        for line in matches_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                matches[(row["blue_epoch"], row["red_epoch"])] = row

    pairs = sorted({
        (frozen, opponent) if team == "BLUE" else (opponent, frozen)
        for team in TEAMS for frozen in frozen_epochs for opponent in opponent_epochs
    })
    todo = [pair for pair in pairs if pair not in matches]
    print(f"Learning curve of {', '.join(str(f) for f in folders)}", flush=True)
    print(f"Frozen epochs {frozen_epochs}, opponents every {interval} epochs from 0 to {last}, "
          f"{settings['games']} games per match: {len(pairs)} matches, {len(pairs) - len(todo)} already done.",
          flush=True)
    print(f"Results in {output}", flush=True)

    if todo:
        evaluator = MatchEvaluator(run_dir, run_config, settings)
        ## Frozen parameters on the CPU, loaded once per epoch.
        agents: dict[int, dict[str, dict[str, Any]]] = {}
        for epoch in sorted({e for pair in todo for e in pair}):
            if epoch in available:
                agents[epoch] = evaluator.checkpoint_agents(
                    available[epoch], epoch=epoch, average=epoch > 0 and settings["weights"] == "average",
                )
            else:  # epoch 0 of a run whose epoch_0 folder is gone
                agents[epoch] = evaluator.checkpoint_agents(available[min(available)], initial=True)
        print(f"Loaded {len(agents)} checkpoints.", flush=True)

        root_key = jax.random.fold_in(jax.random.PRNGKey(settings["seed"]), 0x4C4355)
        started = time.perf_counter()
        with matches_path.open("a", encoding="utf-8") as log:
            for index, (blue, red) in enumerate(todo, start=1):
                key = jax.random.fold_in(jax.random.fold_in(root_key, blue), red)
                start = time.perf_counter()
                row = {
                    "blue_epoch": blue, "red_epoch": red,
                    **evaluator.play(agents[blue], agents[red], key),
                    "seconds": round(time.perf_counter() - start, 1),
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                matches[(blue, red)] = row
                rate = row["blue_wins"] / row["completed"] if row["completed"] else float("nan")
                remaining = (time.perf_counter() - started) / index * (len(todo) - index)
                print(f"  [{index}/{len(todo)}] BLUE epoch {blue:>5} vs RED epoch {red:>5}: BLUE win {rate:6.1%}"
                      f"  unfinished={row['unfinished']}  [{row['seconds']}s, ~{remaining / 60:.0f} min left]",
                      flush=True)

    ## Curves from the frozen team's point of view.
    rows = _curve_rows(matches, frozen_epochs, opponent_epochs)
    with (output / "learning_curve.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curves: dict[str, dict[str, list[dict[str, Any]]]] = {team: {} for team in TEAMS}
    for row in rows:
        curves[row["frozen_team"]].setdefault(str(row["frozen_epoch"]), []).append(
            {key: value for key, value in row.items() if key not in ("frozen_team", "frozen_epoch")}
        )
    (output / "learning_curve.json").write_text(json.dumps({
        **settings, "frozen epochs": frozen_epochs, "opponent epochs": opponent_epochs, "curves": curves,
    }, indent=2, allow_nan=False) + "\n")
    _write_curve_tex(output / "learning_curve_values.tex", rows, settings, frozen_epochs, interval, run_dir, run_config)
    print(f"Wrote {output / 'learning_curve.csv'}, learning_curve.json and learning_curve_values.tex", flush=True)
    return output

############################################################################################################################
