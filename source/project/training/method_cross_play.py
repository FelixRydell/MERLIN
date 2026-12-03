############################################################################################################################
## Cross-play between the methods: PPO baseline vs Ataraxos
############################################################################################################################
#
# At each checkpoint epoch, four matches between agents of that same epoch:
#
#     PPO BLUE vs Ataraxos RED      Ataraxos BLUE vs PPO RED      (the cross-play)
#     PPO BLUE vs PPO RED           Ataraxos BLUE vs Ataraxos RED (each method against itself)
#
# BLUE and RED play different games, so one direction alone cannot say which method is better.
# Head to head = a method's wins over both cross-play directions.
#
# Output in runs/method_cross_play/ppo_<run>__ata_<run>/:
#   matches.jsonl                 one row per match with its settings, appended as matches finish;
#                                 a rerun plays only the matches missing for its settings
#   method_cross_play.csv, .json  one row per match, and the head-to-head scores (json)
#   method_cross_play_values.tex  the scores as \val{ppo-ata.cross.4000.blue_win_rate} macros

import csv
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import yaml

from source.project.training.learning_curve import (
    MatchEvaluator, _checkpoints, _percent, _resolve_runs, _wilson, evaluation_settings, mixed_setup,
)
from source.project.training.paper_values import METHOD_TAGS, tex_key, write_values_tex

METHODS = ("ppo_baseline", "ataraxos")
NAMES = {"ppo_baseline": "PPO", "ataraxos": "Ataraxos"}
# (BLUE method, RED method); the cross-play first.
PAIRINGS = (
    ("ppo_baseline", "ataraxos"), ("ataraxos", "ppo_baseline"),
    ("ppo_baseline", "ppo_baseline"), ("ataraxos", "ataraxos"),
)

##

def _pairing_tag(blue: str, red: str) -> str:
    """As paper_values.method_tag: "ppo", "ata", "ppo-ata" (PPO BLUE, Ataraxos RED) or "ata-ppo"."""
    return METHOD_TAGS[blue] if blue == red else f"{METHOD_TAGS[blue]}-{METHOD_TAGS[red]}"

##

def _environment_files(run_dir: Path) -> dict[str, Any]:
    """The run's saved game rules; YAML files parsed, so comments and layout do not count."""
    folder = run_dir / "configs" / "environment"
    return {
        str(path.relative_to(folder)): yaml.safe_load(path.read_text(encoding="utf-8"))
        if path.suffix in (".yml", ".yaml") else path.read_bytes()
        for path in sorted(folder.rglob("*")) if path.is_file() and "__pycache__" not in path.parts
    }

##

def _head_to_head(matches: Mapping[tuple[int, str, str], Mapping[str, Any]], epoch: int) -> dict[str, dict[str, Any]]:
    """Each method's wins over both cross-play directions (once as BLUE, once as RED)."""
    result = {}
    for method, other in (METHODS, METHODS[::-1]):
        as_blue, as_red = matches[(epoch, method, other)], matches[(epoch, other, method)]
        wins = as_blue["blue_wins"] + as_red["completed"] - as_red["blue_wins"]
        completed = as_blue["completed"] + as_red["completed"]
        result[method] = _score(wins, completed)
    return result

##

def _score(wins: int, completed: int) -> dict[str, Any]:
    """Win rate over finished games with its 95% Wilson interval (None without finished games)."""
    low, high = _wilson(wins, completed)
    return {
        "win_rate": wins / completed if completed else None,
        "ci_low": low if completed else None, "ci_high": high if completed else None,
        "wins": wins, "completed": completed,
    }

##

def _write_tex(path: Path, rows, head_to_head, settings, epochs) -> None:
    values: dict[str, Any] = {}
    for row in rows:
        prefix = tex_key(_pairing_tag(row["blue_method"], row["red_method"]), "cross", row["epoch"])
        rate, low, high = (_percent(row[key]) for key in ("blue_win_rate", "ci_low", "ci_high"))
        values.update({
            f"{prefix}.blue_win_rate": rate, f"{prefix}.blue_win_rate.ci_low": low,
            f"{prefix}.blue_win_rate.ci_high": high,
            f"{prefix}.red_win_rate": None if rate is None else 100 - rate,
            f"{prefix}.red_win_rate.ci_low": None if high is None else 100 - high,
            f"{prefix}.red_win_rate.ci_high": None if low is None else 100 - low,
            f"{prefix}.completed": row["completed"], f"{prefix}.unfinished": row["unfinished"],
        })
    for method in METHODS:
        tag = METHOD_TAGS[method]
        for epoch in epochs:
            score = head_to_head[epoch][method]
            prefix = tex_key(tag, "cross", epoch, "head_to_head")
            values.update({
                prefix: _percent(score["win_rate"]),
                f"{prefix}.ci_low": _percent(score["ci_low"]), f"{prefix}.ci_high": _percent(score["ci_high"]),
            })
        values.update({tex_key(tag, "cross.settings", key): value for key, value in settings.items() if key != "runs"})
    write_values_tex(path, values, method=None, header=(
        f"Cross-play of {settings['runs']}, epochs {epochs}, {settings['games']} games per match\n"
        "<BLUE>-<RED>.cross.<epoch>.blue_win_rate / .red_win_rate: ppo-ata = PPO BLUE vs Ataraxos RED, ata-ppo =\n"
        "Ataraxos BLUE vs PPO RED; ppo and ata = that method against itself. In % over finished games\n"
        "(.ci_low/.ci_high: 95% Wilson interval).\n"
        "ppo.cross.<epoch>.head_to_head, ata...: the method's win rate over both cross-play directions."
    ))

##

def method_cross_play(config: Mapping[str, Any]) -> Path:
    """Play the four matches of each epoch between a PPO and an Ataraxos run; returns the output folder."""
    root = Path(__file__).resolve().parents[3]
    epochs = sorted({int(epoch) for epoch in config["epochs"]})
    if not epochs or epochs[0] < 0:
        raise ValueError("epochs: give at least one nonnegative checkpoint epoch.")

    ## The runs
    folders = {method: _resolve_runs(config.get(f"{method} run"), root, method) for method in METHODS}
    run_configs: dict[str, dict[str, Any]] = {}
    available = {method: _checkpoints(folders[method]) for method in METHODS}
    for method in METHODS:
        run_dir = folders[method][0]
        run_configs[method] = yaml.safe_load((run_dir / "run_config.yml").read_text(encoding="utf-8"))
        used = {run_configs[method].get(f"{team} method", "ppo_baseline") for team in ("BLUE", "RED")}
        if used != {method}:
            raise ValueError(f"{run_dir} trained {sorted(used)}, not {method} for both teams.")
        missing = [epoch for epoch in epochs if epoch not in available[method]]
        if missing:
            raise FileNotFoundError(
                f"{NAMES[method]}: no checkpoint for epochs {missing} in {[str(path) for path in folders[method]]}. "
                f"Saved epochs: {sorted(available[method])}."
            )
    rules = [_environment_files(folders[method][0]) for method in METHODS]
    different = sorted(name for name in rules[0].keys() | rules[1].keys() if rules[0].get(name) != rules[1].get(name))
    if different:
        raise ValueError(f"The two runs were trained with different game rules (configs/environment): {different}.")

    ## Match settings: unset ones come from the PPO run's "evaluation" settings, for all matches alike.
    settings: dict[str, Any] = {
        "runs": {method: [str(path) for path in folders[method]] for method in METHODS},
        **evaluation_settings(config, run_configs["ppo_baseline"]),
    }
    output = root / "runs" / "method_cross_play" / "__".join(
        "_".join((METHOD_TAGS[method], *folders[method][-1].parts[-3:])) for method in METHODS
    )
    output.mkdir(parents=True, exist_ok=True)

    ## Matches already played with these settings
    matches: dict[tuple[int, str, str], dict[str, Any]] = {}
    matches_path = output / "matches.jsonl"
    if matches_path.is_file():
        for line in matches_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line.strip() else {}
            if row.get("settings") == settings:
                matches[(row["epoch"], row["blue_method"], row["red_method"])] = row
    todo = [(epoch, blue, red) for epoch in epochs for blue, red in PAIRINGS if (epoch, blue, red) not in matches]
    for method in METHODS:
        print(f"{NAMES[method]:>8}: {', '.join(map(str, folders[method]))}", flush=True)
    print(f"Epochs {epochs}, {settings['games']} games per match, top p {settings['top p']}: "
          f"{len(epochs) * len(PAIRINGS)} matches, {len(todo)} to play.", flush=True)

    if todo:
        own = {method: MatchEvaluator(folders[method][0], run_configs[method], settings) for method in METHODS}
        evaluators = {
            (blue, red): own[blue] if blue == red else MatchEvaluator(
                folders[blue][0], run_configs[blue], settings, setup=mixed_setup(own[blue].setup, own[red].setup),
            ) for blue, red in PAIRINGS
        }
        root_key = jax.random.fold_in(jax.random.PRNGKey(settings["seed"]), 0x4D4350)
        started = time.perf_counter()
        agents: dict[str, Any] = {}
        loaded: int | None = None
        with matches_path.open("a", encoding="utf-8") as log:
            for index, (epoch, blue, red) in enumerate(todo, start=1):
                if epoch != loaded:
                    agents = {method: own[method].checkpoint_agents(available[method][epoch], epoch=epoch)
                              for method in METHODS}
                    loaded = epoch
                # Each match has its own key, so its result does not depend on which others run.
                key = jax.random.fold_in(jax.random.fold_in(root_key, epoch), PAIRINGS.index((blue, red)))
                row = {
                    "epoch": epoch, "blue_method": blue, "red_method": red,
                    **evaluators[(blue, red)].play(agents[blue], agents[red], key), "settings": settings,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                matches[(epoch, blue, red)] = row
                rate = row["blue_wins"] / row["completed"] if row["completed"] else float("nan")
                remaining = (time.perf_counter() - started) / index * (len(todo) - index)
                print(f"  [{index}/{len(todo)}] epoch {epoch:>5}: {NAMES[blue]:>8} BLUE vs {NAMES[red]:<8} RED: "
                      f"BLUE win {rate:6.1%}  unfinished={row['unfinished']}  [~{remaining / 60:.0f} min left]",
                      flush=True)

    ## Results
    rows: list[dict[str, Any]] = []
    for epoch in epochs:
        for blue, red in PAIRINGS:
            match = matches[(epoch, blue, red)]
            score = _score(match["blue_wins"], match["completed"])
            rows.append({
                "epoch": epoch, "blue_method": blue, "red_method": red,
                "blue_win_rate": score["win_rate"], "ci_low": score["ci_low"], "ci_high": score["ci_high"],
                "blue_wins": match["blue_wins"], "completed": match["completed"],
                "unfinished": match["unfinished"], "games": match["games"],
            })
    head_to_head = {epoch: _head_to_head(matches, epoch) for epoch in epochs}
    with (output / "method_cross_play.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "method_cross_play.json").write_text(json.dumps({
        "settings": settings, "epochs": epochs, "matches": rows,
        "head_to_head": {str(epoch): scores for epoch, scores in head_to_head.items()},
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _write_tex(output / "method_cross_play_values.tex", rows, head_to_head, settings, epochs)

    def percent(value: float | None) -> str:
        return "-" if value is None else f"{value:.1%}"

    print("\nBLUE win rate (BLUE method vs RED method), and head to head over both cross-play directions", flush=True)
    titles = [f"{NAMES[blue]} vs {NAMES[red]}" for blue, red in PAIRINGS] + [f"{NAMES[m]} wins" for m in METHODS]
    print("  ".join(["epoch", *(f"{title:>20}" for title in titles)]), flush=True)
    for index, epoch in enumerate(epochs):
        cells = [row["blue_win_rate"] for row in rows[index * len(PAIRINGS):(index + 1) * len(PAIRINGS)]]
        cells += [head_to_head[epoch][method]["win_rate"] for method in METHODS]
        print("  ".join([f"{epoch:>5}", *(f"{percent(cell):>20}" for cell in cells)]), flush=True)
    print(f"\nWrote method_cross_play.csv, .json and method_cross_play_values.tex in {output}", flush=True)
    return output

############################################################################################################################
