
############################################################################################################################
## Training metrics
############################################################################################################################

############################################################################################################################
## Imports
##

from collections.abc import Mapping
import json
import math
from pathlib import Path
import resource
from typing import Any

import jax
import numpy as np

############################################################################################################################
## Memory
##

def print_memory_usage():
    """One line; Linux CPU peak RSS and JAX GPU allocator current/peak."""
    gib = 1024**3
    cpu_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    summary = [f"CPU RAM peak: {cpu_peak / gib:.2f} GiB"]
    for device in jax.local_devices():
        if device.platform != "gpu":
            continue
        stats = device.memory_stats()
        if stats is None:
            continue
        for key, label in (("bytes_in_use", "current"), ("peak_bytes_in_use", "peak")):
            value = stats.get(key)
            if value is not None:
                summary.append(f"GPU {device.id} {label}: {value / gib:.2f} GiB")
    print(" | ".join(summary), flush=True)

############################################################################################################################
## Logger factory
##

def make_log_metrics(log_dir: str | Path, *, print_config: Mapping[str, Any]):
    """Persist every epoch; print only the sections enabled in print dictionary.

    Epoch zero always prints enabled sections. Other epochs print at the
    configured print interval. Test results print whenever supplied, including
    between ordinary summary epochs. Saving never forces an ordinary summary.
    Best-response functions that print directly must have their own verbosity
    gated at their call site; this logger cannot intercept their output.
    """
    flags = dict(print_config)
    interval = flags["interval"]
    if type(interval) is not int or interval < 1:
        raise ValueError("print dictionary/interval must be a positive integer.")
    for name in ("rollout stats", "train step stats", "rollout and training time", "peak memory"):
        if type(flags.get(name, False)) is not bool:
            raise ValueError(f"print dictionary/{name} must be boolean.")
    directory = Path(log_dir).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    metrics_path = directory / "metrics.jsonl"

    ##

    def flatten(metrics, prefix):
        result = {}
        for name, value in metrics.items():
            key = f"{prefix}/{name}"
            if isinstance(value, Mapping):
                result.update(flatten(value, key))
                continue
            if value is None:
                result[key] = None
                continue
            array = np.asarray(value)
            if array.ndim != 0 or array.dtype.kind not in "biuf":
                raise ValueError(f"Metric {key!r} must be a numeric scalar.")
            scalar = array.item()
            result[key] = None if isinstance(scalar, float) and not math.isfinite(scalar) else scalar
        return result

    ##

    def log_metrics(
        epoch: int,
        rollout_metrics: Mapping[str, Any],
        update_metrics: Mapping[str, Any],
        *,
        evaluation_metrics: Mapping[str, Any] | None = None,
        timing_metrics: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        host = jax.device_get({
            "rollout": dict(rollout_metrics), "update": dict(update_metrics),
            "evaluation": dict(evaluation_metrics or {}), "timing": dict(timing_metrics or {}),
        })
        record: dict[str, Any] = {"epoch": int(epoch)}
        for section, values in host.items():
            record.update(flatten(values, section))
        if record.get("rollout/episodes_completed") == 0:
            for key in tuple(record):
                if key.startswith("rollout/mean_episode_"):
                    record[key] = None
        with metrics_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, allow_nan=False) + "\n")
        print_summary = epoch == 0 or epoch % interval == 0
        summary = [f"Epoch {epoch}"]
        if print_summary and flags.get("rollout stats", False):
            for label, key in (
                ("games", "episodes_completed"), ("return BLUE", "mean_episode_return_B"),
                ("heuristic BLUE", "mean_episode_heuristic_return_B"), ("rounds", "mean_episode_rounds"),
                ("heuristic weight", "heuristic_weight"),
            ):
                value = record.get(f"rollout/{key}")
                summary.append(f"{label}={value:.4g}" if value is not None else f"{label}=n/a")
        if print_summary:
            print(" | ".join(summary), flush=True)
        if print_summary and flags.get("rollout stats", False):
            for label, names in (
                ("Sensors", ("LFAS", "helicopter dips", "active sonar", "periscope")),
                ("Weapons", ("MTLS", "Stingray", "torpedoes", "cruise missiles")),
            ):
                entries = []
                for name in names:
                    count = record.get(f"rollout/action_uses/{name}")
                    entries.append(f"{name}={count if count is not None else 'n/a'}")
                print(f"  {label} | " + " | ".join(entries), flush=True)

            games = record.get("rollout/episodes_completed")
            entries = []
            for label, key in (
                ("goal out of time", "loss_goal_out_of_time"),
                ("MEU eliminated", "loss_meu_eliminated"),
            ):
                count = record.get(f"rollout/{key}")
                if games and count is not None:
                    entries.append(f"{label}={count}/{games} ({count / games:.1%})")
                else:
                    entries.append(f"{label}=n/a")
            print("  BLUE losses | " + " | ".join(entries), flush=True)

        if print_summary and flags.get("train step stats", False):
            for kind in ("action", "deploy"):
                for team in ("BLUE", "RED"):
                    prefix = f"update/{kind}/{team}"
                    entries = []
                    for label, key in (("policy", "policy_loss"), ("value", "value_loss"),
                                       ("entropy", "entropy"), ("KL", "approx_kl"), ("clip", "clip_fraction"),
                                       ("magnet KL", "magnet_kl"), ("data KL", "data_kl"),
                                       ("magnet weight", "magnet_weight")):
                        value = record.get(f"{prefix}/{key}")
                        if value is not None:
                            entries.append(f"{label}={value:.4g}")
                    if entries:
                        print(f"  {kind} {team} | " + " | ".join(entries), flush=True)
        for label in ("initial", "prior"):
            entries = []
            for team in ("BLUE", "RED"):
                prefix = f"evaluation/{label}/{team}"
                if f"{prefix}/games" not in record:
                    continue
                rate = record.get(f"{prefix}/win_rate")
                incomplete = record.get(f"{prefix}/unfinished_games", 0)
                text = f"{team} win={rate:.1%}" if rate is not None else f"{team} win=n/a"
                text += f" (games={record[f'{prefix}/games']}"
                text += f", unfinished={incomplete})" if incomplete else ")"
                entries.append(text)
            if entries:
                reference_epoch = record.get(f"evaluation/{label}/reference_epoch")
                reference_text = f" (epoch {reference_epoch})" if reference_epoch is not None else ""
                print(f"  Epoch {epoch} vs {label}{reference_text} | " + " | ".join(entries), flush=True)
        if print_summary and flags.get("rollout and training time", False):
            entries = [f"{name.removeprefix('timing/')}={value:.2f}s"
                       for name, value in record.items() if name.startswith("timing/") and value is not None]
            if entries:
                print("  " + " | ".join(entries), flush=True)
        if print_summary and flags.get("peak memory", False):
            print_memory_usage()
        return record

    ##

    return log_metrics

############################################################################################################################
