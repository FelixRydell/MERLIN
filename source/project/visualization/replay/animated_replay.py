
############################################################################################################################
## Merlin MP4 replay renderer
############################################################################################################################

############################################################################################################################
## Imports
#

from collections.abc import Callable, Mapping
import math
from pathlib import Path
import textwrap
from typing import Any, cast

import jax
import numpy as np
from matplotlib.animation import FFMpegWriter, writers
from matplotlib.artist import Artist
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


############################################################################################################################
## Unit styles
############################################################################################################################

# team, collection, abbreviation, label, marker, colour.
UNIT_STYLES = (
    ("BLUE", "type_23_frigates", "FR", "Frigate", "s", "#1463a3"),
    ("BLUE", "wave_class_rfas", "WA", "Wave RFA", "D", "#2184a0"),
    ("BLUE", "merchant_vessels", "MV", "Merchant", "p", "#597184"),
    ("BLUE", "merlin_mk2s", "ME", "Merlin", "^", "#1463a3"),
    ("BLUE", "wildcats", "WI", "Wildcat", "v", "#2184a0"),
    ("RED", "kilo_ssks", "KI", "Kilo", "o", "#bf3038"),
    ("RED", "akula_ssns", "AK", "Akula", "h", "#8d1b30"),
    ("RED", "nonsubs", "NS", "Non-sub", "P", "#bd7277"),
)


############################################################################################################################
## Helpers
############################################################################################################################

def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)

##

def _at(value: Any, frame: int) -> np.ndarray:
    """Replay leaves have axes (time, singleton batch, ...)."""
    return np.asarray(value)[frame, 0]

##

def _scalar(value: Any, frame: int) -> Any:
    return _at(value, frame).reshape(-1)[0].item()

##

def _column_name(index: int) -> str:
    result = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result

##

def _terminal_result(env: Any, states: Any, frame: int) -> tuple[str, str]:
    """Use the engine's victory flags, rather than inferring from rewards."""
    game = jax.tree.map(lambda leaf: np.asarray(leaf)[frame], states)
    blue_won, unreachable = env._terminal_status(game)
    blue_won = bool(np.asarray(blue_won).reshape(-1)[0])
    unreachable = bool(np.asarray(unreachable).reshape(-1)[0])
    name = "wave_class_rfas" if env.meu_type == "wave class rfa" else "type_23_frigates"
    meu = _get(_get(game, "searcher"), name)
    active = bool(np.asarray(_get(meu, "active"))[0, 0])
    row = int(np.asarray(_get(meu, "grid_position"))[0, 0, 1])
    arrived = active and bool(np.any(row == np.asarray(env.goal_rows)))

    if blue_won:
        reason = "MEU reached a goal row." if arrived else "All RED submarines eliminated; the MEU can still reach its goal."
        return "BLUE", reason
    if not active:
        return "RED", "The mission essential unit was destroyed."
    if unreachable:
        return "RED", "The MEU cannot reach a goal row within the remaining rounds."
    return "RED", "The game time limit was reached without a BLUE victory."


############################################################################################################################
## Factory
############################################################################################################################

def make_create_animated_replay(
    env: Any,
    anim_config: Mapping[str, Any],
    animation_folder: str | Path,
) -> Callable[..., Path]:
    """Create an MP4 renderer independent of the agents' learning method.

    create_replay(trajectory, filename='game.mp4') accepts collect_game.py's
    trajectory format. GameState leaves are (T+1, 1, ...), action_labels has
    T strings, and raw action records are optional. No environment stepping,
    policy calls or random sampling take place during rendering.

    Use grid_position (x,y), with row 1 at the bottom. Assign the display
    colours from north to south while keeping zone IDs at their game coordinates.
    Show-unit flags are display filters, not an implementation of a team's
    information state. Contacts are optional and show both teams' reports.
    Requires an ffmpeg executable supporting libx264. No display is required.
    """
    config = dict(anim_config)
    width, height = int(env.width), int(env.height)
    if "board size" in config and tuple(config["board size"]) != (width, height):
        raise ValueError("animation board size must match the environment board size.")
    if "time between frames" in config:
        seconds = float(config["time between frames"])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("time between frames must be positive and finite.")
        fps = 1.0 / seconds
    else:
        fps = float(config.get("fps", 4))
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite.")
    total_size = tuple(float(value) for value in config.get("total size", (16, 10)))
    if len(total_size) != 2 or any(not math.isfinite(x) or x <= 0 for x in total_size):
        raise ValueError("total size must contain two positive finite dimensions in inches.")
    dpi = int(config.get("dpi", 100))
    if dpi < 1:
        raise ValueError("dpi must be positive.")
    hold_seconds = float(config.get("final hold seconds", 3.0))
    if not math.isfinite(hold_seconds) or hold_seconds < 0:
        raise ValueError("final hold seconds must be nonnegative and finite.")
    show = {
        "BLUE": bool(config.get("BLUE show units", True)),
        "RED": bool(config.get("RED show units", True)),
    }
    show_contacts = bool(config.get("show contacts", False))
    show_actions = bool(config.get("show action coverage", True))
    coverage_alpha = float(config.get("action coverage alpha", 0.25))
    if not math.isfinite(coverage_alpha) or not 0 <= coverage_alpha <= 1:
        raise ValueError("action coverage alpha must be between 0 and 1.")
    trail_steps = int(config.get("trail steps", 12))
    if trail_steps < 0:
        raise ValueError("trail steps must be nonnegative.")
    folder = Path(animation_folder).expanduser().resolve()
    zone_map = np.asarray(env.colored_zone_ids, dtype=np.int32)
    if zone_map.shape != (height, width):
        raise ValueError("Environment coloured-zone matrix has the wrong shape.")
    if height == 24:
        # Row 1 is at the bottom. Grey has four rows, each other band has five.
        band_by_row = np.repeat([4, 3, 2, 1, 0], [4, 5, 5, 5, 5])
        display_bands = np.broadcast_to(band_by_row[:, None], (height, width))
        # Extend each displayed label's column span over its physical colour band.
        zone_centres = np.array([21, 16, 11, 6, 1])
        zone_map = 5 * display_bands + zone_map[zone_centres[band_by_row], :] % 5
    else:
        zone_bands = zone_map // 5
        display_bands = zone_bands
        band_ids = np.unique(zone_bands)
        if band_ids.size == 5:
            # Colour indices follow physical rows so either zone-ID ordering works.
            mean_rows = np.array([np.where(zone_bands == band)[0].mean() for band in band_ids])
            north_to_south = band_ids[np.argsort(-mean_rows, kind="stable")]
            palette_index = np.empty(5, dtype=np.int32)
            palette_index[north_to_south] = np.arange(5)
            display_bands = palette_index[zone_bands]
    slope_map = np.asarray(env.slope_directions)
    if slope_map.shape != (height, width, 2):
        raise ValueError("Environment slope directions must have shape (H, W, 2).")
    slope_y, slope_x = np.where(np.any(slope_map != 0, axis=-1))
    show_slope = bool(config.get("show slope", True)) and slope_x.size > 0
    meu_type = env.meu_type

    ##

    def create_animated_replay(
        trajectory: Mapping[str, Any],
        filename: str = "game.mp4",
    ) -> Path:
        """Stream each recorded state to ffmpeg and return the saved path."""
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".mp4":
            raise ValueError("filename must be an MP4 basename, such as game.mp4.")
        if not writers.is_available("ffmpeg"):
            raise RuntimeError("MP4 export requires ffmpeg. On Ubuntu: sudo apt install ffmpeg")
        states = trajectory["gamestates"]
        rounds = np.asarray(_get(states, "round"))
        if rounds.ndim < 2 or rounds.shape[1] != 1 or rounds.shape[0] < 1:
            raise ValueError("Render one game at a time: state leaves must have shape (T+1, 1, ...).")
        frame_count = rounds.shape[0]
        winner, result_reason = ("", "")
        if bool(_scalar(_get(states, "done"), frame_count - 1)):
            winner, result_reason = _terminal_result(env, states, frame_count - 1)
        labels = trajectory.get("action_labels")
        if labels is not None and len(labels) != frame_count - 1:
            raise ValueError("Provide one action label per transition (T labels for T+1 states).")
        folder.mkdir(parents=True, exist_ok=True)
        output_path = folder / filename

        ## Headless canvas; retain only the current frame's artists.
        fig = Figure(figsize=(total_size[0], total_size[1]), dpi=dpi, facecolor="#f7f9fc")
        FigureCanvasAgg(fig)
        grid = fig.add_gridspec(1, 2, width_ratios=(1.65, 1), wspace=0.17)
        ax = fig.add_subplot(grid[0, 0])
        panel = fig.add_subplot(grid[0, 1])
        panel.set_axis_off()
        fig.subplots_adjust(left=0.055, right=0.97, bottom=0.13, top=0.9)
        fig.suptitle("MERLIN | Game replay", fontsize=20, fontweight="bold", color="#182b44")

        ## Grid and coloured zones. All coordinates are zero-based cell centres.
        palette = ListedColormap(("#f6e6a5", "#bcd5ee", "#e8bdbe", "#c7ad94", "#d3d5d8"))
        ax.imshow(
            display_bands, origin="lower", cmap=palette, vmin=0, vmax=4,
            extent=(-0.5, width - 0.5, -0.5, height - 0.5),
            interpolation="nearest", alpha=0.8,
        )
        ax.set_xlim(-0.5, width - 0.5)
        ax.set_ylim(-0.5, height - 0.5)
        ax.set_aspect("equal")
        ax.set_xticks(np.arange(width), [_column_name(x) for x in range(width)], fontsize=8)
        ax.set_yticks(np.arange(height), [str(y + 1) for y in range(height)], fontsize=8)
        ax.set_xticks(np.arange(width + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(height + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="#ffffff", linewidth=0.55, alpha=0.85)
        ax.tick_params(which="minor", length=0)
        horizontal_zones = display_bands if height == 24 else zone_map
        for y in range(height):
            for x in range(width):
                if x + 1 < width and zone_map[y, x] != zone_map[y, x + 1]:
                    ax.plot([x + 0.5, x + 0.5], [y - 0.5, y + 0.5], color="#687382", linewidth=1.1)
                if y + 1 < height and horizontal_zones[y, x] != horizontal_zones[y + 1, x]:
                    ax.plot([x - 0.5, x + 0.5], [y + 0.5, y + 0.5], color="#687382", linewidth=1.1)
        if height == 24:
            # Use the displayed band centres, including the four-row grey band.
            for band in np.unique(display_bands):
                rows = np.flatnonzero(display_bands[:, 0] == band)
                centre_y = float(rows.mean())
                zone_row = zone_map[int(centre_y)]
                for zone in np.unique(zone_row):
                    xs = np.flatnonzero(zone_row == zone)
                    ax.text(float(xs.mean()), centre_y, str(int(zone % 5) + 1),
                            ha="center", va="center", fontsize=13, color="#4a5666", alpha=0.8)
        else:
            for zone in np.unique(zone_map):
                ys, xs = np.where(zone_map == zone)
                ax.text(float(xs.mean()), float(ys.mean()), str(int(zone % 5) + 1),
                        ha="center", va="center", fontsize=13, color="#4a5666", alpha=0.8)

        ## Show slope cells and their configured direction vectors.
        if show_slope:
            ax.scatter(slope_x, slope_y, marker="s", s=150, facecolors="none",
                       edgecolors="#55515c", linewidths=0.7, alpha=0.35, zorder=1.5)
            directions = slope_map[slope_y, slope_x]
            ax.quiver(
                slope_x, slope_y, directions[:, 0] * 0.65, directions[:, 1] * 0.65,
                angles="xy", scale_units="xy", scale=1, pivot="middle",
                color="#49434f", width=0.003, alpha=0.35, zorder=1.7,
            )

        legend = [
            Line2D([], [], marker=marker, linestyle="", color=color, label=label, markersize=8)
            for team, _, _, label, marker, color in UNIT_STYLES if show[team]
        ]
        if show["BLUE"]:
            legend.append(Line2D([], [], marker="*", linestyle="", color="#d89400", label="MEU", markersize=11))
        if show_slope:
            legend.append(Line2D([], [], marker=">", linestyle="", color="#49434f",
                                 label="Slope direction", markersize=8))
        if legend:
            fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=9,
                       bbox_to_anchor=(0.5, 0.02))
        status = panel.text(0, 1, "", transform=panel.transAxes, va="top", fontsize=14, color="#182b44")
        action_text = panel.text(0, 0.83, "", transform=panel.transAxes, va="top", fontsize=11, color="#33475e")
        result_text = panel.text(0, 0.73, "", transform=panel.transAxes, va="top", fontsize=10,
                                 fontweight="bold", color="#182b44")
        roster_text = panel.text(0, 0.60, "", transform=panel.transAxes, va="top", fontsize=9,
                                 color="#33475e", family="monospace", linespacing=1.45)
        panel.text(0, 0.025, "Markers are offset slightly where units share a square.\n"
                   "Unit visibility switches are display filters.", transform=panel.transAxes,
                   va="bottom", fontsize=8, color="#687382")
        dynamic: list[Artist] = []

        ##

        def paint_cells(points, color, *, alpha=coverage_alpha):
            points = np.asarray(points, dtype=np.int32).reshape(-1, 2)
            points = points[np.all((points >= 0) & (points < [width, height]), axis=1)]
            for x, y in np.unique(points, axis=0):
                patch = Rectangle(
                    (float(x) - 0.5, float(y) - 0.5), 1, 1,
                    facecolor=color, edgecolor=color, alpha=alpha,
                    linewidth=1.1, zorder=2.2,
                )
                ax.add_patch(patch)
                dynamic.append(patch)

        ##

        def contact_positions(side, specifications, frame):
            arrays = []
            for collection, field in specifications:
                owner = _get(side, collection) if collection else side
                value = _get(owner, field)
                if value is not None:
                    arrays.append(_at(value, frame).reshape(-1, 2))
            return np.concatenate(arrays, axis=0) if arrays else np.empty((0, 2), dtype=np.int32)

        ##

        def draw_action(frame):
            """Use the action and pre-action origin; never rerun sensor rolls."""
            records = trajectory.get("actions")
            if not show_actions or frame == 0 or records is None:
                return ""
            previous = frame - 1
            team_id = int(_at(records["team"], previous).reshape(-1)[0])
            team = "BLUE" if team_id == 0 else "RED"
            if not show[team]:
                return ""
            group, unit_id, action_id, choice = map(int, _at(records[team], previous)[:4])
            if group >= (3 if team == "BLUE" else 2):
                return ""
            side = _get(states, "searcher" if team == "BLUE" else "evader")
            collection = (
                ("type_23_frigates", "merlin_mk2s", "wildcats")[group]
                if team == "BLUE" else ("kilo_ssks", "akula_ssns")[group]
            )
            units = _get(side, collection)
            origin = _at(_get(units, "grid_position"), previous)[unit_id]
            color = "#2378c4" if team == "BLUE" else "#e07a16"
            sensor = ""
            if team == "BLUE" and group == 0 and action_id == 0:
                offsets = np.asarray(env._range_offsets(env.Type_23_Frigate_dict["lfas"], "lfas"))
                paint_cells(origin + offsets, color)
                sensor = "LFAS coverage"
            elif team == "BLUE" and group == 1 and action_id == 3:
                offsets = np.asarray(env._range_offsets(env.Merlin_Mk2_dict["sonar"], "3x3"))
                paint_cells(origin + offsets, color)
                paint_cells([origin], color, alpha=min(1.0, coverage_alpha * 2))
                sensor = "Dip coverage (darker centre square)"
            elif team == "RED" and action_id in (0, 1):
                x, y = map(int, origin)
                ys, xs = np.where(zone_map == zone_map[y, x])
                paint_cells(np.stack((xs, ys), axis=-1), color)
                sensor = "Periscope coverage" if action_id == 0 else "Active-sonar coverage"
            is_attack = (
                (team == "BLUE" and ((group == 0 and action_id == 1) or (group in (1, 2) and action_id == 5)))
                or (team == "RED" and (action_id == 2 or (group == 1 and action_id == 3)))
            )
            if is_attack:
                if team == "BLUE":
                    contacts = contact_positions(side, (
                        ("type_23_frigates", "lfas_contacts"), ("merlin_mk2s", "dip_contacts"),
                    ), previous)
                    target = contacts[choice] if 0 <= choice < len(contacts) else None
                else:
                    cfg = env.Kilo_SSK_dict if group == 0 else env.Akula_SSN_dict
                    weapon = "torpedo" if action_id == 2 else "cruise missile"
                    offsets = np.asarray(env._range_offsets(cfg[weapon], "3x3" if weapon == "torpedo" else "13x13"))
                    contacts = contact_positions(side, (
                        ("", "announced_frigates"),
                        ("kilo_ssks", "periscope_contacts"), ("akula_ssns", "periscope_contacts"),
                        ("kilo_ssks", "active_sensor_contacts"), ("akula_ssns", "active_sensor_contacts"),
                    ), previous)
                    slot = choice - len(offsets)
                    target = origin + offsets[choice] if 0 <= choice < len(offsets) else (
                        contacts[slot] if 0 <= slot < len(contacts) else None
                    )
                if target is not None and np.all((target >= 0) & (target < [width, height])):
                    paint_cells([target], "#db2446", alpha=0.45)
                    arrow = ax.annotate(
                        "", xy=tuple(target), xytext=tuple(origin),
                        arrowprops={"arrowstyle": "->", "color": "#db2446", "lw": 1.8}, zorder=4,
                    )
                    dynamic.append(arrow)
                    dynamic.append(ax.scatter([target[0]], [target[1]], marker="x", s=170,
                                              color="#db2446", linewidths=2, zorder=7))
                    sensor = f"Attack target: {_column_name(int(target[0]))}{int(target[1]) + 1}"
                    opponent = _get(states, "evader" if team == "BLUE" else "searcher")
                    damaged = []
                    for other_team, name, abbreviation, *_ in UNIT_STYLES:
                        if other_team == team:
                            continue
                        targets = _get(opponent, name)
                        health = _get(targets, "health")
                        if health is None:
                            continue
                        before = _at(health, previous).reshape(-1)
                        after = _at(health, frame).reshape(-1)
                        alive = _at(_get(targets, "active"), frame).reshape(-1)
                        for index in np.flatnonzero(after < before):
                            outcome = "damaged" if alive[index] else "destroyed"
                            damaged.append(f"{abbreviation}{index + 1} {outcome}")
                    sensor += "; " + (", ".join(damaged) if damaged else "no damage recorded")
            return sensor

        ##

        def draw_contacts(frame):
            blue = _get(states, "searcher")
            red = _get(states, "evader")
            reports = []
            if show["BLUE"]:
                reports.extend((
                    (_get(_get(blue, "type_23_frigates"), "lfas_contacts"), "#168d56", "D"),
                    (_get(_get(blue, "merlin_mk2s"), "dip_contacts"), "#168d56", "D"),
                    (_get(blue, "rise_contacts"), "#168d56", "D"),
                    (_get(blue, "slameye_contacts"), "#168d56", "D"),
                ))
            if show["RED"]:
                for name in ("kilo_ssks", "akula_ssns"):
                    units = _get(red, name)
                    reports.extend((
                        (_get(units, "periscope_contacts"), "#bd6c16", "o"),
                        (_get(units, "active_sensor_contacts"), "#bd6c16", "o"),
                    ))
                reports.extend((
                    (_get(red, "announced_frigates"), "#bd6c16", "o"),
                    (_get(red, "merlin_squares"), "#bd6c16", "o"),
                    (_get(red, "heli_squares"), "#bd6c16", "o"),
                ))
            for report, color, marker in reports:
                if report is None:
                    continue
                points = _at(report, frame).reshape(-1, 2)
                points = points[np.all((points >= 0) & (points < [width, height]), axis=1)]
                if points.size:
                    points = np.unique(points, axis=0)
                    dynamic.append(ax.scatter(points[:, 0], points[:, 1], s=180, marker=marker,
                                              facecolors="none", edgecolors=color, linewidths=1.4, zorder=4))

        ##

        def draw_frame(frame):
            for artist in dynamic:
                artist.remove()
            dynamic.clear()
            event_description = draw_action(frame)
            entries = []
            roster = []
            for team, name, abbreviation, _, marker, color in UNIT_STYLES:
                if not show[team]:
                    continue
                side = _get(states, "searcher" if team == "BLUE" else "evader")
                units = _get(side, name)
                if units is None:
                    continue
                positions = _at(_get(units, "grid_position"), frame).reshape(-1, 2)
                active = _at(_get(units, "active"), frame).reshape(-1).astype(bool)
                for index, (position, alive) in enumerate(zip(positions, active)):
                    x, y = map(int, position)
                    if not (0 <= x < width and 0 <= y < height):
                        continue
                    label = f"{abbreviation}{index + 1}"
                    is_meu = index == 0 and (
                        (name == "wave_class_rfas" and meu_type == "wave class rfa")
                        or (name == "type_23_frigates" and meu_type == "type 23 frigate")
                    )
                    details = "inactive" if not alive else ""
                    if alive and _get(units, "on_deck") is not None:
                        deck = bool(_at(_get(units, "on_deck"), frame)[index])
                        fuel = float(_at(_get(units, "endurance"), frame)[index])
                        ammo = int(_at(_get(units, "remaining_stingrays"), frame)[index])
                        details = f"{'deck' if deck else 'air'} fuel={fuel:g} ammo={ammo}"
                    elif alive and _get(units, "torpedoes_remaining") is not None:
                        ammo = int(_at(_get(units, "torpedoes_remaining"), frame)[index])
                        details = f"torp={ammo}"
                        if _get(units, "cruise_missiles_remaining") is not None:
                            missiles = int(_at(_get(units, "cruise_missiles_remaining"), frame)[index])
                            details += f" missile={missiles}"
                    roster.append(f"{'*' if is_meu else ' '}{label:<5} {_column_name(x)}{y + 1:<3} {details}")
                    entries.append((x, y, label, marker, color, alive, is_meu))
                    if alive and trail_steps:
                        first = max(0, frame - trail_steps)
                        path = np.asarray(_get(units, "grid_position"))[first:frame + 1, 0, index]
                        visibility = np.asarray(_get(units, "active"))[first:frame + 1, 0, index].astype(bool)
                        path = np.where(visibility[:, None], path, np.nan)
                        line, = ax.plot(path[:, 0], path[:, 1], color=color, alpha=0.35, linewidth=1, zorder=2)
                        dynamic.append(line)

            ## Keep overlapping units distinguishable without changing coordinates.
            counts: dict[tuple[int, int], int] = {}
            slots: dict[tuple[int, int], int] = {}
            for x, y, *_ in entries:
                counts[(x, y)] = counts.get((x, y), 0) + 1
            for x, y, label, marker, color, alive, is_meu in entries:
                key = (x, y)
                slot = slots.get(key, 0)
                slots[key] = slot + 1
                angle = 2 * math.pi * slot / counts[key]
                radius = 0.22 if counts[key] > 1 else 0.0
                px, py = x + radius * math.cos(angle), y + radius * math.sin(angle)
                if is_meu and alive:
                    dynamic.append(ax.scatter([px], [py], s=260, marker="*", color="#e7ad21",
                                              edgecolors="#8f6100", linewidths=0.7, zorder=5))
                dynamic.append(ax.scatter([px], [py], s=65 if alive else 45,
                                          marker=marker if alive else "x", color=color,
                                          alpha=1.0 if alive else 0.35, zorder=6))
                dynamic.append(ax.annotate(label, (px, py), xytext=(4, 5), textcoords="offset points",
                                           fontsize=6, color=color, fontweight="bold", zorder=7))
            if show_contacts:
                draw_contacts(frame)

            done = bool(_scalar(_get(states, "done"), frame))
            team = "BLUE" if int(_scalar(_get(states, "turn"), frame)) == 0 else "RED"
            game_status = f"{winner} WINS" if done else f"To act: {team}"
            result_text.set_text(textwrap.fill(result_reason, width=44) if done else "")
            result_color = "#1463a3" if winner == "BLUE" else "#bf3038"
            status.set_color(result_color if done else "#182b44")
            result_text.set_color(result_color)
            fig.suptitle(
                f"MERLIN | {winner} WINS" if done else "MERLIN | Game replay",
                fontsize=20, fontweight="bold", color=result_color if done else "#182b44",
            )
            if frame == frame_count - 1 and trajectory.get("truncated", False):
                game_status = "Step limit reached (unfinished)"
            status.set_text(
                f"Round {int(_scalar(_get(states, 'round'), frame))} | {game_status}\n"
                f"Time: {float(_scalar(_get(states, 'time'), frame)):g} min\n"
                f"Decision {frame} / {frame_count - 1}"
            )
            if frame == 0:
                description = "Initial deployment"
            elif labels is not None:
                description = str(labels[frame - 1])
            else:
                # Raw action IDs are recorded, but decoding their method-specific
                # representation belongs in the adapter, not in this renderer.
                description = f"Decision {frame} completed"
            description = textwrap.fill(description, width=45)
            if event_description:
                description += "\n" + textwrap.fill(event_description, width=45)
            action_text.set_text(description)
            roster_text.set_text("UNITS (* = MEU)\n\n" + "\n".join(roster))

        ## Stream frames; do not build a list of rendered images in memory.
        writer = FFMpegWriter(
            fps=cast(Any, fps), codec="libx264",
            metadata={"title": "Merlin game replay"},
            extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"],
        )
        try:
            with writer.saving(fig, str(output_path), dpi=dpi):
                for frame in range(frame_count):
                    draw_frame(frame)
                    writer.grab_frame()
                for _ in range(max(0, round(hold_seconds * fps))):
                    writer.grab_frame()
        finally:
            fig.clear()

        return output_path

    ##

    return create_animated_replay


############################################################################################################################
