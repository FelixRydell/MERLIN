
#########################################################################################################################
## Apply the small state-schema and initial deck-alert updates required by this GUI
#########################################################################################################################

import ast
from pathlib import Path
import argparse
import shutil

##

def update(root, check=False):
    classes_path = root / "source/project/environment/classes.py"
    merlin_path = root / "source/project/environment/merlin.py"
    if not classes_path.is_file() or not merlin_path.is_file():
        raise ValueError("Run from the project root, or pass --project-root.")

    original = classes_path.read_text()
    lines = original.splitlines(True)
    insertions = []
    for node in ast.parse(original).body:
        if isinstance(node, ast.ClassDef) and node.name in ("Merlin_Mk2", "Wildcat"):
            names = {n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
            missing = []
            count = "N_me" if node.name == "Merlin_Mk2" else "N_wi"
            if "has_flown" not in names:
                missing.append(f"    has_flown: jnp.ndarray # (B, {count}): whether ever launched successfully\n")
            if "stingrays_fired_this_turn" not in names:
                missing.append(f"    stingrays_fired_this_turn: jnp.ndarray # (B, {count}): torpedoes fired this round\n")
            if missing:
                insertions.append((node.end_lineno, "\n" + "".join(missing)))
    for line, text in sorted(insertions, reverse=True):
        lines.insert(line, text)
    classes = "".join(lines)

    original_merlin = merlin_path.read_text()
    lines = original_merlin.splitlines(True)
    edits = []
    found = set()
    for node in ast.walk(ast.parse(original_merlin)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id not in ("Merlin_Mk2", "Wildcat"):
            continue
        for keyword in node.keywords:
            if keyword.arg != "deck_alert_time_left":
                continue
            value = keyword.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "zeros":
                name = node.func.id
                source = "".join(lines[value.lineno - 1:value.end_lineno])
                indent = " " * keyword.col_offset
                count = "N_me" if name == "Merlin_Mk2" else "N_wi"
                replacement = (f'{indent}deck_alert_time_left = jnp.full(\n'
                               f'{indent}    (B, self.{count}),\n'
                               f'{indent}    self.{name}_dict["maximum time at deck alert"],\n'
                               f'{indent}    dtype=jnp.int32\n'
                               f'{indent}),\n')
                # Only replace the complete known constructor keyword, never a timer update.
                if not source.lstrip().startswith("deck_alert_time_left = jnp.zeros("):
                    raise ValueError("Unexpected deck-alert initialiser. Review merlin.py manually.")
                edits.append((keyword.lineno - 1, value.end_lineno, replacement))
                found.add(name)
            elif isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "full":
                found.add(node.func.id)
    if found != {"Merlin_Mk2", "Wildcat"}:
        raise ValueError("Could not recognise both aircraft deck-alert initialisers; no files changed.")
    for start, end, replacement in sorted(edits, reverse=True):
        lines[start:end] = [replacement]
    merlin = "".join(lines)
    merlin = merlin.replace(
        '"""Deploy fully fuelled, armed aircraft; initial launch requires AF/BF."""',
        '"""Deploy fully fuelled, armed aircraft with the full deck-alert allowance."""'
    )
    ## Restrict merchants to the same configured BLUE deployment rows
    merlin = merlin.replace(
        'for positions in (sampled_sea_dep.sample_pos_fr, sampled_sea_dep.sample_pos_wa):',
        'for positions in (sampled_sea_dep.sample_pos_fr, sampled_sea_dep.sample_pos_wa, sampled_sea_dep.sample_pos_mv):'
    )

    ## Controlled BLUE ships may remain stationary, independent of acoustic speed categories
    old_speed = '''            valid_speed = jnp.any(
                speed[..., None] == allowed_speeds,
                axis=-1
            )'''
    new_speed = '''            valid_speed = (speed == 0) | jnp.any(
                speed[..., None] == allowed_speeds,
                axis=-1
            )'''
    if old_speed not in merlin and new_speed not in merlin:
        raise ValueError("Could not recognise BLUE speed validation; no files changed.")
    merlin = merlin.replace(old_speed, new_speed)

    ## Comms exposure is resolved before the new WSM depth allocation takes effect
    old_depth = '''                & jnp.all(
                    ~active | (depth == 0),
                    axis=1,
                    keepdims=True
                )
'''
    merlin = merlin.replace(old_depth, '')
    ast.parse(classes)
    ast.parse(merlin)
    if check:
        print("Updates needed" if classes != original or merlin != original_merlin else "Already current")
        return
    for path, before, after in ((classes_path, original, classes), (merlin_path, original_merlin, merlin)):
        if after != before:
            backup = path.with_name(path.name + ".before_gui")
            if not backup.exists():
                shutil.copy2(path, backup)
            path.write_text(after)
            print("Updated", path)
    print("Environment preparation complete. Existing backups were preserved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the existing Merlin environment for the debug GUI.")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    update(args.project_root.resolve(), check=args.check)
