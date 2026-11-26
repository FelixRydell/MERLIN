
############################################################################################################################
## Values for papers: a generated TeX file of \csname macros
############################################################################################################################
#
# write_values_tex(path, values) writes one line per value:
#
#     \expandafter\gdef\csname val@ppo.target_kl\endcsname{0.03}
#
# Use it in a paper with
#
#     \input{pbt_values.tex}
#     \newcommand{\val}[1]{\ifcsname val@#1\endcsname\csname val@#1\endcsname
#       \else\textbf{??\detokenize{#1}}\fi}
#
# and \num{\val{ppo.target_kl}} (siunitx) or \val{run.batch_size} in the text.

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}

##

def format_value(value: Any) -> str:
    """Numbers stay plain (siunitx \\num formats them); floats get 3 significant digits."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
        text = f"{value:.3g}"
        # 3.15e-05 -> 3.15e-5
        return re.sub(r"e([+-])0*(\d)", lambda m: "e" + ("-" if m[1] == "-" else "") + m[2], text)
    return "".join(_TEX_SPECIAL.get(char, char) for char in str(value))

##

def tex_key(*parts: Any) -> str:
    """Join key parts with dots; spaces become underscores, other unsafe characters are dropped."""
    key = ".".join(str(part).strip().replace(" ", "_") for part in parts)
    return re.sub(r"[^A-Za-z0-9._\-]", "", key)

##

def flatten(prefix: str, mapping: Mapping[str, Any], *, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    """Flatten nested mappings into dotted keys; lists become one key per element."""
    values: dict[str, Any] = {}
    for name, value in mapping.items():
        if name in skip:
            continue
        key = tex_key(prefix, name)
        if isinstance(value, Mapping):
            values.update(flatten(key, value))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                if isinstance(item, Mapping):
                    values.update(flatten(tex_key(key, index), item))
                else:
                    values[tex_key(key, index)] = item
        else:
            values[key] = value
    return values

##

def write_values_tex(path: Path, values: Mapping[str, Any], *, header: str = "") -> None:
    """Write every value as \\expandafter\\gdef\\csname val@<key>\\endcsname{<value>}."""
    lines = ["% Generated file: do not edit; it is overwritten by the next run."]
    lines += [f"% {line}" for line in header.splitlines()]
    lines += [
        "% Use: \\input{this file} and",
        "%   \\newcommand{\\val}[1]{\\ifcsname val@#1\\endcsname\\csname val@#1\\endcsname",
        "%     \\else\\textbf{??\\detokenize{#1}}\\fi}",
        "",
    ]
    for key in sorted(values):
        lines.append(f"\\expandafter\\gdef\\csname val@{tex_key(key)}\\endcsname{{{format_value(values[key])}}}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)   # a paper build never sees a half-written file
