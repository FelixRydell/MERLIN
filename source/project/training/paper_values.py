
############################################################################################################################
## Values for papers: a generated TeX file of \csname macros
############################################################################################################################
#
# write_values_tex(path, values, method=method_tag(run_config)) writes one line per value,
# every key starting with the run's method tag ("ppo" or "ata"; see method_tag):
#
#     \expandafter\gdef\csname val@ata.pbt.ppo.target_kl\endcsname{0.03}
#
# Use it in a paper with
#
#     \input{pbt_values.tex}
#     \newcommand{\val}[1]{\ifcsname val@#1\endcsname\csname val@#1\endcsname
#       \else\textbf{??\detokenize{#1}}\fi}
#
# and \val{ppo.pbt.learning_rate.BLUE} or $\eta = \val{ata.pbt.learning_rate.BLUE}$ in the text.

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_TEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
                "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}

##

SIGNIFICANT_DIGITS = 5

##

def format_value(value: Any) -> str:
    """Floats: 5 significant digits, trailing zeros dropped.

    |x| < 1e-3 or >= 1e4 becomes \\ensuremath{2.5235 \\times 10^{-5}} (works in
    text and math mode); other floats stay decimal (0.99, 0.0079245, 67.188).
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return "\\ensuremath{\\mathrm{NaN}}" if math.isnan(value) else ("\\ensuremath{\\infty}" if value > 0 else "\\ensuremath{-\\infty}")
        if value != 0 and not 1e-3 <= abs(value) < 1e4:
            mantissa, exponent = f"{value:.{SIGNIFICANT_DIGITS - 1}e}".split("e")
            mantissa = mantissa.rstrip("0").rstrip(".")
            return f"\\ensuremath{{{mantissa} \\times 10^{{{int(exponent)}}}}}"
        text = f"{value:.{SIGNIFICANT_DIGITS}g}"
        return text if "e" not in text else f"{value:.{SIGNIFICANT_DIGITS}f}".rstrip("0").rstrip(".")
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

METHOD_TAGS = {"ppo_baseline": "ppo", "ataraxos": "ata"}

def method_tag(run_config: Mapping[str, Any]) -> str:
    """"ppo" or "ata" when both teams use that method; "<BLUE tag>-<RED tag>" (e.g. "ata-ppo") otherwise."""
    blue, red = (METHOD_TAGS.get(name, name) for name in (
        run_config.get("BLUE method", "ppo_baseline"), run_config.get("RED method", "ppo_baseline"),
    ))
    return tex_key(blue if blue == red else f"{blue}-{red}")

##

def write_values_tex(path: Path, values: Mapping[str, Any], *, method: str | None, header: str = "") -> None:
    """Write every value as \\expandafter\\gdef\\csname val@<method>.<key>\\endcsname{<value>}.

    method=None: the file holds several methods and every key already starts with its tag.
    """
    if method is not None and (not method or "." in method):
        raise ValueError("method must be a tag such as 'ppo' or 'ata' (see method_tag).")
    prefix = "" if method is None else f"{method}."
    lines = ["% Generated file: do not edit; it is overwritten by the next run."]
    lines += [f"% {line}" for line in header.splitlines()]
    if method is not None:
        lines.append(f"% Every key starts with the method tag {method!r}: \\val{{{method}.<key>}}.")
    lines += [
        "% Use: \\input{this file} and",
        "%   \\newcommand{\\val}[1]{\\ifcsname val@#1\\endcsname\\csname val@#1\\endcsname",
        "%     \\else\\textbf{??\\detokenize{#1}}\\fi}",
        "",
    ]
    for key in sorted(values):
        lines.append(
            f"\\expandafter\\gdef\\csname val@{prefix}{tex_key(key)}\\endcsname{{{format_value(values[key])}}}"
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)   # a paper build never sees a half-written file
