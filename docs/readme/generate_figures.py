#!/usr/bin/env python3
"""Draw the front page's figure from docs/readme/figure_data.json.

    python3 analysis/readme_frontpage.py --write   # recompute the data first
    python3 docs/readme/generate_figures.py        # then draw

The figure is written in four layouts: wide and narrow, light and dark. The
narrow canvas is smaller so its type stays readable on a phone. Text is drawn
as paths, so the layout does not depend on the reader's fonts. Each file
records the SHA-256 of the data it was drawn from, which
analysis/readme_frontpage.py --check compares.

Needs matplotlib (requirements-plot.lock).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as Outline  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = (HERE / "figure_data.json").read_bytes()
DATA = json.loads(RAW)
# The numbers and the settings' names come from the data file, and nothing else
# in the repository is imported, so the data and this script are all the figure
# depends on.
NAMES = DATA["names"]
SOURCE = "Drawn from docs/readme/figure_data.json, sha256 " + hashlib.sha256(RAW).hexdigest()
OUT = HERE / "figures"

plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path",
                     "svg.hashsalt": "qwen36-front-page", "axes.unicode_minus": True})

# blue: faster than the reference; orange: slower; grey: level with it
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#1f2328", "muted": "#59636e", "grid": "#e4e8ec",
              "blue": "#0072b2", "orange": "#c0561a", "grey": "#7d8590"},
    "dark": {"bg": "#0d1117", "ink": "#e6edf3", "muted": "#9198a1", "grid": "#2a3139",
             "blue": "#338ced", "orange": "#e76624", "grey": "#8b949e"},
}


def save(fig, stem: str, theme_name: str, narrow: bool):
    name = stem + ("_narrow" if narrow else "") + ("_dark" if theme_name == "dark" else "")
    fig.savefig(OUT / f"{name}.svg", facecolor=fig.get_facecolor(),
                metadata={"Description": SOURCE, "Date": None, "Creator": "generate_figures.py"})
    plt.close(fig)


def colour(theme: dict, change: float) -> str:
    return theme["blue"] if change > 1 else theme["orange"] if change < -1 else theme["grey"]


def signed(value: float, digits: int = 0) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


# The rows by the kind of drafting, so that the eye compares kinds first.
GROUPS = (
    (("Drafters made for this model",), ("spec-dflash-n2", "spec-mtp-n2", "spec-dflash-n4")),
    (("n-gram: guesses from text already seen,", "with no draft model"),
     ("ngram-map-k4v-m8", "ngram-mod-n24", "ngram-cache")),
    (("A small general model as the drafter", "(Qwen3.5-0.8B)"), ("spec-draft-n8", "spec-draft-n1")),
)


def bar(fig, x0: float, x1: float, y: float, height: float, color: str) -> None:
    """A bar in inches from the baseline at x0 to x1, its data end rounded."""
    r = min(0.035, abs(x1 - x0), height / 2)
    d = r if x1 >= x0 else -r
    top, low = y + height / 2, y - height / 2
    verts = [(x0, top), (x1 - d, top), (x1, top), (x1, top - r), (x1, low + r),
             (x1, low), (x1 - d, low), (x0, low), (x0, top)]
    codes = [Outline.MOVETO, Outline.LINETO, Outline.CURVE3, Outline.CURVE3, Outline.LINETO,
             Outline.CURVE3, Outline.CURVE3, Outline.LINETO, Outline.CLOSEPOLY]
    fig.add_artist(PathPatch(Outline(verts, codes), facecolor=color, edgecolor="none",
                             transform=fig.dpi_scale_trans, zorder=3))


def line(fig, x0, y0, x1, y1, color, width, dashes=None) -> None:
    style = (0, dashes) if dashes else "-"
    fig.add_artist(plt.Line2D([x0, x1], [y0, y1], color=color, linewidth=width, linestyle=style,
                              transform=fig.dpi_scale_trans, zorder=2))


def text(fig, x, y, s, color, size, ha="left", va="center", bold=False, back=None):
    box = {"facecolor": back, "edgecolor": "none", "pad": 1.0} if back else None
    fig.text(x, y, s, transform=fig.dpi_scale_trans, color=color, fontsize=size, ha=ha, va=va,
             fontweight="bold" if bold else "normal", bbox=box, zorder=5, linespacing=1.45)


def methods(theme_name: str, narrow: bool):
    t = THEMES[theme_name]
    rows = {r["arm"]: r for r in DATA["o2"]["rows"]}
    base = rows.pop("baseline")
    shown = [arm for _, arms in GROUPS for arm in arms]
    assert sorted(shown) == sorted(rows), "the figure's groups are not the run's settings"
    # what the title and the note under the figure say, held to the data
    faster = {a for a, r in rows.items() if r["change_pct"] > 0}
    assert faster == set(GROUPS[0][1]), "another setting than DFlash and MTP was faster"
    assert all((r["ci95_pct"][1] - r["ci95_pct"][0]) / 2 < 1 for r in rows.values()), \
        "an interval is wider than a point each way"
    held = DATA["memory"]["o2"]
    less = [held["baseline"] - held[a] for a in shown if a.startswith("spec-")]
    span = f"{min(less):,.0f} to {max(less):,.0f} MiB"
    spread = f"{signed(DATA['twelve']['min_pct'])}% to {signed(DATA['twelve']['max_pct'])}%"
    # "with short drafts" in the title: in the draft-depth runs these deeper drafts were slower
    low, high = DATA["o2"]["prompt_tokens"]
    assert high < 100, "the figure calls the prompts short"
    deep = {r["name"]: r["change_pct"] for r in DATA["depth"]["rows"]}
    assert all(deep[name][depth] < 0 for name, depth in (("DFlash", "6"), ("DFlash", "8"), ("MTP", "8"))), \
        "deeper drafts are no longer slower"

    if narrow:
        width = 3.75
        title = "Only DFlash and MTP, with short\ndrafts, made Qwen3.6 faster"
        subtitle = ("Change in decode speed against no\nspeculation on ten short prompts: one\n"
                    "request at a time, thinking on,\none RTX 3090.")
        note = (f"Run O2: ten prompts of {low} to {high}\ntokens, 300-token replies, nine\n"
                "blocks; each 95% interval over the\nblocks is within 1 point either way.\n"
                "UD-Q4_K_XL, llama.cpp 3737e4137.\n"
                f"Over twelve runs on 26 August,\nDFlash at depth 2 gave {spread}.\n"
                f"DFlash, MTP and the external draft\nmodel had {span} less\n"
                "of the target on the GPU than with no\nspeculation; the bars include that cost.")
        left, right, lo, hi = 0.12, 3.66, -92.0, 45.0
        pitch, head_line, top, note_h = 0.4, 0.17, 1.70, 1.88
    else:
        width = 8.38
        title = "Only DFlash and MTP, with short drafts, made Qwen3.6 faster"
        subtitle = ("Change in decode speed against no speculation on ten short prompts: one request at a time, "
                    "thinking on, one RTX 3090.")
        note = (f"Run O2: ten prompts of {low} to {high} tokens, 300-token replies, nine blocks; each 95% interval over "
                "the blocks\nis within 1 point either way. UD-Q4_K_XL, llama.cpp 3737e4137.\n"
                f"Over twelve runs on 26 August, DFlash at depth 2 gave {spread}.\n"
                f"DFlash, MTP and the external draft model had {span} less of the target on the "
                "GPU than with no\nspeculation; the bars include that cost.")
        left, right, lo, hi = 2.0, 8.12, -90.0, 34.0
        pitch, head_line, top, note_h = 0.29, 0.19, 1.0, 1.06

    # a wide canvas has room for each group's name on one line
    groups = [(head if narrow else (" ".join(head),), arms) for head, arms in GROUPS]
    # measure the height first: the canvas is as tall as its parts
    body = sum(len(head) * head_line + 0.12 + pitch * len(arms) for head, arms in groups)
    height = top + body + 0.34 + note_h
    fig = plt.figure(figsize=(width, height), dpi=72, facecolor=t["bg"])
    zero = left + (0 - lo) / (hi - lo) * (right - left)

    def at(value: float) -> float:
        return left + (value - lo) / (hi - lo) * (right - left)

    text(fig, 0.12, height - 0.12, title, t["ink"], 12.5, va="top", bold=True)
    text(fig, 0.12, height - (0.68 if narrow else 0.46), subtitle, t["muted"], 8.8, va="top")
    plot_top = height - top
    text(fig, zero, plot_top + 0.11, f"no speculation, {base['tok_s']:.1f} tok/s", t["muted"], 8.5,
         ha="right" if narrow else "center")
    plot_low = plot_top - body
    for tick in (-75, -50, -25, 25):
        line(fig, at(tick), plot_low, at(tick), plot_top, t["grid"], 0.8)
    line(fig, zero, plot_low - 0.02, zero, plot_top, t["muted"], 1.2, (4, 3))
    for tick in (-75, -50, -25, 0, 25):
        label_ = "0%" if tick == 0 else f"{signed(tick)}%"
        text(fig, at(tick), plot_low - 0.15, label_, t["muted"], 8.5, ha="center")

    y = plot_top
    for head, arms in groups:
        y -= 0.06
        for part in head:
            text(fig, 0.12, y - head_line / 2, part, t["ink"], 9.2, bold=True, back=t["bg"])
            y -= head_line
        y -= 0.06
        for arm in arms:
            r = rows[arm]
            change = r["change_pct"]
            value = f"{signed(change, 0 if abs(change) >= 1 else 1)}%"
            if narrow:
                text(fig, left, y - 0.11, NAMES[arm], t["ink"], 8.8, back=t["bg"])
                mid = y - 0.28
            else:
                mid = y - pitch / 2
                text(fig, 0.3, mid, NAMES[arm], t["ink"], 9.5)
            end = at(change)
            bar(fig, zero, end, mid, 0.13, colour(t, change))
            text(fig, end + (0.05 if change > 0 else -0.05), mid, value, t["ink"], 9.5,
                 ha="left" if change > 0 else "right", bold=True, back=t["bg"])
            y -= pitch

    text(fig, 0.12, 0.08, note, t["muted"], 8.2, va="bottom")
    save(fig, "methods", theme_name, narrow)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for theme_name in THEMES:
        for narrow in (False, True):
            methods(theme_name, narrow)
    root = HERE.parents[1]
    drawn = [Path(__file__).resolve(), *sorted(OUT.glob("*.svg"))]
    (HERE / "figures.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n"
        for p in drawn), encoding="utf-8")
    print(f"wrote {len(drawn) - 1} SVGs to {OUT}")


if __name__ == "__main__":
    main()
