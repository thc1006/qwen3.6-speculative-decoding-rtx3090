#!/usr/bin/env python3
"""Draw the front page's figures from docs/readme/figure_data.json.

    python3 analysis/readme_frontpage.py --write   # recompute the data first
    python3 docs/readme/generate_figures.py        # then draw

Each figure is written in four layouts: wide and narrow, light and dark. The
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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = (HERE / "figure_data.json").read_bytes()
DATA = json.loads(RAW)
# Every label comes from the data file, and nothing else in the repository is
# imported, so the data and this script are all a figure depends on.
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
             "blue": "#4ea7e6", "orange": "#f0883e", "grey": "#8b949e"},
}


def percent(value: float, _pos=None) -> str:
    return "0%" if value == 0 else f"{value:+.0f}%".replace("-", "−")


def canvas(theme: dict, size: tuple[float, float], title: str, subtitle: str):
    fig = plt.figure(figsize=size, facecolor=theme["bg"])
    height = size[1]
    fig.text(0.03, 1 - 0.12 / height, title, color=theme["ink"], fontsize=11.5,
             fontweight="bold", va="top", linespacing=1.3)
    lines = title.count("\n") + 1
    fig.text(0.03, 1 - (0.12 + 0.22 * lines + 0.04) / height, subtitle, color=theme["muted"],
             fontsize=8.5, va="top", linespacing=1.4)
    return fig


def axes(fig, theme: dict, rect: tuple[float, float, float, float]):
    ax = fig.add_axes(rect, facecolor=theme["bg"])
    ax.tick_params(colors=theme["muted"], labelsize=8.5, length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.grid(True, color=theme["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    return ax


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def label(ax, theme: dict, x, y, text, **kw):
    """Text with the background behind it, so grid lines do not cross letters."""
    kw.setdefault("color", theme["ink"])
    kw.setdefault("va", "center")
    ax.text(x, y, text, bbox={"facecolor": theme["bg"], "edgecolor": "none", "pad": 1.0},
            zorder=6, **kw)


def footer(fig, theme: dict, text: str, inches: float):
    fig.text(0.03, inches / fig.get_figheight(), text, color=theme["muted"], fontsize=8,
             va="bottom", linespacing=1.5)


def save(fig, stem: str, theme_name: str, narrow: bool):
    name = stem + ("_narrow" if narrow else "") + ("_dark" if theme_name == "dark" else "")
    fig.savefig(OUT / f"{name}.svg", facecolor=fig.get_facecolor(),
                metadata={"Description": SOURCE, "Date": None, "Creator": "generate_figures.py"})
    plt.close(fig)


def colour(theme: dict, change: float) -> str:
    return theme["blue"] if change > 1 else theme["orange"] if change < -1 else theme["grey"]


def methods(theme_name: str, narrow: bool):
    t = THEMES[theme_name]
    rows = DATA["o2"]["rows"]
    if narrow:
        fig = canvas(t, (3.75, 7.57), "Decode speed against no\nspeculation, run O2",
                     "Qwen3.6 UD-Q4_K_XL, one RTX 3090")
        ax = axes(fig, t, (0.06, 0.211, 0.88, 0.657))
        step = 1.35
    else:
        fig = canvas(t, (8.38, 4.77), "Decode speed against no speculation, run O2",
                     "Qwen3.6 UD-Q4_K_XL on one RTX 3090, llama.cpp 3737e4137")
        ax = axes(fig, t, (0.25, 0.2, 0.53, 0.617))
        step = 1.0
    ys = [(len(rows) - 1 - i) * step for i in range(len(rows))]
    ax.set_xlim(-80, 32)
    ax.set_xticks([-75, -50, -25, 0, 25])
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    ax.set_ylim(-0.6, ys[0] + (0.85 if narrow else 0.6))
    ax.axvline(0, color=t["muted"], linewidth=0.9, linestyle=(0, (3, 3)), zorder=2)
    for r, y in zip(rows, ys):
        name, change = NAMES[r["arm"]], r["change_pct"]
        if r["arm"] == "baseline":
            ax.scatter(0, y, s=30, marker="D", color=t["ink"], zorder=5)
            value = "reference"
        else:
            low, high = r["ci95_pct"]
            ax.errorbar(change, y, xerr=[[change - low], [high - change]], fmt="o",
                        color=colour(t, change), markersize=5.5, capsize=2.5, zorder=5)
            value = f"{signed(change)}%"
        if narrow:
            label(ax, t, -80, y + 0.42, name, fontsize=8.6)
            label(ax, t, 32, y + 0.42, f"{value}, {r['tok_s']:.0f} tok/s", fontsize=8.2, ha="right")
        else:
            label(ax, t, 1.14, y, f"{r['tok_s']:.1f}", transform=ax.get_yaxis_transform(),
                  fontsize=9.5, ha="right")
            label(ax, t, 1.38, y, value, transform=ax.get_yaxis_transform(), fontsize=9.5,
                  ha="right", fontweight="bold")
    if narrow:
        ax.set_yticks([])
    else:
        ax.set_yticks(ys, labels=[NAMES[r["arm"]] for r in rows])
        for tick in ax.get_yticklabels():
            tick.set_color(t["ink"])
            tick.set_fontsize(9.5)
        for x, head in ((1.14, "tok/s"), (1.38, "change")):
            ax.text(x, 1.02, head, color=t["muted"], fontsize=8.5, ha="right",
                    va="bottom", transform=ax.transAxes)
    # The drafter arms did not keep the baseline's placement (ERRATA A20).
    held = DATA["memory"]["o2"]
    less = [held["baseline"] - held[r["arm"]] for r in rows if r["arm"].startswith("spec-")]
    span = f"{min(less):,.0f} to {max(less):,.0f} MiB"
    footer(fig, t, "Nine blocks, ten prompts, thinking on, 300-token replies.\n"
                   "95% intervals over blocks are narrower than the markers.\n"
                   f"DFlash, MTP and external draft: {span} less of the target on the GPU than no speculation."
           if not narrow else
           "Nine blocks, ten prompts, thinking on,\n300-token replies. 95% intervals are\n"
           "narrower than the markers. DFlash, MTP\nand external draft had "
           f"{min(less):,.0f} to\n{max(less):,.0f} MiB less of the target on the GPU\nthan no speculation.", 0.08)
    save(fig, "methods", theme_name, narrow)


def invocations(theme_name: str, narrow: bool):
    t = THEMES[theme_name]
    rows = DATA["twelve"]["rows"]
    if narrow:
        fig = canvas(t, (3.75, 5.3), "DFlash at depth 2 in twelve\nruns on 26 August",
                     "Against no speculation in the\nsame run")
        ax = axes(fig, t, (0.12, 0.233, 0.62, 0.573))
        value_x = 1.30
    else:
        fig = canvas(t, (8.38, 4.77), "DFlash at depth 2 in twelve runs on 26 August",
                     "Each run against no speculation measured in the same run")
        ax = axes(fig, t, (0.09, 0.219, 0.70, 0.598))
        value_x = 1.16
    ys = list(range(len(rows) - 1, -1, -1))
    ax.set_xlim(0, 30)
    ax.set_xticks([0, 10, 20, 30])
    ax.xaxis.set_major_formatter(FuncFormatter(percent))
    ax.set_ylim(-0.6, len(rows) - 0.4)
    for r, y in zip(rows, ys):
        ax.scatter(r["change_pct"], y, s=34, marker="s" if r["timed_build"] else "o",
                   color=t["blue"], zorder=5)
        label(ax, t, value_x, y, f"{signed(r['change_pct'])}%",
              transform=ax.get_yaxis_transform(), fontsize=8.8, ha="right")
    ax.set_yticks(ys, labels=[r["tag"] for r in rows])
    for tick in ax.get_yticklabels():
        tick.set_color(t["ink"])
    whole, dflash = DATA["twelve"]["target_mib"]
    less = f"{whole - dflash:,.0f} MiB"
    footer(fig, t, "Squares are builds with timers added. The spread is what was observed,\n"
                   "not a confidence interval.\n"
                   f"In all twelve, DFlash had {less} less of the target on the GPU than the baseline."
           if not narrow else
           "Squares are builds with timers added.\nThe spread is what was observed,\n"
           f"not a confidence interval. In all twelve,\nDFlash had {less} less of the\n"
           "target on the GPU than the baseline.", 0.08)
    save(fig, "invocations", theme_name, narrow)


def placement(theme_name: str, narrow: bool):
    t = THEMES[theme_name]
    rows = DATA["placement"]["rows"]
    if narrow:
        fig = canvas(t, (3.75, 4.0), "Server on performance or\nefficiency cores, run Y",
                     "i9-13900K host, one RTX 3090")
        ax = axes(fig, t, (0.06, 0.30, 0.88, 0.385))
    else:
        fig = canvas(t, (8.38, 3.07), "Server on performance or efficiency cores, run Y",
                     "i9-13900K host, one RTX 3090, twelve blocks")
        ax = axes(fig, t, (0.17, 0.273, 0.79, 0.416))
    ax.set_xlim(0, 160)
    ax.set_xticks([0, 40, 80, 120, 160])
    ax.set_ylim(-0.6, 1.7)
    names = [NAMES[r["arm"]] for r in rows]
    for r, y in zip(rows, (1, 0)):
        fast, slow = r["p_tok_s"], r["e_tok_s"]
        ax.plot([slow, fast], [y, y], color=t["grey"], linewidth=1.6, zorder=3)
        ax.scatter(fast, y, s=36, color=t["blue"], zorder=5)
        ax.scatter(slow, y, s=36, color=t["orange"], zorder=5)
        label(ax, t, slow - 4, y, f"{slow:.1f}", ha="right", fontsize=9)
        label(ax, t, fast + 4, y, f"{fast:.1f}", ha="left", fontsize=9)
        if narrow:
            label(ax, t, 0, y + 0.38, NAMES[r["arm"]], fontsize=8.6)
    if narrow:
        ax.set_yticks([])
    else:
        ax.set_yticks((1, 0), labels=names)
        for tick in ax.get_yticklabels():
            tick.set_color(t["ink"])
            tick.set_fontsize(9.5)
    handles = [Line2D([], [], marker="o", linestyle="", color=t["blue"], label="performance cores"),
               Line2D([], [], marker="o", linestyle="", color=t["orange"], label="efficiency cores")]
    fig.legend(handles=handles, loc="lower left",
               bbox_to_anchor=(0.02, 0.70 if narrow else 0.70), ncol=2, frameon=False,
               fontsize=8, labelcolor=t["muted"], handletextpad=0.3, columnspacing=1.0)
    # Both arms had part of the target in host memory, by their memory use.
    footer(fig, t, "Decode speed in tokens per second, averaged over the blocks.\n"
                   "By memory use, the CPU computed part of the target in both arms."
           if not narrow else
           "Decode speed in tokens per second,\naveraged over the blocks. By memory\n"
           "use, the CPU computed part of the\ntarget in both arms.", 0.08)
    save(fig, "placement", theme_name, narrow)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for theme_name in THEMES:
        for narrow in (False, True):
            for draw in (methods, invocations, placement):
                draw(theme_name, narrow)
    root = HERE.parents[1]
    drawn = [Path(__file__).resolve(), *sorted(OUT.glob("*.svg"))]
    (HERE / "figures.sha256").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root).as_posix()}\n"
        for p in drawn), encoding="utf-8")
    print(f"wrote {len(drawn) - 1} SVGs to {OUT}")


if __name__ == "__main__":
    main()
