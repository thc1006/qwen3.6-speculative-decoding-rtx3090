#!/usr/bin/env python3
"""Recompute every measured figure on the front page from the request records.

    python3 analysis/readme_frontpage.py --check   # exit 1 on any difference
    python3 analysis/readme_frontpage.py --write   # rewrite the blocks and data

The front page is .github/README.md, which GitHub shows in place of the root
README. The root README stays as the v4.2 audit left it: analysis/verify_claims.py
reads it and is bound to that release.

Each measured figure on the front page sits between <!-- BEGIN:name --> and
<!-- END:name --> markers. This script builds those blocks from the committed
arm-runs, compares them with the page, and writes docs/readme/figure_data.json,
which docs/readme/generate_figures.py draws. Each SVG records the SHA-256 of
the data file it was drawn from. The GPU memory figures come from the server
logs, through docs/readme/placement.json (analysis/placement_from_logs.py).

Standard library and this repository's analysis modules only.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_blocks  # noqa: E402
import placement_from_logs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = ".github/README.md"
DATA = "docs/readme/figure_data.json"
FIGURES = "docs/readme/figures"
V4 = "v4_audit_2026_08_25/data"
V5 = "v5_pinning_2026_09_26/data"
COUNTERS = V4 + "/acceptance_counter_comparison.json"

O2 = "matrix_O2_latin_20260826_153711"
# The twelve runs of spec-dflash-n2 in ERRATA A16: same memory policy, models
# and prompts, all on 2026-08-26.
TWELVE = (
    ("M1", "matrix_M1_20260826_075816"),
    ("O", "matrix_O_headtohead_20260826_081806"),
    ("O2", O2),
    ("T", "matrix_T_timers_20260826_182639"),
    ("T3", "matrix_T3_timers_20260826_203251"),
    ("O3", "matrix_O3_latin_20260826_203251"),
    *((f"U{i}", f"matrix_U{i}_dflashvar_20260826_210153") for i in range(1, 7)),
)
# libllama-server-impl.so of the build with timers added to the source.
TIMED_LIBRARY = "ce94855f4f2d82ba4d93abc3e909ca45085133798e29c6f54d2a55c6afbcbc9e"
# Requests in flight -> run directory, one row of the table per setting.
CONCURRENCY = (
    ("spec-draft-n8", {1: "matrix_I2_conc1_20260826_014750",
                       4: "matrix_I2_conc4_20260826_014750",
                       8: "matrix_I2_conc8_20260826_014750"}),
    ("spec-dflash-n4", {1: "matrix_K1_sweep_20260826_025615",
                        4: "matrix_K_conc4_20260826_025615",
                        8: "matrix_K_conc8_20260826_025615"}),
    ("spec-mtp-n2", {1: "matrix_M1_20260826_075816",
                     4: "matrix_M2_conc4_20260826_081806",
                     8: "matrix_M2_conc8_20260826_081806"}),
)
# Draft depth -> arm, one request at a time, one run per drafter. M1's MTP at
# depth 4 did not replicate (ERRATA A14), so it is not a figure here.
DEPTH = (
    ("DFlash", "matrix_K1_sweep_20260826_025615",
     {n: f"spec-dflash-n{n}" for n in (1, 2, 3, 4, 6, 8)}),
    ("MTP", "matrix_M1_20260826_075816",
     {n: f"spec-mtp-n{n}" for n in (1, 2, 8)}),
)
RUN_P = "matrix_P_extended_20260826_110747"
W2_SESSIONS = tuple(f"matrix_W2_s{i}_20260830_220554" for i in range(1, 13))
W2_ARMS = ("spec-dflash-n2", "spec-mtp-n2", "spec-dflash-n4", "spec-draft-n8")
RUN_Y = "matrix_Y_pinning_20260926_131110"
P_CORES, E_CORES = "0,2,4,6,8,10,12,14", "16-23"

NAMES = {
    "spec-dflash-n2": "DFlash, depth 2",
    "spec-mtp-n2": "MTP, depth 2",
    "spec-dflash-n4": "DFlash, depth 4",
    "baseline": "No speculation",
    "ngram-map-k4v-m8": "n-gram map",
    "ngram-mod-n24": "n-gram mod",
    "ngram-cache": "n-gram cache",
    "spec-draft-n8": "External draft, depth 8",
    "spec-draft-n1": "External draft, depth 1",
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def manifest(run: Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def arms(run: Path, only: tuple[str, ...] | None = None) -> dict[str, dict[int, dict]]:
    """arm -> repeat -> arm-run record."""
    out: dict[str, dict[int, dict]] = {}
    for path in sorted(run.glob("*__rep*.json")):
        name = path.name.rsplit("__rep", 1)[0]
        if only and name not in only:
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        require(record["arm"] == name and not record.get("crashed"), str(path))
        require(record["repeat"] not in out.setdefault(name, {}),
                f"two arm-runs for one repeat: {path}")
        require(len(record["rows"]) > 0, f"no requests: {path}")
        out[name][record["repeat"]] = record
    require(bool(out), f"no arm-runs under {run}")
    return out


def rows_of(records: dict[int, dict]) -> list[dict]:
    return [row for k in sorted(records) for row in records[k]["rows"]]


def rate(records: dict[int, dict]) -> float:
    return paired_blocks.pooled(rows_of(records))


def block_logs(arm: dict[int, dict], base: dict[int, dict]) -> list[float]:
    require(set(arm) == set(base), "arm and baseline repeats differ")
    return [math.log(paired_blocks.pooled(arm[k]["rows"])
                     / paired_blocks.pooled(base[k]["rows"])) for k in sorted(arm)]


def interval(logs: list[float]) -> dict:
    """Geometric mean change and its 95 % Student-t interval, in per cent."""
    mean = st.mean(logs)
    half = paired_blocks.t_critical_975(len(logs) - 1) * st.stdev(logs) / math.sqrt(len(logs))
    return {"change_pct": 100 * math.expm1(mean),
            "ci95_pct": [100 * math.expm1(mean - half), 100 * math.expm1(mean + half)]}


def o2(root: Path) -> dict:
    run = root / V4 / O2
    records = arms(run)
    m = manifest(run)
    require(len(records) == 9 and m["think"] == "on" and m["concurrency"] == 1,
            "O2 is not nine arms, thinking on, one request at a time")
    base = records["baseline"]
    out = []
    for name, recs in records.items():
        rows = rows_of(recs)
        require(len(recs) == 9 and len(rows) == 90, f"O2 {name}: not nine blocks of ten")
        require(all(r["predicted_n"] == m["max_tokens"] == 300 for r in rows),
                f"O2 {name}: a request did not produce 300 tokens")
        require(all(r["thinking_suppressed"] is False for r in rows),
                f"O2 {name}: thinking was suppressed")
        drafted = sum(r["draft_n"] or 0 for r in rows)
        accepted = sum(r["draft_n_accepted"] or 0 for r in rows)
        generated = sum(r["predicted_n"] for r in rows)
        out.append({"arm": name, "tok_s": rate(recs),
                    **interval(block_logs(recs, base)),
                    "drafted": drafted, "accepted": accepted, "generated": generated,
                    "no_answer": sum(r["n_content_chars"] == 0 for r in rows),
                    "requests": len(rows),
                    **drafter_counts(root, O2, name, recs)})
    positions, blocks = paired_blocks.observed_schedule(run)
    require(blocks == 9 and paired_blocks.is_position_balanced(positions),
            "O2 is not balanced for position")
    out.sort(key=lambda r: -r["tok_s"])
    prompts = {r["usage"]["prompt_tokens"] for recs in records.values() for r in rows_of(recs)}
    return {"run": O2, "blocks": 9, "requests": 90 * len(out), "rows": out,
            "prompt_tokens": [min(prompts), max(prompts)]}


def drafter_counts(root: Path, run: str, name: str, recs: dict[int, dict]) -> dict:
    """The drafter's own counter, from the server logs (ERRATA A13). Its server
    side has to be the count the arm-run records hold."""
    rows = [r for r in json.loads((root / COUNTERS).read_text(encoding="utf-8"))
            if r["run"] == run and r["arm"] == name]
    drafting = name != "baseline"
    require((sorted(r["repeat"] for r in rows) == sorted(recs)) == drafting,
            f"{run} {name}: the counter comparison does not cover its repeats")
    for row in rows:
        own = recs[row["repeat"]]["rows"]
        require(row["server_drafted"] == sum(r["draft_n"] or 0 for r in own)
                and row["server_accepted"] == sum(r["draft_n_accepted"] or 0 for r in own),
                f"{run} {name}: the comparison's server count is not the records'")
    return {"drafter_drafted": sum(r["drafter_drafted"] for r in rows),
            "drafter_accepted": sum(r["drafter_accepted"] for r in rows)}


def twelve(root: Path) -> dict:
    held = placement_from_logs.recorded(root)
    out, texts, drafts, bases, servers, sizes = [], {}, {}, [], set(), set()
    for tag, dirname in TWELVE:
        run = root / V4 / dirname
        m = manifest(run)
        require(str(m["ctx"]) == "8192" and str(m["fit_target"]) == "3072"
                and m["think"] == "on" and m["concurrency"] == 1
                and m["created"].startswith("2026-08-26"),
                f"{dirname} is not one of the twelve's configuration")
        servers.add(m["server_sha256"])
        records = arms(run, ("baseline", "spec-dflash-n2"))
        base, arm = records["baseline"], records["spec-dflash-n2"]
        for key, recs in (("baseline", base), ("spec-dflash-n2", arm)):
            for record in recs.values():
                rows = record["rows"]
                require(len(rows) == 10 and all(r.get("tokens") for r in rows),
                        f"{dirname}: {key} lacks its ten token lists")
                texts.setdefault(key, set()).add(json.dumps(
                    [[r["content"], r["reasoning_content"], r["tokens"]] for r in rows]))
                drafts.setdefault(key, set()).add(json.dumps(
                    [[r["draft_n"], r["draft_n_accepted"]] for r in rows]))
        library = m.get("server_lib_sha256", {}).get("libllama-server-impl.so")
        require((library == TIMED_LIBRARY) == (tag in ("T", "T3")),
                f"{dirname}: the timed build is not where the page says it is")
        bases.append(rate(base))
        sizes.add((held[dirname]["baseline"], held[dirname]["spec-dflash-n2"]))
        out.append({"tag": tag, "run": dirname, "blocks": len(arm),
                    "timed_build": library == TIMED_LIBRARY,
                    "change_pct": 100 * (rate(arm) / rate(base) - 1)})
    require(all(len(v) == 1 for v in texts.values()), "output differs between runs")
    require(all(len(v) == 1 for v in drafts.values()), "draft counts differ between runs")
    require(len(servers) == 1, "the server binary differs between runs")
    require(len(sizes) == 1, "the target's memory split differs between runs")
    changes = [r["change_pct"] for r in out]
    return {"rows": out, "blocks": sum(r["blocks"] for r in out),
            "min_pct": min(changes), "max_pct": max(changes), "median_pct": st.median(changes),
            "baseline_range_pct": 100 * (max(bases) - min(bases)) / st.mean(bases),
            "target_mib": list(sizes.pop())}


def throughput_change(run: Path, name: str, level: int) -> float:
    """Total throughput of one arm against the same run's baseline, in per cent.

    Total throughput is output tokens over wall-clock time, as the runner
    recorded it; `level` requests were in flight in every arm-run.
    """
    m = manifest(run)
    require(m["concurrency"] == level and m["think"] == "on",
            f"{run.name}: not {level} in flight with thinking on")
    records = arms(run, ("baseline", name))
    mean = {}
    for key, recs in records.items():
        require(len(recs) == 3, f"{run.name}: {key} does not have three repeats")
        for record in recs.values():
            agg = record["aggregate_tok_s"]
            tokens = sum(r["predicted_n"] for r in record["rows"])
            # runs A to R recorded this under the older name
            peak = record.get("max_client_requests_in_flight", record.get("max_in_flight"))
            require(peak == level, f"{run.name}: {key} did not have {level} requests in flight")
            require(abs(agg - tokens / record["wall_s"]) <= 0.01 * agg,
                    f"{run.name}: {key} throughput is not tokens over wall time")
        mean[key] = st.mean(r["aggregate_tok_s"] for r in recs.values())
    return 100 * (mean[name] / mean["baseline"] - 1)


def busy_share(rows: list[dict], row: dict, level: int) -> float:
    """The fraction of one request's time with at least `level` requests running."""
    points = sorted({p for r in rows for p in (r["t_start"], r["t_end"])
                     if row["t_start"] <= p <= row["t_end"]})
    full = sum(b - a for a, b in zip(points, points[1:])
               if sum(r["t_start"] <= (a + b) / 2 < r["t_end"] for r in rows) >= level)
    return full / (row["t_end"] - row["t_start"])


def first_eight_change(run: Path, name: str) -> float:
    """Decode-rate change of the first eight of ten requests, four in flight."""
    records = arms(run, ("baseline", name))
    first = {}
    for key, recs in records.items():
        first[key] = {}
        for k, record in recs.items():
            rows = record["rows"]
            eight = sorted(rows, key=lambda r: r["t_start"])[:8]
            require(len(rows) == 10
                    and st.mean(busy_share(rows, r, 4) for r in eight) >= 0.95,
                    f"{run.name}: {key}: the first eight did not run with four in flight")
            first[key][k] = {"rows": eight}
    logs = block_logs(first[name], first["baseline"])
    require(all(v < 0 for v in logs), f"{run.name}: not slower in every repeat")
    return interval(logs)["change_pct"]


def concurrency(root: Path) -> dict:
    rows = []
    for name, runs in CONCURRENCY:
        row = {"arm": name,
               "change_pct": {str(level): throughput_change(root / V4 / dirname, name, level)
                              for level, dirname in runs.items()}}
        if name != "spec-draft-n8":
            row["first_eight_pct"] = first_eight_change(root / V4 / runs[4], name)
        rows.append(row)
    return {"repeats": 3, "rows": rows}


def decode_change(records: dict[str, dict[int, dict]], name: str) -> float:
    return interval(block_logs(records[name], records["baseline"]))["change_pct"]


def depth(root: Path) -> dict:
    out = []
    for label, dirname, by_depth in DEPTH:
        run = root / V4 / dirname
        m = manifest(run)
        require(m["think"] == "on" and m["concurrency"] == 1, f"{dirname} is not one at a time")
        records = arms(run)
        require(all(len(records[a]) == 3 for a in ("baseline", *by_depth.values())),
                f"{dirname}: not three repeats")
        out.append({"name": label, "run": dirname, "fit_target": m["fit_target"],
                    "change_pct": {str(n): decode_change(records, arm)
                                   for n, arm in by_depth.items()}})
    return {"repeats": 3, "rows": out}


def other_prompts(root: Path) -> dict:
    """Run P: the headline settings on twenty prompts that share none with O2's."""
    run = root / V4 / RUN_P
    m = manifest(run)
    require(m["think"] == "on" and m["concurrency"] == 1, "run P is not one at a time")
    records = arms(run)
    require(all(len(v) == 3 and len(v[0]["rows"]) == 20 for v in records.values()),
            "run P: not three repeats of twenty prompts")
    return {"rows": [{"arm": a, "change_pct": decode_change(records, a)}
                     for a in ("spec-dflash-n2", "spec-mtp-n2")]}


def memory(root: Path) -> dict:
    """The target model's CUDA buffer behind each figure the page compares."""
    held = placement_from_logs.recorded(root)
    o2_run = held[O2]
    require(all(o2_run[a] == o2_run["baseline"] for a in o2_run if a.startswith("ngram"))
            and o2_run["spec-draft-n1"] == o2_run["spec-draft-n8"],
            "O2's memory split does not group as the page says")
    by_depth = {label: {"0": held[run]["baseline"],
                        **{str(n): held[run][a] for n, a in arms_.items()}}
                for label, run, arms_ in DEPTH}
    by_depth["MTP"]["4"] = held["matrix_M1_20260826_075816"]["spec-mtp-n4"]
    levels = {}
    for name, runs in CONCURRENCY:
        levels[name] = {str(level): [held[dirname]["baseline"], held[dirname][name]]
                        for level, dirname in runs.items()}
    external = {tuple(v) for v in levels["spec-draft-n8"].values()}
    require(len(external) == 1 and len(set(next(iter(external)))) == 1
            and all("999" in manifest(root / V4 / d)["common_args"]
                    for d in dict(CONCURRENCY)["spec-draft-n8"].values()),
            "the external model's concurrency runs did not keep every weight on the GPU")
    return {"o2": o2_run, "depth": by_depth, "concurrency": levels}


def predecessors(records: dict[str, dict[int, dict]]) -> dict[tuple[str, str], int]:
    """How often each arm ran straight after each other arm, from t_start."""
    order: dict[int, list[tuple[float, str]]] = {}
    for name, recs in records.items():
        for k, record in recs.items():
            order.setdefault(k, []).append((min(r["t_start"] for r in record["rows"]), name))
    seen: dict[tuple[str, str], int] = {}
    for starts in order.values():
        names = [n for _, n in sorted(starts)]
        for before, after in zip(names, names[1:]):
            seen[before, after] = seen.get((before, after), 0) + 1
    return seen


def thinking_off(root: Path) -> dict:
    """Run W2: every request ran to 300 tokens in the '-cap' arms; the others
    stopped where the model stopped."""
    logs: dict[str, list[float]] = {a: [] for a in W2_ARMS}
    free: dict[str, list[float]] = {a: [] for a in W2_ARMS}
    for dirname in W2_SESSIONS:
        run = root / V4 / dirname
        m = manifest(run)
        require(m["think"] == "off" and m["order_mode"] == "williams"
                and m["concurrency"] == 1 and m["max_tokens"] == 300,
                f"{dirname} is not a W2 session")
        records = arms(run)
        require(len(records) == 10 and all(len(v) == 10 for v in records.values()),
                f"{dirname}: not a 10 by 10 square")
        positions, _ = paired_blocks.observed_schedule(run)
        pairs = predecessors(records)
        require(paired_blocks.is_position_balanced(positions)
                and len(pairs) == 90 and set(pairs.values()) == {1},
                f"{dirname}: not balanced for position and predecessor")
        require(all(r["thinking_suppressed"] is True
                    for recs in records.values() for r in rows_of(recs)),
                f"{dirname}: a request was not thinking-off")
        base = records["baseline-cap"]
        for name in W2_ARMS:
            capped = records[f"{name}-cap"]
            require(all(r["predicted_n"] == 300 for r in rows_of(capped) + rows_of(base)),
                    f"{dirname}: a capped request did not produce 300 tokens")
            logs[name].append(st.mean(block_logs(capped, base)))
            free[name].append(st.mean(block_logs(records[name], records["baseline"])))
    return {"sessions": len(W2_SESSIONS),
            "rows": [{"arm": n, **interval(logs[n]),
                      "free_pct": interval(free[n])["change_pct"]} for n in W2_ARMS]}


def busy(record: dict, column: int) -> float:
    """GPU utilisation in the snapshot taken as an arm-run finished."""
    return float(record["gpu_after"].split(", ")[column].split()[0])


def placement(root: Path) -> dict:
    """Run Y: the server on eight performance cores, then on eight efficiency cores."""
    run = root / V5 / RUN_Y
    records = arms(run)
    column = manifest(run)["gpu_fields"].split(",").index("utilization.gpu")
    out = []
    for name in ("spec-dflash-n2", "baseline"):
        fast, slow = records[name], records[name + "-ecore"]
        require(len(fast) == len(slow) == 12, f"run Y: {name} is not twelve blocks")
        require(all(r["cpus_allowed"] == P_CORES for r in fast.values())
                and all(r["cpus_allowed"] == E_CORES for r in slow.values()),
                f"run Y: {name} did not run on the cores the page says")
        for k in fast:
            require([[r["content"], r["reasoning_content"], r["tokens"]] for r in fast[k]["rows"]]
                    == [[r["content"], r["reasoning_content"], r["tokens"]] for r in slow[k]["rows"]],
                    f"run Y: {name} output differs between placements")
        out.append({"arm": name,
                    "p_tok_s": st.mean(paired_blocks.pooled(r["rows"]) for r in fast.values()),
                    "e_tok_s": st.mean(paired_blocks.pooled(r["rows"]) for r in slow.values()),
                    "p_busy_pct": st.mean(busy(r, column) for r in fast.values()),
                    "e_busy_pct": st.mean(busy(r, column) for r in slow.values()),
                    **interval(block_logs(slow, fast))})
    return {"run": RUN_Y, "blocks": 12, "rows": out}


@functools.lru_cache(maxsize=None)
def compute(root: Path = ROOT) -> dict:
    return {"o2": o2(root), "other_prompts": other_prompts(root), "memory": memory(root),
            "depth": depth(root), "twelve": twelve(root), "concurrency": concurrency(root),
            "thinking_off": thinking_off(root), "placement": placement(root)}


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def mib(value: float) -> str:
    return f"{value:,.0f}"


def pct(value: float) -> str:
    return f"{signed(value)} %"


def share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.1f} %" if whole else "n/a"


def blocks(data: dict) -> dict[str, str]:
    """The text of every marked block on the front page."""
    o = {r["arm"]: r for r in data["o2"]["rows"]}
    t, c = data["twelve"], {r["arm"]: r for r in data["concurrency"]["rows"]}
    off = {r["arm"]: r for r in data["thinking_off"]["rows"]}
    y = {r["arm"]: r for r in data["placement"]["rows"]}
    other = {r["arm"]: r["change_pct"] for r in data["other_prompts"]["rows"]}
    held = data["memory"]

    headline = "\n".join((
        "With one request at a time and thinking on, DFlash and MTP, two drafters built",
        "for this model, made decoding faster at short draft depths. A small general model",
        "used as the drafter made it much slower:",
        "",
        f"- **DFlash, draft depth 2: {pct(o['spec-dflash-n2']['change_pct'])}** tokens per second over no speculation.",
        f"  The same setting, run twelve times on one day, gave {pct(t['min_pct'])} to {pct(t['max_pct'])},",
        f"  median {pct(t['median_pct'])}.",
        f"- **MTP, draft depth 2: {pct(o['spec-mtp-n2']['change_pct'])}.**",
        f"- **Qwen3.5-0.8B as the draft model, depth 1: {pct(o['spec-draft-n1']['change_pct'])}.**",
        "",
        f"On twenty other prompts, DFlash gave {pct(other['spec-dflash-n2'])} and MTP {pct(other['spec-mtp-n2'])}. With",
        f"thinking off and every reply forced to 300 tokens, they gave {pct(off['spec-dflash-n2']['change_pct'])} and",
        f"{pct(off['spec-mtp-n2']['change_pct'])}.",
        "",
        "Each drafter needs GPU memory, and llama.cpp moved part of the target model to",
        "system memory to make room, so these gains are what was left after that",
        "([GPU memory](#gpu-memory)). With several requests at once they shrank or turned",
        f"into losses: at eight requests, DFlash at depth 4 cut total throughput by {abs(c['spec-dflash-n4']['change_pct']['8']):.1f} %.",
        "DFlash at depths 6 and 8, and MTP at depth 8, were slower than no speculation",
        "([draft depth](#draft-depth)).",
    ))

    in_memory = "\n".join((
        "| Setting, run O2 | Target model on the GPU |",
        "|---|---:|",
        f"| No speculation, and the n-gram methods | {mib(held['o2']['baseline'])} MiB |",
        *(f"| {label} | {mib(held['o2'][arm])} MiB |" for label, arm in (
            (NAMES["spec-dflash-n2"], "spec-dflash-n2"), (NAMES["spec-dflash-n4"], "spec-dflash-n4"),
            ("External draft model", "spec-draft-n8"), (NAMES["spec-mtp-n2"], "spec-mtp-n2"))),
    ))

    table = ["| Setting | tok/s | Change | 95 % interval | Accepted, server count | Accepted, drafter count |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in data["o2"]["rows"]:
        base = r["arm"] == "baseline"
        low, high = r["ci95_pct"]
        table.append("| {} | {:.1f} | {} | {} | {} | {} |".format(
            NAMES[r["arm"]], r["tok_s"],
            "reference" if base else pct(r["change_pct"]),
            "n/a" if base else f"{signed(low, 2)} to {signed(high, 2)} %",
            share(r["accepted"], r["drafted"]),
            share(r["drafter_accepted"], r["drafter_drafted"])))

    one, ngram, plain = o["spec-draft-n1"], o["ngram-map-k4v-m8"], o["baseline"]
    require(one["drafter_accepted"] == one["drafter_drafted"],
            "the external model's counter no longer reports every draft accepted")
    require(max(ngram["drafted"], ngram["drafter_drafted"]) < 400, "the n-gram map drafted more")
    reasoning = [o[a] for a in ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2")]
    require(all(r["no_answer"] == r["requests"] for r in reasoning),
            "a DFlash or MTP reply reached an answer")
    activity = "\n".join((
        "A high acceptance rate does not mean a gain. For the external model at depth 1,",
        f"the drafter's counter reports every draft token accepted and the server's {share(one['accepted'], one['drafted'])};",
        "[ERRATA A13](../ERRATA.md#a13-there-are-two-acceptance-counters-they-disagree-and-the-disagreement-is-exactly-the-checkpoint-path)",
        "calls the server count an under-count for this kind of drafter. Either way it cut",
        f"decode speed by {abs(one['change_pct']):.1f} %. The n-gram map drafted fewer than 400 tokens for",
        f"{ngram['generated']:,} output tokens by either count, too few to matter.",
        "",
        f"The prompts were {data['o2']['prompt_tokens'][0]} to {data['o2']['prompt_tokens'][1]} tokens long, and every DFlash and MTP reply was",
        f"still reasoning when it reached 300 tokens, as were {plain['no_answer']} of the {plain['requests']} replies",
        "without speculation. These are rates on reasoning text.",
    ))

    dflash, mtp = (next(r for r in data["depth"]["rows"] if r["name"] == n) for n in ("DFlash", "MTP"))
    depths = ["| Draft depth | DFlash | Target on the GPU | MTP | Target on the GPU |",
              "|---:|---:|---:|---:|---:|",
              f"| none | reference | {mib(held['depth']['DFlash']['0'])} MiB "
              f"| reference | {mib(held['depth']['MTP']['0'])} MiB |"]
    for n in ("1", "2", "3", "4", "6", "8"):
        cells = []
        for row, label in ((dflash, "DFlash"), (mtp, "MTP")):
            size = held["depth"][label].get(n)
            cells.append(pct(row["change_pct"][n]) if n in row["change_pct"]
                         else "left out" if size else "not run")
            cells.append(f"{mib(size)} MiB" if size else "")
        depths.append("| {} | {} |".format(n, " | ".join(cells)))

    spread = "\n".join((
        f"The twelve runs hold {t['blocks']} blocks. With DFlash every block produced the same text,",
        "and so did every block without it; DFlash drafted, and had accepted, the same",
        f"number of tokens each time, and in all twelve the target had {mib(t['target_mib'][1])} MiB",
        f"on the GPU ({mib(t['target_mib'][0])} without DFlash). The rate without speculation stayed",
        f"within {t['baseline_range_pct']:.1f} % across runs, while the DFlash gain moved by",
        f"{t['max_pct'] - t['min_pct']:.1f} percentage points.",
    ))

    conc = ["| Requests in flight | External draft, depth 8 | DFlash, depth 4 | MTP, depth 2 |",
            "|---:|---:|---:|---:|"]
    for level in ("1", "4", "8"):
        conc.append("| {} | {} | {} | {} |".format(level, *(
            pct(c[a]["change_pct"][level]) for a in ("spec-draft-n8", "spec-dflash-n4", "spec-mtp-n2"))))
    at = {a: held["concurrency"][a] for a in ("spec-dflash-n4", "spec-mtp-n2")}
    require(all(v["4"] == v["1"] for v in at.values()), "the split changed from one request to four")
    require(all(v["8"][1] < v["4"][1] for v in at.values()), "no further move at eight")
    conc += [
        "",
        "At four requests the batch of ten ends with only two running, which helps the",
        "speculative settings. The first eight requests, which had four in flight for",
        f"nearly all of their time, decoded {abs(c['spec-dflash-n4']['first_eight_pct']):.1f} % slower with DFlash and",
        f"{abs(c['spec-mtp-n2']['first_eight_pct']):.1f} % slower with MTP than without speculation.",
        "",
        "At eight requests DFlash and MTP had less of the target model on the GPU than at",
        f"four: {mib(at['spec-dflash-n4']['8'][1])} MiB against {mib(at['spec-dflash-n4']['4'][1])} for DFlash, and "
        f"{mib(at['spec-mtp-n2']['8'][1])} against {mib(at['spec-mtp-n2']['4'][1])}",
        "for MTP. Without speculation the target also lost room there, but less:",
        f"{mib(at['spec-dflash-n4']['4'][0] - at['spec-dflash-n4']['8'][0])} MiB in the DFlash run and "
        f"{mib(at['spec-mtp-n2']['4'][0] - at['spec-mtp-n2']['8'][0])} in the MTP run. The external draft model ran",
        f"without `--fit` and had {mib(held['concurrency']['spec-draft-n8']['1'][1])} MiB at every level.",
    ]

    thinking = ["| Setting | Thinking on, run O2 | Off, 300 tokens forced, run W2 | Off, natural stop, run W2 |",
                "|---|---:|---:|---:|"]
    for name in W2_ARMS:
        thinking.append("| {} | {} | {} | {} |".format(
            NAMES[name], pct(o[name]["change_pct"]), pct(off[name]["change_pct"]),
            pct(off[name]["free_pct"])))
    spread_points = t["max_pct"] - t["min_pct"]
    require(all(abs(table_[a] - table_[b]) < spread_points
                for a, b in (("spec-dflash-n2", "spec-mtp-n2"),)
                for table_ in ({n: o[n]["change_pct"] for n in (a, b)},
                               {n: off[n]["change_pct"] for n in (a, b)},
                               {n: off[n]["free_pct"] for n in (a, b)})),
            "DFlash and MTP differ by more than the run-to-run spread")

    moved = y["spec-dflash-n2"], y["baseline"]
    require(abs(moved[1]["e_busy_pct"] - moved[1]["p_busy_pct"]) < 5,
            "utilisation without speculation moved more than the page says")
    place = "\n".join((
        "In September, on the same host (an i9-13900K), moving `llama-server` from the",
        f"performance cores to the efficiency cores slowed decoding by {abs(y['spec-dflash-n2']['change_pct']):.2f} %",
        f"with DFlash and {abs(y['baseline']['change_pct']):.2f} % without (run Y, {data['placement']['blocks']} blocks, same output on both",
        f"sets of cores). With DFlash the GPU's utilisation fell from {moved[0]['p_busy_pct']:.0f} % to {moved[0]['e_busy_pct']:.0f} %;",
        f"without speculation it barely moved, from {moved[1]['p_busy_pct']:.0f} % to {moved[1]['e_busy_pct']:.0f} %.",
    ))

    return {"headline": headline, "memory": in_memory, "o2-table": "\n".join(table),
            "activity": activity, "depth": "\n".join(depths),
            "spread": spread, "concurrency": "\n".join(conc),
            "thinking-off": "\n".join(thinking), "placement": place}


def checked_figures() -> dict:
    """What this script compares, for analysis/figure_registry.py."""
    return {PAGE: blocks(compute())}


def marker(name: str) -> re.Pattern:
    """Group 2 is the block with its final newline, or empty."""
    return re.compile(rf"(<!-- BEGIN:{re.escape(name)} -->\n)(.*?)(<!-- END:{re.escape(name)} -->)",
                      re.S)


def read_page(root: Path) -> str:
    return (root / PAGE).read_text(encoding="utf-8")


def check_page(text: str, expected: dict[str, str]) -> list[str]:
    bad = []
    if sorted(re.findall(r"<!-- BEGIN:([\w-]+) -->", text)) != sorted(expected):
        bad.append(f"{PAGE}: the marked blocks are not {sorted(expected)}")
    for name, body in expected.items():
        hits = list(marker(name).finditer(text))
        if len(hits) != 1 or hits[0][2] != body + "\n":
            bad.append(f"{PAGE}: block {name} differs from the records; "
                       f"run analysis/readme_frontpage.py --write")
    return bad


def check_figure_files(root: Path, text: str) -> list[str]:
    """Every figure the page shows exists and was drawn from the current data."""
    digest = hashlib.sha256((root / DATA).read_bytes()).hexdigest()
    shown = sorted(set(re.findall(r'(?:src|srcset|href)="\.\./(docs/readme/figures/[^"]+)"', text)))
    bad = [] if shown else [f"{PAGE}: no figures"]
    for rel in shown:
        path = root / rel
        if not path.is_file():
            bad.append(f"{rel}: missing")
        elif digest not in path.read_text(encoding="utf-8"):
            bad.append(f"{rel}: not drawn from the current {DATA}; "
                       f"run docs/readme/generate_figures.py")
    return bad


def serialise(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args not in (["--check"], ["--write"]):
        sys.exit("usage: analysis/readme_frontpage.py --check | --write")
    data = compute()
    if args == ["--write"]:
        (ROOT / DATA).parent.mkdir(parents=True, exist_ok=True)
        (ROOT / DATA).write_text(serialise(data), encoding="utf-8")
        text = read_page(ROOT)
        for name, body in blocks(data).items():
            require(len(marker(name).findall(text)) == 1, f"block {name} is not on the page once")
            text = marker(name).sub(lambda m, body=body: m[1] + body + "\n" + m[3], text)
        (ROOT / PAGE).write_text(text, encoding="utf-8")
        print(f"wrote {DATA} and the blocks of {PAGE}; now redraw the figures")
        return
    text = read_page(ROOT)
    bad = check_page(text, blocks(data))
    if not (ROOT / DATA).is_file() or (ROOT / DATA).read_text(encoding="utf-8") != serialise(data):
        bad.append(f"{DATA} differs from the records")
    else:
        bad += check_figure_files(ROOT, text)
    if bad:
        sys.exit("\n".join(bad))
    print(f"{PAGE} matches the committed request records")


if __name__ == "__main__":
    main()
