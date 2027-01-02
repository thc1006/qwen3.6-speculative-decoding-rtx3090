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
the data file it was drawn from, and docs/readme/figures.sha256 the SHA-256 of
each SVG and of the script, so a figure edited by hand or drawn by an older
script fails the check. The GPU memory figures and the drafter's counts come
from the server logs, through docs/readme/placement.json
(analysis/placement_from_logs.py).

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
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_blocks  # noqa: E402
import placement_from_logs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAGE = ".github/README.md"
DATA = "docs/readme/figure_data.json"
FIGURES = "docs/readme/figures"
# The SHA-256 of each figure and of the script that drew them, written by it.
DRAWER = "docs/readme/generate_figures.py"
FIGURE_SUMS = "docs/readme/figures.sha256"
V4 = "v4_audit_2026_08_25/data"
V5 = "v5_pinning_2026_09_26/data"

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
RUN_R = "matrix_R_ext_thinkoff_20260826_110747"
W2_SESSIONS = tuple(f"matrix_W2_s{i}_20260830_220554" for i in range(1, 13))
W2_ARMS = ("spec-dflash-n2", "spec-mtp-n2", "spec-dflash-n4", "spec-draft-n8")
RUN_Y = "matrix_Y_pinning_20260926_131110"
P_CORES, E_CORES = "0,2,4,6,8,10,12,14", "16-23"
# Unicode categories counted as symbols: emoji and other symbols, modifier
# symbols, non-spacing marks such as the emoji variation selector, and joiners.
SYMBOLS = ("So", "Sk", "Mn", "Cf")
ONLY = 0.99   # share of symbols from which appended text counts as symbols only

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
                    **drafter_counts(root, O2, name, drafted)})
    positions, blocks = paired_blocks.observed_schedule(run)
    require(blocks == 9 and paired_blocks.is_position_balanced(positions),
            "O2 is not balanced for position")
    out.sort(key=lambda r: -r["tok_s"])
    prompts = {r["usage"]["prompt_tokens"] for recs in records.values() for r in rows_of(recs)}
    return {"run": O2, "blocks": 9, "requests": 90 * len(out), "rows": out,
            "prompt_tokens": [min(prompts), max(prompts)]}


def drafter_counts(root: Path, run: str, name: str, drafted: int) -> dict:
    """The drafter's own counter over the measured requests (ERRATA A13), from
    the server logs through the placement record. Its drafted count has to be
    the records'."""
    counted = placement_from_logs.record_of(root)["drafter"].get(run, {}).get(name, [0, 0])
    require(counted[0] == drafted, f"{run} {name}: the drafter's drafted count is not the records'")
    return {"drafter_drafted": counted[0], "drafter_accepted": counted[1]}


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
            "baseline_tok_s": [min(bases), max(bases)],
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


def decode_change_at(run: Path, name: str) -> float:
    """Decode-rate change over all ten requests of one concurrency run."""
    records = arms(run, ("baseline", name))
    return interval(block_logs(records[name], records["baseline"]))["change_pct"]


def concurrency(root: Path) -> dict:
    rows = []
    for name, runs in CONCURRENCY:
        row = {"arm": name,
               "change_pct": {str(level): throughput_change(root / V4 / dirname, name, level)
                              for level, dirname in runs.items()}}
        if name != "spec-draft-n8":
            row["first_eight_pct"] = first_eight_change(root / V4 / runs[4], name)
            row["decode_all_pct"] = decode_change_at(root / V4 / runs[4], name)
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
                    "baseline_tok_s": rate(records["baseline"]),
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


def other_prompts_off(root: Path) -> dict:
    """Run R: run P's twenty prompts with thinking off, replies ending on their own."""
    run = root / V4 / RUN_R
    m = manifest(run)
    require(m["think"] == "off" and m["prompt_set"] == "extended" and m["concurrency"] == 1,
            "run R is not the twenty prompts, one at a time with thinking off")
    records = arms(run)
    rows = [r for v in records.values() for rec in v.values() for r in rec["rows"]]
    require(all(len(v) == 3 and len(v[0]["rows"]) == 20 for v in records.values())
            and all(r["thinking_suppressed"] is True for r in rows)
            and any(r["predicted_n"] < m["max_tokens"] for r in rows),
            "run R: not three repeats of replies left to stop")
    return {"rows": [{"arm": a, "change_pct": decode_change(records, a)}
                     for a in ("spec-dflash-n2", "spec-mtp-n2")]}


def texts_by_tag(run: Path, name: str) -> dict[str, tuple]:
    """Each prompt's output tokens, the same in every repeat of one arm."""
    out: dict[str, set] = {}
    for record in arms(run, (name,))[name].values():
        for row in record["rows"]:
            out.setdefault(row["tag"], set()).add(tuple(row["tokens"]))
    require(all(len(v) == 1 for v in out.values()), f"{run.name}: {name} repeats differ")
    return {tag: v.pop() for tag, v in out.items()}


def repeats_differ(run: Path, name: str) -> int:
    """The prompts whose output differs between repeats of one arm."""
    out: dict[str, set] = {}
    for record in arms(run, (name,))[name].values():
        for row in record["rows"]:
            out.setdefault(row["tag"], set()).add(tuple(row["tokens"]))
    return sum(len(v) > 1 for v in out.values())


def footprint(run: Path, name: str) -> float:
    """GPU memory the server held, from the snapshots around each arm-run, MiB."""
    column = manifest(run)["gpu_fields"].split(",").index("memory.used")
    values = {float(r["gpu_after"].split(", ")[column].split()[0])
              - float(r["gpu_before"].split(", ")[column].split()[0])
              for r in arms(run, (name,))[name].values()}
    require(len(values) == 1, f"{run.name}: {name} footprint differs between repeats")
    return values.pop()


def memory(root: Path) -> dict:
    """The target model's CUDA buffer behind each figure the page compares, and
    what moving part of it to system memory does to the output."""
    held = placement_from_logs.recorded(root)
    o2_run = held[O2]
    require(all(o2_run[a] == o2_run["baseline"] for a in o2_run if a.startswith("ngram"))
            and o2_run["spec-draft-n1"] == o2_run["spec-draft-n8"],
            "O2's memory split does not group as the page says")
    require(all(o2_run[a] < o2_run["baseline"] for a in o2_run if a.startswith("spec-draft")),
            "the external model in O2 kept the baseline's placement")
    by_depth = {label: {"0": held[run]["baseline"],
                        **{str(n): held[run][a] for n, a in arms_.items()}}
                for label, run, arms_ in DEPTH}
    by_depth["MTP"]["4"] = held["matrix_M1_20260826_075816"]["spec-mtp-n4"]
    levels = {}
    for name, runs in CONCURRENCY:
        levels[name] = {str(level): [held[dirname]["baseline"], held[dirname][name]]
                        for level, dirname in runs.items()}
    whole = max(v for arms_ in held.values() for v in arms_.values())
    k1 = dict((label, run) for label, run, _ in DEPTH)["DFlash"]
    require(held[k1]["baseline"] == whole and o2_run["baseline"] < whole,
            "run K is not the whole target on the GPU, or O2 is")
    on_gpu, moved = (texts_by_tag(root / V4 / run, "baseline") for run in (k1, O2))
    require(set(on_gpu) == set(moved), "the two runs did not use the same prompts")
    differ = sum(on_gpu[t] != moved[t] for t in on_gpu)
    external = {tuple(v) for v in levels["spec-draft-n8"].values()}
    require(external == {(whole, whole)}
            and all({"999", "16384"} <= set(manifest(root / V4 / d)["common_args"])
                    for d in dict(CONCURRENCY)["spec-draft-n8"].values()),
            "the external model's concurrency runs did not keep every weight on the GPU")
    w2 = {held[d][a] for d in W2_SESSIONS for a in ("spec-dflash-n2",)}
    require(len(w2) == 1 and len({held[d]["spec-mtp-n2"] for d in W2_SESSIONS}) == 1,
            "W2's sessions differ in their memory split")
    # A micro-batch of 32 tokens or more copies weights held in host memory to
    # the GPU: [drafted steps with one, all drafted steps, the largest].
    record = placement_from_logs.record_of(root)
    steps, prompts = record["steps"], record["prompts"]
    require({a for a, v in steps[O2].items() if v[0] and o2_run[a] < whole} == {"ngram-mod-n24"},
            "the arms of O2 whose long steps copied weights changed")
    require(all(prompts[run][a] >= placement_from_logs.COPIED
                for run, arms_ in held.items() for a, size in arms_.items() if size < whole),
            "an arm with weights in system memory read no prompt in a long micro-batch")
    runs = dict(CONCURRENCY)
    dflash8 = steps[runs["spec-dflash-n4"][8]]["spec-dflash-n4"]
    mtp8 = steps[runs["spec-mtp-n2"][8]]["spec-mtp-n2"]
    require(dflash8[0] > 0, "no DFlash step at eight requests copies weights")
    require(mtp8[0] == 0, "an MTP step at eight requests copies weights")
    require(all(size < arms_["baseline"] for arms_ in held.values() for a, size in arms_.items()
                if a.startswith(("spec-dflash", "spec-mtp"))),
            "a run held the placement fixed for DFlash or MTP")
    require(all(repeats_differ(root / V4 / dirname, arm)
                for name, by_level in CONCURRENCY for level, dirname in by_level.items()
                if level > 1 for arm in ("baseline", name)),
            "an arm repeated its text with several requests in flight")
    return {"o2": o2_run, "depth": by_depth, "concurrency": levels, "whole": whole,
            "long_at_eight": {"spec-dflash-n4": dflash8, "spec-mtp-n2": mtp8},
            "ngram_long": steps[O2]["ngram-mod-n24"],
            "w2": {a: held[W2_SESSIONS[0]][a] for a in ("spec-dflash-n2", "spec-mtp-n2")},
            "output_differs": {"prompts": len(on_gpu), "differ": differ}}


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


def symbol_share(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(unicodedata.category(c) in SYMBOLS for c in chars) / len(chars) if chars else 0.0


def said(row: dict) -> str:
    return (row.get("reasoning_content") or "") + (row.get("content") or "")


def forced_in_symbols(natural: dict[int, dict], forced: dict[int, dict]) -> set[str]:
    """The prompts whose reply stopped before 300 tokens on its own and was
    forced on in symbols only."""
    texts: dict[tuple[str, int], tuple[int, str]] = {}
    for mode, records in enumerate((natural, forced)):
        for row in rows_of(records):
            value = (row["predicted_n"], said(row))
            require(texts.setdefault((row["tag"], mode), value) == value,
                    f"{row['tag']}: the repeats differ")
    out = set()
    for tag, mode in sorted(texts):
        if mode == 0:
            tokens, text = texts[tag, 0]
            full = texts[tag, 1][1]
            require(full.startswith(text), f"{tag}: the forced reply does not extend the natural one")
            if tokens < 300 and symbol_share(full[len(text):]) >= ONLY:
                out.add(tag)
    return out


def only(records: dict[int, dict], tags) -> dict[int, dict]:
    """The arm-runs with the requests of the given prompts, all if None."""
    return {k: {"rows": [r for r in v["rows"] if tags is None or r["tag"] in tags]}
            for k, v in records.items()}


def thinking_off(root: Path) -> dict:
    """Run W2: every request ran to 300 tokens in the '-cap' arms; the others
    stopped where the model stopped. Over all ten prompts, over those forced on
    in symbols only, and over the rest."""
    parts = ("all", "padded", "rest")
    logs: dict[str, dict[str, list[float]]] = {a: {p: [] for p in parts} for a in W2_ARMS}
    free: dict[str, dict[str, list[float]]] = {a: {p: [] for p in parts} for a in W2_ARMS}
    word: dict[str, list[float]] = {a: [] for a in W2_ARMS}
    padded: set[str] | None = None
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
        found = forced_in_symbols(records["baseline"], base)
        require(padded in (None, found), f"{dirname}: other prompts were forced on in symbols")
        padded = found
        tags = {r["tag"] for r in rows_of(base)}
        require(len((tags - padded) & {r["tag"] for r in rows_of(records["baseline"])
                                       if r["predicted_n"] == 300}) == 3,
                f"{dirname}: not three of the other four ran to 300 without speculation")
        stopped = {r["tag"] for r in rows_of(records["baseline"]) if r["predicted_n"] < 300}
        require(stopped - padded == {"code_small"},
                f"{dirname}: another reply was forced on in words")
        for name in W2_ARMS:
            word[name].append(
                st.mean(block_logs(only(records[f"{name}-cap"], {"code_small"}),
                                   only(base, {"code_small"})))
                - st.mean(block_logs(only(records[name], {"code_small"}),
                                     only(records["baseline"], {"code_small"}))))
        subsets = {"all": None, "padded": padded, "rest": tags - padded}
        for name in W2_ARMS:
            capped = records[f"{name}-cap"]
            require(all(r["predicted_n"] == 300 for r in rows_of(capped) + rows_of(base)),
                    f"{dirname}: a capped request did not produce 300 tokens")
            # the external drafter is in words on one of those prompts
            require(name == "spec-draft-n8" or padded <= forced_in_symbols(records[name], capped),
                    f"{dirname}: {name} was not forced on in symbols where the baseline was")
            for part, keep in subsets.items():
                logs[name][part].append(st.mean(block_logs(only(capped, keep), only(base, keep))))
                free[name][part].append(st.mean(block_logs(only(records[name], keep),
                                                          only(records["baseline"], keep))))
    require(all(st.mean(v) < 0 for v in word.values()),
            "forcing code_small on in words no longer lowers every setting's gain")
    return {"sessions": len(W2_SESSIONS), "prompts": len(tags), "padded": sorted(padded),
            "rows": [{"arm": n, **interval(logs[n]["all"]),
                      "free_pct": interval(free[n]["all"])["change_pct"],
                      **{f"{part}_pct": interval(logs[n][part])["change_pct"]
                         for part in ("padded", "rest")},
                      **{f"{part}_free_pct": interval(free[n][part])["change_pct"]
                         for part in ("padded", "rest")}} for n in W2_ARMS]}


def placement(root: Path) -> dict:
    """Run Y: the server on eight performance cores, then on eight efficiency cores."""
    run = root / V5 / RUN_Y
    records = arms(run)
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
                    **interval(block_logs(slow, fast))})
    footprints = {a: [footprint(root / V4 / O2, a), footprint(run, a)]
                  for a in ("baseline", "spec-dflash-n2")}
    return {"run": RUN_Y, "blocks": 12, "rows": out, "footprint_mib": footprints}


def alt_texts(data: dict) -> dict[str, str]:
    """Each figure's description. They state figures outside any block, so they
    are written from the same data and looked for on the figure's own image."""
    o2_change = {r["arm"]: r["change_pct"] for r in data["o2"]["rows"] if r["arm"] != "baseline"}
    require(min(o2_change[a] for a in ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2")) > 0
            and -1 < max(v for a, v in o2_change.items() if a.startswith("ngram")) <= 0
            and all(-80 < o2_change[a] < -70 for a in ("spec-draft-n1", "spec-draft-n8")),
            "the methods figure's description no longer holds")
    drafters = [o2_change[a] for a in ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2")]
    ngrams = [v for a, v in o2_change.items() if a.startswith("ngram")]
    return {
        "methods": "Only DFlash and MTP, with short drafts, made Qwen3.6 faster. Decode speed against no speculation "
        f"in run O2, ten prompts of {data['o2']['prompt_tokens'][0]} to {data['o2']['prompt_tokens'][1]} tokens, one "
        "request at a time with thinking on: DFlash at depths 2 and 4, and MTP at depth 2, were "
        f"{round(min(drafters))} to {round(max(drafters))} per cent faster, the n-gram methods level to "
        f"{round(-min(ngrams))} per cent slower, and a small general model as the drafter about three quarters slower.",
    }


@functools.lru_cache(maxsize=None)
def compute(root: Path = ROOT) -> dict:
    return {"names": NAMES, "o2": o2(root), "other_prompts": other_prompts(root),
            "other_prompts_off": other_prompts_off(root), "memory": memory(root),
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
    off_other = {r["arm"]: r["change_pct"] for r in data["other_prompts_off"]["rows"]}
    held = data["memory"]

    headline = "\n".join((
        f"The figure shows run O2: ten prompts of {data['o2']['prompt_tokens'][0]} to {data['o2']['prompt_tokens'][1]} "
        "tokens, thinking on,",
        "one request at a time.",
        "Beyond that setting:",
        "",
        f"- **Twenty other prompts,** thinking on: DFlash and MTP at depth 2 gave {pct(other['spec-dflash-n2'])} and "
        f"{pct(other['spec-mtp-n2'])}.",
        "- **Thinking off,** on the ten prompts of the figure: DFlash and MTP at depth 2 gave",
        f"  {pct(off['spec-dflash-n2']['free_pct'])} and {pct(off['spec-mtp-n2']['free_pct'])} when replies ended on their own, and "
        f"DFlash at depth 4",
        f"  {pct(off['spec-dflash-n4']['free_pct'])}. Forced to 300 tokens the first two gave "
        f"{pct(off['spec-dflash-n2']['change_pct'])} and {pct(off['spec-mtp-n2']['change_pct'])}, but",
        "  on six of the ten prompts what forcing added is only emoji and other",
        "  symbols, which are easy to draft ([thinking off](#thinking-off), run W2).",
        "- **Twelve runs of one setting:** DFlash at depth 2 on one day, the figure's run",
        f"  among them, gave {pct(t['min_pct'])} to {pct(t['max_pct'])}, median {pct(t['median_pct'])}.",
        "- **Several requests at once:** the gains shrank or turned into losses; at eight",
        f"  requests, DFlash at depth 4 cut total throughput by {abs(c['spec-dflash-n4']['change_pct']['8']):.1f} %.",
        "- **Deeper drafts:** DFlash at depths 6 and 8, and MTP at depth 8, were slower",
        "  than no speculation ([draft depth](#draft-depth)).",
        "",
        "The drafters take GPU memory, and llama.cpp moved more of the target model to",
        "system memory for them, so these figures include that cost",
        "([GPU memory](#gpu-memory)).",
    ))

    whole = held["whole"]
    k_run = next(r for r in data["depth"]["rows"] if r["name"] == "DFlash")
    require(str(k_run["fit_target"]) == "2048" and k_run["baseline_tok_s"] > t["baseline_tok_s"][1],
            "run K no longer decodes faster than the twelve runs")
    changed = held["output_differs"]
    require(changed["differ"] > 0, "moving weights to system memory no longer changes output")
    in_memory = "\n".join((
        f"With every layer on the GPU, the target model takes {mib(whole)} MiB there.",
        "When llama.cpp's `--fit`, on by default, cannot keep its free-memory margin,",
        "it moves some of the target's expert weights to system memory. The CPU",
        "computes with them, except in a micro-batch of 32 tokens or more, for which",
        "the experts that micro-batch uses are first copied to the GPU. With one",
        "request in flight a generation step is one micro-batch. Every arm here with a",
        "server log and weights in system memory also read part of a prompt in a",
        "micro-batch that long, so each copied experts at least once. With one request",
        "at a time, tokens per second are timed over generation only; the total",
        "throughput of concurrent runs includes the prompts. Every log still reads",
        "`offloaded 41/41 layers to GPU`; the size of the CUDA buffer shows the move.",
        "A drafter takes more memory, so more of the target moved, and some had moved",
        "even without one:",
        "",
        "| Setting, run O2 | Target on the GPU | Target in system memory |",
        "|---|---:|---:|",
        *(f"| {label} | {mib(held['o2'][arm])} MiB | {mib(whole - held['o2'][arm])} MiB |"
          for label, arm in (("No speculation, and the n-gram methods", "baseline"),
                             (NAMES["spec-dflash-n2"], "spec-dflash-n2"),
                             (NAMES["spec-dflash-n4"], "spec-dflash-n4"),
                             ("External draft model", "spec-draft-n8"),
                             (NAMES["spec-mtp-n2"], "spec-mtp-n2"))),
        "",
        "For DFlash, llama.cpp could not estimate the drafter (its logs say so). The",
        "extra move comes from the target's rollback buffer, which grows with draft",
        "depth and which the estimate counts twice; the drafter loaded into the margin.",
        f"n-gram mod drafts up to 64 tokens at once. In {held['ngram_long'][0]} of its {held['ngram_long'][1]}",
        "drafted steps in run O2, the system-memory experts that step used were copied",
        "to the GPU, which no generation step without speculation did: part of its",
        "generation ran on the GPU where the arm without speculation used the CPU.",
        "",
        "Where the weights sit changes the text as well as the speed. With one",
        "request at a time each run repeated its own text exactly, but without",
        "speculation run K, with the whole target on the GPU, and run O2 produced",
        f"different text on {changed['differ']} of the {changed['prompts']} prompts. Run K (a 2,048 MiB margin instead of 3,072) also decoded faster",
        f"without speculation: {k_run['baseline_tok_s']:.1f} tokens per second, against {t['baseline_tok_s'][0]:.1f} to",
        f"{t['baseline_tok_s'][1]:.1f} in the twelve runs at 3,072 MiB below.",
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
    require(ngram["drafted"] < 400, "the n-gram map drafted more")
    reasoning = [o[a] for a in ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2")]
    require(all(r["no_answer"] == r["requests"] for r in reasoning),
            "a DFlash or MTP reply reached an answer")
    activity = "\n".join((
        "A high acceptance rate does not mean a gain. For the external model at depth 1,",
        f"the drafter's counter reports every draft token accepted and the server's {share(one['accepted'], one['drafted'])};",
        "[ERRATA A13](../ERRATA.md#a13-there-are-two-acceptance-counters-they-disagree-and-the-disagreement-is-exactly-the-checkpoint-path)",
        "calls the server count an under-count for this kind of drafter. Either way it cut",
        f"decode speed by {abs(one['change_pct']):.1f} %. The n-gram map drafted {ngram['drafted']} tokens for",
        f"{ngram['generated']:,} output tokens, too few to matter.",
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
        f"DFlash at depth 2, run twelve times on one day, gave {pct(t['min_pct'])} to {pct(t['max_pct'])}",
        "over no speculation in the same run",
        "([run by run](../v4_audit_2026_08_25/README.md#what-supports-that-result-and-what-limits-it)).",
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
    require(all(c[a]["decode_all_pct"] < 0 and c[a]["first_eight_pct"] < c[a]["decode_all_pct"]
                for a in ("spec-dflash-n4", "spec-mtp-n2")),
            "four requests no longer decode slower with speculation")
    conc += [
        "",
        "Measured as decode speed, DFlash and MTP were already slower than no",
        f"speculation at four requests: {pct(c['spec-dflash-n4']['decode_all_pct'])} and {pct(c['spec-mtp-n2']['decode_all_pct'])} over all ten requests, and",
        f"{pct(c['spec-dflash-n4']['first_eight_pct'])} and {pct(c['spec-mtp-n2']['first_eight_pct'])} over the first eight, which ran with four in flight",
        "for nearly their whole time. The batch of ten ends with only two running.",
        "",
        "At eight requests DFlash and MTP had less of the target model on the GPU than at",
        f"four: {mib(at['spec-dflash-n4']['8'][1])} MiB against {mib(at['spec-dflash-n4']['4'][1])} for DFlash, and "
        f"{mib(at['spec-mtp-n2']['8'][1])} against {mib(at['spec-mtp-n2']['4'][1])}",
        "for MTP. Without speculation the target also lost room there, but less:",
        f"{mib(at['spec-dflash-n4']['4'][0] - at['spec-dflash-n4']['8'][0])} MiB in the DFlash run and "
        f"{mib(at['spec-mtp-n2']['4'][0] - at['spec-mtp-n2']['8'][0])} in the MTP run. Of DFlash's {held['long_at_eight']['spec-dflash-n4'][1]} drafted",
        f"steps there, {held['long_at_eight']['spec-dflash-n4'][0]} had a micro-batch of 32 tokens or more, and the system-memory",
        "experts that micro-batch used were copied to the GPU; in MTP's steps no",
        f"micro-batch with drafted or generated tokens held more than {held['long_at_eight']['spec-mtp-n2'][2]}. The external",
        f"draft model ran with `-ngl 999` and `-c 16384`, which kept all {mib(whole)} MiB on",
        "the GPU at every level.",
        "",
        "With several requests in flight no arm wrote the same text in all three",
        "repeats, the arm without speculation included.",
    ]

    thinking = ["| Setting | Thinking on, run O2 | Off, 300 tokens forced, run W2 | Off, natural stop, run W2 |",
                "|---|---:|---:|---:|"]
    for name in W2_ARMS:
        thinking.append("| {} | {} | {} | {} |".format(
            NAMES[name], pct(o[name]["change_pct"]), pct(off[name]["change_pct"]),
            pct(off[name]["free_pct"])))
    order = [(o["spec-dflash-n2"]["change_pct"], o["spec-mtp-n2"]["change_pct"]),
             (off["spec-dflash-n2"]["change_pct"], off["spec-mtp-n2"]["change_pct"]),
             (off["spec-dflash-n2"]["free_pct"], off["spec-mtp-n2"]["free_pct"])]
    more = held["o2"]["spec-dflash-n2"] - held["o2"]["spec-mtp-n2"]
    n2, mtp, n4 = (off[a] for a in ("spec-dflash-n2", "spec-mtp-n2", "spec-dflash-n4"))
    require(len(data["thinking_off"]["padded"]) == 6 and data["thinking_off"]["prompts"] == 10,
            "forcing no longer adds only symbols on six of the ten prompts")
    require(n4["padded_free_pct"] < 0 < n4["padded_pct"]
            and min(n4["rest_free_pct"], n4["rest_pct"]) > 0,
            "DFlash at depth 4 no longer changes sides on the six prompts alone")
    require(order[0][0] > order[0][1] and all(a < b for a, b in order[1:]) and more > 0,
            "DFlash and MTP no longer change places, or MTP no longer keeps more on the host")
    require(all(held["w2"][a] == held["o2"][a] for a in ("spec-dflash-n2", "spec-mtp-n2")),
            "W2's memory split is not O2's")
    thinking += [
        "",
        "Each column is compared with no speculation from its own run. Which of DFlash",
        "and MTP comes first changes between the columns, and MTP kept more of the",
        f"target in system memory, {mib(more)} MiB more than DFlash at depth 2, so these runs",
        "do not rank the two.",
        "",
        "The forced column is not the gain on a longer reply. On six of the ten",
        "prompts, what forcing added to the DFlash and MTP replies, and to those",
        "without speculation, is only emoji and other symbols, which are easy to",
        "draft. Over those six, DFlash and MTP at depth 2 gave",
        f"{pct(n2['padded_pct'])} and {pct(mtp['padded_pct'])} forced, against "
        f"{pct(n2['padded_free_pct'])} and {pct(mtp['padded_free_pct'])} left to stop;",
        f"over the other four, {pct(n2['rest_pct'])} and {pct(mtp['rest_pct'])} against "
        f"{pct(n2['rest_free_pct'])} and {pct(mtp['rest_free_pct'])}; three of those four",
        "already ran to 300 tokens without speculation. On the fourth, `code_small`,",
        "forcing added words, and every setting did worse forced than left to stop. DFlash at",
        f"depth 4 was behind no speculation over the six left to stop "
        f"({pct(n4['padded_free_pct'])}) and ahead",
        f"forced ({pct(n4['padded_pct'])}); over the other four it was ahead both ways",
        "([ERRATA A23](../ERRATA.md#a23-forced-replies-mostly-added-symbols-and-other-errors-found-with-it)).",
        "",
        "Run R, on the twenty other prompts with replies left to stop, gave",
        f"{pct(off_other['spec-dflash-n2'])} for DFlash and {pct(off_other['spec-mtp-n2'])} for MTP.",
    ]

    used = data["placement"]["footprint_mib"]
    require(used["baseline"][1] <= used["baseline"][0] and used["spec-dflash-n2"][1] == used["spec-dflash-n2"][0],
            "run Y kept more of the target on the GPU than run O2")
    place = "\n".join((
        "In September, on the same host (an i9-13900K), moving `llama-server` from the",
        f"performance cores to the efficiency cores slowed decoding by {abs(y['spec-dflash-n2']['change_pct']):.2f} %",
        f"with DFlash at depth 2 ({y['spec-dflash-n2']['p_tok_s']:.1f} to {y['spec-dflash-n2']['e_tok_s']:.1f} tok/s) and "
        f"{abs(y['baseline']['change_pct']):.2f} % without ({y['baseline']['p_tok_s']:.1f} to {y['baseline']['e_tok_s']:.1f})",
        f"(run Y, {data['placement']['blocks']} blocks, same output on both sets of cores).",
        "",
        "Run Y used the same 3,072 MiB margin as run O2. Its memory use shows that",
        "neither arm, with DFlash or without, held more of the target on the GPU than in",
        "O2, so the CPU had part of the model to compute. Its server logs are not",
        "published.",
    ))

    caveat = "\n".join((
        "So every August DFlash, MTP and external draft figure on this page compares",
        "two different placements, except the external model's concurrency column. No",
        "run here holds the placement fixed for DFlash or MTP. The external model's",
        "loss does not depend on the move: in that column the whole target was on the",
        "GPU in every arm.",
        "[ERRATA A20](../ERRATA.md#a20---fit-kept-a-different-amount-of-the-target-model-in-host-memory-for-different-arms) says which other results this touches.",
    ))

    return {"headline": headline, "memory": in_memory, "placement-caveat": caveat,
            "o2-table": "\n".join(table),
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
    """Every figure the page shows exists, was drawn from the current data by the
    current script, and has not been edited since."""
    digest = hashlib.sha256((root / DATA).read_bytes()).hexdigest()
    sums = root / FIGURE_SUMS
    recorded = {name: value for value, name in
                (line.split("  ", 1) for line in sums.read_text(encoding="utf-8").splitlines())
                } if sums.is_file() else {}
    shown = sorted(set(re.findall(r'(?:src|srcset|href)="\.\./(docs/readme/figures/[^"]+)"', text)))
    bad = [] if shown else [f"{PAGE}: no figures"]
    if recorded.get(DRAWER) != hashlib.sha256((root / DRAWER).read_bytes()).hexdigest():
        bad.append(f"{FIGURE_SUMS}: the figures were not drawn by the current {DRAWER}; run it")
    for rel in shown:
        path = root / rel
        if not path.is_file():
            bad.append(f"{rel}: missing")
        elif digest not in path.read_text(encoding="utf-8"):
            bad.append(f"{rel}: not drawn from the current {DATA}; "
                       f"run docs/readme/generate_figures.py")
        elif recorded.get(rel) != hashlib.sha256(path.read_bytes()).hexdigest():
            bad.append(f"{rel}: not the file {DRAWER} wrote")
    return bad


def picture(name: str, alt: str) -> str:
    """One figure on the page: a link to it, and the file each screen is shown."""
    to = f"../{FIGURES}/{name}"
    wide_dark = "(prefers-color-scheme: dark)"
    narrow = "(max-width: 600px)"
    return "\n".join((
        f'<a href="{to}.svg">',
        "<picture>",
        f'  <source media="{wide_dark} and {narrow}" srcset="{to}_narrow_dark.svg">',
        f'  <source media="{narrow}" srcset="{to}_narrow.svg">',
        f'  <source media="{wide_dark}" srcset="{to}_dark.svg">',
        f'  <img src="{to}.svg" width="838" alt="{alt}">',
        "</picture>",
        "</a>",
    ))


def bad_pictures(text: str, alts: dict[str, str]) -> list[str]:
    """Each figure is on the page once, as `picture` writes it, and nothing else
    on the page points at a figure. A check of the `<img>` alone passes a page
    that shows a phone some other file, or none."""
    out = []
    for name, alt in alts.items():
        block = picture(name, alt)
        if text.count(block) != 1:
            out.append(f"{PAGE}: the picture of {name} is not as it has to be")
        text = text.replace(block, "")
    if f"{FIGURES}/" in text or "<picture" in text:
        out.append(f"{PAGE}: a figure or a picture outside those blocks")
    return out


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
    bad += [f"{PAGE}: {name}.svg is not described as: {alt}" for name, alt in alt_texts(data).items()
            if not re.search(rf'<img src="\.\./{FIGURES}/{name}\.svg"[^>]* alt="{re.escape(alt)}"', text)]
    bad += bad_pictures(text, alt_texts(data))
    if not (ROOT / DATA).is_file() or (ROOT / DATA).read_text(encoding="utf-8") != serialise(data):
        bad.append(f"{DATA} differs from the records")
    else:
        bad += check_figure_files(ROOT, text)
    if bad:
        sys.exit("\n".join(bad))
    print(f"{PAGE} matches the committed request records")


if __name__ == "__main__":
    main()
