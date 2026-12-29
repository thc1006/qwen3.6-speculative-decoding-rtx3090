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
the data file it was drawn from.

Standard library and analysis/paired_blocks.py only.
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

ROOT = Path(__file__).resolve().parents[1]
PAGE = ".github/README.md"
DATA = "docs/readme/figure_data.json"
FIGURES = "docs/readme/figures"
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
W2_SESSIONS = tuple(f"matrix_W2_s{i}_20260830_220554" for i in range(1, 13))
W2_ARMS = ("spec-dflash-n2", "spec-mtp-n2", "spec-dflash-n4", "spec-draft-n8")
RUN_Y = "matrix_Y_pinning_20260926_131110"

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
                    "drafted": drafted, "accepted": accepted, "generated": generated})
    positions, blocks = paired_blocks.observed_schedule(run)
    require(blocks == 9 and paired_blocks.is_position_balanced(positions),
            "O2 is not balanced for position")
    out.sort(key=lambda r: -r["tok_s"])
    return {"run": O2, "blocks": 9, "requests": 90 * len(out), "rows": out}


def twelve(root: Path) -> dict:
    out, texts, drafts, bases, servers = [], {}, {}, [], set()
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
        out.append({"tag": tag, "run": dirname, "blocks": len(arm),
                    "timed_build": library == TIMED_LIBRARY,
                    "change_pct": 100 * (rate(arm) / rate(base) - 1)})
    require(all(len(v) == 1 for v in texts.values()), "output differs between runs")
    require(all(len(v) == 1 for v in drafts.values()), "draft counts differ between runs")
    require(len(servers) == 1, "the server binary differs between runs")
    changes = [r["change_pct"] for r in out]
    return {"rows": out, "blocks": sum(r["blocks"] for r in out),
            "min_pct": min(changes), "max_pct": max(changes),
            "baseline_cv_pct": 100 * st.stdev(bases) / st.mean(bases)}


def concurrency(root: Path) -> dict:
    out = []
    for name, runs in CONCURRENCY:
        cells = {}
        for level, dirname in runs.items():
            run = root / V4 / dirname
            m = manifest(run)
            require(m["concurrency"] == level and m["think"] == "on",
                    f"{dirname}: not {level} in flight with thinking on")
            records = arms(run, ("baseline", name))
            mean = {}
            for key, recs in records.items():
                require(len(recs) == 3, f"{dirname}: {key} does not have three repeats")
                for record in recs.values():
                    agg = record["aggregate_tok_s"]
                    tokens = sum(r["predicted_n"] for r in record["rows"])
                    # runs A to R recorded this under the older name
                    peak = record.get("max_client_requests_in_flight", record.get("max_in_flight"))
                    require(peak == level,
                            f"{dirname}: {key} did not have {level} requests in flight")
                    require(abs(agg - tokens / record["wall_s"]) <= 0.01 * agg,
                            f"{dirname}: {key} throughput is not tokens over wall time")
                mean[key] = st.mean(r["aggregate_tok_s"] for r in recs.values())
            cells[str(level)] = 100 * (mean[name] / mean["baseline"] - 1)
        out.append({"arm": name, "change_pct": cells})
    return {"rows": out, "repeats": 3}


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
    """Run W2: every request ran to 300 tokens in the '-cap' arms."""
    logs: dict[str, list[float]] = {a: [] for a in W2_ARMS}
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
        base = records["baseline-cap"]
        for name in W2_ARMS:
            capped = records[f"{name}-cap"]
            require(all(r["predicted_n"] == 300 for r in rows_of(capped) + rows_of(base)),
                    f"{dirname}: a capped request did not produce 300 tokens")
            logs[name].append(st.mean(block_logs(capped, base)))
    return {"sessions": len(W2_SESSIONS),
            "rows": [{"arm": n, **interval(logs[n])} for n in W2_ARMS]}


def placement(root: Path) -> dict:
    """Run Y: the server on eight performance cores, then on eight efficiency cores."""
    run = root / V5 / RUN_Y
    records = arms(run)
    out = []
    for name in ("spec-dflash-n2", "baseline"):
        fast, slow = records[name], records[name + "-ecore"]
        require(len(fast) == len(slow) == 12, f"run Y: {name} is not twelve blocks")
        for k in fast:
            require([[r["content"], r["reasoning_content"], r["tokens"]] for r in fast[k]["rows"]]
                    == [[r["content"], r["reasoning_content"], r["tokens"]] for r in slow[k]["rows"]],
                    f"run Y: {name} output differs between placements")
        out.append({"arm": name,
                    "p_tok_s": st.mean(paired_blocks.pooled(r["rows"]) for r in fast.values()),
                    "e_tok_s": st.mean(paired_blocks.pooled(r["rows"]) for r in slow.values()),
                    **interval(block_logs(slow, fast))})
    return {"run": RUN_Y, "blocks": 12, "rows": out}


@functools.lru_cache(maxsize=None)
def compute(root: Path = ROOT) -> dict:
    return {"o2": o2(root), "twelve": twelve(root), "concurrency": concurrency(root),
            "thinking_off": thinking_off(root), "placement": placement(root)}


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def blocks(data: dict) -> dict[str, str]:
    """The text of every marked block on the front page."""
    o = {r["arm"]: r for r in data["o2"]["rows"]}
    t, c = data["twelve"], {r["arm"]: r["change_pct"] for r in data["concurrency"]["rows"]}
    off = {r["arm"]: r for r in data["thinking_off"]["rows"]}
    y = {r["arm"]: r for r in data["placement"]["rows"]}

    headline = "\n".join((
        "With one request at a time and thinking on, a drafter made for this model made",
        "decoding faster, and a small general model used as the drafter made it much slower:",
        "",
        f"- **DFlash, draft depth 2: {signed(o['spec-dflash-n2']['change_pct'])} %** tokens per second over no speculation.",
        f"  Run twelve times on one day, the same setting ranged from {signed(t['min_pct'])} % to {signed(t['max_pct'])} %.",
        f"- **MTP, draft depth 2: {signed(o['spec-mtp-n2']['change_pct'])} %.**",
        f"- **Qwen3.5-0.8B as the draft model, depth 1: {signed(o['spec-draft-n1']['change_pct'])} %.**",
        "",
        "With several requests at once the gains shrink or turn into losses: at eight",
        f"requests DFlash at depth 4 was {signed(c['spec-dflash-n4']['8'])} % and MTP at depth 2 was {signed(c['spec-mtp-n2']['8'])} %.",
    ))

    table = ["| Setting | tok/s | Change | 95 % interval | Draft tokens per output token | Accepted |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in data["o2"]["rows"]:
        base = r["arm"] == "baseline"
        low, high = r["ci95_pct"]
        table.append("| {} | {:.1f} | {} | {} | {:.3f} | {} |".format(
            NAMES[r["arm"]], r["tok_s"],
            "reference" if base else f"{signed(r['change_pct'])} %",
            "n/a" if base else f"{signed(low, 2)} to {signed(high, 2)} %",
            r["drafted"] / r["generated"],
            f"{100 * r['accepted'] / r['drafted']:.1f} %" if r["drafted"] else "n/a"))

    ngram = o["ngram-map-k4v-m8"]
    activity = "\n".join((
        "A high acceptance rate does not mean a gain. The external model at depth 1 had",
        f"{100 * o['spec-draft-n1']['accepted'] / o['spec-draft-n1']['drafted']:.1f} % of its draft tokens accepted and was still "
        f"{signed(o['spec-draft-n1']['change_pct'])} %. The n-gram map's",
        f"{100 * ngram['accepted'] / ngram['drafted']:.1f} % comes from {ngram['drafted']} draft tokens for "
        f"{ngram['generated']:,} output tokens, too few to matter.",
    ))

    spread = "\n".join((
        f"The twelve runs hold {t['blocks']} blocks. Every block produced the same text with DFlash,",
        "and the same text without it, and DFlash had the same number of tokens drafted and",
        f"accepted each time. The no-speculation rate varied by {t['baseline_cv_pct']:.2f} % across runs",
        f"(coefficient of variation); the DFlash gain moved by {t['max_pct'] - t['min_pct']:.1f} percentage points.",
    ))

    conc = ["| Requests in flight | External draft, depth 8 | DFlash, depth 4 | MTP, depth 2 |",
            "|---:|---:|---:|---:|"]
    for level in ("1", "4", "8"):
        conc.append("| {} | {} % | {} % | {} % |".format(
            level, signed(c["spec-draft-n8"][level]),
            signed(c["spec-dflash-n4"][level]), signed(c["spec-mtp-n2"][level])))

    thinking = ["| Setting | Thinking on, run O2 | Thinking off, run W2 |", "|---|---:|---:|"]
    for name in W2_ARMS:
        thinking.append("| {} | {} % | {} % |".format(
            NAMES[name], signed(o[name]["change_pct"]), signed(off[name]["change_pct"])))

    place = "\n".join((
        "On the i9-13900K host, moving `llama-server` from the performance cores to the",
        f"efficiency cores slowed decoding by {abs(y['spec-dflash-n2']['change_pct']):.2f} % with DFlash and "
        f"{abs(y['baseline']['change_pct']):.2f} % without",
        f"(run Y, {data['placement']['blocks']} blocks, same output in both placements).",
    ))

    return {"headline": headline, "o2-table": "\n".join(table), "activity": activity,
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
