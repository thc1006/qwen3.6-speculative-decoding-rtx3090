#!/usr/bin/env python3
"""The log-derived records over the measured requests only (ERRATA A21).

Before the requests an arm-run records, the runner sends as many warm-up
requests as it runs at once, and the server log holds those too. Five committed
files were read from whole logs, so they count the warm-up:

- acceptance_counter_comparison.json: the drafter's own counter and the
  speculative checkpoint events
- the checkpoint timers of runs T, T3 and T4
- spec_accounting_20260826.json: the drafter accounting of runs J2, K1 and M1

This reads the same logs from the first measured request on, with the same
extractors, and writes analysis/measured_requests.json. docs/errata/A21.md gives
each affected figure as published and over the measured requests.

    python3 analysis/measured_requests.py                  # print the tables
    python3 analysis/measured_requests.py --check          # documents against the records
    python3 analysis/measured_requests.py --write-tables   # rebuild docs/errata/A21.md's tables
    python3 analysis/measured_requests.py --logs ARCHIVE... --write
    python3 analysis/measured_requests.py --logs ARCHIVE... --check

--logs takes the raw_logs archives of release v4.2, read through zstd, or one
directory they were unpacked into. A log is read only if its SHA-256 is the one
EVIDENCE_MANIFEST.sha256 holds for it.
"""
from __future__ import annotations

import collections
import contextlib
import json
import re
import statistics as st
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_acceptance_counters as counters  # noqa: E402
import extract_checkpoint_timers as timers      # noqa: E402
import extract_spec_accounting as accounting    # noqa: E402
import past_threshold_fit                       # noqa: E402
import placement_effects                        # noqa: E402
import placement_from_logs                      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = "v4_audit_2026_08_25/data"
RECORD = "analysis/measured_requests.json"
TABLES = "docs/errata/A21.md"
BEGIN, END = "<!-- measured:begin -->\n", "<!-- measured:end -->\n"

COMPARISON = "acceptance_counter_comparison.json"
ACCOUNTING = "spec_accounting_20260826.json"
RUN_T = "matrix_T_timers_20260826_182639"
RUN_T3 = "matrix_T3_timers_20260826_203251"
RUN_T4 = "matrix_T4_split_20260827_175051"
TIMERS = {  # record file -> the run whose logs it was read from
    "checkpoint_timers_20260826.json": RUN_T,
    "checkpoint_timers_20260827_split.json": RUN_T4,
    f"{RUN_T3}/checkpoint_timers.json": RUN_T3,
}
# Committed directory -> the name the log archives keep the run under.
ARCHIVED_AS = {
    "C_master_matrix_think_on": "matrix_C_20260825_204529",
    "D_master_matrix_think_off": "matrix_D_20260825_204529",
    "E_past_threshold": "matrix_E_threshold_20260825_224802",
    "H_pmin_sweep": "matrix_H_pmin_20260826_005716",
}
# Runs that stopped before finishing: the comparison has their rows, the tree
# has no arm-run records for them. Each ran one request at a time.
UNRECORDED = {
    "matrix_G_dflash_20260826_000124",
    "matrix_I_conc1_20260826_012917",
    "matrix_J_dflash_fit_20260826_014308",
}
# The acceptance boundary run L fitted, and the fewest drafted tokens an arm-run
# needs to be scored against it (the audit README's scorecard).
BOUNDARY, ENOUGH = 48.2, 100


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def committed(root: Path, name: str) -> list[dict]:
    held = json.loads((root / DATA / name).read_text(encoding="utf-8"))
    return held if isinstance(held, list) else held["rows"]


def run_dir(root: Path, run: str) -> Path:
    for name, archived in ARCHIVED_AS.items():
        if archived == run:
            return root / DATA / name
    return root / DATA / run


def log_name(run: str, stem: str) -> str:
    return f"{run}/server_logs/{stem}.log"


def sent(root: Path, run: str, stem: str, text: str) -> tuple[int, int]:
    """(warm-up, measured) requests of one arm-run."""
    path = run_dir(root, run) / f"{stem}.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        # the August runner sent one request at a time and recorded no figure
        return record.get("concurrency", 1), len(record["rows"])
    require(run in UNRECORDED, f"{run} {stem}: no arm-run record")
    return 1, len({found[2] for found in placement_from_logs.PROMPT.finditer(text)}) - 1


def last(pattern, text: str):
    found = None
    for found in pattern.finditer(text):
        pass
    return found


def gained(pattern, text: str, before: str, group: int, kind=int):
    """A running total's growth over the measured requests."""
    end, start = last(pattern, text), last(pattern, before)
    require(end is not None, "no drafter statistics in the log")
    return kind(end.group(group)) - (kind(start.group(group)) if start else 0)


def comparison_row(row: dict, text: str, part: str, before: str) -> dict:
    stats = counters.RE_STATS
    calls, drafts, drafted, accepted = (gained(stats, text, before, g) for g in (2, 4, 6, 7))
    require(drafted == row["server_drafted"],
            f"{row['run']} {row['arm']} {row['repeat']}: the drafter drafted {drafted} "
            f"measured tokens, the server {row['server_drafted']}")
    return {"run": row["run"], "arm": row["arm"], "repeat": row["repeat"],
            "drafter_calls_generate": calls, "drafter_drafts": drafts,
            "drafter_drafted": drafted, "drafter_accepted": accepted,
            "drafter_pct": round(100 * accepted / drafted, 1) if drafted else None,
            "checkpoints_created": part.count("created speculative checkpoint"),
            "checkpoints_restored": part.count("restoring speculative checkpoint")}


def timer_row(stem: str, run: str, text: str, part: str, before: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{stem}.log"
        path.write_text(part, encoding="utf-8")
        row = {"run": run, **timers.analyse(str(path))}
    # the drafter's own time inside generate(), which no committed record holds
    # for these runs
    dur = accounting.RE_STATS
    for key, whole, upto in (("drafter_generate_s", text, before),
                             ("drafter_generate_s_whole_log", text, "")):
        row[key] = (round(gained(dur, whole, upto, 9, float) / 1000, 2)
                    if last(dur, whole) else 0.0)
    row["sync_us"] = sum(int(v) for body in timers.RE_AUDIT.findall(part)
                         for k, v in timers.RE_PAIR.findall(body) if k.startswith("sync_"))
    for key, whole in (("", part), ("_whole_log", text)):
        row[f"audit_records{key}"] = len(timers.RE_AUDIT.findall(whole))
        row[f"context_checkpoints{key}"] = (whole.count("created context checkpoint")
                                            + whole.count("restored context checkpoint"))
    return row


def accounting_row(row: dict, stem: str, text: str, part: str, before: str) -> dict:
    created = accounting.RE_CREATE.findall(part)
    restored = [int(v) for v in accounting.RE_RESTORE.findall(part)]
    out = {"run": row["run"], "arm": row["arm"], "log": f"{stem}.log",
           "checkpoints_created": len(created), "checkpoints_restored": len(restored)}
    if created:
        written = round(sum(float(a) for a, _ in created) / 1024, 2)
        read_back = round(sum(restored) / 2 ** 30, 2)
        out.update(nominal_state_written_gib=written, nominal_state_read_back_gib=read_back,
                   nominal_state_total_gib=round(written + read_back, 2))
    dur = accounting.RE_STATS
    if last(dur, text):
        drafts, drafted, accepted = (gained(dur, text, before, g) for g in (2, 4, 5))
        out.update(drafts_generated=drafts, draft_tokens_generated=drafted,
                   draft_tokens_accepted=accepted,
                   draft_token_acceptance_pct=round(100 * accepted / drafted, 1),
                   drafter_generate_s=round(gained(dur, text, before, 9, float) / 1000, 2))
    return out


def from_logs(root: Path, sources: list[Path]) -> dict:
    held = placement_from_logs.attested(root)
    wanted: dict[str, list[tuple[str, int]]] = {}
    for i, row in enumerate(committed(root, COMPARISON)):
        wanted.setdefault(log_name(row["run"], f"{row['arm']}__rep{row['repeat']}"),
                          []).append((COMPARISON, i))
    for name, run in TIMERS.items():
        for i, row in enumerate(committed(root, name)):
            wanted.setdefault(log_name(run, row["log"][:-4]), []).append((name, i))
    for i, row in enumerate(committed(root, ACCOUNTING)):
        wanted.setdefault(log_name(row["run"], row["log"][:-4]), []).append((ACCOUNTING, i))
    out: dict[tuple[str, int], dict] = {}
    seen = set()
    for name, data in placement_from_logs.log_bytes(sources, set(wanted)):
        if name in seen:
            continue
        seen.add(name)
        text = placement_from_logs.check_log(name, data, held)
        run, stem = name.split("/")[0], Path(name).stem
        part = placement_from_logs.measured_part(text, *sent(root, run, stem, text))
        before = text[:len(text) - len(part)]
        for record, i in wanted[name]:
            row = committed(root, record)[i]
            if record == COMPARISON:
                out[record, i] = comparison_row(row, text, part, before)
            elif record == ACCOUNTING:
                out[record, i] = accounting_row(row, stem, text, part, before)
            else:
                out[record, i] = timer_row(stem, run, text, part, before)
    missing = sorted(set(wanted) - seen)
    require(not missing, f"{len(missing)} logs not found, the first {missing[:3]}")

    def rows(record: str) -> list[dict]:
        return [out[record, i] for i in range(len(committed(root, record)))]

    return {"what": "the figures of five committed files read from the first measured "
                    "request of each server log on, so without the runner's warm-up "
                    "requests (ERRATA A21)",
            "written_by": "analysis/measured_requests.py",
            "comparison": rows(COMPARISON),
            "timers": {name: rows(name) for name in TIMERS},
            "accounting": rows(ACCOUNTING)}


def serialise(data: dict) -> str:
    return json.dumps(data, indent=1) + "\n"


def record_of(root: Path) -> dict:
    """The committed record, held to what the tree can check without the logs:
    the same rows as the committed files, and the two counters drafting alike."""
    record = json.loads((root / RECORD).read_text(encoding="utf-8"))
    original = committed(root, COMPARISON)
    key = lambda r: (r["run"], r["arm"], r["repeat"])  # noqa: E731
    require([key(r) for r in record["comparison"]] == [key(r) for r in original],
            f"{RECORD}: the comparison rows are not the committed record's")
    for new, old in zip(record["comparison"], original):
        require(new["drafter_drafted"] == old["server_drafted"],
                f"{RECORD}: {key(new)} drafted differs from the server's count")
        if new["checkpoints_created"] == 0:
            require(new["drafter_accepted"] == old["server_accepted"],
                    f"{RECORD}: {key(new)} took no checkpoint and the counters differ")
        else:
            require(new["drafter_accepted"] > old["server_accepted"],
                    f"{RECORD}: {key(new)} took checkpoints and the server is not below")
    require(sorted(record["timers"]) == sorted(TIMERS), f"{RECORD}: the timer records differ")
    for name in TIMERS:
        require([r["log"] for r in record["timers"][name]]
                == [r["log"] for r in committed(root, name)],
                f"{RECORD}: {name} rows are not the committed record's")
    require([(r["run"], r["log"]) for r in record["accounting"]]
            == [(r["run"], r["log"]) for r in committed(root, ACCOUNTING)],
            f"{RECORD}: the accounting rows are not the committed record's")
    return record


# --- the figures, each as published and over the measured requests ------------

def decode_s(root: Path, run: str, arm: str) -> float:
    """Mean decode time of one arm over its repeats, from the request records."""
    totals = [sum(r["predicted_ms"] for r in json.loads(p.read_text(encoding="utf-8"))["rows"])
              for p in sorted((root / DATA / run).glob(f"{arm}__rep*.json"))]
    return st.mean(totals) / 1000


def one(values) -> int:
    """The same count in every repeat."""
    held = set(values)
    require(len(held) == 1, f"the repeats differ: {sorted(held)}")
    return held.pop()


def spread(values) -> str:
    """One count, or the lowest and highest of several."""
    held = sorted(set(values))
    return str(held[0]) if len(held) == 1 else f"{held[0]} to {held[-1]}"


def arm_rows(rows: list[dict], arm: str) -> list[dict]:
    return [r for r in rows if r["arm"] == arm]


def printed_accounting(root: Path) -> dict[str, tuple[str, str]]:
    """A12's accounting table as printed: row -> (seconds, share of the excess).

    The drafter's time and the unattributed rest are there and in no committed
    record, so their published figures are read from the entry."""
    entry = (root / "ERRATA.md").read_text(encoding="utf-8").split("### A12.", 1)[1]
    table = entry.split("| | seconds | share of the excess |\n", 1)[1].split("\n\n", 1)[0]
    out = {}
    for line in table.splitlines()[1:]:
        label, seconds, share = (c.strip().replace("**", "") for c in line.strip("|").split("|"))
        out[label] = (seconds, share.removesuffix(" %"))
    return out


def checkpoint_cost(root: Path, record: dict) -> list[list[tuple[str, str, str]]]:
    """A12, A16 and B9: run T, then T4 and T3."""
    names = list(TIMERS)
    old = {name: committed(root, name) for name in names}
    new = record["timers"]
    t_name, t4_name, t3_name = names
    excess = {run: decode_s(root, run, "spec-draft-n8") - decode_s(root, run, "baseline")
              for run in (RUN_T, RUN_T4, RUN_T3)}
    n8_old, n8_new = arm_rows(old[t_name], "spec-draft-n8"), arm_rows(new[t_name], "spec-draft-n8")
    printed = printed_accounting(root)
    whole = round(excess[RUN_T], 1)

    def mean(rows, *keys):
        return st.mean(sum(r[k] for k in keys) for r in rows)

    def cells(label, fn, fmt="{:.2f}"):
        return (label, fmt.format(fn(n8_old)), fmt.format(fn(n8_new)))

    def share(seconds):
        return f"{100 * round(seconds, 2) / whole:.1f}"

    # the table adds up as A12's does: rounded terms against the rounded excess
    gen = next(r["drafter_generate_s"] for r in n8_new if r["log"].endswith("__rep0.log"))
    left = whole - round(mean(n8_new, "checkpoint_total_s"), 2) - gen
    run_t = [
        ("excess over no speculation, s", f"{whole}", f"{whole}"),
        cells("checkpoints created per arm-run", lambda r: one(x["creates"] for x in r), "{}"),
        cells("checkpoints restored per arm-run", lambda r: one(x["restores"] for x in r), "{}"),
        cells("`update_tgt`, s", lambda r: mean(r, "update_tgt_s")),
        cells("`load_tgt`, s", lambda r: mean(r, "load_tgt_s")),
        cells("`load_dft`, s", lambda r: mean(r, "load_dft_s")),
        cells("restores, `load_tgt` and `load_dft`, s",
              lambda r: mean(r, "load_tgt_s", "load_dft_s")),
        cells("all checkpoint calls, s", lambda r: mean(r, "checkpoint_total_s")),
        ("all checkpoint calls, lowest and highest repeat, s",
         *(f"{min(x['checkpoint_total_s'] for x in r):.2f} to "
           f"{max(x['checkpoint_total_s'] for x in r):.2f}" for r in (n8_old, n8_new))),
        ("share of the excess: `update_tgt`, %",
         *(share(mean(r, "update_tgt_s")) for r in (n8_old, n8_new))),
        ("share of the excess: `load_tgt`, %",
         *(share(mean(r, "load_tgt_s")) for r in (n8_old, n8_new))),
        ("share of the excess: `load_dft`, %",
         *(share(mean(r, "load_dft_s")) for r in (n8_old, n8_new))),
        ("share of the excess: restores, %",
         *(share(mean(r, "load_tgt_s", "load_dft_s")) for r in (n8_old, n8_new))),
        ("share of the excess: all checkpoint calls, %",
         *(share(mean(r, "checkpoint_total_s")) for r in (n8_old, n8_new))),
        ("drafter `generate()`, first repeat, s",
         printed["drafter `generate()`"][0], f"{gen:.2f}"),
        ("share of the excess: drafter `generate()`, %",
         printed["drafter `generate()`"][1], share(gen)),
        ("unattributed, s", printed["unattributed"][0], f"{left:.2f}"),
        ("unattributed, %", printed["unattributed"][1], share(left)),
        ("timer records in one arm-run's log",
         str(one(r["audit_records_whole_log"] for r in n8_new)),
         str(one(r["audit_records"] for r in n8_new))),
        ("context checkpoints created or restored per arm-run, every arm",
         str(one(r["context_checkpoints_whole_log"] for r in new[t_name])),
         str(one(r["context_checkpoints"] for r in new[t_name]))),
        ("DFlash drafter `generate()`, first repeat, s",
         f"{arm_rows(new[t_name], 'spec-dflash-n2')[0]['drafter_generate_s_whole_log']:.2f}",
         f"{arm_rows(new[t_name], 'spec-dflash-n2')[0]['drafter_generate_s']:.2f}"),
    ]
    others = []
    for label, name, run in (("T4", t4_name, RUN_T4), ("T3", t3_name, RUN_T3)):
        o, n = arm_rows(old[name], "spec-draft-n8"), arm_rows(new[name], "spec-draft-n8")
        others += [
            (f"run {label}: checkpoints created and restored per arm-run",
             *(f"{one(x['creates'] for x in r)} and {one(x['restores'] for x in r)}"
               for r in (o, n))),
            (f"run {label}: all checkpoint calls, s",
             *(f"{mean(r, 'checkpoint_total_s'):.2f}" for r in (o, n))),
            (f"run {label}: share of its excess, %",
             *(f"{100 * mean(r, 'checkpoint_total_s') / excess[run]:.1f}" for r in (o, n))),
        ]
        if label == "T4":
            others.append(("run T4: `update_tgt`, `load_tgt` and `load_dft`, s",
                           *(", ".join(f"{mean(r, k):.2f}" for k in
                                       ("update_tgt_s", "load_tgt_s", "load_dft_s"))
                             for r in (o, n))))
    n4 = arm_rows(new[t4_name], "spec-draft-n8")
    others.append(("run T4: waiting on `synchronize()`, s",
                   f"{st.mean(r['sync_total_s'] for r in arm_rows(old[t4_name], 'spec-draft-n8')):.3f}",
                   f"{st.mean(r['sync_us'] for r in n4) / 1e6:.3f}"))
    return [run_t, others]


@contextlib.contextmanager
def counters_of(rows: list[dict]):
    """past_threshold_fit reading these counter rows instead of the committed ones."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "counters.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        held, past_threshold_fit.COUNTERS = past_threshold_fit.COUNTERS, str(path)
        try:
            yield
        finally:
            past_threshold_fit.COUNTERS = held


def merged(root: Path, record: dict) -> list[dict]:
    """The committed counter rows with the measured drafter and checkpoint figures."""
    return [{**old, **new} for old, new in zip(committed(root, COMPARISON), record["comparison"])]


def volume(root: Path, record: dict) -> list[tuple[str, str, str]]:
    """Checkpoint volume, and the figures that follow from the counts."""
    t = list(TIMERS)[0]
    old_t = arm_rows(committed(root, t), "spec-draft-n8")
    new_t = arm_rows(record["timers"][t], "spec-draft-n8")
    j = {True: next(r for r in committed(root, ACCOUNTING)
                    if r["run"].startswith("matrix_J2_") and r["arm"] == "spec-draft-n8"),
         False: next(r for r in record["accounting"]
                     if r["run"].startswith("matrix_J2_") and r["arm"] == "spec-draft-n8")}
    mib = j[True]["checkpoint_total_mib"]
    out = []
    for label, key in (("written", "creates"), ("read back", "restores")):
        out.append((f"run T: state {label}, GiB",
                    *(f"{one(r[key] for r in rows) * mib / 1024:.2f}" for rows in (old_t, new_t))))
    out.append(("run T: written and read back, GiB",
                *(f"{(one(r['creates'] for r in rows) + one(r['restores'] for r in rows)) * mib / 1024:.2f}"
                  for rows in (old_t, new_t))))
    out.append(("run J: written and read back, GiB",
                *(f"{j[p]['nominal_state_total_gib']:.2f}" for p in (True, False))))
    out.append(("run J: state written, and read back, GiB",
                *(f"{j[p]['nominal_state_written_gib']:.2f} and {j[p]['nominal_state_read_back_gib']:.2f}"
                  for p in (True, False))))
    out.append(("run J: checkpoints created and restored per arm-run",
                *(f"{j[p]['checkpoints_created']} and {j[p]['checkpoints_restored']}" for p in (True, False))))
    beyond = {p: tuple(one(r[k] for r in rows) - j[p][f"checkpoints_{done}"]
                       for k, done in (("creates", "created"), ("restores", "restored")))
              for p, rows in ((True, old_t), (False, new_t))}
    out.append(("creates and restores run T makes beyond run J",
                *(f"{beyond[p][0]} and {beyond[p][1]}" for p in (True, False))))
    out.append(("the same as a share of run T's, %",
                *(" and ".join(f"{100 * n / one(r[k] for r in rows):.1f}"
                               for n, k in zip(beyond[p], ("creates", "restores")))
                  for p, rows in ((True, old_t), (False, new_t)))))
    fits = {}
    for published, rows in ((True, committed(root, COMPARISON)), (False, merged(root, record))):
        with counters_of(rows):
            fits[published] = past_threshold_fit.build()
    n1 = {p: one(r["checkpoints_created"] for r in rows if r["run"] == past_threshold_fit.C_RUN
                 and r["arm"] == "spec-draft-n1")
          for p, rows in ((True, committed(root, COMPARISON)), (False, record["comparison"]))}
    out += [("checkpoints in one `n_max` 1 arm-run of run C", str(n1[True]), str(n1[False])),
            ("per request", f"{n1[True] / 10:.1f}", f"{n1[False] / 10:.1f}")]
    out.append(("checkpoints in one `n_max` 128 arm-run of run E",
                *(str(one(r["checkpoints_created"] for r in rows if r["run"] == past_threshold_fit.E_RUN
                          and r["arm"] == "spec-draft-n128"))
                  for rows in (committed(root, COMPARISON), record["comparison"]))))
    for n in (1, 128):
        out.append((f"checkpoint MiB per generated token at `n_max` {n}",
                    *(f"{fits[p]['checkpoints']['mib_per_generated_token'][n]:.1f}"
                      for p in (True, False))))
    for name, nm in (("`n_max` 1, `p_min` 0", "n_max 1, p_min 0"),
                     ("`n_max` 8, `p_min` 0.90", "n_max 8, p_min 0.90")):
        out.append((f"A10: rounds per generated token at {name}",
                    *(f"{fits[p]['pmin']['two_configurations'][nm]['rounds_per_gen']:.2f}"
                      for p in (True, False))))
    swept = [sweep(rows) for rows in (committed(root, COMPARISON), merged(root, record))]
    out.append(("A10: rounds per generated token, `p_min` 0, `n_max` 8 to 128",
                *(f"{min(r):.2f} to {max(r):.2f}" for r, _ in swept)))
    out.append(("A10: R² the rounds term adds on the `p_min` 0 sweep, points",
                *(f"{gain:.3f}" for _, gain in swept)))
    out.append(("A10: rounds differ by, %",
                *(f"{fits[p]['pmin']['two_configurations']['rounds_differ_pct']:.0f}"
                  for p in (True, False))))
    out.append(("A10: rounds and volume refit, bias on `p_min` > 0 arms, %",
                *(f"{fits[p]['pmin']['refit']['models']['rounds + volume']['bias_p_min_positive_pct']:.1f}"
                  for p in (True, False))))
    return out


def pooled_rate(directory: Path, arm: str) -> float | None:
    rows = [row for p in sorted(directory.glob(f"{arm}__rep*.json"))
            for row in json.loads(p.read_text(encoding="utf-8")).get("rows") or []]
    if not rows:
        return None
    return 1000 * sum(r["predicted_n"] for r in rows) / sum(r["predicted_ms"] for r in rows)


def named(root: Path, run: str) -> Path:
    """A run's directory by the name the counter record gives it. Runs C, D, E
    and H are committed under other names, so the published scorecard, which
    joins this way, leaves them out (ERRATA A22)."""
    return root / DATA / run


def scored(root: Path, rows: list[dict], where=named) -> list[dict]:
    """One line per (run, arm) with a baseline beside it, repeats summed."""
    summed: dict[tuple[str, str], dict] = {}
    types = {(r["run"], r["arm"]): r["spec_type"] for r in committed(root, COMPARISON)}
    for r in rows:
        acc = summed.setdefault((r["run"], r["arm"]), dict.fromkeys(
            ("server_drafted", "server_accepted", "drafter_drafted", "drafter_accepted"), 0))
        for k in acc:
            acc[k] += r[k]
    out = []
    for (run, arm), c in summed.items():
        if "conc4" in run or "conc8" in run:
            continue
        base, rate = (pooled_rate(where(root, run), name) for name in ("baseline", arm))
        if not base or not rate:
            continue
        kind = types[run, arm]
        out.append({
            "family": ("external" if kind == "draft-simple"
                       else "self" if kind in ("draft-dflash", "draft-mtp") else "ngram"),
            "run": run, "arm": arm, "gain": 100 * (rate / base - 1),
            "server": 100 * c["server_accepted"] / c["server_drafted"],
            "drafter": 100 * c["drafter_accepted"] / c["drafter_drafted"],
            "drafted": c["drafter_drafted"]})
    return out


def scorecard(root: Path, record: dict) -> list[tuple[str, str, str]]:
    """The audit README's scorecard of run L's acceptance boundary."""
    data = {True: scored(root, committed(root, COMPARISON)),
            False: scored(root, merged(root, record))}

    def right(row, counter):
        return (round(row[counter], 1) >= BOUNDARY) == (row["gain"] > 0)

    def tally(lines, counter, family=None):
        held = [r for r in lines if family in (None, r["family"])]
        return f"{sum(right(r, counter) for r in held)} of {len(held)}"

    kept = {p: [r for r in data[p] if r["drafted"] >= ENOUGH] for p in data}
    out = [("arm-runs with an acceptance figure and a baseline",
            *(str(len(data[p])) for p in (True, False))),
           ("of them scored, having drafted at least 100 tokens",
            *(str(len(kept[p])) for p in (True, False))),
           ("left out, and the most one of them drafted",
            *(f"{len(data[p]) - len(kept[p])}, "
              f"{max(r['drafted'] for r in data[p] if r['drafted'] < ENOUGH)}" for p in (True, False))),
           ("the fewest a scored arm-run drafted",
            *(str(min(r["drafted"] for r in kept[p])) for p in (True, False)))]
    for counter in ("server", "drafter"):
        out.append((f"{counter} counter: right on the sign",
                    *(tally(kept[p], counter) for p in (True, False))))
        for family, label in (("self", "self-speculative"), ("ngram", "drafter-free n-gram"),
                              ("external", "external drafter")):
            out.append((f"{counter} counter: {label}",
                        *(tally(kept[p], counter, family) for p in (True, False))))
        out.append((f"{counter} counter: without leaving any out",
                    *(tally(data[p], counter) for p in (True, False))))
    misses = {p: [r for r in kept[p] if not right(r, "server")] for p in data}
    out.append(("misses on the server counter", *(str(len(misses[p])) for p in (True, False))))
    out.append(("of them within 2 points of the boundary",
                *(str(sum(abs(r["server"] - BOUNDARY) < 2 for r in misses[p]))
                  for p in (True, False))))
    return out


def a13_table(root: Path) -> list[tuple[int, str]]:
    """The committed rows A13's table quotes: the first of each arm whose server
    figure is the printed one, as verify_claims.py picks them."""
    printed = {"spec-dflash-n2": 72.8, "spec-mtp-n2": 78.4, "spec-draft-n8": 29.7,
               "ngram-cache": 1.8, "ngram-map-k4v-m8": 0.0, "spec-draft-n1": 68.7}
    rows = committed(root, COMPARISON)
    return [(next(i for i, r in enumerate(rows)
                  if r["arm"] == arm and round(r["server_pct"], 1) == pct), arm)
            for arm, pct in printed.items()]


def acceptance(root: Path, record: dict) -> list[list[tuple[str, str, str]]]:
    """A1, A13, run O's footnote and run N."""
    old = committed(root, COMPARISON)
    new = merged(root, record)

    def gap(r):
        return abs(r["drafter_pct"] - r["server_pct"])

    def single(r):
        return "_conc4" not in r["run"] and "_conc8" not in r["run"]

    a13 = []
    for label, pick, fn in (("largest gap between the counters, no checkpoint, points",
                             lambda r: r["checkpoints_created"] == 0, max),
                            ("smallest gap, checkpoints taken, points",
                             lambda r: r["checkpoints_created"] > 0, min)):
        a13.append((label, *(f"{fn(gap(r) for r in rows if single(r) and pick(r)):.2f}"
                             for rows in (old, new))))
    for i, arm in a13_table(root):
        a13.append((f"A13's table, `{arm}`: drafter counter, %",
                    f"{old[i]['drafter_pct']:.1f}", f"{new[i]['drafter_pct']:.1f}"))
        a13.append((f"A13's table, `{arm}`: checkpoints",
                    str(old[i]["checkpoints_created"]), str(new[i]["checkpoints_created"])))
    n1 = [next(i for i, r in enumerate(old) if r["arm"] == "spec-draft-n1")]
    a13.append(("`spec-draft-n1`, the drafter's accepted of drafted",
                *(f"{rows[n1[0]]['drafter_accepted']} of {rows[n1[0]]['drafter_drafted']}"
                  for rows in (old, new))))
    o = []
    for label, key in (("drafted", "drafter_drafted"), ("accepted", "drafter_accepted")):
        o.append((f"run O `ngram-map-k4v-m8`: drafter {label} tokens, three repeats",
                  *(str(sum(r[key] for r in rows if r["run"].startswith("matrix_O_headtohead_")
                            and r["arm"] == "ngram-map-k4v-m8")) for rows in (old, new))))
    o.append(("run O `ngram-map-k4v-m8`: drafter counter, %",
              *(f"{100 * float(o[1][i]) / float(o[0][i]):.1f}" for i in (1, 2))))
    n_arms = ("ngram-map-k", "ngram-map-k-m8", "ngram-map-k-m4")
    n_rows = {p: {a: [r for r in rows if r["run"].startswith("matrix_N_") and r["arm"] == a]
                  for a in n_arms} for p, rows in ((True, old), (False, new))}
    n = []
    for label, key in (("`generate()` calls per repeat", "drafter_calls_generate"),
                       ("drafts returned per repeat, `size_m` 48, 8, 4", "drafter_drafts"),
                       ("drafted tokens per repeat", "drafter_drafted"),
                       ("accepted tokens per repeat", "drafter_accepted")):
        if key == "drafter_calls_generate":
            cells = [spread(r[key] for a in n_arms for r in n_rows[p][a]) for p in (True, False)]
        else:
            cells = [", ".join(str(one(r[key] for r in n_rows[p][a])) for a in n_arms)
                     for p in (True, False)]
        n.append((f"run N: {label}", *cells))
    n.append(("run N: `generate()` calls and drafts over the thirty requests, default arm",
              *(" and ".join(str(sum(r[k] for r in n_rows[p]["ngram-map-k"]))
                             for k in ("drafter_calls_generate", "drafter_drafts"))
                for p in (True, False))))
    n.append(("run N: drafter counter, %",
              *(", ".join(f"{one(r['drafter_pct'] for r in n_rows[p][a]):.1f}" for a in n_arms)
                for p in (True, False))))
    acct = {p: {(r["run"][:10], r["arm"]): r for r in rows}
            for p, rows in ((True, committed(root, ACCOUNTING)), (False, record["accounting"]))}
    dur = []
    for label, key in (("run J2 external drafter", ("matrix_J2_", "spec-draft-n8")),
                       ("run M1 MTP at `n_max` 1", ("matrix_M1_", "spec-mtp-n1")),
                       ("run K1 DFlash at `n_max` 2", ("matrix_K1_", "spec-dflash-n2"))):
        dur.append((f"{label}: `generate()`, s",
                    *(f"{acct[p][key]['drafter_generate_s']:.2f}" for p in (True, False))))
    span = {p: [r["drafter_generate_s"] for k, r in acct[p].items()
                if k[1].startswith(("spec-dflash", "spec-mtp"))] for p in acct}
    dur.append(("every self-speculative arm of J2, K1 and M1: `generate()`, s",
                *(f"{min(span[p]):.2f} to {max(span[p]):.2f}" for p in (True, False))))
    return [a13, o + n, dur]


def tables(root: Path = ROOT) -> str:
    """The tables of docs/errata/A21.md."""
    record = record_of(root)
    run_t, others = checkpoint_cost(root, record)
    a13, on, dur = acceptance(root, record)
    sections = (("Checkpoint cost in run T (A12, B9)", run_t),
                ("Checkpoint cost in runs T4 and T3 (A12, A16)", others),
                ("Checkpoint counts and what follows from them "
                 "(A9, A10, A12, the issue table, the preregistration)", volume(root, record)),
                ("The two acceptance counters (A1, A13)", a13),
                ("Runs O and N", on),
                ("The threshold scorecard", scorecard(root, record)),
                ("Drafter time", dur))
    out = []
    for title, lines in sections:
        out.append(f"## {title}\n")
        out.append("| figure | as published | measured requests |\n|---|---:|---:|")
        out += [f"| {label} | {old} | {new} |" for label, old, new in lines]
        out.append("")
    return "\n".join(out)


def block(text: str) -> str:
    require(text.count(BEGIN) == 1 and text.count(END) == 1,
            f"{TABLES}: the table block is not marked once")
    return text.split(BEGIN, 1)[1].split(END, 1)[0]


# --- what ERRATA A21 and the dated notes say ----------------------------------
# Each is rendered whole from the records and compared whole, so a changed
# figure, a changed word or a removed note differs.

HEADING = "### A21. Five records counted the warm-up requests\n"
ANCHOR = "#a21-five-records-counted-the-warm-up-requests"
NOTE = "**Correction, 2026-12-30.** "
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
N_ARMS = ("ngram-map-k", "ngram-map-k-m8", "ngram-map-k-m4")   # size_m 48, 8 and 4
O_RUNS = "matrix_O"                                            # runs O, O2 and O3


def lower(old: float, new: float) -> float:
    """How much lower the second is than the first, per cent."""
    return 100 * (1 - new / old)


def span(values) -> str:
    values = list(values)
    lo, hi = round(min(values)), round(max(values))
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def sweep(rows: list[dict]) -> tuple[list[float], float]:
    """A10's p_min 0 sweep: rounds per generated token from n_max 8 up, and the
    points of R² the rounds term adds to volume alone over the whole sweep."""
    p = past_threshold_fit
    with counters_of(rows):
        arms = p.build()["arms"]
        order = p.SUB + p.SUPRA
        rounds = {n: p.drafter_rounds(p.C_RUN if n in p.SUB else p.E_RUN, f"spec-draft-n{n}",
                                      arms[n]["generated"] / arms[n]["repeats"]) for n in order}
    ms = [arms[n]["ms_per_token"] for n in order]

    def fit(X):
        co = p.ols(X, ms)
        return p.r_squared(ms, [sum(c * x for c, x in zip(co, row)) for row in X])

    volume_only = fit([[arms[n]["draft_per_gen"], 1.0] for n in order])
    both = fit([[rounds[n], arms[n]["draft_per_gen"], 1.0] for n in order])
    return [rounds[n] for n in order if n >= 8], 100 * (both - volume_only)


def judged(root: Path, rows: list[dict], where=named) -> dict:
    """The audit README's scorecard over one set of counter rows."""
    lines = scored(root, rows, where)
    kept = [r for r in lines if r["drafted"] >= ENOUGH]

    def right(row, counter):
        return (round(row[counter], 1) >= BOUNDARY) == (row["gain"] > 0)

    misses = [r for r in kept if not right(r, "server")]
    return {"scored": len(kept), "left": [r for r in lines if r["drafted"] < ENOUGH],
            "fewest": min(r["drafted"] for r in kept),
            "right": sum(right(r, "server") for r in kept),
            "drafter_right": sum(right(r, "drafter") for r in kept),
            "same": all(right(r, "server") == right(r, "drafter") for r in kept),
            "misses": misses,
            "k4v_misses": sum(r["arm"] == "ngram-map-k4v-m8" for r in misses)}


def figures(root: Path = ROOT) -> dict:
    """What the prose states, as published and over the measured requests."""
    record = record_of(root)
    old, new = committed(root, COMPARISON), merged(root, record)
    t, t4, t3 = TIMERS
    n8 = {p: arm_rows(rows, "spec-draft-n8") for p, rows in
          ((True, committed(root, t)), (False, record["timers"][t]))}
    n8_t4 = {p: arm_rows(rows, "spec-draft-n8") for p, rows in
             ((True, committed(root, t4)), (False, record["timers"][t4]))}
    acct = {p: {(r["run"][:10] if "J2" not in r["run"] else "matrix_J2_", r["arm"]): r for r in rows}
            for p, rows in ((True, committed(root, ACCOUNTING)), (False, record["accounting"]))}
    printed = printed_accounting(root)

    excess = round(decode_s(root, RUN_T, "spec-draft-n8") - decode_s(root, RUN_T, "baseline"), 1)
    total = {p: st.mean(r["checkpoint_total_s"] for r in rows) for p, rows in n8.items()}
    gen = {True: float(printed["drafter `generate()`"][0]),
           False: next(r["drafter_generate_s"] for r in n8[False] if r["log"].endswith("__rep0.log"))}
    creates = {p: one(r["creates"] for r in rows) for p, rows in n8.items()}
    restores = {p: one(r["restores"] for r in rows) for p, rows in n8.items()}
    share = {p: round(100 * total[p] / excess) for p in total}
    left = {True: round(float(printed["unattributed"][1])),
            False: round(100 * (excess - round(total[False], 2) - round(gen[False], 2)) / excess)}
    require(share[False] < 50, "the checkpoint calls are not under half of the excess")
    for name, run in ((t4, RUN_T4), (t3, RUN_T3)):
        rows = arm_rows(record["timers"][name], "spec-draft-n8")
        part = st.mean(r["checkpoint_total_s"] for r in rows) / (
            decode_s(root, run, "spec-draft-n8") - decode_s(root, run, "baseline"))
        require(round(100 * part) == share[False] and one(r["creates"] for r in rows) == creates[False]
                and one(r["restores"] for r in rows) == restores[False],
                f"{name} does not read as run T does")
    restore_share = round(100 * st.mean(r["load_tgt_s"] + r["load_dft_s"] for r in n8[False]) / excess)

    c_run = {p: {a: [r for r in rows if r["run"] == past_threshold_fit.C_RUN and r["arm"] == a]
                 for a in ("spec-draft-n8", "spec-draft-n1")} for p, rows in ((True, old), (False, new))}
    c8 = {p: (one(r["checkpoints_created"] for r in c_run[p]["spec-draft-n8"]),
              one(r["checkpoints_restored"] for r in c_run[p]["spec-draft-n8"])) for p in (True, False)}
    c_n1 = {p: one(r["checkpoints_created"] for r in c_run[p]["spec-draft-n1"]) for p in (True, False)}
    j = {p: acct[p]["matrix_J2_", "spec-draft-n8"] for p in acct}
    j8 = {p: (j[p]["checkpoints_created"], j[p]["checkpoints_restored"]) for p in j}
    require(j8[True] == c8[True], "runs C and J do not give the external drafter the same counts")
    o_n1 = [r for r in new if r["run"].startswith(O_RUNS) and r["arm"] == "spec-draft-n1"]

    fits = {}
    for p, rows in ((True, old), (False, new)):
        with counters_of(rows):
            fits[p] = past_threshold_fit.build()
    rounds_differ = {p: round(fits[p]["pmin"]["two_configurations"]["rounds_differ_pct"])
                     for p in fits}
    sweeps = {p: sweep(rows) for p, rows in ((True, old), (False, new))}
    swept = {p: sweeps[p][0] for p in sweeps}
    bias = {p: fits[p]["pmin"]["refit"]["models"]["rounds + volume"]["bias_p_min_positive_pct"]
            for p in fits}
    require(abs(sweeps[True][1] - sweeps[False][1]) < 0.01 and abs(bias[True] - bias[False]) < 0.5,
            "the R² the rounds term adds, or the refit's bias, moves")
    mib = {p: fits[p]["checkpoints"]["mib_per_generated_token"] for p in fits}
    a13 = {arm: (old[i], new[i]) for i, arm in a13_table(root)}
    gap = {arm: tuple(abs(r["drafter_pct"] - r["server_pct"]) for r in rows)
           for arm, rows in a13.items()}
    require(abs(gap["spec-draft-n8"][0] - gap["spec-draft-n8"][1]) < 0.5,
            "spec-draft-n8's gap between the counters moves")
    require(gap["spec-dflash-n2"][1] == 0 and a13["spec-dflash-n2"][1]["checkpoints_created"] == 0,
            "the two counters are not equal on A13's spec-dflash-n2")

    run_n = {p: {a: [r for r in rows if r["run"].startswith("matrix_N_") and r["arm"] == a]
                 for a in N_ARMS} for p, rows in ((True, old), (False, new))}
    drafting = ("drafter_calls_generate", "drafter_drafts", "drafter_drafted", "drafter_accepted")
    for p, rows in ((True, old), (False, new)):
        for a in N_ARMS:
            twin = [r for r in rows if r["run"].startswith("matrix_N_")
                    and r["arm"] == a.replace("ngram-map-k", "ngram-map-k4v")]
            require([[r[k] for k in drafting] for r in twin]
                    == [[r[k] for k in drafting] for r in run_n[p][a]],
                    f"run N's k4v arms do not draft as {a} does")
    drafted = {p: [one(r["drafter_drafted"] for r in run_n[p][a]) for a in N_ARMS] for p in run_n}
    n_each = {p: [r for a in N_ARMS for r in run_n[p][a]] for p in run_n}

    k4v = next(i for i, arm in a13_table(root) if arm == "ngram-map-k4v-m8")
    widest = max(new, key=lambda r: abs(r["drafter_pct"] - r["server_pct"])
                 if r["drafter_pct"] is not None and r["server_pct"] is not None else 0)
    require(widest["arm"] == "spec-draft-n1", "spec-draft-n1 does not have the widest gap")
    ck = [r for r in new if r["checkpoints_created"]]
    o_arms = {r["arm"] for r in new if r["run"].startswith("matrix_O_headtohead_")}
    o_ck = {r["arm"] for r in ck if r["run"].startswith("matrix_O_headtohead_")}
    o_k4v = [r for r in new if r["run"].startswith("matrix_O_headtohead_") and r["arm"] == "ngram-map-k4v-m8"]

    totals = [(lower(o["drafter_drafted"], n["drafter_drafted"]), n["arm"])
              for o, n in zip(old, new) if o["drafter_drafted"]]
    most, most_arm = max(totals)
    require(most_arm.startswith("ngram-map") and min(totals)[0] < 0.5,
            "token totals do not fall as A21 says")
    accepted = [(lower(o["drafter_accepted"], n["drafter_accepted"]), n["arm"])
                for o, n in zip(old, new) if o["drafter_accepted"]]
    acc_most, acc_arm = max(accepted)
    require(acc_arm.startswith("ngram-map"), "accepted totals do not fall most on ngram-map")
    together = [lower(o["checkpoints_created"], n["checkpoints_created"]) for o, n in zip(old, new)
                if o["spec_type"] == "draft-simple" and o["checkpoints_created"]
                and ("conc4" in o["run"] or "conc8" in o["run"])]
    dflash = next(r for r in record["timers"][t] if r["log"] == "spec-dflash-n2__rep0.log")
    t4_total = {p: st.mean(r["checkpoint_total_s"] for r in rows) for p, rows in n8_t4.items()}

    card = {p: judged(root, rows) for p, rows in ((True, old), (False, new))}
    moved = {(r["run"], r["arm"]) for r in card[False]["left"]} - {(r["run"], r["arm"])
                                                               for r in card[True]["left"]}
    require(card[False]["same"] and len(moved) == 1 and next(iter(moved))[1].startswith("ngram-map"),
            "the scorecard does not move as A21 says")

    drops = [lower(creates[True], creates[False]), lower(restores[True], restores[False]),
             lower(total[True], total[False]), lower(gen[True], gen[False]),
             lower(c8[True][0], c8[False][0]), lower(c8[True][1], c8[False][1]),
             lower(c_n1[True], c_n1[False]),
             lower(j8[True][0], j8[False][0]), lower(j8[True][1], j8[False][1]),
             lower(j[True]["nominal_state_total_gib"], j[False]["nominal_state_total_gib"])]
    single = [r for r in old if "_conc4" not in r["run"] and "_conc8" not in r["run"]]
    ck_single = sum(1 for r in single if r["checkpoints_created"])
    times = [lower(a["drafter_generate_s"], b["drafter_generate_s"]) for a, b in
             zip(committed(root, ACCOUNTING), record["accounting"]) if a.get("drafter_generate_s")]
    return {
        "drop": span(drops + times), "times_drop": span(times), "tok_drop_max": round(most),
        "acc_drop_max": round(acc_most), "conc_drop": span(together),
        "single": len(single), "single_ck": ck_single, "single_none": len(single) - ck_single,
        "calls_s": round(total[False]), "n8_runs": len(n8[False]),
        "dflash_s": round(dflash["drafter_generate_s"]),
        "n8_drafter": round(a13["spec-draft-n8"][1]["drafter_pct"]),
        "n8_ck": a13["spec-draft-n8"][1]["checkpoints_created"],
        "gen_share": round(100 * round(gen[False], 2) / excess),
        "t4_s": round(t4_total[False]), "t4_s_old": round(t4_total[True]),
        "j_gib": round(j[False]["nominal_state_total_gib"]),
        "share": share[False], "share_old": share[True], "left": left[False], "left_old": left[True],
        "restore_share": restore_share,
        "creates": creates[False], "restores": restores[False],
        "j_creates": j8[False][0], "j_restores": j8[False][1],
        "dc_old": creates[True] - j8[True][0], "dr_old": restores[True] - j8[True][1],
        "dc": creates[False] - j8[False][0], "dr": restores[False] - j8[False][1],
        "c8_creates": c8[True][0], "c8_restores": c8[True][1],
        "n1_creates": one(r["checkpoints_created"] for r in o_n1),
        "n1_restores": one(r["checkpoints_restored"] for r in o_n1),
        "c_n1": c_n1[False], "c_n1_old": c_n1[True], "per": c_n1[False] // 10,
        "t4_drop": span(lower(st.mean(r[k] for r in n8_t4[True]), st.mean(r[k] for r in n8_t4[False]))
                        for k in ("update_tgt_s", "load_tgt_s", "load_dft_s")),
        "mib_drop": span(lower(mib[True][n], mib[False][n]) for n in (1, 128)),
        "rounds_drop": span(lower(a, b) for a, b in zip(swept[True], swept[False])),
        "rounds_differ": rounds_differ[False], "rounds_differ_old": rounds_differ[True],
        "runs": len(new), "none": len(new) - len(ck), "with": len(ck),
        "k4v": (new[k4v]["drafter_accepted"], new[k4v]["drafter_drafted"]),
        "k4v_old": (old[k4v]["drafter_accepted"], old[k4v]["drafter_drafted"]),
        "n_drafted": drafted[False], "n_drafted_old": drafted[True],
        "n_accepted": one(r["drafter_accepted"] for r in n_each[False]),
        "n_pct": round(max(r["drafter_pct"] for r in n_each[False])),
        "n_pct_old": round(max(r["drafter_pct"] for r in n_each[True])),
        "calls": one(r["drafter_calls_generate"] for r in n_each[False]),
        "calls_old": sorted({r["drafter_calls_generate"] for r in n_each[True]}),
        "drafts": one(r["drafter_drafts"] for r in n_each[False]),
        "drafts_old": sorted({r["drafter_drafts"] for r in n_each[True]}),
        "repeats": len(run_n[False][N_ARMS[0]]),
        "eq_rows": len(o_arms - o_ck), "ck_rows": len(o_ck),
        "o_k4v": (sum(r["drafter_accepted"] for r in o_k4v), sum(r["drafter_drafted"] for r in o_k4v)),
        "scored": card[False]["scored"], "scored_old": card[True]["scored"],
        "right": card[False]["right"], "right_old": card[True]["right"],
        "drafter_right_old": card[True]["drafter_right"],
        "left_out": len(card[False]["left"]),
        "left_out_max": max(r["drafted"] for r in card[False]["left"]),
        "scored_min": card[False]["fewest"],
        "misses": len(card[False]["misses"]),
        "k4v_misses": card[False]["k4v_misses"], "k4v_misses_old": card[True]["k4v_misses"],
    }


def entry(f: dict) -> str:
    """ERRATA A21, under its heading."""
    d48, d8, d4 = f["n_drafted"]
    o48, o8, o4 = f["n_drafted_old"]
    (a, d), (big_a, big_d) = f["k4v"], f["k4v_old"]
    calls_lo, calls_hi = f["calls_old"]
    drafts_lo, drafts_hi = f["drafts_old"]
    return "\n\n".join([
        "Found on 2026-12-30. Before the requests an arm-run records, the runner sends as many "
        "warm-up requests as it runs at once and waits for them, and the server log holds those "
        "too. Five committed files were read from whole logs, so they count the warm-up as well "
        "as the measured requests: the drafter's own counter and the speculative checkpoint "
        "events ([`acceptance_counter_comparison.json`](v4_audit_2026_08_25/data/"
        "acceptance_counter_comparison.json)), the checkpoint timers of runs T, T3 and T4, one "
        "file each, and the drafter accounting of runs J2, K1 and M1 "
        "([`spec_accounting_20260826.json`](v4_audit_2026_08_25/data/spec_accounting_20260826.json)). "
        "The server's counters, the decode times and every throughput figure already covered the "
        "measured requests only, and none of them moves.",
        "Most of the runs these figures come from send one request at a time, ten prompts each, "
        "so the warm-up is one request in eleven. The external drafter's checkpoint counts in "
        "runs T, C and J, its checkpoint time in run T and volume in run J, and the "
        f"`generate()` times in runs T, J2, K1 and M1, fall by {f['drop']} per cent. Other "
        "figures move further. Drafted-token totals fall by up to "
        f"{f['tok_drop_max']} per cent and accepted ones by up to {f['acc_drop_max']} per cent, "
        "most on the `ngram-map` arms, and at four and eight requests at once, where as many "
        "warm-up requests go first, the external drafter's checkpoint creates fall by "
        f"{f['conc_drop']} per cent. These readings change:",
        "\n".join([
            f"- **A12.** The checkpoint calls are about {f['share']} per cent of the external "
            f"drafter's extra decode time, not {f['share_old']}, so they are no longer more than "
            f"half of it. They are still its largest measured part, and about {f['left']} per cent "
            f"is left to neither the checkpoints nor the drafter, not {f['left_old']}.",
            f"- **Runs T and J.** A12 puts the gap between them, {f['dc_old']} creates and "
            f"{f['dr_old']} restores, down to variation between runs. Over the measured requests the "
            f"gap is {f['dc']} and {f['dr']}.",
            f"- **A13.** The two counters draft the same number of tokens in all {f['runs']} "
            f"arm-runs. They accept the same number in all {f['none']} arm-runs that took no "
            f"speculative checkpoint, and in the other {f['with']} the server accepts fewer. The gap "
            "A13 published where no checkpoint was taken was the warm-up. In its table "
            f"`ngram-map-k4v-m8` changes most: the drafter accepted {a} of {d} tokens, not {big_a} "
            f"of {big_d}, so `spec-draft-n1` now has the widest gap.",
            f"- **Run N.** At `size_m` 48, 8 and 4 the drafter drafted what the server counted, "
            f"{d48}, {d8} and {d4} tokens per repeat, not {o48}, {o8} and {o4}. It accepted "
            f"{WORDS[f['n_accepted']]} token in each repeat where the server accepted none, so it "
            f"reads at most {f['n_pct']} per cent, not {f['n_pct_old']}, and these arms are no "
            f"longer the worst case. `generate()` was called {f['calls']} times per repeat and "
            f"returned {WORDS[f['drafts']]} draft, not {calls_lo} or {calls_hi} times and "
            f"{WORDS[drafts_lo]} or {WORDS[drafts_hi]}.",
            f"- **The threshold scorecard**, which counts an arm's repeats as one arm-run, scores "
            f"{f['scored']}, not {f['scored_old']}: one more `ngram-map` arm drafted fewer than "
            f"{ENOUGH} tokens, and the {WORDS[f['left_out']]} left out drafted at most "
            f"{f['left_out_max']}. The sign is right for {f['right']} of the {f['scored']} on either "
            f"counter, and both give the same verdict on each, so the published "
            f"{f['drafter_right_old']} against {f['right_old']}, and the verdicts that flipped "
            "without the minimum-sample exclusion, came from the warm-up. Like the published "
            "table it leaves out runs C, D, E and H, whose committed directories carry other names "
            "than the counter record gives them ([A22](#a22-the-threshold-scorecard-left-out-"
            "runs-c-d-e-and-h)).",
            f"- **A10.** The two configurations it compares differ by {f['rounds_differ']} per cent "
            f"in rounds, not {f['rounds_differ_old']}. Rounds per generated token on the `p_min` 0 "
            f"sweep are about {f['rounds_drop']} per cent lower, and the R² the rounds term adds "
            "there barely changes.",
            "- **The preregistration and the row for upstream issue #24055** count "
            f"{f['c_n1_old']} checkpoints. Over the measured requests there are {f['c_n1']} "
            f"checkpoints in one `n_max` 1 arm-run, {f['per']} per request.",
        ]),
        "Three errors found while checking have nothing to do with the warm-up. The audit README "
        f"says `spec-draft-n1` pays {f['c8_creates']} saves and {f['c8_restores']} restores, and a "
        "later paragraph about that arm quotes the same pair; they are `spec-draft-n8`'s, which "
        f"A12 gives as run J's. Over the measured requests `spec-draft-n1` made {f['n1_creates']} "
        f"creates and {f['n1_restores']} restores in each of runs O, O2 and O3. The note under "
        f"the run O table says the server under-reports on four rows, where {WORDS[f['ck_rows']]} "
        f"rows take checkpoints. And the changelog's entry on A13 gives {f['single']} arm-runs "
        "with the counts of its first set of 73, 31 without a checkpoint and 42 with one; over "
        f"the {f['single']} they are {f['single_none']} and {f['single_ck']}, as A13's table "
        "has them.",
        "[`docs/errata/A21.md`](docs/errata/A21.md) gives each affected figure as published and "
        "over the measured requests. `analysis/measured_requests.py` reads the measured values "
        "from the release logs into [`analysis/measured_requests.json`]"
        "(analysis/measured_requests.json) with the extractors that made the old records, and its "
        "`--check` compares the documents with them. The older entries and the audit README keep "
        "their published figures, because `analysis/verify_claims.py`, which is bound to release "
        "v4.2, checks them against the old records; dated notes beside them point here.",
    ])


def notes(f: dict) -> dict[str, list[str]]:
    """The dated notes, file by file."""
    here = f"([A21]({ANCHOR}))"
    up = f"([ERRATA A21](../ERRATA.md{ANCHOR}))"
    link = f"[ERRATA A21](ERRATA.md{ANCHOR})"
    (a, d), (big_a, big_d) = f["k4v"], f["k4v_old"]
    d48, d8, d4 = f["n_drafted"]
    total = f["calls"] * f["repeats"]
    o_a, o_d = f["o_k4v"]
    t4 = (f"{NOTE}T4's figures above include the warm-up request. Over the measured requests the "
          f"calls take about {f['t4_s']} seconds rather than {f['t4_s_old']}, each component about "
          f"{f['t4_drop']} per cent less, and every repeat has {f['creates']} creates and "
          f"{f['restores']} restores")
    n1 = f"`spec-draft-n1` made {f['n1_creates']} creates and {f['n1_restores']} restores"
    return {
        "ERRATA.md": [
            f"{NOTE}These gaps were read with the warm-up requests in the drafter's counter. Over "
            "the measured requests the two counters are equal wherever no checkpoint was taken, "
            "`spec-draft-n8`'s gap barely moves, and `ngram-map-k4v-m8`'s drafter accepted "
            f"{a} of {d} drafted tokens where the server accepted none, not {big_a} of {big_d} "
            f"{here}.",
            f"{NOTE}The round counts include the warm-up's drafts. Over the measured requests the "
            f"two configurations differ by {f['rounds_differ']} per cent in rounds rather than "
            f"{f['rounds_differ_old']}, rounds per generated token on the `p_min` 0 sweep are "
            f"about {f['rounds_drop']} per cent lower, the R² the rounds term adds and the refit's "
            f"bias barely move, and the finding stands {here}.",
            f"{NOTE}These count the warm-up request too: the arm-run made {f['c_n1']} checkpoints, "
            f"{f['per']} per request, over the measured requests {here}.",
            f"{NOTE}The drafter's counter and the checkpoint counts in this entry include the "
            "warm-up requests. Over the measured requests the two counters draft the same number "
            "of tokens in every arm-run, and accept the same number in every one that took no "
            f"checkpoint. In the table below `ngram-map-k4v-m8` changes most, with {a} of {d} "
            f"tokens accepted by the drafter rather than {big_a} of {big_d} {here}.",
            f"{NOTE}The checkpoint counts, times and shares in this entry, and the drafter's "
            "`generate()` times, include the warm-up request. Over the measured requests the "
            f"checkpoint calls are about {f['share']} per cent of the excess, not {f['share_old']}, "
            f"and about {f['left']} per cent of it is unattributed, not {f['left_old']} {here}.",
            f"{NOTE}Over the measured requests the two runs are {f['dc']} creates and {f['dr']} "
            f"restores apart, {f['creates']} and {f['restores']} against {f['j_creates']} and "
            f"{f['j_restores']}, and run J's combined volume is about {f['j_gib']} GiB. Most of "
            f"the gap above came from the warm-up requests {here}.",
            f"{t4} {here}.",
            f"{NOTE}Over the measured requests every arm-run of both runs makes {f['creates']} "
            f"creates and {f['restores']} restores, and the checkpoint calls are about "
            f"{f['share']} per cent of the excess {here}.",
            f"{NOTE}All of these include the warm-up request. Over the measured requests the merged "
            f"restore row is about {f['restore_share']} per cent {here}.",
        ],
        "v4_audit_2026_08_25/README.md": [
            f"{NOTE}Over the measured requests the table scores {f['scored']} arm-runs, "
            f"{f['right']} of them right, with either counter giving the same verdict on each. The "
            f"rescoring and the flips above came from the warm-up {up}.",
            f"{NOTE}The drafter's figures above include the warm-up request. Over the measured "
            f"requests it drafted {d48}, {d8} and {d4} tokens per repeat at `size_m` 48, 8 and 4, "
            f"the same as the server, and accepted {WORDS[f['n_accepted']]} token in each repeat, "
            f"so it reads at most {f['n_pct']} per cent and these arms are no longer the worst case. "
            f"`generate()` was called {f['calls']} times per repeat, {total} over the thirty "
            f"requests, and returned {WORDS[f['drafts'] * f['repeats']]} drafts in all, so the "
            "method the next paragraph says drafts twice in "
            f"{f['calls_old'][0]} opportunities drafts once in {f['calls']} {up}.",
            f"{NOTE}Over the measured requests the two counters are equal on the "
            f"{WORDS[f['eq_rows']]} self-speculative rows, {WORDS[f['ck_rows']]} rows take "
            f"checkpoints rather than four, and the drafter accepted {o_a} of the {o_d} tokens "
            f"`ngram-map-k4v-m8` drafted {up}.",
            f"{NOTE}The {f['c8_creates']} and {f['c8_restores']} are `spec-draft-n8`'s, which "
            f"ERRATA A12 gives as run J's. Over the measured requests {n1} in each of runs O, O2 "
            f"and O3 {up}.",
            f"{NOTE}These count the warm-up request's checkpoints and drafting. Over the measured "
            f"requests the checkpoint calls are about {f['share']} per cent of the excess, not more "
            f"than half, the drafter's `generate()` about {f['gen_share']}, and about {f['left']} "
            f"per cent is unattributed {up}.",
            f"{NOTE}The two paragraphs above count the warm-up request. Over the measured requests "
            f"the calls take about {f['calls_s']} seconds, each of `spec-draft-n8`'s "
            f"{WORDS[f['n8_runs']]} arm-runs makes {f['creates']} saves and {f['restores']} "
            f"restores, and `spec-dflash-n2` spends about {f['dflash_s']} seconds drafting {up}.",
            f"{NOTE}Over the measured requests the checkpoint share in the rows above is about "
            f"{f['share']} per cent, the drafter's `generate()` about {f['gen_share']} and the "
            f"unattributed part about {f['left']} {up}.",
            f"{NOTE}The {f['c8_creates']} and {f['c8_restores']} are `spec-draft-n8`'s, counted "
            f"with the warm-up request. Over the measured requests {n1} {up}.",
            f"{NOTE}Over the measured requests: {f['scored']} arm-runs, {f['right']} right on "
            f"either counter, and {WORDS[f['left_out']]} left out that drafted at most "
            f"{f['left_out_max']} tokens, against at least {f['scored_min']} for the rest. "
            f"There are {WORDS[f['misses']]} misses, and `ngram-map-k4v-m8` is "
            f"{WORDS[f['k4v_misses']]} of them, not {WORDS[f['k4v_misses_old']]} {up}.",
            f"{NOTE}These figures include the warm-up. Over the measured requests that arm-run of "
            f"the external drafter made {f['j_creates']} creates and {f['j_restores']} restores, "
            f"about {f['j_gib']} GiB nominal, the checkpoint calls are about {f['share']} per cent "
            f"of the excess, and the drafter times are about {f['times_drop']} per cent lower "
            f"{up}.",
        ],
        "README.md": [
            f"{NOTE}The #24055 row counts the warm-up request's checkpoints. Over the ten measured "
            f"requests that arm-run made {f['c_n1']}, {f['per']} per request ({link}).",
        ],
        "PULL_REQUEST.md": [
            f"{NOTE}These count the warm-up request. Over the measured requests the checkpoint "
            f"calls are about {f['share']} per cent of the excess, the drafter's `generate()` "
            f"about {f['gen_share']}, and about {f['left']} per cent is unattributed (ERRATA A21).",
            f"Over the measured requests it scores {f['scored']} arm-runs (ERRATA A21).",
            "Over the measured requests the two counters are equal where no checkpoint was taken "
            "(ERRATA A21).",
            "above (with the warm-up request; ERRATA A21).",
            f"{t4} (ERRATA A21).",
        ],
        "RETEST_TODO.md": [
            f"(both with the warm-up request; {link})",
            f"({f['c_n1']} without the warm-up request, {link})",
            f"(about {f['share']} without the warm-up request) measures",
        ],
        "v4_audit_2026_08_25/PROSPECTIVE_PLAN_X_HOST_LOAD.md": [
            f"{NOTE}A13's drafter figures quoted above include the warm-up request. Over the "
            "measured requests the two counters are equal on `spec-dflash-n2`, so its gap came "
            "from the warm-up and not from the server under-counting, and `spec-draft-n8`'s "
            f"drafter reads about {f['n8_drafter']} per cent with {f['n8_ck']} checkpoints {up}.",
        ],
        "v4_audit_2026_08_25/PREREGISTERED_PREDICTION.md": [
            f"{NOTE}The {f['c_n1_old']} checkpoints include the warm-up request's: over the ten "
            f"measured requests there are {f['c_n1']}, {f['per']} per request, and the traffic "
            f"figures are about {f['mib_drop']} per cent lower. The refutation stands "
            f"([ERRATA A21](../ERRATA.md{ANCHOR})).",
        ],
        "CHANGELOG.md": [
            "Added 2026-12-30. The server logs hold the runner's warm-up requests, and five "
            "committed files read from whole logs counted them: the drafter's own counter and the "
            "checkpoint events, the checkpoint timers, and the drafter accounting. The checkpoint "
            f"calls are about {f['share']} per cent of the external drafter's excess decode time "
            "rather than more than half; the two acceptance counters are equal wherever no "
            "checkpoint is taken; run N's drafter drafted what the server counted; and the "
            f"threshold scorecard scores {f['scored']} arm-runs, on which both counters agree. "
            "Throughput and the server's counters are unchanged. ERRATA A21 sets this out, "
            "`analysis/measured_requests.py` reads the measured values from the release logs, and "
            "`docs/errata/A21.md` gives every affected figure in both forms. The older entries "
            "below keep their figures as published.",
            f"{NOTE}The 31 and 42 arm-runs and the half-point margin are from the first set of 73. "
            f"Over the {f['single']} the counts are {f['single_none']} and {f['single_ck']} "
            "(ERRATA A13).",
        ],
    }


def paragraphs(text: str) -> list[str]:
    """Paragraphs and list items, one each."""
    return [p for blk in text.split("\n\n") for p in re.split(r"\n(?=- )", blk) if p.strip()]


def split_entry(errata: str, heading: str = HEADING) -> tuple[str, str]:
    """(an entry's text under its heading, ERRATA.md without it)."""
    before, found, after = errata.partition(heading)
    if not found:
        return "", errata
    body = re.split(r"\n(?=---\n|##)", after, maxsplit=1)[0]
    return body, before + after[len(body):]


def held_to(read, label: str, heading: str, wanted_entry: str, wanted_notes: dict) -> list[str]:
    """Where an entry or a dated note differs from what the figures render."""
    flat = placement_effects.flat
    body, rest = split_entry(read("ERRATA.md"), heading)
    absent = [p for p in paragraphs(wanted_entry) if flat(p) not in flat(body)]
    out = [f"ERRATA {label}: {flat(p)[:90]}" for p in absent]
    if not absent and flat(body) != flat(wanted_entry):
        out.append(f"ERRATA {label}: the entry holds more, or in another order, than the records give")
    for rel, wanted in wanted_notes.items():
        text = flat(rest if rel == "ERRATA.md" else read(rel))
        for note, times in collections.Counter(map(flat, wanted)).items():
            if text.count(note) != times:
                out.append(f"{rel}: {note[:90]}")
    return out


def prose_problems(f: dict, read) -> list[str]:
    return held_to(read, "A21", HEADING, entry(f), notes(f))


def check(root: Path = ROOT, texts: dict[str, str] | None = None) -> list[str]:
    """What differs from the records: the tables, A21 and the notes."""
    def read(rel: str) -> str:
        return (texts or {}).get(rel) or (root / rel).read_text(encoding="utf-8")

    missing = []
    if block(read(TABLES)) != tables(root) + "\n":
        missing.append(f"{TABLES}: the tables are not the records'")
    return missing + prose_problems(figures(root), read)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args == []:
        print(tables())
    elif args == ["--check"]:
        missing = check()
        if missing:
            sys.exit("differs from the records:\n" + "\n".join(missing))
        print("docs/errata/A21.md, ERRATA A21 and the notes match the records")
    elif args == ["--write-tables"]:
        path = ROOT / TABLES
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace(BEGIN + block(text) + END, BEGIN + tables() + "\n" + END),
                        encoding="utf-8")
        print(f"wrote the tables of {TABLES}")
    elif len(args) >= 3 and args[0] == "--logs" and args[-1] in ("--check", "--write"):
        data = serialise(from_logs(ROOT, [Path(a) for a in args[1:-1]]))
        if args[-1] == "--write":
            (ROOT / RECORD).write_text(data, encoding="utf-8")
            print(f"wrote {RECORD}")
        elif (ROOT / RECORD).read_text(encoding="utf-8") == data:
            print(f"{RECORD} matches the server logs")
        else:
            sys.exit(f"{RECORD} differs from the server logs")
    else:
        sys.exit("usage: analysis/measured_requests.py [--check | --write-tables | "
                 "--logs ARCHIVE... --check | --logs ARCHIVE... --write]")


if __name__ == "__main__":
    main()
