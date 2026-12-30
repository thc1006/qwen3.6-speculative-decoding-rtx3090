#!/usr/bin/env python3
"""The threshold scorecard over every run (ERRATA A22).

The audit README scores run L's acceptance boundary on every (run, arm) with a
matched baseline. It joined the counter record to the run directories by the
run names the record gives, and the committed directories of runs C, D, E and H
carry other names, so their arms were left out. This scores them too, with the
committed counters and with the measured ones of ERRATA A21, and holds ERRATA
A22 and its dated notes to what it reads.

    python3 analysis/scorecard_runs.py          # print the scorecard, both ways
    python3 analysis/scorecard_runs.py --check  # documents against the records
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measured_requests as m  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HEADING = "### A22. The threshold scorecard left out runs C, D, E and H\n"
ANCHOR = "#a22-the-threshold-scorecard-left-out-runs-c-d-e-and-h"
NOTE = m.NOTE
FAMILIES = ("self", "ngram", "external")
NEAR = 2   # points either side of the boundary
# The runs whose arm-runs the counter record does not hold, and the four
# configurations nearly all of them repeat.
OUTSIDE = ("A", "B", "T4", "V2", "V3", "W", "W2")
REPEATED = ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2", "spec-draft-n8")


def right(row: dict, counter: str) -> bool:
    return (round(row[counter], 1) >= m.BOUNDARY) == (row["gain"] > 0)


def tally(lines: list[dict]) -> dict:
    kept = [r for r in lines if r["drafted"] >= m.ENOUGH]
    left = [r for r in lines if r["drafted"] < m.ENOUGH]
    return {"all": len(lines), "scored": len(kept), "left": len(left),
            "left_max": max(r["drafted"] for r in left), "fewest": min(r["drafted"] for r in kept),
            "server": sum(right(r, "server") for r in kept),
            "drafter": sum(right(r, "drafter") for r in kept),
            "every_server": sum(right(r, "server") for r in lines),
            "every_drafter": sum(right(r, "drafter") for r in lines),
            "family": {f: tuple(sum(right(r, c) for r in kept if r["family"] == f)
                                for c in ("server", "drafter"))
                       + (sum(r["family"] == f for r in kept),) for f in FAMILIES},
            "misses": [r for r in kept if not right(r, "server")],
            "split": [r for r in kept if right(r, "server") != right(r, "drafter")],
            "kept": kept}


def partition(misses: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """The misses as A22 sorts them: spec-draft-n1, the external drafter's others
    in runs C and H, and the ones near the boundary."""
    n1 = [r for r in misses if r["arm"] == "spec-draft-n1"]
    high = [r for r in misses if r not in n1 and r["family"] == "external"]
    near = [r for r in misses if r not in n1 and r not in high]
    m.require(all(abs(r["server"] - m.BOUNDARY) < NEAR for r in near),
              "a miss is neither spec-draft-n1, the external drafter nor near the boundary")
    m.require({r["run"] for r in high} == {m.ARCHIVED_AS["C_master_matrix_think_on"],
                                           m.ARCHIVED_AS["H_pmin_sweep"]},
              "the external drafter's other misses are not those of runs C and H")
    return n1, high, near


def outside(root: Path) -> list[dict]:
    """One line per (directory, arm) with a baseline beside it that the counter
    record does not hold, on the server's counter."""
    recorded = {r["run"] for r in m.committed(root, m.COMPARISON)}
    out = []
    for directory in sorted((root / m.DATA).iterdir()):
        if not directory.is_dir() or m.ARCHIVED_AS.get(directory.name, directory.name) in recorded:
            continue
        parts = directory.name.split("_")
        run = parts[1] if parts[0] == "matrix" else parts[0]
        base = m.pooled_rate(directory, "baseline")
        for arm in sorted({p.name.rsplit("__rep", 1)[0] for p in directory.glob("*__rep*.json")}):
            rows = [row for p in sorted(directory.glob(f"{arm}__rep*.json"))
                    for row in json.loads(p.read_text(encoding="utf-8")).get("rows") or []]
            drafted = sum(row.get("draft_n") or 0 for row in rows)
            if arm == "baseline" or not base or not drafted:
                continue
            accepted = sum(row.get("draft_n_accepted") or 0 for row in rows)
            out.append({"run": run, "arm": arm, "drafted": drafted,
                        "server": 100 * accepted / drafted,
                        "gain": 100 * (m.pooled_rate(directory, arm) / base - 1)})
    return out


def figures(root: Path = ROOT) -> dict:
    record = m.record_of(root)
    old, new = m.committed(root, m.COMPARISON), m.merged(root, record)
    published = tally(m.scored(root, old))
    every = tally(m.scored(root, old, m.run_dir))
    measured = tally(m.scored(root, new, m.run_dir))

    added = {(r["run"], r["arm"]) for r in every["kept"]} - {(r["run"], r["arm"])
                                                          for r in published["kept"]}
    m.require({run for run, _ in added} == set(m.ARCHIVED_AS.values()),
              "the arms added are not those of runs C, D, E and H")
    n1, high, near = partition(every["misses"])
    m_n1, m_high, m_near = partition(measured["misses"])
    m.require(published["family"]["self"] == every["family"]["self"],
              "the four runs add a self-speculative arm")
    m.require(every["server"] == every["drafter"]
              and every["family"]["ngram"][0] == every["family"]["ngram"][1],
              "the counters do not agree where A22 says they do")
    beyond = outside(root)
    m.require({r["run"] for r in beyond} == set(OUTSIDE), "other runs are outside the counter record")
    m.require(all(r["drafted"] >= m.ENOUGH for r in beyond), "an arm-run outside drafted too little")
    wrong = [r for r in beyond if not right(r, "server")]
    low = [r for r in wrong if r["arm"].startswith("spec-dflash-n4")
           and 0 < m.BOUNDARY - r["server"] < NEAR and r["gain"] > 0]
    legacy = [r for r in wrong if r["run"] == "A" and round(r["server"]) == 100 and r["gain"] < 0]
    m.require(len(low) + len(legacy) == len(wrong), "another miss outside the counter record")
    repeats = [r for r in beyond if r["arm"].removesuffix("-cap") in REPEATED]
    together = {(r["run"], r["arm"]) for r in old if "conc4" in r["run"] or "conc8" in r["run"]}
    others = [r for r in every["kept"] if r["family"] != "self"]
    m.require(all(r["gain"] < 0 for r in others), "an external or drafter-free arm is faster")
    split = measured["split"]
    m.require([(r["run"], r["arm"]) for r in split]
              == [(m.ARCHIVED_AS["C_master_matrix_think_on"], "spec-draft-n4")],
              "the counters do not disagree on run C's spec-draft-n4 alone")

    return {"published": published, "every": every, "measured": measured,
            "added": {f: sum(r["family"] == f for r in every["kept"]) - published["family"][f][2]
                      for f in FAMILIES},
            "n1": len(n1), "high": len(high), "near": len(near),
            "m_n1": len(m_n1), "m_high": len(m_high), "m_near": len(m_near),
            "together": len(together), "outside": len(beyond),
            "outside_right": len(beyond) - len(wrong), "outside_low": len(low),
            "outside_legacy": len(legacy), "outside_other": len(beyond) - len(repeats),
            "high_acc": (round(min(r["server"] for r in high)), round(max(r["server"] for r in high))),
            "high_slow": (round(min(-r["gain"] for r in high)), round(max(-r["gain"] for r in high))),
            "ext_acc": round(max(r["server"] for r in others if r["family"] == "external")),
            "split_server": round(split[0]["server"]), "split_drafter": round(split[0]["drafter"]),
            "split_slow": round(-split[0]["gain"])}


def entry(f: dict) -> str:
    """ERRATA A22, under its heading."""
    pub, every, meas = f["published"], f["every"], f["measured"]
    fam_p, fam_e = pub["family"], every["family"]
    lo, hi = f["high_acc"]
    slow_lo, slow_hi = f["high_slow"]
    return "\n\n".join([
        "Found on 2026-12-30, while checking A21. The audit README scores run L's acceptance "
        "boundary against every arm-run for which both an acceptance figure and a matched "
        "baseline exist. The counter record was joined to the run directories by the names the "
        "record gives the runs, and the committed directories of runs C, D, E and H carry other "
        f"names, so their {sum(f['added'].values())} arms dropped out: {f['added']['external']} of "
        f"the external drafter and {f['added']['ngram']} drafter-free. `analysis/verify_claims.py`, "
        "which is bound to release v4.2, notes the difference for run C where it reads that run's "
        "sweep, and keeps the join.",
        "The text beside the scorecard leaves two other limits of its scope unsaid. It leaves out the "
        f"{m.WORDS[f['together']]} arm-runs at four and eight requests at once, and it reads the "
        "counter record, which does not hold runs A, B, T4, V2, V3, W and W2. Those hold "
        f"{f['outside']} arm-runs with an acceptance figure and a baseline, all but "
        f"{m.WORDS[f['outside_other']]} of them repeats of `spec-dflash-n2`, `spec-dflash-n4`, "
        "`spec-mtp-n2` and `spec-draft-n8`. On the server counter the boundary gets the sign right "
        f"on {f['outside_right']} of them: {f['outside_low']} of the misses are `spec-dflash-n4`, "
        "just below the boundary and faster than no speculation, and the other "
        f"{m.WORDS[f['outside_legacy']]} are run A's arms, which read 100 per cent and are slower.",
        "Counted the same way but with all four runs, the boundary gets the sign right on "
        f"{every['server']} of {every['scored']} arm-runs on either counter, not on "
        f"{pub['server']} and {pub['drafter']} of {pub['scored']}. The self-speculative arms do not change, "
        f"{fam_e['self'][0]} of {fam_e['self'][2]} on the server counter and {fam_e['self'][1]} on "
        f"the drafter's. The drafter-free arms go from {fam_p['ngram'][0]} of {fam_p['ngram'][2]} "
        f"to {fam_e['ngram'][0]} of {fam_e['ngram'][2]}, and the external drafter from "
        f"{fam_p['external'][0]} of {fam_p['external'][2]} to {fam_e['external'][0]} of "
        f"{fam_e['external'][2]} on the server counter and {fam_e['external'][1]} on the drafter's. "
        f"Without the minimum-sample exclusion it is {every['every_server']} of {every['all']} on "
        f"the server counter and {every['every_drafter']} on the drafter's.",
        f"There are {len(every['misses'])} misses on the server counter, not {len(pub['misses'])}. "
        f"{m.WORDS[f['n1']].capitalize()} are `spec-draft-n1`; {m.WORDS[f['high']]} more are the "
        f"external drafter in runs C and H, at acceptance between {lo} and {hi} per cent and "
        f"{slow_lo} to {slow_hi} per cent slower than no speculation; and {m.WORDS[f['near']]} sit "
        f"within {m.WORDS[NEAR]} points of the boundary.",
        "The audit README concludes beside the table that the boundary holds inside the "
        "self-speculative family and not across families. The four runs add no self-speculative "
        "arm, and what they add bears out the second half: none of the "
        f"{fam_e['external'][2]} external drafter arms is faster than no speculation, at any "
        f"acceptance up to {f['ext_acc']} per cent, and none of the {fam_e['ngram'][2]} "
        "drafter-free ones is either.",
        f"Over the measured requests (A21) it is {meas['server']} of {meas['scored']} on the "
        f"server counter and {meas['drafter']} on the drafter's, with {len(meas['misses'])} misses "
        "on the server counter. The two counters then disagree on one arm, run C's "
        f"`spec-draft-n4`, which reads {f['split_server']} per cent on the server counter and "
        f"{f['split_drafter']} on the drafter's and is {f['split_slow']} per cent slower.",
        "The published figures are in the audit README, the pull request description and the "
        "changelog; dated notes beside them point here. `analysis/scorecard_runs.py --check` "
        "derives the figures above from the records.",
    ])


def notes(f: dict) -> dict[str, list[str]]:
    """The dated notes, file by file."""
    every, meas = f["every"], f["measured"]
    fam = every["family"]
    up = f"([ERRATA A22](../ERRATA.md{ANCHOR}))"
    return {
        "v4_audit_2026_08_25/README.md": [
            f"{NOTE}The table and the counts above leave out runs C, D, E and H. With them, on "
            f"the counters as published, the boundary gets the sign right on {every['server']} of "
            f"{every['scored']} arm-runs on either counter: {fam['self'][0]} of {fam['self'][2]} "
            f"self-speculative ({fam['self'][1]} on the drafter's counter), {fam['ngram'][0]} of "
            f"{fam['ngram'][2]} drafter-free and {fam['external'][0]} of {fam['external'][2]} on "
            f"the external drafter ({fam['external'][1]} on the drafter's counter). Over the measured "
            f"requests it gets {meas['server']} of {meas['scored']} right on the server counter "
            f"and {meas['drafter']} on the drafter's {up}.",
            f"{NOTE}These also leave out runs C, D, E and H. With them, over the measured "
            f"requests, {meas['server']} of {meas['scored']} are right, "
            f"{round(100 * meas['server'] / meas['scored'])} per cent, and there are "
            f"{len(meas['misses'])} misses: {m.WORDS[f['m_n1']]} are `spec-draft-n1`, "
            f"{m.WORDS[f['m_high']]} more are the external drafter at {f['high_acc'][0]} to "
            f"{f['high_acc'][1]} per cent acceptance in runs C and H, and "
            f"{m.WORDS[f['m_near']]} sit within {m.WORDS[NEAR]} points of the boundary {up}.",
        ],
        "PULL_REQUEST.md": [
            f"Runs C, D, E and H were left out. With them it is {every['server']} / "
            f"{every['scored']}, with {len(every['misses'])} misses, and {meas['server']} / "
            f"{meas['scored']} over the measured requests, with {len(meas['misses'])} "
            "(ERRATA A22).",
        ],
        "CHANGELOG.md": [
            "Added 2026-12-30. The audit README's scorecard of run L's acceptance boundary joined "
            "the counter record to the run directories by name, which dropped runs C, D, E and H. "
            f"With them it is {every['server']} of {every['scored']} arm-runs, not "
            f"{f['published']['server']} of {f['published']['scored']}, and {meas['server']} of "
            f"{meas['scored']} over the measured requests. None of the {fam['external'][2]} "
            "external drafter arms is faster than no speculation. ERRATA A22 sets this out and "
            "`analysis/scorecard_runs.py --check` derives it.",
            "This still left out runs C, D, E and H; with them it is "
            f"{every['server']} / {every['scored']} (ERRATA A22).",
        ],
    }


def check(root: Path = ROOT, texts: dict[str, str] | None = None) -> list[str]:
    def read(rel: str) -> str:
        return (texts or {}).get(rel) or (root / rel).read_text(encoding="utf-8")

    f = figures(root)
    return m.held_to(read, "A22", HEADING, entry(f), notes(f))


def report(f: dict) -> str:
    out = ["| | published | all runs | measured requests |", "|---|---:|---:|---:|"]
    cols = [f["published"], f["every"], f["measured"]]
    for label, key in (("arm-runs", "all"), ("scored", "scored"), ("server counter right", "server"),
                       ("drafter counter right", "drafter")):
        out.append(f"| {label} | " + " | ".join(str(c[key]) for c in cols) + " |")
    for fam in FAMILIES:
        out.append(f"| {fam}: server, drafter, scored | "
                   + " | ".join(", ".join(map(str, c["family"][fam])) for c in cols) + " |")
    out.append("| server counter misses | " + " | ".join(str(len(c["misses"])) for c in cols) + " |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args == []:
        print(report(figures()))
    elif args == ["--check"]:
        missing = check()
        if missing:
            sys.exit("differs from the records:\n" + "\n".join(missing))
        print("ERRATA A22 and the notes match the records")
    else:
        sys.exit("usage: analysis/scorecard_runs.py [--check]")


if __name__ == "__main__":
    main()
