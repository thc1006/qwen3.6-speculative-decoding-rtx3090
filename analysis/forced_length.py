#!/usr/bin/env python3
"""What forced replies added, and other figures ERRATA A23 corrects.

Runs V, V2, V3, W and W2 sent `ignore_eos`, so that every reply ran to 300
tokens. This reads what forcing appended after each natural stop and what that
does to each setting's change against no speculation. It also reads the
same-prompt comparisons of runs C, D and L, the share of the advantage thinking
off takes, and the first repeat of run C. It writes docs/errata/A23.md and holds
that page, ERRATA A23 and its dated notes to the records.

    python3 analysis/forced_length.py            # print docs/errata/A23.md
    python3 analysis/forced_length.py --write    # rewrite it
    python3 analysis/forced_length.py --check    # documents against the records
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measured_requests as m  # noqa: E402
import paired_blocks  # noqa: E402
import readme_frontpage as front  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = front.V4
PAGE = "docs/errata/A23.md"
HEADING = "### A23. Forced replies mostly added symbols, and other errors found with it\n"
ANCHOR = "#a23-forced-replies-mostly-added-symbols-and-other-errors-found-with-it"
NOTE = "**Correction, 2027-01-01.** "
CAP = 300

ARMS = front.W2_ARMS
EVERY = ("baseline", *ARMS)
ONLY = front.ONLY

# Each forced run as its sessions: (left to stop, forced). V and V2 hold the two
# in two directories; V3, W and W2 in one, the forced arm named "<arm>-cap".
FORCED = {
    "V": (("matrix_V_freerun_20260826_210956", "matrix_V_hardcap_20260826_210956"),),
    "V2": tuple((f"matrix_V2_s{i}_freerun_20260827_044442",
                 f"matrix_V2_s{i}_hardcap_20260827_044442") for i in range(1, 9)),
    "V3": tuple((f"matrix_V3_s{i}_20260827_102614",) * 2 for i in (1, 2)),
    "W": tuple((f"matrix_W_s{i}_20260828_104222",) * 2 for i in range(1, 6)),
    "W2": tuple((name,) * 2 for name in front.W2_SESSIONS),
}
C = "C_master_matrix_think_on"
D = "D_master_matrix_think_off"
L_ON = "matrix_L_thinkon_20260826_032652"
L_OFF = "matrix_L_thinkoff_20260826_032652"
# Thinking on and off, on the two prompt sets of the audit README's workload
# control: the ten prompts of v1 and the twenty others.
MIX = (("the ten prompts of v1", "matrix_O_headtohead_20260826_081806",
        "matrix_M3_thinkoff_20260826_081806"),
       ("the twenty others", front.RUN_P, front.RUN_R))


# --- reading ------------------------------------------------------------------

def sessions(root: Path, run: str) -> list[tuple[dict, dict]]:
    """[(left to stop, forced)] per session, each arm -> repeat -> arm-run."""
    out = []
    for free_dir, cap_dir in FORCED[run]:
        free = front.arms(root / DATA / free_dir)
        if cap_dir == free_dir:
            cap = {a.removesuffix("-cap"): r for a, r in free.items() if a.endswith("-cap")}
            free = {a: r for a, r in free.items() if not a.endswith("-cap")}
        else:
            cap = front.arms(root / DATA / cap_dir)
        m.require(set(EVERY) <= set(free) and set(EVERY) <= set(cap),
                  f"run {run}: an arm is missing")
        out.append((free, cap))
    return out


def replies(runs: dict) -> tuple[list[str], dict]:
    """The prompts in order, and (mode, arm, prompt) -> (tokens, text), which every
    repeat and session of every forced run has to agree on."""
    tags: list[str] = []
    seen: dict[tuple[str, str, str], tuple[int, str]] = {}
    for run, held in runs.items():
        for pair in held:
            for mode, recs in zip(("free", "cap"), pair):
                for arm in EVERY:
                    for record in recs[arm].values():
                        for row in record["rows"]:
                            said = (row["predicted_n"], front.said(row))
                            m.require(seen.setdefault((mode, arm, row["tag"]), said) == said,
                                      f"run {run}: {arm} did not repeat {row['tag']}")
                            if row["tag"] not in tags:
                                tags.append(row["tag"])
    return tags, seen


def composition(runs: dict) -> list[dict]:
    """Per prompt and arm: the natural length and what forcing appended."""
    tags, said = replies(runs)
    out = []
    for tag in tags:
        row = {"tag": tag}
        for arm in EVERY:
            tokens, text = said["free", arm, tag]
            forced_tokens, forced = said["cap", arm, tag]
            m.require(forced_tokens == CAP and forced.startswith(text)
                      and (tokens < CAP or forced == text),
                      f"{arm} {tag}: the forced reply does not extend the natural one")
            added = forced[len(text):]
            row[arm] = {"tokens": tokens, "added": len(added), "symbols": front.symbol_share(added)}
        out.append(row)
    return out


def groups(prompts: list[dict]) -> tuple[list[str], list[str], list[str]]:
    """(stopped before the cap without speculation, those of them to which forcing
    added only symbols, every other prompt)."""
    stopped = [p["tag"] for p in prompts if p["baseline"]["tokens"] < CAP]
    padded = [p["tag"] for p in prompts
              if p["tag"] in stopped and p["baseline"]["symbols"] >= ONLY]
    rest = [p["tag"] for p in prompts if p["tag"] not in padded]
    m.require([t for t in stopped if t not in padded] == ["code_small"],
              "another reply was forced on in words")
    words = [(arm, p["tag"]) for p in prompts for arm in ARMS
             if p["tag"] in padded and p[arm]["symbols"] < ONLY]
    m.require(words == [("spec-draft-n8", "long_explain")],
              "another drafting arm was forced on in words")
    return stopped, padded, rest


def change(run: str, held: list, arm: str, tags, mode: int) -> float:
    """The arm's change against no speculation over the given prompts, mode 0 left
    to stop and 1 forced. Run W2 as the front page takes it, the geometric mean
    over sessions; the others as analysis/length_mode.py does, each session's
    pooled rates compared and then averaged."""
    if run == "W2":
        logs = [st.mean(front.block_logs(front.only(s[mode][arm], tags),
                                         front.only(s[mode]["baseline"], tags)))
                for s in held]
        return front.interval(logs)["change_pct"]
    return st.mean(100 * (front.rate(front.only(s[mode][arm], tags))
                          / front.rate(front.only(s[mode]["baseline"], tags)) - 1) for s in held)


def acceptance(held: list, arm: str, tags, mode: int) -> float:
    rows = [r for s in held for r in front.rows_of(front.only(s[mode][arm], tags))]
    return 100 * sum(r["draft_n_accepted"] for r in rows) / sum(r["draft_n"] for r in rows)


def rows_of(records: dict, tags=None) -> list[dict]:
    return [r for r in front.rows_of(records) if tags is None or r["tag"] in tags]


def against_baseline(run: dict, arm: str, tags=None) -> float:
    return 100 * (paired_blocks.pooled(rows_of(run[arm], tags))
                  / paired_blocks.pooled(rows_of(run["baseline"], tags)) - 1)


def accepted(run: dict, arm: str, tags=None) -> float:
    rows = rows_of(run[arm], tags)
    return 100 * sum(r["draft_n_accepted"] for r in rows) / sum(r["draft_n"] for r in rows)


def lengths(run: dict) -> dict[str, set[int]]:
    """prompt -> the token counts its replies had, over every arm and repeat."""
    out: dict[str, set[int]] = {}
    for records in run.values():
        for r in front.rows_of(records):
            out.setdefault(r["tag"], set()).add(r["predicted_n"])
    return out


def same_prompts(root: Path) -> dict:
    """Runs C and D, and run L, over all ten prompts and over the ones on which
    every arm of the thinking-off run generated the same number of tokens."""
    runs = {name: front.arms(root / DATA / name) for name in (C, D, L_ON, L_OFF)}
    counts = {name: lengths(run) for name, run in runs.items()}
    five = [t for t, n in counts[D].items() if len(n) == 1]
    m.require(sorted(t for t, n in counts[L_OFF].items() if len(n) == 1) == sorted(five),
              "runs D and L no longer match on the same prompts")
    m.require(all(n == {CAP} for name in (C, L_ON) for n in counts[name].values()),
              "a thinking-on reply stopped early")
    tokens = sorted(next(iter(counts[D][t])) for t in five)
    m.require(tokens == sorted(next(iter(counts[L_OFF][t])) for t in five),
              "runs D and L differ in the length of the matched prompts")
    two = [t for t in five if counts[D][t] == {CAP}]
    table = {}
    for arm in ("spec-draft-n8", "ngram-cache"):
        for label, tags in (("all", None), ("five", five), ("two", two)):
            for mode, name in (("on", C), ("off", D)):
                table[arm, label, mode] = {"accepted": accepted(runs[name], arm, tags),
                                           "change": against_baseline(runs[name], arm, tags)}
    run_l = {(arm, label, mode): against_baseline(runs[name], arm, tags)
             for arm in ("spec-dflash-n2", "spec-dflash-n4", "spec-dflash-n6", "spec-draft-n8")
             for label, tags in (("all", None), ("five", five))
             for mode, name in (("on", L_ON), ("off", L_OFF))}
    halves = {name: (sum(r["thinking_suppressed"] for recs in runs[name].values()
                         for r in front.rows_of(recs)),
                     sum(len(front.rows_of(recs)) for recs in runs[name].values()))
              for name in (L_ON, L_OFF)}
    m.require(halves[L_ON][0] == 0 and halves[L_OFF][0] == halves[L_OFF][1],
              "run L's halves are not thinking on and off")
    early = {arm: st.mean(row["predicted_n"] < CAP for row in front.rows_of(runs[D][arm]))
             for arm in ("baseline", "spec-draft-n8")}
    return {"five": five, "two": two, "tokens": tokens, "cd": table, "l": run_l,
            "halves": halves, "early": early}


def shares(root: Path) -> list[dict]:
    """How much of the thinking-on advantage thinking off takes."""
    out = []
    for arm in ("spec-dflash-n2", "spec-mtp-n2"):
        for label, on_dir, off_dir in MIX:
            on = against_baseline(front.arms(root / DATA / on_dir), arm)
            off = against_baseline(front.arms(root / DATA / off_dir), arm)
            out.append({"arm": arm, "set": label, "on": on, "off": off,
                        "taken": 100 * (1 - off / on)})
    return out


def first_repeats(root: Path) -> list[dict]:
    """Run C: the first repeat of each arm against its other four, on the request
    mean the audit README quotes, and the card's state when it started."""
    out = []
    for arm, records in front.arms(root / DATA / C).items():
        m.require(sorted(records) == [0, 1, 2, 3, 4], f"run C {arm}: not five repeats")
        means = [st.mean(r["predicted_per_second"] for r in records[k]["rows"]) for k in range(5)]
        fields = records[0]["gpu_before"].split(", ")
        out.append({"arm": arm, "step": 100 * (means[0] / st.mean(means[1:]) - 1),
                    "busy": fields[3], "temp": int(fields[-1])})
    return out


def figures(root: Path = ROOT) -> dict:
    runs = {run: sessions(root, run) for run in FORCED}
    prompts = composition(runs)
    stopped, padded, rest = groups(prompts)
    sets = {"all": [p["tag"] for p in prompts], "padded": padded, "rest": rest}
    gains = {(run, arm, label, mode): change(run, held, arm, tags, mode)
             for run, held in runs.items() for arm in ARMS
             for label, tags in sets.items() for mode in (0, 1)}
    per_prompt = {(arm, tag, mode): change("W2", runs["W2"], arm, [tag], mode)
                  for arm in ARMS for tag in sets["all"] for mode in (0, 1)}
    accept = {(arm, label, mode): acceptance(runs["W2"], arm, tags, mode)
              for arm in ARMS for label, tags in sets.items() for mode in (0, 1)}
    code = {(run, arm, mode): change(run, held, arm, ["code_small"], mode)
            for run, held in runs.items() for arm in ARMS for mode in (0, 1)}
    record = json.loads((root / "results/draft-qwen3-0.6b.json").read_text(encoding="utf-8"))
    args = record["server_args"]
    m.require("-ngld" in args and "-ngld" not in (root / "run_matrix.sh").read_text(encoding="utf-8"),
              "run_matrix.sh and the recorded draft-model arguments no longer differ by -ngld")
    return {"prompts": prompts, "stopped": stopped, "padded": padded, "rest": rest,
            "gains": gains, "per_prompt": per_prompt, "accept": accept, "code": code,
            "same": same_prompts(root), "shares": shares(root), "first": first_repeats(root),
            "ngld": args[args.index("-ngld") + 1]}


# --- the page -----------------------------------------------------------------

SETTINGS = {"baseline": "No speculation", **{a: front.NAMES[a] for a in ARMS}}


def one(value: float) -> str:
    return front.signed(value)


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [f"| {' | '.join(header)} |",
            "|" + "|".join("---" if k == 0 else "---:" for k in range(len(header))) + "|",
            *(f"| {' | '.join(row)} |" for row in rows)]


def page(f: dict) -> str:
    """docs/errata/A23.md."""
    s = f["same"]
    out = [
        "# Forced replies, and the other figures of A23",
        "",
        f"[ERRATA A23](../../ERRATA.md{ANCHOR}) says what changes. This page is written from the",
        "request records by [`analysis/forced_length.py`](../../analysis/forced_length.py), and",
        "`--check` compares it byte for byte.",
        "",
        "## What forcing added",
        "",
        "Runs V, V2, V3, W and W2 gave every setting one reply to each prompt in each",
        "form, the same in every repeat and session: left to stop, and forced to 300",
        "tokens with `ignore_eos`. Each forced reply begins with the natural one.",
        "A symbol here is a character of Unicode category So, Sk, Mn or Cf (emoji and",
        "other symbols, emoji modifiers, variation selectors, joiners); spaces are not",
        "counted. Each cell gives the tokens the natural reply had, then the share of",
        "symbols in what forcing added.",
        "",
        *table(["prompt", *(SETTINGS[a] for a in EVERY)],
               [[f"`{p['tag']}`", *(f"{p[a]['tokens']}" if not p[a]["added"]
                                    else f"{p[a]['tokens']}, {100 * p[a]['symbols']:.0f} %"
                                    for a in EVERY)] for p in f["prompts"]]),
        "",
        "The six prompts that stopped early without speculation and were forced on in",
        "symbols only: " + ", ".join(f"`{t}`" for t in f["padded"]) + ".",
        "The other four: " + ", ".join(f"`{t}`" for t in f["rest"]) + ".",
        "",
        "## Change against no speculation",
        "",
        "Run W2 as the front page takes it, the geometric mean over sessions; V, V2, V3",
        "and W as `analysis/length_mode.py` does, each session's pooled rates compared",
        "and then averaged.",
        "",
        *table(["run, setting", "all ten, left to stop", "all ten, forced", "six, left to stop",
                "six, forced", "four, left to stop", "four, forced"],
               [[f"{run}, {SETTINGS[arm]}",
                 *(one(f["gains"][run, arm, label, mode]) + " %"
                   for label in ("all", "padded", "rest") for mode in (0, 1))]
                for run in FORCED for arm in ARMS]),
        "",
        "## Acceptance in run W2",
        "",
        "Draft tokens accepted, on the server's counter.",
        "",
        *table(["setting", "all ten, left to stop", "all ten, forced", "six, left to stop",
                "six, forced", "four, left to stop", "four, forced"],
               [[SETTINGS[arm], *(f"{f['accept'][arm, label, mode]:.1f} %"
                                  for label in ("all", "padded", "rest") for mode in (0, 1))]
                for arm in ARMS]),
        "",
        "## Run W2, prompt by prompt",
        "",
        "Change against no speculation, left to stop and forced.",
        "",
        *table(["prompt", *(f"{SETTINGS[a]}, {mode}" for a in ARMS
                            for mode in ("left to stop", "forced"))],
               [[f"`{p['tag']}`", *(one(f["per_prompt"][a, p["tag"], mode]) + " %"
                                    for a in ARMS for mode in (0, 1))] for p in f["prompts"]]),
        "",
        "## Runs C and D, and run L, on the same prompts",
        "",
        "With thinking off, every arm of runs D and L generated the same number of tokens",
        "on five prompts: " + ", ".join(f"`{t}`" for t in s["five"]) + ".",
        "They are not the same length as each other: "
        + ", ".join(map(str, s["tokens"][:-1])) + f" and {s['tokens'][-1]} tokens.",
        "Two of them ran to 300 tokens with thinking on and off: "
        + " and ".join(f"`{t}`" for t in s["two"]) + ".",
        "Runs C (thinking on) and D (off):",
        "",
        *table(["setting, thinking", "all ten, accepted", "change", "five, accepted", "change",
                "two, accepted", "change"],
               [[f"{SETTINGS.get(arm, '`' + arm + '`')}, {mode}",
                 *(cell for label in ("all", "five", "two")
                   for cell in (f"{s['cd'][arm, label, mode]['accepted']:.1f} %",
                                one(s["cd"][arm, label, mode]["change"]) + " %"))]
                for arm in ("spec-draft-n8", "ngram-cache") for mode in ("on", "off")]),
        "",
        "Run L, change against no speculation:",
        "",
        *table(["setting", "all ten, on", "all ten, off", "five, on", "five, off"],
               [[f"`{arm}`", *(one(s["l"][arm, label, mode]) + " %"
                               for label in ("all", "five") for mode in ("on", "off"))]
                for arm in ("spec-dflash-n2", "spec-dflash-n4", "spec-dflash-n6", "spec-draft-n8")]),
        "",
        "Requests with thinking suppressed in run L: "
        f"{s['halves'][L_ON][0]} of {s['halves'][L_ON][1]} with thinking on, "
        f"{s['halves'][L_OFF][0]} of {s['halves'][L_OFF][1]} with it off.",
        "",
        "## The share of the advantage thinking off takes",
        "",
        *table(["setting, prompts", "thinking on", "thinking off", "share of the advantage taken"],
               [[f"{SETTINGS[r['arm']]}, {r['set']}", one(r["on"]) + " %", one(r["off"]) + " %",
                 f"{r['taken']:.1f} %"] for r in f["shares"]]),
        "",
        "## Run C, the first repeat against the other four",
        "",
        "Mean request rate of the first repeat against that of the other four, with the",
        "GPU's state when the first repeat's server was about to start.",
        "",
        *table(["arm", "first repeat against the others", "GPU utilisation", "temperature"],
               [[f"`{r['arm']}`", one(r["step"]) + " %", r["busy"], f"{r['temp']} °C"]
                for r in sorted(f["first"], key=lambda r: r["arm"] != "baseline")]),
    ]
    return "\n".join(out) + "\n"


# --- what ERRATA A23 and the dated notes say -----------------------------------

def whole(value: float) -> str:
    return f"{round(value)}".replace("-", "−")


def signed(value: float) -> str:
    r = round(value)
    return ("+" if r > 0 else "−" if r < 0 else "") + str(abs(r))


def facts(f: dict) -> dict:
    """The figures the entry and the notes quote, with the claims they rest on."""
    g, a, s = f["gains"], f["accept"], f["same"]
    for run in FORCED:
        n4 = "spec-dflash-n4"
        m.require(g[run, n4, "all", 0] < 0 < g[run, n4, "all", 1]
                  and g[run, n4, "padded", 0] < 0 < g[run, n4, "padded", 1]
                  and min(g[run, n4, "rest", 0], g[run, n4, "rest", 1]) > 0,
                  f"run {run}: spec-dflash-n4 no longer changes sign on the padded six alone")
    widest = max(abs(g[run, arm, "rest", 1] - g[run, arm, "rest", 0]) for run in FORCED for arm in ARMS)
    m.require(all(a[arm, "padded", 1] > a[arm, "padded", 0] for arm in ARMS),
              "forcing no longer raises acceptance on the padded six")
    m.require(all(f["code"][run, arm, 1] < f["code"][run, arm, 0] for run in FORCED for arm in ARMS),
              "forcing code_small on in words no longer lowers every gain")
    others = [r for r in f["first"] if r["arm"] != "baseline"]
    level = [r for r in others if abs(r["step"]) < 1]
    faster = [r for r in others if r["step"] >= 1]
    slower = [r for r in others if r["step"] <= -1]
    m.require([r["arm"] for r in f["first"] if r["busy"] == "0 %"] == ["baseline"],
              "more than the baseline's first repeat started on an idle card")
    m.require(min(s["early"].values()) > 0.5,
              "most thinking-off replies no longer stop before the cap")
    taken = {(r["arm"], r["set"]): r["taken"] for r in f["shares"]}
    return {
        "six": len(f["padded"]), "early": len(f["stopped"]), "prompts": len(f["prompts"]),
        "bound": int(widest) + 1,
        "five": s["tokens"],
        "on_acc": whole(s["cd"]["spec-draft-n8", "five", "on"]["accepted"]),
        "off_acc": whole(s["cd"]["spec-draft-n8", "five", "off"]["accepted"]),
        "all_on_acc": whole(s["cd"]["spec-draft-n8", "all", "on"]["accepted"]),
        "on_slow": whole(-s["cd"]["spec-draft-n8", "five", "on"]["change"]),
        "off_slow": whole(-s["cd"]["spec-draft-n8", "five", "off"]["change"]),
        "l_all_on": whole(s["l"]["spec-dflash-n4", "all", "on"]),
        "l_five_on": whole(s["l"]["spec-dflash-n4", "five", "on"]),
        "l_five_off": whole(s["l"]["spec-dflash-n4", "five", "off"]),
        "requests": s["halves"][L_ON][1],
        "taken": [whole(taken[arm, label]) for arm in ("spec-dflash-n2", "spec-mtp-n2")
                  for label, _, _ in MIX],
        "arms": len(others), "level": len(level), "faster": len(faster),
        "faster_by": m.span(r["step"] for r in faster),
        "slower": len(slower), "slower_by": m.span(-r["step"] for r in slower),
        "temps": m.span(r["temp"] for r in others if r["busy"] != "0 %"),
        "stops": m.span(p["baseline"]["tokens"] for p in f["prompts"] if p["tag"] in f["stopped"]),
    }


def entry(f: dict) -> str:
    """ERRATA A23, under its heading."""
    g, a, x = f["gains"], f["accept"], facts(f)
    lengths = f"{', '.join(map(str, x['five'][:-1]))} and {x['five'][-1]}"
    ten = m.WORDS[10]
    six, four = m.WORDS[x["six"]], m.WORDS[x["prompts"] - x["six"]]

    def listed(run, arm, mode):
        """All ten prompts, the padded ones and the others."""
        values = [whole(g[run, arm, label, mode]) for label in ("all", "padded", "rest")]
        if len(set(values)) == 1:
            return f"{values[0]} on all three"
        return f"{values[0]}, {values[1]} and {values[2]}"

    n2, mtp, n4 = "spec-dflash-n2", "spec-mtp-n2", "spec-dflash-n4"
    return "\n\n".join([
        "Found on 2027-01-01, in a check of the thinking-off figures. Runs V, V2, V3, W and W2 "
        f"sent `ignore_eos`, so every reply ran to {CAP} tokens. Without speculation "
        f"{m.WORDS[x['early']]} of the {ten} prompts had stopped earlier on their own, at "
        f"{x['stops']} tokens, and on {six} of those {m.WORDS[x['early']]} at least "
        f"{round(100 * ONLY)} per cent of what forcing added is emoji and other symbols. On "
        "`code_small` it "
        f"added more about the code. The arms with a drafter add symbols on those {six} too, "
        "except the external drafter on `long_explain`, and the drafters guess them more often "
        f"than the text before them: in run W2, over the {six}, DFlash at depth 2 had "
        f"{whole(a[n2, 'padded', 0])} per cent of its draft tokens accepted when left to stop and "
        f"{whole(a[n2, 'padded', 1])} when forced, and over the other {four} "
        f"{whole(a[n2, 'rest', 0])} and {whole(a[n2, 'rest', 1])}.",
        "So a forced figure does not measure a longer reply of the same kind. In run W2, "
        f"over all {ten} prompts, the {six} and the other {four}, DFlash at depth 2 gained "
        f"{listed('W2', n2, 1)} per cent forced and {listed('W2', n2, 0)} left to stop, and MTP "
        f"at depth 2 gained {listed('W2', mtp, 1)} forced and {listed('W2', mtp, 0)} left to "
        f"stop. In run V2 DFlash at depth 2 gained {listed('V2', n2, 1)} forced and "
        f"{listed('V2', n2, 0)} left to stop.",
        f"`{n4}` changes sign under forcing over all {ten} prompts, from "
        f"{signed(g['W2', n4, 'all', 0])} to {signed(g['W2', n4, 'all', 1])} per cent in run W2. "
        f"On the {six} it goes from {signed(g['W2', n4, 'padded', 0])} to "
        f"{signed(g['W2', n4, 'padded', 1])}; on the other {four} it is faster than no "
        f"speculation both ways, by {whole(g['W2', n4, 'rest', 0])} and "
        f"{whole(g['W2', n4, 'rest', 1])} per cent. So the sign change that A17 calls its "
        f"strongest result comes from the {six}, in runs V, V2, V3, W and W2 alike. On the other "
        f"{four}, the gains forced and left to stop differ by less than {x['bound']} points for "
        "every setting in all five runs. On `code_small`, where forcing added words, every "
        "setting's gain was lower forced than left to stop; one prompt cannot say what longer "
        "replies would do.",
        "A17 also says that for the arms that draft from a model the thinking-off figures "
        "understate speculation. It restricts each thinking-off run to the prompts on which every "
        "arm generated the same number of tokens. In runs D and L those are five prompts that "
        f"generated {lengths} tokens, not {CAP} each. The restriction also changes which prompts "
        "are compared: with thinking on, where every reply is 300 tokens, restricting run L to "
        f"the same five moves `{n4}` from +{x['l_all_on']} to +{x['l_five_on']} per cent. Those "
        "shifts mix a change of prompts with a change of length, and do not show that the "
        "thinking-off figures understate speculation.",
        "The audit README compares the external drafter's acceptance with thinking off on those "
        f"five, {x['off_acc']} per cent, with thinking on over all {ten}, {x['all_on_acc']}, and "
        "concludes that the fall was the length, not the workload, and that the cost is smaller "
        f"with thinking off. On the same five it accepts {x['on_acc']} per cent with thinking on "
        f"and {x['off_acc']} with it off, and is {x['on_slow']} and {x['off_slow']} per cent "
        "slower. Neither conclusion follows. The replies on those five still differ in length "
        "between the two halves, so the runs do not separate length from thinking, and D3b's "
        "reading that reasoning traces are easier for the drafter is not established either.",
        "It also says the workload takes two thirds of the advantage away on both prompt sets. "
        f"Thinking off takes {x['taken'][0]} per cent of DFlash's advantage on the {ten} prompts "
        f"of v1 and {x['taken'][1]} on the twenty others, and {x['taken'][2]} and "
        f"{x['taken'][3]} per cent of MTP's.",
        f"Under run L's table it says thinking was suppressed on {x['requests']} of "
        f"{x['requests']} requests in the left half and on 0 of {x['requests']} in the right. It "
        "is the other way round, and the sentence is corrected.",
        "It says three other arms show no such first-repeat step, because only the first arm of "
        f"the first repeat starts on an idle, cool card. Of run C's {x['arms']} arms besides "
        f"the baseline, {m.WORDS[x['level']]} have a first repeat within 1 per cent of the other "
        f"four, {m.WORDS[x['faster']]} are {x['faster_by']} per cent faster in it and "
        f"{m.WORDS[x['slower']]} is {x['slower_by']} per cent slower. Only the baseline's first "
        f"repeat started on an idle card; the others started at {x['temps']} °C with the GPU busy, "
        "so a cool card does not account for the larger steps.",
        "`run_matrix.sh` passed `--server-args` without quotes, so `bench_runner.py` stopped with "
        "an argument error at the first arm that used it. The arguments are quoted now and the "
        "flags unchanged. As committed, the script could not have produced the three drafting "
        f"results in `results/`; the draft model's also records `-ngld {f['ngld']}`, which the "
        "script does not pass.",
        "The older entries and the audit README keep their published figures, because "
        "`analysis/verify_claims.py`, which is bound to release v4.2, checks several of them; "
        "dated notes beside them point here. Its assertion that the acceptance fall is the short "
        "outputs compares five prompts with all ten, and stays for the same reason. "
        "[`docs/errata/A23.md`](docs/errata/A23.md) gives the figures per prompt and per run. "
        "`analysis/forced_length.py --check` derives the figures above from the records.",
    ])


def notes(f: dict) -> dict[str, list[str]]:
    """The dated notes, file by file."""
    g, x = f["gains"], facts(f)
    up = f"([ERRATA A23](../ERRATA.md{ANCHOR}))"
    here = f"([A23]({ANCHOR}))"
    lengths = f"{', '.join(map(str, x['five'][:-1]))} and {x['five'][-1]}"
    six, four = m.WORDS[x["six"]], m.WORDS[x["prompts"] - x["six"]]
    n4 = "spec-dflash-n4"
    same = (f"On the same five the drafter accepts {x['on_acc']} per cent with thinking on and "
            f"{x['off_acc']} with it off, and is {x['on_slow']} and {x['off_slow']} per cent "
            "slower.")
    return {
        "ERRATA.md": [
            f"{NOTE}With thinking off, the five prompts of runs D and L generated {lengths} "
            f"tokens, not {CAP} each, and restricting to them changes which prompts are compared: "
            f"with thinking on it moves run L's `{n4}` from +{x['l_all_on']} to "
            f"+{x['l_five_on']} per cent. The shifts above do not show that the thinking-off "
            f"figures understate speculation {here}.",
            f"{NOTE}On {six} of the {m.WORDS[x['early']]} prompts that stopped early without "
            f"speculation, what forcing added is emoji and other symbols only. In run V2 `{n4}` goes from "
            f"{signed(g['V2', n4, 'padded', 0])} per cent free-running to "
            f"{signed(g['V2', n4, 'padded', 1])} capped on those {six}; on the other {four} it is "
            f"ahead of no speculation both ways, by {whole(g['V2', n4, 'rest', 0])} and "
            f"{whole(g['V2', n4, 'rest', 1])} per cent {here}.",
            f"{NOTE}Most of the hard cap's shift comes from the {six} prompts it extends with "
            f"symbols. On the other {four}, the gains free-running and capped differ by less than "
            f"{x['bound']} points for every setting in all five runs, and `{n4}` does not change "
            f"sign {here}.",
            f"{NOTE}With thinking off most replies stopped before {CAP} tokens and with it on "
            "none did, so these runs do not separate thinking from reply length for the draft "
            f"model, here or in the draft-model bullet below {here}.",
        ],
        "README.md": [
            f"{NOTE}Neither the matched prompts nor the forced cap behind A17's change of sign "
            f"isolates length: the matched prompts are a different set, and what forcing added "
            f"without speculation to {six} prompts is symbols only "
            f"([ERRATA A23](ERRATA.md{ANCHOR})).",
        ],
        "v4_audit_2026_08_25/README.md": [
            f"{NOTE}The five prompts generated {lengths} tokens, not {CAP} each, and the paragraph "
            f"above sets them, with thinking off, against all ten with thinking on. {same} Neither "
            f"that the fall was the length nor that the cost is smaller with thinking off follows "
            f"{up}.",
            f"{NOTE}Those three arms are not typical. Of the {x['arms']} arms besides the "
            f"baseline, {m.WORDS[x['level']]} have a first repeat within 1 per cent of the other "
            f"four, {m.WORDS[x['faster']]} are {x['faster_by']} per cent faster in it and "
            f"{m.WORDS[x['slower']]} is {x['slower_by']} per cent slower. Only the baseline's first "
            f"repeat started on an idle card; the others started at {x['temps']} °C with the GPU "
            f"busy {up}.",
            f"{NOTE}With thinking off the five prompts generated {lengths} tokens, not {CAP} each. "
            "Restricting to them also changes which prompts are compared: with thinking on, where "
            f"every reply is {CAP} tokens, it moves `{n4}` from +{x['l_all_on']} to "
            f"+{x['l_five_on']} per cent. On the same five it gains {x['l_five_on']} per cent with "
            f"thinking on and {x['l_five_off']} with it off {up}.",
            f"{NOTE}This sentence had the two halves the wrong way round {up}.",
            f"{NOTE}Thinking off takes {x['taken'][0]} per cent of DFlash's advantage on the ten "
            f"prompts of v1 and {x['taken'][1]} on the twenty others, and {x['taken'][2]} and "
            f"{x['taken'][3]} per cent of MTP's, not two thirds throughout {up}.",
            f"{NOTE}The row on thinking-off comparisons says no archived run used "
            f"`BENCH_IGNORE_EOS`. Runs V, V2, V3, W and W2 did. On {six} prompts of ten what "
            f"forcing added without speculation is symbols only, so those runs do not measure longer replies of the "
            f"same kind, and the shifts the row quotes also change which prompts are compared "
            f"{up}.",
            f"{NOTE}The five prompts generated {lengths} tokens, not {CAP} each, and the "
            f"length-matched column is compared with all ten prompts with thinking on. {same} "
            "Forcing the cap does not settle it: once a reply has ended, what it adds is mostly "
            "symbols. The next paragraph's reading of which workload suits the draft model is "
            f"not established either {up}.",
        ],
        "PULL_REQUEST.md": [
            f"{NOTE}On {six} of the ten prompts what forcing added without speculation is emoji and "
            f"other symbols only, and most of the shift above comes from them. On the other {four}, the gains "
            f"free-running and capped differ by less than {x['bound']} points for every setting "
            "(ERRATA A23).",
        ],
        "RETEST_TODO.md": [
            f"{NOTE}Forcing `ignore_eos` mostly adds runs of symbols once a reply has ended, so "
            "it does not give longer replies of the same kind. A length-matched comparison needs prompts "
            f"that run long on their own ([A23](ERRATA.md{ANCHOR})).",
        ],
        "CHANGELOG.md": [
            "Added 2027-01-01. Runs V, V2, V3, W and W2 forced every reply to 300 tokens, and on "
            f"{six} prompts of ten what that added without speculation is emoji and other symbols only. "
            f"Most of what forcing changes in the gains comes from them; on the other {four} prompts "
            "the gains forced and left "
            f"to stop differ by less than {x['bound']} points for every setting. The same check corrects "
            "the length-matched reading of runs D and L, the two thirds of the advantage, the "
            "halves of run L and the reading of run C's first repeats, and puts the server "
            "arguments of `run_matrix.sh` in quotes, without which it could not run. ERRATA A23 sets "
            "these out and `analysis/forced_length.py --check` derives the figures.",
        ],
    }


def check(root: Path = ROOT, texts: dict[str, str] | None = None) -> list[str]:
    """What differs from the records: the page, A23 and the notes."""
    def read(rel: str) -> str:
        return (texts or {}).get(rel) or (root / rel).read_text(encoding="utf-8")

    f = figures(root)
    missing = [] if read(PAGE) == page(f) else [f"{PAGE}: the page is not the records'"]
    return missing + m.held_to(read, "A23", HEADING, entry(f), notes(f))


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args == []:
        print(page(figures()), end="")
    elif args == ["--write"]:
        (ROOT / PAGE).write_text(page(figures()), encoding="utf-8")
        print(f"wrote {PAGE}")
    elif args == ["--check"]:
        missing = check()
        if missing:
            sys.exit("differs from the records:\n" + "\n".join(missing))
        print("docs/errata/A23.md, ERRATA A23 and the notes match the records")
    else:
        sys.exit("usage: analysis/forced_length.py [--write | --check]")


if __name__ == "__main__":
    main()
