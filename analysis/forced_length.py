#!/usr/bin/env python3
"""What forced replies added, and other figures ERRATA A23 corrects.

Runs V, V2, V3, W and W2 ran each setting left to stop and again with
`ignore_eos`, which runs every reply to 300 tokens. This reads what forcing
appended after each natural stop and what that does to each setting's change
against no speculation, also when only one group of prompts is forced. It reads
the same-prompt comparisons of runs C, D and L, each drafter's gain with thinking
on and off, and the first repeat of run C. It writes docs/errata/A23.md and holds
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
# The other thinking-off runs that did not force the cap, which A17 restricts too.
M3_OFF = MIX[0][2]
V_OFF = FORCED["V"][0][0]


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
        # V and V2 forced a whole run with the run-level flag; the others forced
        # the "-cap" arms of one invocation.
        manifest = json.loads((root / DATA / cap_dir / "manifest.json").read_text(encoding="utf-8"))
        m.require((manifest.get("ignore_eos"), manifest.get("hardcap_suffix"))
                  == ((True, None) if cap_dir != free_dir else (False, "-cap")),
                  f"run {run}: {cap_dir} did not force the way A23 says")
        out.append((free, cap))
    return out


def forced_on(held: list, arms: tuple[str, ...], tags) -> list[tuple[dict, dict]]:
    """The sessions with the replies to `tags` forced and every other reply left to
    stop, in the left-to-stop position."""
    return [({arm: {k: {"rows": [r for r in free[arm][k]["rows"] if r["tag"] not in tags]
                                 + [r for r in cap[arm][k]["rows"] if r["tag"] in tags]}
                    for k in free[arm]} for arm in arms}, cap) for free, cap in held]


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

    def own_full(arm: str, on: str, off: str) -> list[str]:
        """The prompts this arm ran to the cap on in every repeat, thinking on and
        off. Its acceptance depends on its own replies, so these need not be ones
        every arm matched on."""
        kept = [lengths({arm: runs[name][arm]}) for name in (on, off)]
        return [t for t in counts[on] if all(n[t] == {CAP} for n in kept)]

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
    own = own_full("spec-draft-n8", C, D)
    each = {t: {mode: accepted(runs[name], "spec-draft-n8", [t])
                for mode, name in (("on", C), ("off", D))} for t in own}
    pooled_own = {mode: accepted(runs[name], "spec-draft-n8", own)
                  for mode, name in (("on", C), ("off", D))}
    others = {name: front.arms(root / DATA / name) for name in (M3_OFF, V_OFF, front.RUN_R)}
    m.require(all(r["thinking_suppressed"] for run in others.values()
                  for recs in run.values() for r in front.rows_of(recs)),
              "a request of a thinking-off run was not thinking-off")
    matched = {name: {t: next(iter(n)) for t, n in lengths(run).items() if len(n) == 1}
               for name, run in others.items()}
    of_five = {t: next(iter(counts[D][t])) for t in five}
    m.require(matched[M3_OFF] == of_five and matched[V_OFF] == of_five,
              "runs M3 and V no longer match on the prompts and lengths of runs D and L")
    r_six = sorted(matched[front.RUN_R].values())
    l_each = {t: {mode: accepted(runs[name], "spec-dflash-n2", [t])
                  for mode, name in (("on", L_ON), ("off", L_OFF))}
              for t in own_full("spec-dflash-n2", L_ON, L_OFF)}
    zh = lengths({a: runs[L_OFF][a] for a in ("baseline", "spec-dflash-n2")})["zh_hant"]
    l_early = st.mean(r["predicted_n"] < CAP for recs in runs[L_OFF].values()
                      for r in front.rows_of(recs))
    ngram = {label: {mode: against_baseline(runs[name], "ngram-mod-n24", tags)
                     for mode, name in (("on", C), ("off", D))}
             for label, tags in (("all", None), ("two", two))}
    return {"five": five, "two": two, "tokens": tokens, "cd": table, "each": each, "l": run_l,
            "halves": halves, "early": early, "r_six": r_six, "l_each": l_each, "zh": zh,
            "pooled_own": pooled_own,
            "l_early": l_early, "ngram": ngram}


def shares(root: Path) -> list[dict]:
    """How much of the thinking-on advantage thinking off takes."""
    out = []
    for arm in ("spec-dflash-n2", "spec-mtp-n2"):
        for label, on_dir, off_dir in MIX:
            kept = front.arms(root / DATA / on_dir)
            m.require(all(r["predicted_n"] == CAP for a in ("baseline", arm)
                          for r in front.rows_of(kept[a])),
                      "a thinking-on reply behind the shares stopped early")
            on = against_baseline(kept, arm)
            run = front.arms(root / DATA / off_dir)
            off = against_baseline(run, arm)
            early = [st.mean(r["predicted_n"] < CAP for r in front.rows_of(run[a]))
                     for a in ("baseline", arm)]
            out.append({"arm": arm, "set": label, "on": on, "off": off,
                        "taken": 100 * (1 - off / on), "early": early})
    return out


def first_repeats(root: Path) -> list[dict]:
    """Run C: the first repeat of each arm against its other four, on the request
    mean the audit README quotes, and the card's temperature when it started.

    `gpu_before` also holds utilisation, which is not read here: the driver can
    still report the previous server's figure (bench/retest_runner.py)."""
    out = []
    for arm, records in front.arms(root / DATA / C).items():
        m.require(sorted(records) == [0, 1, 2, 3, 4], f"run C {arm}: not five repeats")
        means = [st.mean(r["predicted_per_second"] for r in records[k]["rows"]) for k in range(5)]
        out.append({"arm": arm, "step": 100 * (means[0] / st.mean(means[1:]) - 1),
                    "temp": int(records[0]["gpu_before"].split(", ")[-1])})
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
    alone = {(run, arm, label): change(run, forced_on(held, ("baseline", arm), sets[label]),
                                       arm, None, 0)
             for run, held in runs.items() for arm in ARMS for label in ("padded", "rest")}
    record = json.loads((root / "results/draft-qwen3-0.6b.json").read_text(encoding="utf-8"))
    args = record["server_args"]
    m.require("-ngld" in args and "-ngld" not in (root / "run_matrix.sh").read_text(encoding="utf-8"),
              "run_matrix.sh and the recorded draft-model arguments no longer differ by -ngld")
    return {"prompts": prompts, "stopped": stopped, "padded": padded, "rest": rest,
            "gains": gains, "per_prompt": per_prompt, "accept": accept, "code": code, "alone": alone,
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
        "Left to stop and without speculation, all of them but `code_small` ran to 300 tokens.",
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
        "## One group of prompts forced",
        "",
        "Change against no speculation over all ten prompts, recombined from the records of",
        "each run: one group's replies are taken from the forced arms and the rest from the",
        "arms left to stop. No run forced one group alone.",
        "",
        *table(["run, setting", "none forced", "six forced", "four forced", "all forced"],
               [[f"{run}, {SETTINGS[arm]}", *(one(value) + " %" for value in (
                   f["gains"][run, arm, "all", 0], f["alone"][run, arm, "padded"],
                   f["alone"][run, arm, "rest"], f["gains"][run, arm, "all", 1]))]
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
        "Draft-model acceptance on each prompt the drafter itself ran to 300 tokens on",
        "with thinking on and off:",
        "",
        *table(["prompt", "thinking on", "thinking off"],
               [[f"`{t}`", *(f"{s['each'][t][mode]:.1f} %" for mode in ("on", "off"))]
                for t in s["each"]]),
        "",
        "Runs M3 and V match on the same five prompts, at the same lengths. Run R matches",
        f"on {m.WORDS[len(s['r_six'])]}, which generated "
        + ", ".join(map(str, s["r_six"][:-1])) + f" and {s['r_six'][-1]} tokens.",
        "",
        "Run L, `spec-dflash-n2` acceptance on each prompt it ran to 300 tokens on with",
        "thinking on and off:",
        "",
        *table(["prompt", "thinking on", "thinking off"],
               [[f"`{t}`", *(f"{s['l_each'][t][mode]:.1f} %" for mode in ("on", "off"))]
                for t in s["l_each"]]),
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
        "## Thinking on and off, replies left to stop",
        "",
        "The last two columns are the share of the thinking-off replies that stopped before",
        f"{CAP} tokens. With thinking on, none did.",
        "",
        *table(["setting, prompts", "thinking on", "thinking off", "gain lower by",
                "stopped early, no speculation", "stopped early, setting"],
               [[f"{SETTINGS[r['arm']]}, {r['set']}", one(r["on"]) + " %", one(r["off"]) + " %",
                 f"{r['taken']:.1f} %", *(f"{100 * share:.0f} %" for share in r["early"])]
                for r in f["shares"]]),
        "",
        "## Run C, the first repeat against the other four",
        "",
        "Mean request rate of the first repeat against that of the other four, with the",
        "card's temperature when the first repeat's server was about to start.",
        "",
        *table(["arm", "first repeat against the others", "temperature"],
               [[f"`{r['arm']}`", one(r["step"]) + " %", f"{r['temp']} °C"]
                for r in sorted(f["first"], key=lambda r: r["arm"] != "baseline")]),
    ]
    return "\n".join(out) + "\n"


# --- what ERRATA A23 and the dated notes say -----------------------------------

def whole(value: float) -> str:
    return f"{round(value)}".replace("-", "−")


def listing(items: list[str], quote: bool = True) -> str:
    """"a, b and c", names in backticks unless told otherwise."""
    said = [f"`{i}`" if quote else i for i in items]
    return said[0] if len(said) == 1 else f"{', '.join(said[:-1])} and {said[-1]}"


def signed(value: float) -> str:
    r = round(value)
    return ("+" if r > 0 else "−" if r < 0 else "") + str(abs(r))


def facts(f: dict) -> dict:
    """The figures the entry and the notes quote, with the claims they rest on."""
    g, a, s = f["gains"], f["accept"], f["same"]
    n4 = "spec-dflash-n4"
    for run in FORCED:
        m.require(g[run, n4, "all", 0] < 0 < g[run, n4, "all", 1]
                  and g[run, n4, "padded", 0] < 0 < g[run, n4, "padded", 1]
                  and min(g[run, n4, "rest", 0], g[run, n4, "rest", 1]) > 0,
                  f"run {run}: spec-dflash-n4 no longer changes sign on the padded six alone")
        m.require(0 < f["alone"][run, n4, "rest"] < f["alone"][run, n4, "padded"],
                  f"run {run}: forcing one group alone no longer turns spec-dflash-n4 positive")
        for arm in ARMS:
            free, full = g[run, arm, "all", 0], g[run, arm, "all", 1]
            m.require(full > free and f["alone"][run, arm, "rest"] - free < 0.5 * (full - free)
                      < f["alone"][run, arm, "padded"] - free,
                      f"run {run} {arm}: most of the shift no longer comes from the padded six")
    widest = max(abs(g[run, arm, "rest", 1] - g[run, arm, "rest", 0]) for run in FORCED for arm in ARMS)
    m.require(all(a[arm, "padded", 1] > a[arm, "padded", 0] for arm in ARMS),
              "forcing no longer raises acceptance on the padded six")
    m.require(all(f["code"][run, arm, 1] < f["code"][run, arm, 0] for run in FORCED for arm in ARMS),
              "forcing code_small on in words no longer lowers every gain")
    others = [r for r in f["first"] if r["arm"] != "baseline"]
    level = [r for r in others if abs(r["step"]) < 1]
    faster = [r for r in others if r["step"] >= 1]
    slower = [r for r in others if r["step"] <= -1]
    cool = [r["temp"] for r in f["first"] if r["arm"] == "baseline"]
    m.require(len(cool) == 1 and min(r["temp"] for r in others) - cool[0] >= 20,
              "the baseline's first repeat is no longer the only one to start cool")
    m.require(min(s["early"].values()) > 0.5,
              "most thinking-off replies no longer stop before the cap")
    moves = [v["off"] - v["on"] for v in s["each"].values()]
    m.require(min(moves) < 0 < max(moves),
              "the draft model's acceptance no longer moves two ways on its full-length prompts")
    # Of the other four, all but code_small ran to the cap left to stop, so for
    # spec-dflash-n4 forcing them changes code_small's reply alone.
    done = [p for p in f["prompts"] if p["tag"] in f["rest"] and p["tag"] != "code_small"]
    m.require(all(p[a]["tokens"] == CAP for p in done for a in ("baseline", n4)),
              "forcing the other four no longer changes code_small's reply alone")
    code = next(p for p in f["prompts"] if p["tag"] == "code_small")
    m.require(code["baseline"]["tokens"] == code[n4]["tokens"],
              "code_small no longer ends at one length with and without spec-dflash-n4")
    m.require(whole(s["cd"]["spec-draft-n8", "five", "off"]["accepted"])
              == whole(s["cd"]["spec-draft-n8", "all", "on"]["accepted"]),
              "the audit README's two acceptance figures no longer round alike")
    m.require(min(share for r in f["shares"] for share in r["early"]) > 0.5,
              "most replies behind the thinking-off shares no longer stop before the cap")
    m.require(s["l_early"] > 0.5 and max(s["zh"]) < CAP,
              "run L's thinking-off replies no longer mostly stop before the cap")
    l_moves = [v["off"] - v["on"] for v in s["l_each"].values()]
    m.require(min(l_moves) < 0 < max(l_moves),
              "DFlash's acceptance no longer moves two ways on run L's full-length prompts")
    m.require(all(v["on"] < v["off"] for v in s["ngram"].values()),
              "ngram-mod no longer costs more with thinking on")
    r_short = [n for n in s["r_six"] if n < CAP]
    m.require(len(s["r_six"]) == 6 and len(r_short) == 2,
              "run R no longer matches on four full-length prompts and two shorter")
    taken = {(r["arm"], r["set"]): r["taken"] for r in f["shares"]}
    return {
        "r_short": r_short, "r_full": len(s["r_six"]) - len(r_short),
        "zh": " or ".join(map(str, sorted(s["zh"]))),
        "l_each": [(t, whole(v["on"]), whole(v["off"])) for t, v in s["l_each"].items()],
        "own": list(s["each"]), "rise": sum(d > 0 for d in moves), "fall": sum(d < 0 for d in moves),
        "on_own": whole(s["pooled_own"]["on"]), "off_own": whole(s["pooled_own"]["off"]),
        "six": len(f["padded"]), "early": len(f["stopped"]), "prompts": len(f["prompts"]),
        "bound": int(widest) + 1,
        "five": s["tokens"],
        "on_acc": whole(s["cd"]["spec-draft-n8", "five", "on"]["accepted"]),
        "off_acc": whole(s["cd"]["spec-draft-n8", "five", "off"]["accepted"]),
        "all_on_acc": whole(s["cd"]["spec-draft-n8", "all", "on"]["accepted"]),
        "on_slow": whole(-s["cd"]["spec-draft-n8", "five", "on"]["change"]),
        "off_slow": whole(-s["cd"]["spec-draft-n8", "five", "off"]["change"]),
        "shorter": len(s["five"]) - len(s["two"]),
        "six_alone": m.span(f["alone"][run, n4, "padded"] for run in FORCED),
        "rest_alone": m.span(f["alone"][run, n4, "rest"] for run in FORCED),
        "behind": int(max(-g[run, n4, "all", 0] for run in FORCED)) + 1,
        "cool": cool[0], "done": len(done), "code": code["baseline"]["tokens"],
        "l_all_on": whole(s["l"]["spec-dflash-n4", "all", "on"]),
        "l_five_on": whole(s["l"]["spec-dflash-n4", "five", "on"]),
        "l_five_off": whole(s["l"]["spec-dflash-n4", "five", "off"]),
        "requests": s["halves"][L_ON][1],
        "taken": [whole(taken[arm, label]) for arm in ("spec-dflash-n2", "spec-mtp-n2")
                  for label, _, _ in MIX],
        "arms": len(others), "level": len(level), "faster": len(faster),
        "faster_by": m.span(r["step"] for r in faster),
        "slower": len(slower), "slower_by": m.span(-r["step"] for r in slower),
        "temps": m.span(r["temp"] for r in others),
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
        f"ran each setting left to stop and with `ignore_eos`, which runs every reply to {CAP} "
        f"tokens. Left to stop and without speculation, {m.WORDS[x['early']]} of the {ten} "
        f"prompts had ended sooner, at {x['stops']} tokens, and on {six} of those "
        f"{m.WORDS[x['early']]} at least "
        f"{round(100 * ONLY)} per cent of what forcing added is emoji and other symbols. On "
        "`code_small` it "
        f"added more about the code. The arms with a drafter add symbols on those {six} too, "
        f"except the external drafter on `long_explain`, and over the {six} every drafter "
        "guesses them more often than the text before them. In run W2, DFlash at depth 2 had "
        f"{whole(a[n2, 'padded', 0])} per cent of its draft tokens accepted over the {six} when "
        f"left to stop and {whole(a[n2, 'padded', 1])} when forced, and over the other {four} "
        f"{whole(a[n2, 'rest', 0])} and {whole(a[n2, 'rest', 1])}.",
        "So a forced figure does not measure a longer reply of the same kind. In run W2, "
        f"for all {ten} prompts, the {six} and the other {four} in turn, DFlash at depth 2 gained "
        f"{listed('W2', n2, 1)} per cent forced and {listed('W2', n2, 0)} left to stop, and MTP "
        f"at depth 2 gained {listed('W2', mtp, 1)} forced and {listed('W2', mtp, 0)} left to "
        f"stop. In run V2 DFlash at depth 2 gained {listed('V2', n2, 1)} forced and "
        f"{listed('V2', n2, 0)} left to stop.",
        f"`{n4}` changes sign under forcing over all {ten} prompts, from "
        f"{signed(g['W2', n4, 'all', 0])} to {signed(g['W2', n4, 'all', 1])} per cent in run W2. "
        f"On the {six} it goes from {signed(g['W2', n4, 'padded', 0])} to "
        f"{signed(g['W2', n4, 'padded', 1])}; on the other {four} it is faster than no "
        f"speculation both ways, by {whole(g['W2', n4, 'rest', 0])} and "
        f"{whole(g['W2', n4, 'rest', 1])} per cent. On `code_small`, where forcing added words, "
        "every setting's gain was lower forced than left to stop; one prompt cannot say what "
        f"longer replies would do. Recombining the records so that only the {six} are forced "
        f"puts `{n4}` {x['six_alone']} per cent ahead of no speculation in the five runs, so most "
        "of the shift that A17 calls its strongest result comes from them. With only the other "
        f"{four} forced it is {x['rest_alone']} per cent ahead, but only because `code_small` "
        f"then counts {CAP} tokens instead of {x['code']} in the pooled rate. On the other "
        f"{four}, {m.WORDS[x['done']]} of which already ran to {CAP} tokens without speculation, "
        f"the gains forced and left to stop differ by less than {x['bound']} points for every "
        "setting in all five runs.",
        "A17 also says that for the arms that draft from a model the thinking-off figures "
        "understate speculation. It restricts each thinking-off run to the prompts on which every "
        "arm generated the same number of tokens. In runs D, L, M3 and V those are five prompts "
        f"that generated {lengths} tokens, not {CAP} each, and in run R six, "
        f"{m.WORDS[x['r_full']]} of which ran to {CAP} tokens and two to {x['r_short'][0]} and "
        f"{x['r_short'][1]}. The restriction also changes which prompts "
        "are compared: with thinking on, where every reply is 300 tokens, restricting run L to "
        f"the same five moves `{n4}` from +{x['l_all_on']} to +{x['l_five_on']} per cent. Those "
        "shifts mix a change of prompts with a change of length, and do not show that the "
        "thinking-off figures understate speculation.",
        "The audit README compares the external drafter's acceptance with thinking off on those "
        f"five with thinking on over all {ten}, about {x['off_acc']} per cent each, and "
        "concludes that the fall was the length, not the workload, and that the cost is smaller "
        f"with thinking off. On the same five it accepts {x['on_acc']} per cent with thinking on "
        f"and {x['off_acc']} with it off, and is {x['on_slow']} and {x['off_slow']} per cent "
        f"slower. Neither conclusion follows. On {m.WORDS[x['shorter']]} of the five the replies "
        "are still shorter with thinking off, so length and thinking stay mixed there. The "
        f"drafter itself ran to {CAP} tokens both ways on {m.WORDS[len(x['own'])]} of the {ten} "
        f"prompts, {listing(x['own'])}. On those it accepts {x['on_own']} per cent with "
        f"thinking on and {x['off_own']} with it off, but acceptance rises on "
        f"{m.WORDS[x['rise']]} and falls on {m.WORDS[x['fall']]}, and {m.WORDS[len(x['own'])]} "
        "prompts that move both ways do not establish D3b's reading that reasoning traces are "
        "easier for the drafter.",
        "It also says the workload takes two thirds of the advantage away on both prompt sets. "
        "With thinking off and replies left to stop, DFlash's gain at depth 2 is "
        f"{x['taken'][0]} per cent below its thinking-on figure on the {ten} prompts of v1 and "
        f"{x['taken'][1]} below it on the twenty others, and MTP's {x['taken'][2]} and "
        f"{x['taken'][3]}. Most of those replies stop early, so these runs do not say how much "
        "thinking itself takes.",
        f"Under run L's table it said thinking was suppressed on {x['requests']} of "
        f"{x['requests']} requests in the left half and on 0 of {x['requests']} in the right. It "
        "is the other way round, and the sentence is corrected.",
        "It says three other arms show no such first-repeat step, because only the first arm of "
        f"the first repeat starts on an idle, cool card. Of run C's {x['arms']} arms besides "
        f"the baseline, {m.WORDS[x['level']]} have a first repeat within 1 per cent of the other "
        f"four, {m.WORDS[x['faster']]} are {x['faster_by']} per cent faster in it and "
        f"{m.WORDS[x['slower']]} is {x['slower_by']} per cent slower. Only the baseline's first "
        f"repeat started on a cool card, at {x['cool']} °C; the others started at {x['temps']} °C, "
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
    (t0, on0, off0), *more = x["l_each"]
    rest = listing([f"{on} and {off} on `{t}`" for t, on, off in more], quote=False)
    same = (f"On the same five the drafter accepts {x['on_acc']} per cent with thinking on and "
            f"{x['off_acc']} with it off, and is {x['on_slow']} and {x['off_slow']} per cent "
            "slower.")
    return {
        "ERRATA.md": [
            f"{NOTE}With thinking off, the prompts on which every arm generated the same number "
            f"of tokens did not all run to {CAP}: runs D, L, M3 and V share five that generated "
            f"{lengths} tokens, and run R has six, {m.WORDS[x['r_full']]} that ran to {CAP} and "
            f"two that ran to {x['r_short'][0]} and {x['r_short'][1]}. The text above and below "
            f"that says each ran to {CAP} is wrong. Restricting to them changes which prompts are "
            f"compared: with thinking on it moves run L's `{n4}` from +{x['l_all_on']} to "
            f"+{x['l_five_on']} per cent. The shifts above do not show that the thinking-off "
            "figures understate speculation, nor that the confound is large or one-directional, "
            f"though the text below says it is both {here}.",
            f"{NOTE}On {six} of the {m.WORDS[x['early']]} prompts that stopped early without "
            f"speculation, what forcing added is emoji and other symbols only. In run V2 `{n4}` goes from "
            f"{signed(g['V2', n4, 'padded', 0])} per cent free-running to "
            f"{signed(g['V2', n4, 'padded', 1])} capped on those {six}; on the other {four} it is "
            f"ahead of no speculation both ways, by {whole(g['V2', n4, 'rest', 0])} and "
            f"{whole(g['V2', n4, 'rest', 1])} per cent {here}.",
            f"{NOTE}Most of the hard cap's shift comes from the {six} prompts it extends with "
            f"symbols. On the other {four}, {m.WORDS[x['done']]} of which already ran to {CAP} "
            "tokens without speculation, the gains free-running and capped differ by less than "
            f"{x['bound']} points for every setting in all five runs, and `{n4}` does not change "
            "sign. On the fourth, `code_small`, where forcing added words, every setting did "
            f"worse capped than free-running {here}.",
            f"{NOTE}With thinking off most replies stopped before {CAP} tokens and with it on "
            "none did, so over the ten prompts these runs do not separate thinking from reply "
            "length for the draft model, here or in the draft-model bullet below. On the "
            f"{m.WORDS[len(x['own'])]} prompts it ran to {CAP} tokens on both ways, its acceptance "
            f"rises on {m.WORDS[x['rise']]} and falls on {m.WORDS[x['fall']]} {here}.",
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
            f"{NOTE}A cool card does not explain the first-repeat steps in other arms. Of the "
            f"{x['arms']} arms besides the baseline, {m.WORDS[x['level']]} have a first repeat "
            f"within 1 per cent of the other four, {m.WORDS[x['faster']]} are "
            f"{x['faster_by']} per cent faster in it and {m.WORDS[x['slower']]} is "
            f"{x['slower_by']} per cent slower. Only the baseline's first repeat started on a cool "
            f"card, at {x['cool']} °C; the others started at {x['temps']} °C {up}.",
            f"{NOTE}With thinking off the five prompts generated {lengths} tokens, not {CAP} each. "
            "Restricting to them also changes which prompts are compared: keeping only those five "
            f"in the thinking-on half, where every reply is {CAP} tokens, moves `{n4}` from "
            f"+{x['l_all_on']} to +{x['l_five_on']} per cent. On the same five it gains "
            f"{x['l_five_on']} per cent with "
            f"thinking on and {x['l_five_off']} with it off {up}.",
            f"{NOTE}This sentence had the two halves the wrong way round {up}.",
            f"{NOTE}Not two thirds throughout. With thinking off and replies left to stop, "
            f"DFlash's gain at depth 2 is {x['taken'][0]} per cent below its thinking-on figure on "
            f"the ten prompts of v1 and {x['taken'][1]} below it on the twenty others, and MTP's "
            f"{x['taken'][2]} and {x['taken'][3]}. Most of those replies stop early, so these runs "
            f"do not say how much thinking itself takes {up}.",
            f"{NOTE}The row on thinking-off comparisons says no archived run used "
            "`BENCH_IGNORE_EOS`. Runs V and V2 did, and V3, W and W2 sent `ignore_eos` on their "
            f"capped arms through `BENCH_HARDCAP_SUFFIX`. On {six} prompts of ten what forcing "
            "added without speculation is symbols only, so none of these runs, including V in the "
            "Files table below, measures longer replies of the same kind. The shifts the row "
            f"quotes also change which prompts are compared {up}.",
            f"{NOTE}The five prompts generated {lengths} tokens, not {CAP} each, and the "
            f"length-matched column is compared with all ten prompts with thinking on. {same} "
            "Forcing the cap does not settle it: once a reply has ended, what it adds is mostly "
            "symbols. The next paragraph's reading of which workload suits the draft model is "
            f"not established either {up}.",
            f"{NOTE}That the thinking-on workload favours speculation is not established. These "
            "runs do not separate thinking from reply length for the drafting models, and "
            f"`ngram-mod` cost more with thinking on {up}.",
            f"{NOTE}Most thinking-off replies in run L stopped before {CAP} tokens, `zh_hant` after "
            f"{x['zh']}, so the table and the fall in gain above compare replies of different "
            f"lengths. On the {m.WORDS[len(x['l_each'])]} prompts where `spec-dflash-n2` ran to "
            f"{CAP} tokens both ways, it accepted {on0} per cent of its draft tokens with thinking "
            f"on and {off0} with it off on `{t0}`, {rest}. "
            f"{m.WORDS[len(x['l_each'])].capitalize()} prompts that move both ways do not "
            f"establish the reading above, that thinking text is the more predictable {up}.",
            f"{NOTE}The halving with thinking off compares replies of different lengths, so it does "
            f"not show how much of the win belongs to the workload {up}.",
        ],
        "PULL_REQUEST.md": [
            f"{NOTE}On {six} of the ten prompts what forcing added without speculation is emoji and "
            f"other symbols only, and most of the shift above comes from them. On the other {four}, "
            f"{m.WORDS[x['done']]} of which already ran to {CAP} tokens without speculation, the "
            f"gains free-running and capped differ by less than {x['bound']} points for every "
            "setting. On the fourth, `code_small`, where forcing added words, every setting did "
            "worse capped (ERRATA A23).",
        ],
        "RETEST_TODO.md": [
            f"{NOTE}Neither the matched prompts nor the forced cap in rows P1-3 and P4-3 isolates "
            "length: the matched prompts are a different set, and what forcing added without "
            f"speculation to {six} prompts of ten is symbols only ([A23](ERRATA.md{ANCHOR})).",
            f"{NOTE}Forcing `ignore_eos` mostly adds runs of symbols once a reply has ended, so "
            "it does not give longer replies of the same kind. A length-matched comparison needs prompts "
            f"that run long on their own ([A23](ERRATA.md{ANCHOR})).",
        ],
        "CHANGELOG.md": [
            f"Added 2027-01-01. Runs V, V2, V3, W and W2 ran each setting left to stop and forced "
            f"to {CAP} tokens, and on {six} prompts of ten what forcing added without speculation "
            "is emoji and other symbols only. "
            f"Most of what forcing changes in the gains comes from them; on the other {four} prompts, "
            f"{m.WORDS[x['done']]} of which already ran to {CAP} tokens without speculation, the "
            f"gains forced and left to stop differ by less than {x['bound']} points for every "
            "setting, though on the fourth, `code_small`, where forcing added words, every "
            "setting did worse forced. The same check corrects the length-matched reading of runs D and L, the two "
            "thirds of the advantage, which half of run L had thinking off and the reading of run "
            "C's first repeats. `run_matrix.sh` now quotes its server arguments; without the "
            "quotes it could not run. ERRATA A23 sets these out and "
            "`analysis/forced_length.py --check` derives the figures.",
            f"{NOTE}That the sign differs between a forced cap and natural stopping does not make "
            f"it a length artefact. On {six} prompts of ten what forcing added without speculation "
            "is symbols only (ERRATA A23).",
            f"{NOTE}What forcing added without speculation to {six} prompts of ten is symbols only, "
            "so run V does not measure longer replies of the same kind (ERRATA A23).",
            f"{NOTE}The length-matched prompts behind row L ran to {lengths} tokens and are a "
            "different set from the ten, so that figure mixes a change of prompts with a change of "
            "length (ERRATA A23).",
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
