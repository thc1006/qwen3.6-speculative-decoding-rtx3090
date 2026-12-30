#!/usr/bin/env python3
"""The figures ERRATA A20 states, from the request records and the placement record.

    python3 analysis/placement_effects.py           # print them
    python3 analysis/placement_effects.py --check   # exit 1 if ERRATA.md differs

The sizes are read from docs/readme/placement.json, which
analysis/placement_from_logs.py writes from the server logs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_from_logs  # noqa: E402
import readme_frontpage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = "v4_audit_2026_08_25/data"
Y = "v5_pinning_2026_09_26/data/matrix_Y_pinning_20260926_131110"
# The MTP head quantised to Q4_K_M needed less memory than the Q8_0 one.
Q4_HEAD = ("matrix_M4_q4km_", "matrix_Q_q4km_")
# Runs before J that pinned -ngl 999 and recorded token ids.
PINNED_BEFORE_J = ("C_master_matrix_think_on", "E_past_threshold", "H_pmin_sweep")


def require(ok: bool, message: str) -> None:
    placement_from_logs.require(ok, message)


def runs_of(root: Path, held: dict) -> list[tuple[str, dict]]:
    return [(run, readme_frontpage.manifest(root / DATA / run)) for run in sorted(held)]


def pct_whole(value: float) -> str:
    return ("−" if value < 0 else "+") + f"{abs(value):.0f} %"


def sizes_by_margin(root: Path, held: dict) -> dict:
    """(margin, requests in flight, arm) to the host share every such run kept,
    over the runs that let --fit place the model. The MTP head quantised to
    Q4_K_M is left out: it needed less."""
    whole = max(v for arms in held.values() for v in arms.values())
    out: dict[tuple, set] = {}
    for run, m in runs_of(root, held):
        if run.startswith(PINNED):
            continue
        key = (m.get("fit_target") or "1024", m.get("concurrency") or 1)
        for arm, size in held[run].items():
            name = arm.removesuffix("-cap").replace("spec-draft-n1", "spec-draft-n8")
            if name.startswith("spec-mtp") and run.startswith(Q4_HEAD):
                continue
            out.setdefault((str(key[0]), key[1], name), set()).add(round(whole - size))
    require(all(len(v) == 1 for v in out.values()),
            f"runs at one margin differ: {[k for k, v in out.items() if len(v) > 1]}")
    return {k: v.pop() for k, v in out.items()}


def listing(root: Path, held: dict) -> list[str]:
    """The lines of A20 that say how much of the target each arm kept."""
    at = sizes_by_margin(root, held)

    def mib(margin: str, requests: int, arm: str) -> str:
        return f"{at[margin, requests, arm]:,}"

    require(at["1024", 1, "baseline"] == at["1024", 1, "spec-draft-n8"] == at["2048", 1, "baseline"] == 0,
            "a run at a small margin moved weights without speculation")
    return [
        "- 1,024 MiB margin (J): none without speculation or with the external draft "
        f"model, {mib('1024', 1, 'spec-dflash-n4')} with DFlash at depth 4, "
        f"{mib('1024', 1, 'spec-dflash-n8')} at 8 and {mib('1024', 1, 'spec-dflash-n16')} at 16.",
        "- 2,048 (K and L): none without speculation, "
        f"{mib('2048', 1, 'spec-draft-n8')} with the external draft model, "
        f"{mib('2048', 1, 'spec-dflash-n2')} with DFlash at depth 2 and "
        f"{mib('2048', 1, 'spec-dflash-n4')} at depth 4. At eight requests (K): "
        f"{mib('2048', 8, 'baseline')} without speculation and "
        f"{mib('2048', 8, 'spec-dflash-n4')} with DFlash.",
        f"- 3,072 (M to W2): {mib('3072', 1, 'baseline')} without speculation, "
        f"{mib('3072', 1, 'spec-draft-n8')} with the external draft model, "
        f"{mib('3072', 1, 'spec-dflash-n2')} with DFlash at depth 2 and "
        f"{mib('3072', 1, 'spec-dflash-n4')} at depth 4, "
        f"{mib('3072', 1, 'spec-mtp-n2')} with MTP at depth 2. At eight requests (M2): "
        f"{mib('3072', 8, 'baseline')} without speculation and "
        f"{mib('3072', 8, 'spec-mtp-n2')} with MTP.",
    ]


def baselines(root: Path, held: dict) -> dict:
    """The arm-runs without speculation on O2's ten prompts, grouped by output."""
    prompts = {(r["tag"], r["usage"]["prompt_tokens"])
               for rec in readme_frontpage.arms(root / DATA / readme_frontpage.O2, ("baseline",))["baseline"].values()
               for r in rec["rows"]}
    groups: dict[tuple, list[tuple[str, float]]] = {}
    for run, m in runs_of(root, held):
        if (m.get("concurrency") or 1) != 1 or "baseline" not in held[run]:
            continue
        for rec in readme_frontpage.arms(root / DATA / run, ("baseline",))["baseline"].values():
            rows = rec["rows"]
            if ({(r["tag"], r["usage"]["prompt_tokens"]) for r in rows} != prompts
                    or any(r["thinking_suppressed"] for r in rows)):
                continue
            out = tuple(sorted((r["tag"], tuple(r["tokens"])) for r in rows))
            groups.setdefault(out, []).append((run, held[run]["baseline"]))
    require(len(groups) == 2, f"{len(groups)} sets of output without speculation, not two")
    whole = max(v for arms in held.values() for v in arms.values())
    by_place = {}
    for out, members in groups.items():
        sizes = {size for _, size in members}
        require(len(sizes) == 1, f"one set of output, two placements: {sorted(sizes)}")
        by_place["whole" if sizes == {whole} else "moved"] = (dict(out), members)
    require(set(by_place) == {"whole", "moved"}, "the two sets do not split by placement")
    on_gpu, moved = by_place["whole"], by_place["moved"]
    return {"whole_arm_runs": len(on_gpu[1]), "moved_arm_runs": len(moved[1]),
            "moved_runs": len({run for run, _ in moved[1]}), "prompts": len(on_gpu[0]),
            "differ": sum(on_gpu[0][t] != moved[0][t] for t in on_gpu[0]),
            "whole_names": sorted({run.split("_")[1] for run, _ in on_gpu[1]}),
            "sets": [on_gpu[0], moved[0]]}


def run_y(root: Path, base: dict) -> dict:
    """Run Y's arm without speculation: its memory and its output."""
    y = root / Y
    outputs = {tuple(sorted((r["tag"], tuple(r["tokens"])) for r in rec["rows"]))
               for rec in readme_frontpage.arms(y, ("baseline",))["baseline"].values()}
    require(len(outputs) == 1, "run Y's repeats differ")
    third = dict(outputs.pop())
    require(third != base["sets"][0] and third != base["sets"][1],
            "run Y's output is one of the two sets")
    less = (readme_frontpage.footprint(root / DATA / readme_frontpage.O2, "baseline")
            - readme_frontpage.footprint(y, "baseline"))
    require(less > 0, "run Y held no less GPU memory than O2")
    return {"less_mib": round(less)}


def copying_arms(record: dict) -> dict:
    """Arm-runs with part of the target in host memory and drafted steps with a
    micro-batch of 32 tokens or more, for which the weights were copied to the
    GPU: [such steps, all drafted steps, the largest micro-batch]."""
    held = record["runs"]
    whole = max(v for arms in held.values() for v in arms.values())
    return {(run, arm): v for run, arms in record["steps"].items()
            for arm, v in arms.items() if v[0] and held[run][arm] < whole}


def concurrent_runs(root: Path, held: dict) -> list[tuple[str, int]]:
    """The runs with several requests in flight."""
    return [(run, m["concurrency"]) for run, m in runs_of(root, held)
            if (m.get("concurrency") or 1) > 1]


def same_placement(root: Path, held: dict, copying: dict) -> dict:
    """Speculative arm-runs that placed the target exactly like the baseline
    beside them, and copied none of it to the GPU: how many requests differ from
    the baseline."""
    out = {"external draft": [0, 0], "n-gram": [0, 0]}
    for run, m in runs_of(root, held):
        if (m.get("concurrency") or 1) != 1:
            continue
        records = readme_frontpage.arms(root / DATA / run)
        if "baseline" not in records:
            continue
        for arm, recs in records.items():
            kind = "n-gram" if arm.startswith("ngram") else "external draft" if arm.startswith("spec-draft") else None
            if (kind is None or arm.endswith("-cap") or held[run][arm] != held[run]["baseline"]
                    or (run, arm) in copying):
                continue
            for k, rec in recs.items():
                base = {r["tag"]: tuple(r["tokens"]) for r in records["baseline"][k]["rows"]}
                for r in rec["rows"]:
                    if r["thinking_suppressed"]:
                        continue
                    out[kind][0] += tuple(r["tokens"]) != base[r["tag"]]
                    out[kind][1] += 1
    return out


def rollback(root: Path) -> dict:
    """The target's recurrent-state buffer at one request, by draft depth."""
    record = json.loads((root / placement_from_logs.RECORD).read_text(encoding="utf-8"))
    out: dict[str, set] = {}
    for run, m in runs_of(root, record["runs"]):
        if (m.get("concurrency") or 1) != 1:
            continue
        for arm, size in record["rollback"][run].items():
            depth = "none" if arm.startswith(("baseline", "ngram")) else arm.split("-n")[-1].split("-")[0]
            if arm.startswith(("spec-draft",)):
                continue
            out.setdefault(depth, set()).add(size)
    require(all(len(v) == 1 for v in out.values()), f"rollback differs within a depth: {out}")
    return {k: round(v.pop()) for k, v in out.items()}


# Runs that pinned -ngl 999 from run J on; every other one let --fit place the model.
PINNED = ("matrix_I2_", "matrix_N_")


def kind(arm: str) -> str:
    if arm.startswith(("baseline", "ngram")):
        return "baseline" if arm.startswith("baseline") else "n-gram"
    return "external" if arm.startswith("spec-draft") else "DFlash" if "dflash" in arm else "MTP"


def premises(root: Path, record: dict) -> None:
    """The statements A20 makes about every run, or none of them."""
    copied(record)
    held, rs = record["runs"], record["rollback"]
    whole = max(v for arms in held.values() for v in arms.values())
    for run, m in runs_of(root, held):
        pinned = "999" in m.get("common_args", [])
        require(pinned == run.startswith(PINNED), f"{run}: -ngl 999 is {pinned}")
        base = held[run]["baseline"]
        require(base == whole or not pinned, f"{run}: a pinned run moved weights")
        for arm, size in held[run].items():
            same = run.startswith(("matrix_I2_", "matrix_J2_"))
            if kind(arm) == "n-gram":
                require(size == base, f"{run} {arm}: an n-gram arm was placed unlike its baseline")
            elif kind(arm) == "external" and same:
                require(size == base, f"{run} {arm}: placed unlike its baseline")
            elif kind(arm) != "baseline":
                require(size < base, f"{run} {arm}: did not keep more in host memory")
            if kind(arm) == "external":
                require(rs[run][arm] == rs[run]["baseline"], f"{run} {arm}: its rollback buffer grew")
        for arm, size in held[run].items():
            require(size == whole or record["prompts"][run][arm] >= placement_from_logs.COPIED,
                    f"{run} {arm}: no prompt was read in a long micro-batch")
        estimates = record["estimate"].get(run, {})
        require(sorted(estimates) == sorted(held[run]), f"{run}: an arm has no estimate")
        free, context = estimates["baseline"]
        for arm, (f, c) in estimates.items():
            grown = rs[run][arm] - rs[run]["baseline"]
            require(abs((free - f) - grown) <= 3 and abs((c - context) - grown) <= 3,
                    f"{run} {arm}: the estimate does not count the rollback growth twice")
        drafted = record["steps"].get(run, {})
        require(sorted(drafted) == sorted(a for a in held[run] if kind(a) != "baseline"),
                f"{run}: the drafted steps do not match the arms")
        for method in ("DFlash", "MTP"):
            moved: dict[int, float] = {}
            for arm, size in held[run].items():
                if kind(arm) == method:
                    moved[int(arm.removesuffix("-cap").rsplit("-n", 1)[1])] = size
            on_gpu = [moved[depth] for depth in sorted(moved)]
            require(all(a > b for a, b in zip(on_gpu, on_gpu[1:])),
                    f"{run}: a deeper {method} draft did not move more of the target")


def depth_sweeps(held: dict) -> list[str]:
    """The runs that drafted with one method at three depths or more."""
    out = set()
    for run, arms in held.items():
        for method in ("DFlash", "MTP"):
            if len({a for a in arms if kind(a) == method and not a.endswith("-cap")}) >= 3:
                out.add(run.split("_")[1])
    return sorted(out)


def copied(record: dict) -> None:
    """A20 names the arms whose long micro-batches copied weights to the GPU."""
    keys = {(run.split("_")[1], arm) for run, arm in copying_arms(record)}
    require(keys == {("O", "ngram-mod-n24"), ("O2", "ngram-mod-n24"), ("O3", "ngram-mod-n24"),
                     ("K", "spec-dflash-n4")}, f"the arms that copied weights are {sorted(keys)}")


def same_at_four(held: dict) -> None:
    """A20 says four requests moved what one did."""
    for four, one in (("matrix_I2_conc4_", "matrix_I2_conc1_"), ("matrix_K_conc4_", "matrix_K1_"),
                      ("matrix_M2_conc4_", "matrix_M1_")):
        a, b = (next(held[r] for r in held if r.startswith(p)) for p in (four, one))
        require(all(a[arm] == b[arm] for arm in a), f"{four} and {one} differ in placement")


def margins(root: Path, held: dict) -> str:
    """A20 names the free-memory margin of each run that let --fit place the model."""
    at: dict[str, set] = {}
    for run, m in runs_of(root, held):
        if not run.startswith(PINNED):
            at.setdefault(str(m.get("fit_target") or "1024"), set()).add(run.split("_")[1])
    require(at.get("1024") == {"J2"} and at.get("2048") == {"K1", "K", "L"}
            and set(at) == {"1024", "2048", "3072"}
            and str(readme_frontpage.manifest(root / Y)["fit_target"]) == "3072",
            f"the margins are not as A20 says: {at}")
    return "1,024 MiB (J), 2,048 MiB (K and L) or 3,072 MiB (M to W2, and run Y)"


def statements(root: Path = ROOT) -> list[str]:
    """Every figure A20 states, as it must read there."""
    held = placement_from_logs.recorded(root)
    record = json.loads((root / placement_from_logs.RECORD).read_text(encoding="utf-8"))
    premises(root, record)
    same_at_four(held)
    whole = max(v for arms in held.values() for v in arms.values())

    def host(prefix: str, arm: str) -> int:
        sizes = {round(whole - held[r][arm]) for r in held if r.startswith(prefix) and arm in held[r]}
        require(len(sizes) == 1, f"{prefix} {arm}: {sorted(sizes)}")
        return sizes.pop()

    base = baselines(root, held)
    require(base["whole_names"] == ["I2", "J2", "K1", "L", "N"],
            f"the runs with the whole target on the GPU are {base['whole_names']}")
    for name in PINNED_BEFORE_J:
        run = root / DATA / name
        require("999" in readme_frontpage.manifest(run)["common_args"],
                f"{name} did not pin -ngl 999")
        require(readme_frontpage.texts_by_tag(run, "baseline") == base["sets"][0],
                f"{name} did not give the output of the whole-target runs")
    y = run_y(root, base)

    copying = copying_arms(record)
    steps = {(run.split("_")[1], arm): v for (run, arm), v in copying.items()}
    o, o2 = steps["O", "ngram-mod-n24"], steps["O2", "ngram-mod-n24"]
    require(steps["O3", "ngram-mod-n24"] == o2, "O2 and O3 drafted differently")
    dflash8 = steps["K", "spec-dflash-n4"]
    require(next(run for run, arm in copying if arm == "spec-dflash-n4").startswith("matrix_K_conc8_"),
            "DFlash copied weights in a run other than K at eight requests")
    mtp8 = next(v["spec-mtp-n2"] for run, v in record["steps"].items() if run.startswith("matrix_M2_conc8_"))

    repeats = {(run, arm): readme_frontpage.repeats_differ(root / DATA / run, arm)
               for run, _ in concurrent_runs(root, held) for arm in held[run]}
    require(all(repeats.values()), "an arm repeated its text with several requests in flight")
    plain = [n for (_, arm), n in repeats.items() if arm == "baseline"]

    same = same_placement(root, held, copying)
    require(same["external draft"][0] == same["external draft"][1],
            "an external draft arm placed like its baseline now matches it")

    rs = rollback(root)
    j4 = host("matrix_J2_", "spec-dflash-n4")
    q4, q8 = ({d: {round(whole - held[r][f"spec-mtp-n{d}"]) for r in held if r.startswith(prefix)}
               for d in (2, 4)} for prefix in (Q4_HEAD, ("matrix_Q_q8_",)))
    require(all(len(v) == 1 for v in (*q4.values(), *q8.values())), "the MTP heads' runs differ")
    q4, q8 = ({d: v.pop() for d, v in head.items()} for head in (q4, q8))
    require(q8[2] - q4[2] == q8[4] - q4[4] > 0, "the Q4_K_M head's lead on the GPU differs by depth")
    require(depth_sweeps(held) == ["J2", "K1", "L", "M1"],
            f"the depth sweeps are {depth_sweeps(held)}")
    mtp, dflash = host("matrix_O2_", "spec-mtp-n2"), host("matrix_O2_", "spec-dflash-n2")
    external = host("matrix_T_", "spec-draft-n8") - host("matrix_T_", "baseline")
    t_dflash = host("matrix_T_", "spec-dflash-n2")
    require(t_dflash == host("matrix_T3_", "spec-dflash-n2"), "T and T3 differ in placement")

    mod = {}
    for name in ("C_master_matrix_think_on", readme_frontpage.O2):
        run = root / DATA / name
        mod[name] = (readme_frontpage.manifest(run)["arms"]["ngram-mod-n24"],
                     readme_frontpage.decode_change(readme_frontpage.arms(run, ("baseline", "ngram-mod-n24")),
                                                    "ngram-mod-n24"))
    (c_flags, c_change), (o2_flags, o2_change) = mod.values()
    require(c_flags == o2_flags, "run C did not use O2's n-gram mod settings")
    loss = readme_frontpage.throughput_change(root / DATA / "matrix_I2_conc1_20260826_014750", "spec-draft-n8", 1)
    return listing(root, held) + [
        margins(root, held),
        f"in MiB of the {round(whole):,} that all 41 layers take on the GPU",
        "No run from J on holds the placement fixed for DFlash or MTP",
        "every arm with part of the target in host memory copied experts while reading its prompts",
        f"the MTP arms kept {q4[2]:,} at depth 2 and {q4[4]:,} at depth 4, against "
        f"{q8[2]:,} and {q8[4]:,} with the Q8_0 head",
        "The depth sweeps of J, K, L and M1 moved more of the target at each deeper draft",
        f"{rs['none']:,} MiB without speculation, {rs['2']:,} MiB at draft depth 2 and {rs['4']:,} MiB at depth 4",
        f"steps of up to {o2[2]} tokens ({o2[0]} of its {o2[1]} drafted steps in O2 and as many in O3, "
        f"{o[0]} of {o[1]} in O)",
        f"({dflash8[0]} of {dflash8[1]} drafted steps, up to {dflash8[2]})",
        f"(J, K1, L, I2 and N: {base['whole_arm_runs']} arm-runs)",
        f"({base['moved_runs']} runs, {base['moved_arm_runs']} arm-runs)",
        f"differ on {base['differ']} of the {base['prompts']} prompts",
        "C, E and H, which pinned `-ngl 999` too, gave the first set",
        f"held {y['less_mib']:,} MiB less GPU memory than O2's",
        f"without speculation, {min(plain)} to {max(plain)} of the {base['prompts']} prompts differ",
        f"DFlash arm had {j4:,} MiB of the target in host memory and its baseline none",
        f"MTP had {mtp - dflash:,} MiB more of the target in host memory than DFlash",
        f"at depths 2 and 4 the Q4_K_M arm had {q8[2] - q4[2]:,} MiB more of the target on the GPU",
        f"MTP's micro-batches with drafted or generated tokens held at most {mtp8[2]}",
        f"at {pct_whole(c_change)}, against {pct_whole(o2_change)} in O2",
        f"on all {same['external draft'][0]} requests",
        f"the other n-gram arms on {same['n-gram'][0]} of {same['n-gram'][1]}",
        f"had {external:,} MiB less of the target in host memory",
        f"in both the DFlash arm had {t_dflash:,} MiB of the target computed by the CPU",
        f"run I2 shows at {pct_whole(loss)} with the whole target on the GPU",
    ]


def check(text: str, root: Path = ROOT) -> list[str]:
    """The statements ERRATA A20 does not carry."""
    entry = text.split("### A20.", 1)
    if len(entry) != 2:
        return ["ERRATA.md has no A20"]
    flat = " ".join(entry[1].split("\n## ", 1)[0].split())
    return [s for s in statements(root) if " ".join(s.split()) not in flat]


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if args == []:
        print("\n".join(statements()))
    elif args == ["--check"]:
        missing = check((ROOT / "ERRATA.md").read_text(encoding="utf-8"))
        if missing:
            sys.exit("ERRATA A20 differs:\n" + "\n".join(missing))
        print("ERRATA A20 matches the records")
    else:
        sys.exit("usage: analysis/placement_effects.py [--check]")


if __name__ == "__main__":
    main()
