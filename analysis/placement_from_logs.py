#!/usr/bin/env python3
"""Where the target model sat in each arm, from the server logs.

llama.cpp's `--fit` moves expert tensors of the target to host memory when the
memory margin cannot be met, and the CPU computes them unless a micro-batch holds
at least 32 tokens. Every log still says `offloaded 41/41 layers to GPU`; the size
of the target's CUDA buffer shows where the weights are. The logs are release
assets, not files in this tree, so this records what they say.

    python3 analysis/placement_from_logs.py --logs raw_logs*.tar.zst --write
    python3 analysis/placement_from_logs.py --logs raw_logs*.tar.zst --check

--logs takes the raw_logs archives of release v4.2, read as streams through
zstd, or one directory they were unpacked into. Each log is read only
if its SHA-256 is the one EVIDENCE_MANIFEST.sha256 holds for it. The record
covers every run directory v4_audit_2026_08_25/data/matrix_*.
analysis/readme_frontpage.py and analysis/placement_effects.py read it. It also
records the drafter's own draft counts, which the front page shows beside the
server's.

Decode calls and drafter counts cover the measured requests only. Before them
the runner sends one warm-up request for each request it runs at once, and waits
for those; the arm-run records hold none of them.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = "docs/readme/placement.json"
V4 = "v4_audit_2026_08_25"
# The target has 41 layers; the drafters load 9, 25 or 42.
TARGET = re.compile(r"load_tensors: offloaded 41/41 layers to GPU")
BUFFER = re.compile(r"load_tensors:\s+CUDA0 model buffer size =\s+([\d.]+) MiB")
BUILD = re.compile(r"common_params_print_info: build (\d+ \([0-9a-f]+\))")
ROLLBACK = re.compile(r"llama_memory_recurrent:\s+CUDA0 RS buffer size =\s+([\d.]+) MiB")
# `total = free + (self = model + context + compute) + ...`, printed by the fitter.
ESTIMATE = re.compile(r"CUDA0 \([^)]*\)\s+\|\s+\d+\s+=\s+(\d+)\s+\+\s+\(\s*\d+\s+=\s+(\d+)\s+\+\s+(\d+)\s+\+")
UNMEASURED = "failed to measure the memory of the extra model, fitting without it"
# Before each decode call every generating slot prints one line, a draft or a
# single token. A slot starting a prompt prints the prompt's size once, and
# before each call that takes more of it, how many of its tokens are decoded.
DECODE = re.compile(r"srv +decode: n_batch \(effective\)")
DRAFTED = re.compile(r"id +(\d+) \| task \d+ \| generate_draft: .*#draft=(\d+)")
SINGLE = re.compile(r"id +(\d+) \| task \d+ \| slot decode token")
PROMPT = re.compile(r"id +(\d+) \| task (\d+) \| new prompt, .*task\.n_tokens = (\d+)")
CACHED = re.compile(r"id +(\d+) \| task (\d+) \| cached n_tokens = (\d+)")
N_RS = re.compile(r"llama_context: n_rs_seq\s+=\s+(\d+)")
UNIFIED = re.compile(r"llama_context: kv_unified\s+=\s+(true|false)")
# The drafter's running totals since the server started, printed after each request.
STATS = re.compile(r"statistics\s+[a-z0-9-]+: #calls\(b,g,a\) =\s*\d+\s+\d+\s+\d+, "
                   r"#gen drafts =\s*\d+, #acc drafts =\s*\d+, "
                   r"#gen tokens =\s*(\d+), #acc tokens =\s*(\d+),")
UBATCH = 512
# llama.cpp copies weights held in host memory to the GPU for a micro-batch of
# this many tokens or more (GGML_OP_OFFLOAD_MIN_BATCH).
COPIED = 32


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def attested(root: Path) -> dict[str, str]:
    """Log path, as the manifest names it, to its SHA-256."""
    out = {}
    for line in (root / V4 / "EVIDENCE_MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def runs_in(root: Path) -> list[str]:
    """Every run directory the record covers."""
    return sorted(d.name for d in (root / V4 / "data").glob("matrix_*") if d.is_dir())


def arm_logs(root: Path, run: str) -> dict[str, list[str]]:
    """Arm to the log names its arm-run records stand beside, from the tree."""
    out: dict[str, list[str]] = {}
    for path in sorted((root / V4 / "data" / run).glob("*__rep*.json")):
        arm = path.name.rsplit("__rep", 1)[0]
        out.setdefault(arm, []).append(f"{run}/server_logs/{path.stem}.log")
    require(bool(out), f"no arm-runs for {run}")
    return out


def target_mib(text: str) -> float:
    """The CUDA buffer of the target's load that holds weights.

    The fitter's trial loads print the same lines with a buffer of zero.
    """
    lines = text.splitlines()
    found = set()
    for i, line in enumerate(lines):
        if TARGET.search(line):
            for extra in lines[i + 1:i + 4]:
                size = BUFFER.search(extra)
                if size and float(size[1]) > 0:
                    found.add(float(size[1]))
    require(len(found) == 1, f"the target's CUDA buffer reads {sorted(found)}")
    return found.pop()


def rollback_mib(text: str) -> float:
    """The target's recurrent-state buffer, printed after the load that holds
    weights. It grows with the draft depth."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if TARGET.search(line) and any(
                (size := BUFFER.search(extra)) and float(size[1]) > 0 for extra in lines[i + 1:i + 4]):
            for later in lines[i:]:
                if found := ROLLBACK.search(later):
                    return float(found[1])
    raise ValueError("no recurrent-state buffer after the target's load")


def estimate_mib(text: str) -> tuple[int, int] | None:
    """The free memory the fitter read and the context it added to the target, from
    its first estimate of the whole target. None where it made no estimate."""
    for line in text.splitlines():
        found = ESTIMATE.search(line)
        if found and int(found[2]) > 10000:
            return int(found[1]), int(found[3])
    return None


def micro_batches(seqs: list[int], keep: int, sequential: bool) -> list[list[int]]:
    """llama_batch_allocr::split_equal of llama.cpp 3737e41, for the sequence id
    of each batch token: each micro-batch takes as many tokens from every
    sequence in it, keeps each sequence's last `keep` together, and, when the KV
    cache is not unified, takes only consecutive sequence ids."""
    by: dict[int, list[int]] = {}
    for i, seq in enumerate(seqs):
        by.setdefault(seq, []).append(i)
    if len(by) == 1 and len(seqs) <= UBATCH:
        return [list(range(len(seqs)))]
    used = [False] * len(seqs)
    out = []
    while True:
        cur: list[int] = []
        for i, seq in enumerate(seqs):
            if not used[i] and seq not in cur and not (sequential and cur and seq != cur[-1] + 1):
                cur.append(seq)
                if len(cur) > UBATCH:
                    break
        if not cur:
            break
        at = [0] * len(cur)
        for k, seq in enumerate(cur):
            while used[by[seq][at[k]]]:
                at[k] += 1
        taken: list[list[int]] = [[] for _ in cur]

        def take(k: int) -> None:
            taken[k].append(by[cur[k]][at[k]])
            used[by[cur[k]][at[k]]] = True
            at[k] += 1

        def left(k: int) -> int:
            return len(by[cur[k]]) - at[k]

        while all(left(k) for k in range(len(cur))):
            for k in range(len(cur)):
                take(k)
            if (len(taken[0]) + 1) * len(cur) > UBATCH:
                break
        n = len(cur)
        if keep:
            n = 0
            while n < len(cur) and not 0 < left(n) < keep:
                n += 1
            if n == 0:
                if len(taken[0]) + left(0) <= UBATCH:
                    while left(0):
                        take(0)
                else:
                    while left(0) < keep:
                        used[taken[0].pop()] = False
                        at[0] -= 1
                n = 1
            for k in range(n, len(cur)):
                for i in taken[k]:
                    used[i] = False
        out.append([i for k in range(n) for i in taken[k]])
    require(all(used), "the split left tokens out")
    return out


def decode_calls(text: str) -> list[tuple[dict[int, int], dict[int, int], bool]]:
    """For each llama_decode call the server made, each slot's generated and
    drafted tokens, each slot's prompt tokens, and whether a slot drafted.

    A prompt goes in several calls. Its piece in one call is the decoded count
    the server logs before the next piece, less the one before this; the last
    piece ends at the prompt's size."""
    calls, sizes = [], {}
    gen: dict[int, int] = {}
    decoded: dict[int, tuple[tuple[str, str], int]] = {}
    drafting = False
    for line in text.splitlines():
        if "id " not in line and "decode:" not in line:
            continue
        if found := DRAFTED.search(line):
            gen[int(found[1])] = int(found[2]) + 1
            drafting = True
        elif found := SINGLE.search(line):
            gen[int(found[1])] = 1
        elif found := PROMPT.search(line):
            sizes[found[1], found[2]] = int(found[3])
        elif found := CACHED.search(line):
            decoded[int(found[1])] = (found[1], found[2]), int(found[3])
        elif DECODE.search(line):
            calls.append((gen, decoded, drafting))
            gen, decoded, drafting = {}, {}, False
    out, later = [], {}
    for gen, decoded, drafting in reversed(calls):
        prompts = {}
        for slot, (task, done) in decoded.items():
            end = later.get(task, sizes[task])
            require(end >= done, "a prompt's decoded count fell")
            prompts[slot], later[task] = end - done, done
        out.append((gen, prompts, drafting))
    return out[::-1]


def measured_part(text: str, warmup: int, measured: int) -> str:
    """The log from the first measured request on, holding the log to the
    number of requests its record says were sent."""
    starts: dict[str, int] = {}
    for found in PROMPT.finditer(text):
        starts.setdefault(found[2], found.start())
    require(len(starts) == warmup + measured,
            f"the log holds {len(starts)} requests, not {warmup} to warm up "
            f"and {measured} measured")
    return text[text.rfind("\n", 0, sorted(starts.values())[warmup]) + 1:]


def drafter_tokens(text: str, warmup: int, measured: int, drafted: int) -> list[int]:
    """The drafter's drafted and accepted tokens over the measured requests: its
    last total in the log less its last one before the first measured request.
    `drafted` is what the server counted for those requests, which has to agree."""
    before = text[:len(text) - len(measured_part(text, warmup, measured))]

    def total(part: str) -> list[int]:
        found = STATS.findall(part)
        return [int(v) for v in found[-1]] if found else [0, 0]

    out = [end - start for end, start in zip(total(text), total(before))]
    require(out[0] == drafted,
            f"the drafter counts {out[0]} drafted tokens, the record {drafted}")
    return out


def record_drafted(root: Path, run: str, stem: str) -> int:
    """The draft tokens the server counted for one arm-run, from its record."""
    record = json.loads((root / V4 / "data" / run / f"{stem}.json").read_text(encoding="utf-8"))
    return sum(r.get("draft_n") or 0 for r in record["rows"])


def requests_sent(root: Path, run: str, stem: str) -> tuple[int, int]:
    """The warm-up and measured requests of one arm-run, from its record."""
    record = json.loads((root / V4 / "data" / run / f"{stem}.json").read_text(encoding="utf-8"))
    return record["concurrency"], len(record["rows"])


def drafted_steps(text: str, warmup: int, measured: int) -> tuple[list[int], int, int]:
    """For each decode call with a draft, the largest micro-batch holding a
    generated or drafted token; how many calls without one had such a
    micro-batch of 32 tokens or more; and the largest micro-batch of prompt
    tokens only."""
    rs = [int(v) for v in N_RS.findall(text)]
    unified = set(UNIFIED.findall(text))
    require(bool(rs) and len(unified) == 1, "the log does not state its context's split settings")
    keep = max(rs) + 1 if max(rs) else 0
    sequential = unified == {"false"}
    drafted, long_plain, prompt_only = [], 0, 0
    for gen, prompts, drafting in decode_calls(measured_part(text, warmup, measured)):
        seqs = [slot for slot in sorted(gen) for _ in range(gen[slot])]
        generated = len(seqs)
        seqs += [slot for slot in sorted(prompts) for _ in range(prompts[slot])]
        if not seqs:
            continue
        ubatches = micro_batches(seqs, keep, sequential)
        prompt_only = max([prompt_only] + [len(u) for u in ubatches if min(u) >= generated])
        if not gen:
            continue
        largest = max(len(u) for u in ubatches if min(u) < generated)
        if drafting:
            drafted.append(largest)
        else:
            long_plain += largest >= COPIED
    return drafted, long_plain, prompt_only


def check_log(name: str, data: bytes, held: dict[str, str]) -> str:
    """The log's text, if the log is the one the manifest holds."""
    require(held.get(name) == hashlib.sha256(data).hexdigest(),
            f"{name} is not the log the manifest holds")
    return data.decode("utf-8", errors="replace")


def log_bytes(sources: list[Path], wanted: set[str]):
    """(name, bytes) of each wanted log, from one unpacked directory or from the
    release archives themselves."""
    if len(sources) == 1 and sources[0].is_dir():
        for name in sorted(wanted):
            if (sources[0] / name).is_file():
                yield name, (sources[0] / name).read_bytes()
        return
    for archive in sources:
        with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    name = member.name.removeprefix("./")
                    if member.isfile() and name in wanted:
                        yield name, tar.extractfile(member).read()
        require(proc.returncode == 0, f"zstd failed on {archive}")


def from_logs(root: Path, sources: list[Path]) -> dict:
    held = attested(root)
    wanted = {name: (run, arm) for run in runs_in(root)
              for arm, names in arm_logs(root, run).items() for name in names}
    seen, builds = {}, set()
    for name, data in log_bytes(sources, set(wanted)):
        text = check_log(name, data, held)
        run, arm = wanted[name]
        require((UNMEASURED in text) == ("dflash" in arm),
                f"{name}: the fitter measured a DFlash drafter, or missed another one")
        build = set(BUILD.findall(text))
        require(len(build) == 1, f"{name}: build reads {sorted(build)}")
        builds |= build
        sent = requests_sent(root, run, Path(name).stem)
        steps_of, long_plain, prompt_only = drafted_steps(text, *sent)
        require(not long_plain, f"{name}: a step without a draft copied weights")
        counted = drafter_tokens(text, *sent, record_drafted(root, run, Path(name).stem))
        seen[name] = (target_mib(text), rollback_mib(text), estimate_mib(text), steps_of, prompt_only,
                      counted)
    missing = sorted(set(wanted) - set(seen))
    require(not missing, f"{len(missing)} logs not found, the first {missing[:3]}")
    require(len(builds) == 1, f"the runs used more than one build: {sorted(builds)}")
    runs: dict[str, dict[str, float]] = {}
    rollback: dict[str, dict[str, float]] = {}
    estimates: dict[str, dict[str, list[int]]] = {}
    steps: dict[str, dict[str, list[int]]] = {}
    prompts: dict[str, dict[str, int]] = {}
    drafter: dict[str, dict[str, list[int]]] = {}
    for run in runs_in(root):
        for arm, names in arm_logs(root, run).items():
            sizes = {seen[name][:2] for name in names}
            require(len(sizes) == 1, f"{run} {arm}: the repeats differ, {sorted(sizes)}")
            runs.setdefault(run, {})[arm], rollback.setdefault(run, {})[arm] = sizes.pop()
            prompts.setdefault(run, {})[arm] = max(seen[name][4] for name in names)
            # The free memory read moves by a few MiB between repeats; the
            # record keeps the first repeat's.
            if first := seen[sorted(names)[0]][2]:
                estimates.setdefault(run, {})[arm] = list(first)
            tokens = [n for name in names for n in seen[name][3]]
            if tokens:
                steps.setdefault(run, {})[arm] = [sum(n >= COPIED for n in tokens), len(tokens), max(tokens)]
            counted = [sum(seen[name][5][i] for name in names) for i in (0, 1)]
            if counted[0]:
                drafter.setdefault(run, {})[arm] = counted
    return {"what": "CUDA0 model buffer of the target model, its recurrent-state buffer "
                    "(rollback), and the free memory and context of the fitter's estimate "
                    "(estimate), MiB; and, for the drafted decode steps of the measured "
                    "requests, how many had a micro-batch of 32 tokens or more, how many "
                    "there were and the largest micro-batch (steps); and their largest "
                    "micro-batch of prompt tokens only (prompts); and the drafter's own "
                    "drafted and accepted tokens over the measured requests (drafter), from "
                    "each arm's server logs",
            "written_by": "analysis/placement_from_logs.py", "build": builds.pop(),
            "runs": runs, "rollback": rollback, "estimate": estimates, "steps": steps,
            "prompts": prompts, "drafter": drafter}


def serialise(data: dict) -> str:
    return json.dumps(data, indent=1) + "\n"


def record_of(root: Path) -> dict:
    return json.loads((root / RECORD).read_text(encoding="utf-8"))


def recorded(root: Path) -> dict[str, dict[str, float]]:
    """The committed record, held to what the tree can check without the logs:
    it names every arm of every run, and the manifest holds a log for each
    arm-run."""
    runs = record_of(root)["runs"]
    require(sorted(runs) == runs_in(root), f"{RECORD} does not name the runs it should")
    held = attested(root)
    for run, arms in runs.items():
        expected = arm_logs(root, run)
        require(sorted(arms) == sorted(expected), f"{RECORD}: {run} arms differ from the records")
        for names in expected.values():
            require(all(name in held for name in names),
                    f"{run}: an arm-run has no log in the manifest")
    return runs


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 3 or args[0] != "--logs" or args[-1] not in ("--check", "--write"):
        sys.exit("usage: analysis/placement_from_logs.py --logs ARCHIVE... | DIR --check | --write")
    data = serialise(from_logs(ROOT, [Path(a) for a in args[1:-1]]))
    if args[-1] == "--write":
        (ROOT / RECORD).write_text(data, encoding="utf-8")
        print(f"wrote {RECORD}")
    elif (ROOT / RECORD).read_text(encoding="utf-8") == data:
        print(f"{RECORD} matches the server logs")
    else:
        sys.exit(f"{RECORD} differs from the server logs")


if __name__ == "__main__":
    main()
