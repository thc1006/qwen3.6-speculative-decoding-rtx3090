#!/usr/bin/env python3
"""Where the target model sat in each arm, from the server logs.

llama.cpp's `--fit` moves expert tensors of the target to host memory when the
memory margin cannot be met, and the CPU computes them unless a step carries at
least 32 tokens. Every log still says `offloaded 41/41 layers to GPU`; the size
of the target's CUDA buffer shows where the weights are. The logs are release
assets, not files in this tree, so this records what they say.

    python3 analysis/placement_from_logs.py --logs raw_logs*.tar.zst --write
    python3 analysis/placement_from_logs.py --logs raw_logs*.tar.zst --check

--logs takes the archives of release raw-evidence-2026-08-27, read as streams
through zstd, or one directory they were unpacked into. Each log is read only
if its SHA-256 is the one EVIDENCE_MANIFEST.sha256 holds for it. The record
covers every run directory v4_audit_2026_08_25/data/matrix_*.
analysis/readme_frontpage.py and analysis/placement_effects.py read it.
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
# One line per slot per drafted step.
DRAFT = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+) .* id +(\d+) \| task \d+ \| generate_draft: .*#draft=(\d+)")
# llama.cpp copies weights held in host memory to the GPU for a step of this many
# tokens or more (GGML_OP_OFFLOAD_MIN_BATCH).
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


def drafted_steps(text: str) -> list[int]:
    """The tokens of every drafted decode step: the sampled token and the draft,
    summed over the slots drafting in it. Lines of different slots within 10 ms
    of each other are one step; a slot's second line is the next one."""
    steps: list[dict[str, int]] = []
    last = None
    for line in text.splitlines():
        found = DRAFT.match(line)
        if not found:
            continue
        minutes, seconds, ms, us, slot, drafted = found.groups()
        now = int(minutes) * 60 + int(seconds) + int(ms) / 1e3 + int(us) / 1e6
        if not steps or now - last >= 0.010 or slot in steps[-1]:
            steps.append({})
        steps[-1][slot] = int(drafted) + 1
        last = now
    return [sum(step.values()) for step in steps]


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
        seen[name] = (target_mib(text), rollback_mib(text), estimate_mib(text), drafted_steps(text))
    missing = sorted(set(wanted) - set(seen))
    require(not missing, f"{len(missing)} logs not found, the first {missing[:3]}")
    require(len(builds) == 1, f"the runs used more than one build: {sorted(builds)}")
    runs: dict[str, dict[str, float]] = {}
    rollback: dict[str, dict[str, float]] = {}
    estimates: dict[str, dict[str, list[int]]] = {}
    steps: dict[str, dict[str, list[int]]] = {}
    for run in runs_in(root):
        for arm, names in arm_logs(root, run).items():
            sizes = {seen[name][:2] for name in names}
            require(len(sizes) == 1, f"{run} {arm}: the repeats differ, {sorted(sizes)}")
            runs.setdefault(run, {})[arm], rollback.setdefault(run, {})[arm] = sizes.pop()
            # The free memory read moves by a few MiB between repeats; the
            # record keeps the first repeat's.
            if first := seen[sorted(names)[0]][2]:
                estimates.setdefault(run, {})[arm] = list(first)
            tokens = [n for name in names for n in seen[name][3]]
            if tokens:
                steps.setdefault(run, {})[arm] = [sum(n >= COPIED for n in tokens), len(tokens), max(tokens)]
    return {"what": "CUDA0 model buffer of the target model, its recurrent-state buffer "
                    "(rollback), and the free memory and context of the fitter's estimate "
                    "(estimate), MiB; and the drafted steps of 32 tokens or more, all "
                    "drafted steps and the largest (steps), from each arm's server logs",
            "written_by": "analysis/placement_from_logs.py", "build": builds.pop(),
            "runs": runs, "rollback": rollback, "estimate": estimates, "steps": steps}


def serialise(data: dict) -> str:
    return json.dumps(data, indent=1) + "\n"


def recorded(root: Path) -> dict[str, dict[str, float]]:
    """The committed record, held to what the tree can check without the logs:
    it names every arm of every run, and the manifest holds a log for each
    arm-run."""
    runs = json.loads((root / RECORD).read_text(encoding="utf-8"))["runs"]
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
