#!/usr/bin/env python3
"""How much of the target model each arm kept on the GPU, from the server logs.

llama.cpp's `--fit` makes room for a drafter by moving some of the target's
expert tensors to host memory. Every log still says `offloaded 41/41 layers to
GPU`; the size of the target's CUDA buffer shows the move. The logs are release
assets, not files in this tree, so this records what they say.

    python3 analysis/placement_from_logs.py --logs DIR --write
    python3 analysis/placement_from_logs.py --logs DIR --check

DIR is where raw_logs.tar.zst, from release v4.2, was unpacked. Each log is read
only if its SHA-256 is the one EVIDENCE_MANIFEST.sha256 holds for it.
analysis/readme_frontpage.py reads the record written here.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = "docs/readme/placement.json"
V4 = "v4_audit_2026_08_25"
# The target has 41 layers; the drafters load 9, 25 or 42.
TARGET = re.compile(r"load_tensors: offloaded 41/41 layers to GPU")
BUFFER = re.compile(r"load_tensors:\s+CUDA0 model buffer size =\s+([\d.]+) MiB")
# Every run the front page takes a memory figure from.
RUNS = (
    "matrix_O2_latin_20260826_153711",
    "matrix_M1_20260826_075816",
    "matrix_O_headtohead_20260826_081806",
    "matrix_T_timers_20260826_182639",
    "matrix_T3_timers_20260826_203251",
    "matrix_O3_latin_20260826_203251",
    *(f"matrix_U{i}_dflashvar_20260826_210153" for i in range(1, 7)),
    "matrix_K1_sweep_20260826_025615",
    "matrix_K_conc4_20260826_025615",
    "matrix_K_conc8_20260826_025615",
    "matrix_M2_conc4_20260826_081806",
    "matrix_M2_conc8_20260826_081806",
    "matrix_I2_conc1_20260826_014750",
    "matrix_I2_conc4_20260826_014750",
    "matrix_I2_conc8_20260826_014750",
)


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


def read_log(logs: Path, name: str, held: dict[str, str]) -> float:
    """One log's target buffer, if the log is the one the manifest holds."""
    data = (logs / name).read_bytes()
    require(held.get(name) == hashlib.sha256(data).hexdigest(),
            f"{name} is not the log the manifest holds")
    return target_mib(data.decode("utf-8", errors="replace"))


def from_logs(root: Path, logs: Path) -> dict:
    held = attested(root)
    runs: dict[str, dict[str, float]] = {}
    for run in RUNS:
        for arm, names in arm_logs(root, run).items():
            sizes = {read_log(logs, name, held) for name in names}
            require(len(sizes) == 1, f"{run} {arm}: the repeats differ, {sorted(sizes)}")
            runs.setdefault(run, {})[arm] = sizes.pop()
    return {"what": "CUDA0 model buffer of the target model, MiB, in each arm's server logs",
            "written_by": "analysis/placement_from_logs.py", "runs": runs}


def serialise(data: dict) -> str:
    return json.dumps(data, indent=1) + "\n"


def recorded(root: Path) -> dict[str, dict[str, float]]:
    """The committed record, held to what the tree can check without the logs:
    it names every arm of every run, and the manifest holds a log for each
    arm-run."""
    runs = json.loads((root / RECORD).read_text(encoding="utf-8"))["runs"]
    require(sorted(runs) == sorted(RUNS), f"{RECORD} does not name the runs it should")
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
    if len(args) != 3 or args[0] != "--logs" or args[2] not in ("--check", "--write"):
        sys.exit("usage: analysis/placement_from_logs.py --logs DIR --check | --write")
    data = serialise(from_logs(ROOT, Path(args[1])))
    if args[2] == "--write":
        (ROOT / RECORD).write_text(data, encoding="utf-8")
        print(f"wrote {RECORD}")
    elif (ROOT / RECORD).read_text(encoding="utf-8") == data:
        print(f"{RECORD} matches the server logs")
    else:
        sys.exit(f"{RECORD} differs from the server logs")


if __name__ == "__main__":
    main()
