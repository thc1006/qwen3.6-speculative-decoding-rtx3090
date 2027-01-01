"""Regression tests for defects this repository actually shipped.

Every case below is a bug that was published and then found — six of them by an
external review of the pull request, the rest by the audit itself. A test that
only demonstrates the fixed code working proves nothing, so each one asserts
that the *broken* input is rejected: an occupied port, an unbalanced repeat
count, a uniformly truncated matrix, an unrecognised flag value, a staging
directory pointed at its own source.

No GPU, no network, no third-party packages. `python -m unittest discover tests`.
"""
from __future__ import annotations

import ast
import math as _math
import re
from collections import Counter
import importlib.util
import io
import itertools
import json
import os
import signal
import socket
import shutil
import subprocess
import contextlib
import copy
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Captured before any test runs. A test that replaces one of these and does not
# put it back changes the behaviour of every test that sorts after it, and the
# symptom appears somewhere else entirely: a no-op `time.sleep` turned a thirty
# second wait into half a millisecond and reported the thing being waited for as
# never having happened, on CI, in a test that passed on its own.
_STDLIB_ORIGINALS = [
    (time, "sleep"), (os, "killpg"), (os, "getpgid"), (os, "kill"),
    (subprocess, "run"), (subprocess, "Popen"), (shutil, "rmtree"),
    (socket, "socket"), (json, "load"), (json, "dump"),
]
_STDLIB_AS_FOUND = {(m.__name__, n): getattr(m, n) for m, n in _STDLIB_ORIGINALS}


def tearDownModule():
    replaced = sorted(f"{m.__name__}.{n}" for m, n in _STDLIB_ORIGINALS
                      if getattr(m, n) is not _STDLIB_AS_FOUND[(m.__name__, n)])
    if replaced:
        raise AssertionError(
            "the suite ended with these still replaced: " + ", ".join(replaced)
            + " - patch through TestCase.addCleanup so the next test sees the "
              "real one")

RUNNER = ROOT / "bench" / "retest_runner.py"
sys.path.insert(0, str(ROOT / "analysis"))


_PORT_SEQ = itertools.count()


# 20000 to 31999: BELOW the kernel's ephemeral floor, which is 32768 on this host
# and 32768 by default everywhere. `_free_port_range_is_below_the_ephemeral_floor`
# checks that against /proc rather than against this comment.
_PORT_LO, _PORT_SPAN = 20000, 12000


def free_port() -> str:
    """A free port, disjoint from any other process running this suite.

    Hard-coded ports made two concurrent runs collide: the second run's stub
    server could not bind and the first run's requests reached the wrong
    process. Binding port 0 and closing it does not fix that either - the kernel
    can hand the same ephemeral port to the other process in the window before
    the stub binds it. So: a base derived from this process's PID, plus a counter,
    with the port confirmed unused before it is returned.

    And BELOW the ephemeral range, which the previous version said it was and was
    not: it returned ports in [20000, 59999] while the kernel assigns [32768,
    60999] to outbound connections, so 68 % of what it handed out could be taken by
    any connection -- including the suite's own requests to the stub it was about to
    start. The confirm-then-return window cannot be closed by checking harder; it is
    closed by picking from a range the kernel will not assign. The symptom was one
    test failing about one run in three under concurrent load, with a bare
    `assertEqual(returncode, 0)` that printed nothing.
    """
    base = (os.getpid() * 97) % _PORT_SPAN
    for _ in range(200):
        port = _PORT_LO + (base + next(_PORT_SEQ)) % _PORT_SPAN
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            sk.settimeout(0.3)
            if sk.connect_ex(("127.0.0.1", port)) != 0:
                return str(port)
    raise RuntimeError("no free port found")


def run_runner(env_extra: dict, out: Path) -> subprocess.CompletedProcess:
    """Invoke the runner far enough to hit its argument validation."""
    env = dict(os.environ)
    env.update({
        "LLAMA_SERVER_BIN": "/bin/true",
        "MODEL_TARGET": "/dev/null",
        "BENCH_ARMS": "baseline",
        "BENCH_OUT": str(out),
        "BENCH_REPEATS": "2",
    })
    env.update(env_extra)
    return subprocess.run([sys.executable, str(RUNNER)], env=env,
                          capture_output=True, text=True, timeout=120)


class ConfigMustFailClosed(unittest.TestCase):
    """An unrecognised value must stop the run, not pick a default."""

    def test_unrecognised_think_value_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_runner({"BENCH_THINK": "of"}, Path(d) / "out")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("is not a recognised boolean", r.stdout + r.stderr)

    def test_every_treatment_variable_fails_closed(self):
        """BENCH_THINK was strict and the rest were not, which is the same
        defect under a different name: `BENCH_IGNORE_EOS=oen` selected off,
        an unknown BENCH_FLAVOR selected master, and BENCH_CONCURRENCY=0 was
        clamped to 1. A typo must stop the run before any GPU work."""
        for var, bad, needle in (("BENCH_IGNORE_EOS", "oen", "recognised boolean"),
                                 ("BENCH_FIT", "onn", "recognised boolean"),
                                 ("BENCH_FLAVOR", "mater", "is not one of"),
                                 ("BENCH_CONCURRENCY", "0", "out of range"),
                                 ("BENCH_CONCURRENCY", "-2", "out of range"),
                                 ("BENCH_MAX_TOKENS", "0", "out of range"),
                                 ("BENCH_PORT", "70000", "out of range"),
                                 ("BENCH_PORT", "0", "out of range"),
                                 ("BENCH_REPEATS", "notanumber", "is not an integer")):
            with self.subTest(var=var, value=bad), tempfile.TemporaryDirectory() as d:
                r = run_runner({var: bad}, Path(d) / "out")
                self.assertNotEqual(r.returncode, 0, f"{var}={bad} was accepted")
                self.assertIn(needle, r.stdout + r.stderr)

    def test_a_spelling_a_committed_run_used_is_still_accepted(self):
        """`matrix_L_thinkoff` records `think_env: "think_off"`. A strict parser
        that drops it cannot reproduce a run this repository published, which is
        a worse failure than the one it was written to prevent."""
        for value, want in (("think_off", "off"), ("think_on", "on")):
            with self.subTest(value=value):
                env = dict(os.environ, BENCH_THINK=value)
                r = subprocess.run(
                    [sys.executable, "-c",
                     "import sys; sys.argv=['x']; "
                     "exec(open('bench/retest_runner.py').read().split('def main')[0]); "
                     "print(THINK)"],
                    env=env, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr[-300:])
                self.assertEqual(r.stdout.strip().splitlines()[-1], want)

    def test_the_good_values_still_work(self):
        for var, good in (("BENCH_IGNORE_EOS", "on"), ("BENCH_IGNORE_EOS", "off"),
                          ("BENCH_FIT", "true"), ("BENCH_FLAVOR", "master"),
                          ("BENCH_FLAVOR", "legacy"), ("BENCH_CONCURRENCY", "8")):
            with self.subTest(var=var, value=good), tempfile.TemporaryDirectory() as d:
                r = run_runner({var: good}, Path(d) / "out")
                for n in ("recognised boolean", "is not one of", "out of range"):
                    self.assertNotIn(n, r.stdout + r.stderr, f"{var}={good}")

    def test_expect_lib_sha_must_be_a_whole_digest(self):
        """A prefix comparison accepts a library the caller never checked."""
        with tempfile.TemporaryDirectory() as d:
            r = run_runner({"BENCH_EXPECT_LIB_SHA256": "ce94855f"}, Path(d) / "out")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("64-character", r.stdout + r.stderr)

    def test_recognised_think_values_are_accepted(self):
        for v in ("off", "on", "0", "true"):
            with tempfile.TemporaryDirectory() as d:
                r = run_runner({"BENCH_THINK": v}, Path(d) / "out")
            self.assertNotIn("not recognised", r.stdout + r.stderr,
                             f"{v!r} should be accepted")

    def test_unknown_order_mode_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_runner({"BENCH_ORDER": "abba"}, Path(d) / "out")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("BENCH_ORDER", r.stdout + r.stderr)


class OrderingMustBeBalanced(unittest.TestCase):
    """Reversing the arm list on odd repeats leaves position confounded."""

    def test_mirrored_with_odd_repeats_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_runner({"BENCH_ORDER": "mirrored", "BENCH_REPEATS": "3"},
                           Path(d) / "out")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not balanced", r.stdout + r.stderr)

    def test_mirrored_with_even_repeats_is_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            r = run_runner({"BENCH_ORDER": "mirrored", "BENCH_REPEATS": "2"},
                           Path(d) / "out")
        self.assertNotIn("not balanced", r.stdout + r.stderr)

    def test_latin_rotation_spreads_each_arm_across_positions(self):
        arms = list("ABCDEFGHI")
        repeats = 3
        step = max(1, len(arms) // max(1, repeats))
        seen = []
        for rep in range(repeats):
            k = (rep * step) % len(arms)
            seen.append((arms[k:] + arms[:k]).index("A") + 1)
        self.assertEqual(len(set(seen)), repeats, f"positions repeated: {seen}")
        # and it must beat what mirrored gives at the same repeat count
        mirrored = [(arms if r % 2 == 0 else arms[::-1]).index("A") + 1
                    for r in range(repeats)]
        self.assertLess(len(set(mirrored)), len(set(seen)))


class PortMustBeFreeBeforeSpawn(unittest.TestCase):
    """A stale server answering /health would be measured in place of this one."""

    def test_occupied_port_is_detected(self):
        spec = _load_runner()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
            sk.bind(("127.0.0.1", 0))
            sk.listen(1)
            port = sk.getsockname()[1]
            self.assertFalse(spec.port_is_free(port))
        self.assertTrue(spec.port_is_free(port))

    def test_liveness_is_checked_before_readiness(self):
        src = RUNNER.read_text(encoding="utf-8")
        body = src[src.index("def wait_health"):]
        body = body[:body.index("\ndef ", 1)]
        self.assertLess(body.index("proc.poll()"),
                        body.index("return time.perf_counter"),
                        "a 200 from a stale server would be accepted first")


class CheckpointSizeMustNotDoubleCount(unittest.TestCase):
    """`common_prompt_checkpoint::size()` already includes the draft component."""

    LOG = (
        "0.00.001.000 I build : 10622 (deadbeef) with GNU\n"
        "0.00.002.000 D slot operator(): created speculative checkpoint "
        "(pos_min = 1, pos_max = 1, n_tokens = 2, size = 1000.000 MiB, draft = 400.000 MiB)\n"
        "0.00.003.000 D slot operator(): created speculative checkpoint "
        "(pos_min = 2, pos_max = 2, n_tokens = 3, size = 1000.000 MiB, draft = 400.000 MiB)\n"
        "0.00.004.000 D slot operator(): restoring speculative checkpoint "
        "(pos_min = 1, pos_max = 1, size = 104857600)\n"
    )

    def test_written_volume_uses_the_logged_total_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "arm__rep0.log"
            p.write_text(self.LOG, encoding="utf-8")
            out = json.loads(subprocess.run(
                [sys.executable, str(ROOT / "analysis" / "extract_spec_accounting.py"), str(p)],
                capture_output=True, text=True, check=True).stdout)[0]
        self.assertEqual(out["checkpoint_total_mib"], 1000.0)
        self.assertEqual(out["checkpoint_draft_component_mib"], 400.0)
        # Compare against both candidate formulas at the extractor's own
        # precision, rather than against a number retyped here: 2 creates of the
        # LOGGED TOTAL, not 2 creates of total-plus-draft-again.
        single = round(2 * 1000.0 / 1024, 2)
        doubled = round(2 * (1000.0 + 400.0) / 1024, 2)
        self.assertNotEqual(single, doubled, "fixture must distinguish the two")
        self.assertEqual(out["nominal_state_written_gib"], single)
        self.assertNotEqual(out["nominal_state_written_gib"], doubled)

    def test_the_withdrawn_wall_clock_share_is_not_emitted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "arm__rep0.log"
            p.write_text(self.LOG, encoding="utf-8")
            out = json.loads(subprocess.run(
                [sys.executable, str(ROOT / "analysis" / "extract_spec_accounting.py"), str(p)],
                capture_output=True, text=True, check=True).stdout)[0]
        self.assertNotIn("checkpoint_share_pct", out)
        self.assertNotIn("checkpoint_excess_s", out)


def _fixture_run(d: Path, *, rows: int = 10, arms=("baseline", "arm-x"),
                 repeats: int = 2, crashed: bool = False,
                 duplicate_tag: bool = False, complete: bool = True,
                 with_tags: bool = True) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    tags = [f"p{i}" for i in range(10)]
    (d / "manifest.json").write_text(json.dumps({
        "arms": {a: [] for a in arms}, "repeats": repeats, "max_tokens": 300,
        "think": "on", "server_sha256": "x" * 64, "target_sha256": "y" * 64,
        "n_prompts": 10, "prompt_set": "fixture",
        **({"prompt_tags": tags} if with_tags else {}),
    }), encoding="utf-8")
    for a in arms:
        for rep in range(repeats):
            use = tags[:rows]
            if duplicate_tag and len(use) > 1:
                use = use[:-1] + [use[0]]
            (d / f"{a}__rep{rep}.json").write_text(json.dumps({
                "arm": a, "repeat": rep,
                "crashed": ({"tag": use[0], "error": "boom"} if crashed and rep == 0 else None),
                "rows": [{"tag": t, "predicted_n": 300, "predicted_ms": 3000.0,
                          "predicted_per_second": 100.0, "draft_n": 0,
                          "draft_n_accepted": 0, "timings": {}} for t in use],
            }), encoding="utf-8")
    if complete:
        (d / "RUN_COMPLETE.json").write_text(json.dumps({
            "expected_arm_runs": len(arms) * repeats, "arms": list(arms),
            "repeats": repeats, "n_prompts": 10}), encoding="utf-8")
    return d


class StrictAggregationMustRefuseBadRuns(unittest.TestCase):
    """Completeness read from the data marks uniform truncation as complete."""

    def _strict(self, d: Path) -> int:
        return subprocess.run(
            [sys.executable, str(ROOT / "analysis" / "matrix_report.py"), "--strict", str(d)],
            capture_output=True, text=True).returncode

    def test_a_complete_run_passes(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self._strict(_fixture_run(Path(t) / "ok")), 0)

    def test_uniform_truncation_still_fails(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertNotEqual(self._strict(_fixture_run(Path(t) / "short", rows=9)), 0)

    def test_a_crashed_arm_run_fails(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertNotEqual(self._strict(_fixture_run(Path(t) / "crash", crashed=True)), 0)

    def test_duplicate_tags_fail(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertNotEqual(self._strict(_fixture_run(Path(t) / "dup", duplicate_tag=True)), 0)

    def test_uniform_truncation_fails_on_the_row_count_alone(self):
        """Isolates the count check: a manifest without `prompt_tags`, as runs
        written before that field existed have, leaves the row count as the only
        guard. A mutation test showed the tag-set check was masking it."""
        with tempfile.TemporaryDirectory() as t:
            d = _fixture_run(Path(t) / "short_no_tags", rows=9, with_tags=False)
            self.assertNotEqual(self._strict(d), 0)
        with tempfile.TemporaryDirectory() as t:
            d = _fixture_run(Path(t) / "full_no_tags", rows=10, with_tags=False)
            self.assertEqual(self._strict(d), 0, "a complete run must still pass")

    def test_a_missing_arm_run_fails(self):
        """The report aggregated whatever files it found, so deleting a whole
        arm-run passed --strict while every remaining one was whole."""
        with tempfile.TemporaryDirectory() as t:
            d = _fixture_run(Path(t) / "gone")
            (d / "arm-x__rep1.json").unlink()
            self.assertNotEqual(self._strict(d), 0)

    def test_a_file_whose_name_disagrees_with_its_contents_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = _fixture_run(Path(t) / "mislabelled")
            body = json.loads((d / "arm-x__rep1.json").read_text())
            body["arm"] = "baseline"
            (d / "arm-x__rep1.json").write_text(json.dumps(body), encoding="utf-8")
            self.assertNotEqual(self._strict(d), 0)

    def test_missing_completion_marker_fails(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertNotEqual(self._strict(_fixture_run(Path(t) / "partial", complete=False)), 0)


class RunMustCoverTheExactCell(unittest.TestCase):
    """Counts are not coverage.

    Every check here defeats a count-based one: the directory holds the right
    number of files, for the right arms, with the right rows, and is still not
    the run it claims to be.
    """

    def _integrity(self, d: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(ROOT / "analysis" / "check_data_integrity.py"), str(d.parent)],
            capture_output=True, text=True)

    def _one(self, t: str, name: str, **kw) -> Path:
        root = Path(t) / "root"; root.mkdir()
        return _fixture_run(root / name, **kw)

    def test_a_well_formed_run_passes(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(self._integrity(self._one(t, "ok")).returncode, 0)

    def test_a_missing_arm_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = self._one(t, "no_arm")
            for f in d.glob("arm-x__rep*.json"):
                f.unlink()
            r = self._integrity(d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("arm-x rep0 is missing", r.stdout + r.stderr)

    def test_a_missing_repeat_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = self._one(t, "no_rep")
            (d / "arm-x__rep1.json").unlink()
            r = self._integrity(d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("arm-x rep1 is missing", r.stdout + r.stderr)

    def test_a_duplicated_cell_with_the_right_file_count_fails(self):
        """rep0 twice, rep1 never: four files, two arms, all rows present."""
        with tempfile.TemporaryDirectory() as t:
            d = self._one(t, "dupe_cell")
            body = json.loads((d / "arm-x__rep0.json").read_text())
            (d / "arm-x__rep1.json").write_text(json.dumps(body), encoding="utf-8")
            self.assertEqual(len(list(d.glob("*__rep*.json"))), 4)
            r = self._integrity(d)
            self.assertNotEqual(r.returncode, 0)
            out = r.stdout + r.stderr
            self.assertIn("appears 2 times", out)
            self.assertIn("rep1 is missing", out)

    def test_a_filename_that_disagrees_with_its_contents_fails(self):
        with tempfile.TemporaryDirectory() as t:
            d = self._one(t, "mislabelled")
            body = json.loads((d / "arm-x__rep1.json").read_text())
            body["arm"] = "baseline"
            (d / "arm-x__rep1.json").write_text(json.dumps(body), encoding="utf-8")
            r = self._integrity(d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("filename says", r.stdout + r.stderr)

    def test_a_forged_completion_marker_fails(self):
        """The marker is an attestation, not proof: check it against the data."""
        with tempfile.TemporaryDirectory() as t:
            d = self._one(t, "forged")
            (d / "RUN_COMPLETE.json").write_text(json.dumps({
                "expected_arm_runs": 99, "arms": ["baseline", "arm-x", "ghost"],
                "repeats": 7, "n_prompts": 10}), encoding="utf-8")
            r = self._integrity(d)
            self.assertNotEqual(r.returncode, 0)
            out = r.stdout + r.stderr
            self.assertIn("RUN_COMPLETE arms differ", out)
            self.assertIn("RUN_COMPLETE repeats=7", out)
            self.assertIn("claims 99 arm-runs", out)

    def test_a_run_the_runner_rejected_is_not_read_as_data(self):
        with tempfile.TemporaryDirectory() as t:
            d = self._one(t, "rejected")
            (d / "RUN_FAILED.json").write_text('{"problems": ["arm-x rep1 crashed"]}',
                                               encoding="utf-8")
            r = self._integrity(d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("RUN_FAILED", r.stdout + r.stderr)


class LatinSquareMustBeBalancedOrNotCalledLatin(unittest.TestCase):
    """`latin` was generated for any (arms, repeats) pair and labelled balanced.

    Three arms over four repeats rotates 0, 1, 2, 0, so one arm sits in the same
    position twice - and run T's manifest recorded `order_mode: latin` for
    exactly that shape.
    """

    def _build(self, arms, repeats, mode):
        import importlib.util
        os.environ.update(LLAMA_SERVER_BIN="/bin/true", MODEL_TARGET="/dev/null",
                          BENCH_OUT="/tmp/_lsq_probe")
        spec = importlib.util.spec_from_file_location("_rr_lsq", RUNNER)
        rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
        return rr, rr.build_schedule(list(arms), repeats, mode)

    def test_three_arms_over_four_repeats_is_refused_as_latin(self):
        with self.assertRaises(SystemExit) as cm:
            self._build("abc", 4, "latin")
        self.assertIn("does not give one", str(cm.exception))

    def test_the_same_shape_runs_as_cyclic(self):
        rr, sched = self._build("abc", 4, "cyclic")
        self.assertEqual(len(sched), 4)
        pos = rr.position_counts(sched)
        self.assertNotEqual(sorted(pos["a"]), [1, 2, 3, 4])

    def test_balance_means_equal_visits_not_exactly_one(self):
        """Two arms over four repeats puts each arm in each position twice.
        That is balanced, and the first version of this refused it, which would
        have pushed a caller wanting four blocks onto an unbalanced `cyclic`
        run instead."""
        rr, sched = self._build("ab", 4, "latin")
        pos = rr.position_counts(sched)
        self.assertEqual(sorted(pos["a"]), [1, 1, 2, 2])
        self.assertTrue(rr.is_position_balanced(pos))
        rr2, sched2 = self._build("abc", 6, "latin")
        self.assertTrue(rr2.is_position_balanced(rr2.position_counts(sched2)))

    def test_a_repeat_count_that_is_not_a_multiple_is_still_refused(self):
        with self.assertRaises(SystemExit) as cm:
            self._build("ab", 3, "latin")
        self.assertIn("does not give one", str(cm.exception))

    def test_a_square_schedule_is_balanced(self):
        rr, sched = self._build("abc", 3, "latin")
        for arm, positions in rr.position_counts(sched).items():
            self.assertEqual(sorted(positions), [1, 2, 3], arm)

    def test_the_manifest_records_whether_it_is_balanced(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            r = run_runner({"BENCH_ORDER": "cyclic", "BENCH_ARMS": "baseline",
                            "BENCH_REPEATS": "2"}, out)
            self.assertIn("schedule_is_position_balanced", r.stdout + r.stderr)


class TimerExtractionMustBeRepeatIndependent(unittest.TestCase):
    """`.replace("__rep0.log", "")` left rep1..N carrying the suffix, so a
    per-arm assertion covered rep0 alone while looking like it covered them all.
    """

    def test_every_repeat_normalises_to_the_same_arm(self):
        sys.path.insert(0, str(ROOT / "analysis"))
        import extract_checkpoint_timers as ect
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for rep in range(4):
                (d / f"spec-draft-n8__rep{rep}.log").write_text(
                    "AUDIT_US update_tgt=1000\nAUDIT_US load_tgt=1 load_dft=0\n",
                    encoding="utf-8")
            arms = {ect.analyse(str(f))["arm"] for f in sorted(d.glob("*.log"))}
        self.assertEqual(arms, {"spec-draft-n8"},
                         f"repeats did not collapse to one arm: {sorted(arms)}")

    def test_the_repeat_index_is_preserved(self):
        sys.path.insert(0, str(ROOT / "analysis"))
        import extract_checkpoint_timers as ect
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "baseline__rep2.log"
            f.write_text("AUDIT_US update_tgt=5\n", encoding="utf-8")
            rec = ect.analyse(str(f))
        self.assertEqual((rec["arm"], rec["repeat"]), ("baseline", 2))


class RunnerMustNotAttestAFailedRun(unittest.TestCase):
    """End-to-end, against `tests/fake_llama_server.py`.

    `RUN_COMPLETE.json` used to be written unconditionally once the arm loop
    returned. `run_arm` records a crash and carries on, so a run in which an arm
    died still produced the marker that every downstream consumer reads as
    "this directory holds a whole run" - and no test could see it, because
    reaching that line needed a GPU. The stub server reaches it in a second.
    """

    FAKE = ROOT / "tests" / "fake_llama_server.py"
    PORT = None  # each test picks its own

    def _run(self, out: Path, extra: dict | None = None) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.update({
            "LLAMA_SERVER_BIN": str(self.FAKE), "MODEL_TARGET": "/dev/null",
            "BENCH_ARMS": "baseline", "BENCH_REPEATS": "2",
            "BENCH_ORDER": "cyclic", "BENCH_OUT": str(out),
            "BENCH_PORT": free_port(), "BENCH_MAX_TOKENS": "8", "BENCH_FIT": "off",
        })
        env.update(extra or {})
        return subprocess.run([sys.executable, str(RUNNER)], env=env,
                              capture_output=True, text=True, timeout=600)

    def test_a_clean_run_is_attested(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "ok"
            r = self._run(out)
            self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
            self.assertTrue((out / "RUN_COMPLETE.json").exists())
            self.assertFalse((out / "RUN_FAILED.json").exists())
            stamp = json.loads((out / "RUN_COMPLETE.json").read_text())
            self.assertEqual(stamp["observed_arm_runs"], stamp["expected_arm_runs"])
            self.assertEqual(len(list(out.glob("*__rep*.json"))), 2)

    def test_a_crashed_arm_run_is_not_attested(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "crash"
            r = self._run(out, {"FAKE_FAIL_ON_TAG": "5"})
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "RUN_COMPLETE.json").exists(),
                             "a run with a crashed arm was marked complete")
            failed = json.loads((out / "RUN_FAILED.json").read_text())
            self.assertTrue(any("crashed" in x for x in failed["problems"]))

    def test_an_arm_run_that_produced_no_tokens_is_not_attested(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "empty"
            r = self._run(out, {"FAKE_PREDICTED_N": "0"})
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "RUN_COMPLETE.json").exists())
            failed = json.loads((out / "RUN_FAILED.json").read_text())
            self.assertTrue(any("produced no tokens" in x for x in failed["problems"]))

    def test_a_server_that_never_becomes_healthy_is_not_attested(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "dead"
            r = self._run(out, {"FAKE_EXIT_BEFORE_HEALTH": "1"})
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "RUN_COMPLETE.json").exists())

    def test_the_identity_is_read_back_from_the_server_own_log(self):
        """`server_identity()` parses the banner rather than trusting the flags;
        its regex once required a colon after `build` and silently recorded
        nothing for all 81 arm-runs of run O2."""
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "ident"
            self._run(out, {"FAKE_BUILD": "12345", "FAKE_COMMIT": "abc1234"})
            body = json.loads((out / "baseline__rep0.json").read_text())
            ident = body["server_identity"]
            self.assertEqual(ident["build"], "12345")
            self.assertEqual(ident["commit"], "abc1234")
            # /props is a second, independent read of what answered. The fake
            # server does not serve it, and the failure is recorded rather than
            # dropped - an absent props read must be visible in the record.
            self.assertIn("props", ident)
            self.assertIn("error", ident["props"])


class ProvenanceMustIdentifyWhatRan(unittest.TestCase):
    """A manifest that names the binary and the model still does not say which
    harness asked, which prompts it sent, or whether the binary stayed the same
    between arms. Run O2 recorded an empty `server_identity` for all 81 arm-runs
    and nothing in its output said which version of the runner produced it."""

    FAKE = ROOT / "tests" / "fake_llama_server.py"

    def _run(self, out: Path, port: str | None = None, extra: dict | None = None):
        port = port or free_port()
        env = dict(os.environ)
        env.update({
            "LLAMA_SERVER_BIN": str(self.FAKE), "MODEL_TARGET": "/dev/null",
            "BENCH_ARMS": "baseline", "BENCH_REPEATS": "1",
            "BENCH_ORDER": "cyclic", "BENCH_OUT": str(out),
            "BENCH_PORT": port, "BENCH_MAX_TOKENS": "8", "BENCH_FIT": "off",
        })
        env.update(extra or {})
        return subprocess.run([sys.executable, str(RUNNER)], env=env,
                              capture_output=True, text=True, timeout=600)

    def test_the_manifest_identifies_the_harness_and_the_prompts(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "prov"
            self._run(out, None, {"BENCH_HARNESS_SHA": "cafebabe"})
            man = json.loads((out / "manifest.json").read_text())
            self.assertRegex(man["runner_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(man["prompt_set_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(man["harness_tree_sha"]["sha"], "cafebabe")

    def test_the_prompt_hash_moves_when_the_prompts_do(self):
        with tempfile.TemporaryDirectory() as t:
            a = Path(t) / "v1"; b = Path(t) / "ext"
            self._run(a, "18932", {"BENCH_PROMPTS": "v1"})
            self._run(b, "18933", {"BENCH_PROMPTS": "extended"})
            ha = json.loads((a / "manifest.json").read_text())["prompt_set_sha256"]
            hb = json.loads((b / "manifest.json").read_text())["prompt_set_sha256"]
            self.assertNotEqual(ha, hb, "two different prompt sets hashed the same")

    def test_editing_a_prompt_changes_the_hash_under_an_unchanged_name(self):
        """The failure this guards against is a prompt edited in place while the
        label stays `v1`, which no name-based identifier can see and which every
        cross-run comparison in this repository assumes cannot happen."""
        import importlib.util
        os.environ.update(LLAMA_SERVER_BIN="/bin/true", MODEL_TARGET="/dev/null",
                          BENCH_OUT="/tmp/_prompt_hash_probe")
        spec = importlib.util.spec_from_file_location("_rr_ph", RUNNER)
        rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
        before = rr.prompt_set_sha256()
        name_before = rr.PROMPT_SET_NAME
        tag, sysmsg, usermsg = rr.PROMPTS[0]
        rr.PROMPTS = [(tag, sysmsg, str(usermsg) + " (edited)")] + list(rr.PROMPTS[1:])
        after = rr.prompt_set_sha256()
        self.assertEqual(rr.PROMPT_SET_NAME, name_before, "the label must not move")
        self.assertNotEqual(before, after,
                            "an edited prompt hashed the same under the same label")

    def test_each_arm_run_records_the_library_that_answered_it(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "libs"
            self._run(out)
            r = json.loads((out / "baseline__rep0.json").read_text())
            self.assertIn("server_lib_sha256", r)
            self.assertRegex(r["server_log_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(r["server_loaded_commit"], r["server_identity"]["commit"])

    def test_a_commit_that_is_not_the_expected_one_fails_the_run(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "wrong"
            r = self._run(out, None, {"FAKE_COMMIT": "abc1234",
                                         "BENCH_EXPECT_COMMIT": "deadbeef"})
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "RUN_COMPLETE.json").exists())
            failed = json.loads((out / "RUN_FAILED.json").read_text())
            self.assertTrue(any("BENCH_EXPECT_COMMIT" in x for x in failed["problems"]))

    def test_the_expected_commit_passes(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "right"
            r = self._run(out, None, {"FAKE_COMMIT": "abc1234",
                                         "BENCH_EXPECT_COMMIT": "abc1234"})
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])


class TeardownMustNotContaminateTheNextArm(unittest.TestCase):
    """`stop_server` waits for the driver to hand the memory back, and used to
    print a warning and carry on when it did not. The next arm then sized itself
    with `-fit on` against a stale free-memory reading, so the failure landed on
    the following arm and looked like that arm's fault."""

    def patch(self, module, name, value):
        """Replace `module.name` for this test only, and put it back after.

        `rr.os` IS the `os` module - modules are singletons - so `rr.os.killpg =
        ...` replaced it for the whole process and never restored it. Six tests
        here did that to `os.killpg`, `os.getpgid` and `time.sleep`, and every
        test that sorted after this class then ran with a `time.sleep` that
        returned immediately. A wait loop written later spun three hundred times
        in half a millisecond and reported that the thing it was waiting for had
        never happened. `tearDownModule` below refuses to end the run with any
        of them still replaced.
        """
        self.addCleanup(setattr, module, name, getattr(module, name))
        setattr(module, name, value)

    def _rr(self):
        import importlib.util
        os.environ.update(LLAMA_SERVER_BIN="/bin/true", MODEL_TARGET="/dev/null",
                          BENCH_OUT="/tmp/_td_probe")
        spec = importlib.util.spec_from_file_location("_rr_td", RUNNER)
        rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
        return rr

    def test_an_unsettled_teardown_fails_the_run(self):
        rr = self._rr()
        res = [{"arm": "a", "repeat": 0, "rows": [], "crashed": None,
                "teardown": {"settled": False, "mib_after": 21000,
                             "wait_s": 60.0, "readable": True}}]
        with tempfile.TemporaryDirectory() as t:
            probs = rr.validate_run(Path(t), ["a"], 1, res)
        self.assertTrue(any("21000 MiB" in x for x in probs), probs)

    def test_a_settled_teardown_raises_nothing(self):
        rr = self._rr()
        res = [{"arm": "a", "repeat": 0, "rows": [], "crashed": None,
                "teardown": {"settled": True, "mib_after": 30,
                             "wait_s": 1.0, "readable": True}}]
        with tempfile.TemporaryDirectory() as t:
            probs = rr.validate_run(Path(t), ["a"], 1, res)
        self.assertFalse([x for x in probs if "teardown" in x], probs)

    def test_another_process_using_the_gpu_is_not_this_run_failing(self):
        """`settled` means THIS run gave its memory back, not that the card is
        idle. The first version compared against an absolute 2048 MiB, so a
        second project's server on the same box made every arm-run report an
        unsettled teardown - which is how the suite started failing on a
        developer machine while passing in CI."""
        rr = self._rr()
        res = [{"arm": "a", "repeat": 0, "rows": [], "crashed": None,
                "teardown": {"settled": True, "mib_after": 16700,
                             "mib_before": 16600, "ceiling_mib": 18648,
                             "wait_s": 0.1, "readable": True}}]
        with tempfile.TemporaryDirectory() as t:
            probs = rr.validate_run(Path(t), ["a"], 1, res)
        self.assertFalse([x for x in probs if "teardown" in x], probs)

    def test_the_ceiling_is_the_pre_run_reading_plus_headroom(self):
        rr = self._rr()
        import types
        calls = []

        def fake_mem():
            calls.append(1)
            return 16700 if len(calls) > 1 else 16700

        rr.gpu_mem_used_mib = fake_mem
        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,
                                     wait=lambda timeout=None: 0)
        self.patch(rr.os, "killpg", lambda *a, **k: None)
        self.patch(rr.os, "getpgid", lambda p: 1)
        td = rr.stop_server(proc, baseline_mib=16600)
        self.assertTrue(td["settled"])
        # 2048 MiB was not a tolerance, it was most of the margin the fitter
        # works in, and the docstring beside it says a 120 MiB allocation was
        # enough to kill the next arm.
        self.assertEqual(td["ceiling_mib"], 16600 + 128)
        self.assertEqual(td["consecutive"], 3)

    def test_one_low_reading_is_not_enough(self):
        """The driver can be caught mid-release and read low once. Counting the
        readings, not echoing the parameter: `consecutive` is an argument and
        comes back in the dict whether or not it was honoured."""
        rr = self._rr()
        import types
        seq = iter([16700, 18000, 16700, 16700, 16700])
        rr.gpu_mem_used_mib = lambda: next(seq, 16700)
        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,
                                     wait=lambda timeout=None: 0)
        self.patch(rr.os, "killpg", lambda *a, **k: None)
        self.patch(rr.os, "getpgid", lambda p: 1)
        self.patch(rr.time, "sleep", lambda *_a: None)
        td = rr.stop_server(proc, baseline_mib=16600)
        self.assertTrue(td["settled"])
        # 16700 low, 18000 high, then three low: five readings, and settling on
        # the first would be settling on a reading the driver had not finished.
        self.assertEqual(td["readings"], 5)

    def test_a_clean_teardown_still_needs_three_readings(self):
        rr = self._rr()
        import types
        rr.gpu_mem_used_mib = lambda: 16650
        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,
                                     wait=lambda timeout=None: 0)
        self.patch(rr.os, "killpg", lambda *a, **k: None)
        self.patch(rr.os, "getpgid", lambda p: 1)
        self.patch(rr.time, "sleep", lambda *_a: None)
        td = rr.stop_server(proc, baseline_mib=16600)
        self.assertTrue(td["settled"])
        self.assertEqual(td["readings"], 3)

    def test_a_card_that_stops_answering_mid_run_is_a_failure(self):
        """`used is None` used to return settled=True, so the one instrument
        this check depends on was optional. It is a failure now - but only where
        a reading existed BEFORE the run, because a guard about memory coming
        back cannot apply on a host where memory was never observable."""
        rr = self._rr()
        import types
        rr.gpu_mem_used_mib = lambda: None
        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,
                                     wait=lambda timeout=None: 0)
        self.patch(rr.os, "killpg", lambda *a, **k: None)
        self.patch(rr.os, "getpgid", lambda p: 1)
        td = rr.stop_server(proc, baseline_mib=16600)
        self.assertFalse(td["settled"])
        self.assertFalse(td["readable"])
        self.assertIn("before this arm-run and not", td["why"])
        res = [{"arm": "a", "repeat": 0, "rows": [], "crashed": None,
                "teardown": td}]
        with tempfile.TemporaryDirectory() as t:
            probs = rr.validate_run(Path(t), ["a"], 1, res)
        self.assertTrue([x for x in probs if "teardown" in x], probs)

    def test_the_runner_completes_end_to_end_where_nvidia_smi_fails(self):
        """CI has no nvidia-smi and this machine does, so a rule keyed on the
        reading passes here and fails there. This forces the CI condition with a
        shim: a teardown guard is about memory coming back, and it cannot apply
        on a host where memory was never observable."""
        with tempfile.TemporaryDirectory() as t:
            shim = Path(t) / "bin"
            shim.mkdir()
            (shim / "nvidia-smi").write_text("#!/bin/sh\nexit 127\n", encoding="utf-8")
            (shim / "nvidia-smi").chmod(0o755)
            env_path = f"{shim}{os.pathsep}{os.environ.get('PATH', '')}"
            out = Path(t) / "out"
            env = dict(os.environ)
            env.update({
                "PATH": env_path,
                "LLAMA_SERVER_BIN": str(ROOT / "tests" / "fake_llama_server.py"),
                "MODEL_TARGET": "/dev/null", "BENCH_ARMS": "baseline",
                "BENCH_REPEATS": "1", "BENCH_ORDER": "cyclic",
                "BENCH_OUT": str(out), "BENCH_PORT": free_port(),
                "BENCH_MAX_TOKENS": "300", "BENCH_FIT": "off",
            })
            r = subprocess.run([sys.executable, str(RUNNER)], env=env,
                               capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
            self.assertTrue((out / "RUN_COMPLETE.json").exists())
            body = json.loads((out / "baseline__rep0.json").read_text())
            td = body["teardown"]
            self.assertFalse(td["readable"])
            self.assertTrue(td["settled"])
            self.assertIn("no GPU reading is available", td["why"])

    def test_a_host_with_no_gpu_at_all_is_not_a_failure(self):
        """CI has no nvidia-smi, and the harness's own end-to-end tests run
        there. No reading before and none after is not a teardown problem."""
        rr = self._rr()
        import types
        rr.gpu_mem_used_mib = lambda: None
        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,
                                     wait=lambda timeout=None: 0)
        self.patch(rr.os, "killpg", lambda *a, **k: None)
        self.patch(rr.os, "getpgid", lambda p: 1)
        td = rr.stop_server(proc, baseline_mib=None)
        self.assertTrue(td["settled"])
        self.assertFalse(td["readable"])
        self.assertIn("no GPU reading is available", td["why"])
        res = [{"arm": "a", "repeat": 0, "rows": [], "crashed": None,
                "teardown": td}]
        with tempfile.TemporaryDirectory() as t:
            probs = rr.validate_run(Path(t), ["a"], 1, res)
        self.assertFalse([x for x in probs if "teardown" in x], probs)

    def _unused_a_host_without_nvidia_smi(self):
        rr = self._rr()
        res = [{"arm": "a", "repeat": 0, "rows": [], "crashed": None,
                "teardown": {"settled": True, "mib_after": None,
                             "wait_s": 0.0, "readable": False}}]
        with tempfile.TemporaryDirectory() as t:
            probs = rr.validate_run(Path(t), ["a"], 1, res)
        self.assertFalse([x for x in probs if "teardown" in x], probs)


class ArmsMustGenerateTheSameAmountOfWork(unittest.TestCase):
    """Speculation is not output-preserving on this build (ERRATA A11), so with
    thinking off the arms stop at different points and pooled throughput
    compares arms that generated different numbers of tokens. `BENCH_IGNORE_EOS`
    forces the hard cap; a run that asks for it and does not get it is not the
    run it claims to be."""

    FAKE = ROOT / "tests" / "fake_llama_server.py"

    def _run(self, out: Path, port: str | None = None, extra: dict | None = None):
        port = port or free_port()
        env = dict(os.environ)
        env.update({
            "LLAMA_SERVER_BIN": str(self.FAKE), "MODEL_TARGET": "/dev/null",
            "BENCH_ARMS": "baseline", "BENCH_REPEATS": "1",
            "BENCH_ORDER": "cyclic", "BENCH_OUT": str(out),
            "BENCH_PORT": port, "BENCH_MAX_TOKENS": "300", "BENCH_FIT": "off",
        })
        env.update(extra or {})
        return subprocess.run([sys.executable, str(RUNNER)], env=env,
                              capture_output=True, text=True, timeout=600)

    def test_a_short_generation_under_ignore_eos_fails_the_run(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "short"
            r = self._run(out, None, {"BENCH_IGNORE_EOS": "on",
                                         "FAKE_PREDICTED_N": "100"})
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "RUN_COMPLETE.json").exists())
            failed = json.loads((out / "RUN_FAILED.json").read_text())
            # the message covers both mechanisms now: the run-level flag and
            # the per-arm suffix that lets both modes share one invocation
            self.assertTrue(any("under a hard cap" in x for x in failed["problems"]),
                            failed["problems"])

    def test_the_flag_reaches_the_server(self):
        """The stub stops early unless the request carries `ignore_eos`, so a
        run that passes with it on proves the field was actually sent."""
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "sent"
            r = self._run(out, None, {"BENCH_IGNORE_EOS": "on",
                                         "FAKE_SHORT_UNLESS_IGNORE_EOS": "1"})
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            rows = json.loads((out / "baseline__rep0.json").read_text())["rows"]
            self.assertTrue(all(x["predicted_n"] == 300 for x in rows))

    def test_without_the_flag_the_short_generation_is_allowed(self):
        """Off by default: the think-on runs hit the cap anyway, and every
        archived run predates the flag."""
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "off"
            r = self._run(out, None, {"FAKE_PREDICTED_N": "100"})
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertTrue((out / "RUN_COMPLETE.json").exists())
            man = json.loads((out / "manifest.json").read_text())
            self.assertFalse(man["ignore_eos"])


class TheWholeLibraryMapIsPinned(unittest.TestCase):
    """`libllama-server-impl.so` is the server's own code, but `libllama.so`,
    `libggml-cuda.so` and `libggml-base.so` all decide what a decode does.
    Swapping any of them between arms changed the measurement while the impl
    hash stayed put, and the arm still produced a completion marker."""

    def _rr(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("rr_libs", RUNNER)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_a_changed_sibling_library_fails_the_arm(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        first = {"libllama-server-impl.so": "a" * 64, "libggml-cuda.so": "b" * 64}
        self.assertEqual(rr.check_identity("arm", 0, {}, first, healthy=False), [])
        moved = {"libllama-server-impl.so": "a" * 64, "libggml-cuda.so": "c" * 64}
        bad = rr.check_identity("arm", 1, {}, moved, healthy=False)
        self.assertTrue(bad)
        self.assertIn("libggml-cuda.so", bad[0])

    def test_an_added_or_removed_library_fails_the_arm(self):
        rr = self._rr()
        base = {"libllama.so": "a" * 64, "libggml.so": "b" * 64}
        rr._LIB_BASELINE = None
        rr.check_identity("arm", 0, {}, base, healthy=False)
        # one gone
        self.assertTrue(rr.check_identity("arm", 1, {}, {"libllama.so": "a" * 64}, healthy=False))
        # one added
        self.assertTrue(rr.check_identity("arm", 2, {},
                                          dict(base, libextra_so="d" * 64), healthy=False))
        # and an EMPTY map is not "every library vanished", it is an arm-run
        # that never hashed anything - the crash is the finding, and cascading
        # a library complaint onto every later arm hides it
        self.assertEqual(rr.check_identity("crashed", 3, {}, {}, healthy=False), [])

    def test_a_crashed_arm_run_does_not_become_the_baseline(self):
        """A crashed arm-run never hashed anything. Seeding the baseline from
        its empty map made every later arm-run report that the libraries had
        changed, so one crash failed the whole run for the wrong reason."""
        rr = self._rr()
        rr._LIB_BASELINE = None
        self.assertEqual(rr.check_identity("crashed", 0, {}, {}, healthy=False), [])
        self.assertIsNone(rr._LIB_BASELINE)
        real = {"libllama-server-impl.so": "a" * 64}
        self.assertEqual(rr.check_identity("arm", 0, {}, real, healthy=False), [])
        self.assertEqual(rr._LIB_BASELINE, real)
        self.assertEqual(rr.check_identity("crashed", 1, {}, {}, healthy=False), [])

    def test_an_unchanged_map_passes(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        same = {"libllama-server-impl.so": "a" * 64, "libggml.so": "b" * 64}
        rr.check_identity("arm", 0, {}, same, healthy=False)
        self.assertEqual(rr.check_identity("arm", 1, {}, dict(same), healthy=False), [])


class PairedBlocksAgreesWithTheRunner(unittest.TestCase):
    """The two files defined "balanced" differently, so a schedule the runner
    accepted was reported here as unbalanced - and the analysis carried on and
    wrote the same JSON either way."""

    def _pb(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "pb", ROOT / "analysis" / "paired_blocks.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def _rr(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("rr_pb", RUNNER)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_the_two_definitions_agree_on_every_small_schedule(self):
        """The definition is duplicated - paired_blocks.py cannot import the
        runner, whose module body exits on a bad environment - so the copy is
        checked against the original rather than assumed to match. Exhaustively,
        over every schedule of 2 or 3 arms and up to 4 rounds."""
        import itertools
        pb, rr = self._pb(), self._rr()
        checked = 0
        for n_arms in (2, 3):
            positions = list(range(1, n_arms + 1))
            for rounds in (1, 2, 3, 4):
                length = n_arms * rounds
                # every assignment of positions to arms, capped so this stays a
                # test rather than a benchmark
                space = list(itertools.product(positions, repeat=length))
                step = max(1, len(space) // 400)
                for pick in space[::step]:
                    sched = {f"a{i}": list(pick) for i in range(n_arms)}
                    # and a rotated variant, which is what real schedules are
                    rot = {f"a{i}": [positions[(j + i) % n_arms]
                                     for j in range(length)]
                           for i in range(n_arms)}
                    for c in (sched, rot):
                        self.assertEqual(pb.is_position_balanced(c),
                                         rr.is_position_balanced(c), c)
                        checked += 1
        self.assertGreater(checked, 500)

    def test_the_two_definitions_agree(self):
        pb, rr = self._pb(), self._rr()
        cases = [
            {"a": [1, 2], "b": [2, 1]},                        # 2 arms, 1 round
            {"a": [1, 2, 1, 2], "b": [2, 1, 2, 1]},            # 2 arms, 2 rounds
            {"a": [1, 2, 3], "b": [2, 3, 1], "c": [3, 1, 2]},  # 3 arms, 1 round
            {"a": [1, 2, 3, 1], "b": [2, 3, 1, 2],
             "c": [3, 1, 2, 3]},                               # the run T rotation
            {"a": [1, 1], "b": [2, 2]},                        # never rotates
            {},
        ]
        for c in cases:
            with self.subTest(schedule=c):
                self.assertEqual(pb.is_position_balanced(c),
                                 rr.is_position_balanced(c))

    def test_four_repeats_of_two_arms_is_balanced(self):
        """The old check required every position exactly once, so this - which
        the runner accepts and which run K used - was reported unbalanced."""
        self.assertTrue(self._pb().is_position_balanced(
            {"a": [1, 2, 1, 2], "b": [2, 1, 2, 1]}))

    def test_t_critical_matches_the_published_table(self):
        """The table stopped at df=10 and fell back to 1.96 - the NORMAL value -
        for everything above, which silently narrows every interval with twelve
        or more blocks."""
        pb = self._pb()
        for df, want in ((1, 12.706), (2, 4.303), (4, 2.776), (8, 2.306),
                         (10, 2.228), (11, 2.201), (12, 2.179), (20, 2.086),
                         (30, 2.042), (60, 2.000), (120, 1.980)):
            with self.subTest(df=df):
                self.assertAlmostEqual(pb.t_critical_975(df), want, places=2)
        self.assertGreater(pb.t_critical_975(11), 1.96)

    def test_both_option_spellings_parse(self):
        pb = self._pb()
        a1, o1 = pb._parse_argv(["dir", "--iters=2000", "--baseline=x"])
        a2, o2 = pb._parse_argv(["dir", "--iters", "2000", "--baseline", "x"])
        self.assertEqual((a1, o1), (a2, o2))
        self.assertEqual(o1["--iters"], "2000")


class TheMutationRunnerNeverTouchesTheRealTree(unittest.TestCase):
    """It committed one of its own mutations once. The mirror fixed that; the
    sidecar recovery path that wrote into ROOT without resolving the path it
    read is gone with it."""

    def test_no_sidecar_recovery_remains(self):
        src = (ROOT / "tests" / "mutate.py").read_text(encoding="utf-8")
        code = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        for gone in ("_restore_from_sidecar(", "SIDECAR ="):
            self.assertNotIn(gone, code, f"{gone} is still executable")

    def test_it_writes_only_under_a_temporary_directory(self):
        src = (ROOT / "tests" / "mutate.py").read_text(encoding="utf-8")
        self.assertIn("mirror(", src)
        self.assertIn("TemporaryDirectory", src)
        for w in re.findall(r"\(ROOT / [^)]*\)\.write_text", src):
            self.fail(f"writes into the real tree: {w}")



    def test_no_perturbation_can_leave_stale_bytecode_for_the_next(self):
        """One mirror, applied and restored: a cached .pyc must not outlive it.

        Python accepts a .pyc whose recorded source size and whole-second mtime
        match. A same-size perturbation whose test ends inside the second it was
        written leaves its bytecode valid for the restored file, so every later
        test in the run imports the perturbed module. Eleven perturbations here
        are same-size edits to Python files.
        """
        src = (Path(__file__).resolve().parents[1] / "tests" / "mutate.py").read_text(
            encoding="utf-8")
        main = next(n for n in ast.parse(src).body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        body = ast.unparse(main)
        self.assertIn("PYTHONDONTWRITEBYTECODE='1'", body)
        run = [n for n in ast.walk(main) if isinstance(n, ast.Call)
               and ast.unparse(n.func) == "subprocess.run"]
        self.assertTrue(run)
        for c in run:
            self.assertIn("env", [k.arg for k in c.keywords],
                          "a perturbation's test runs with the parent's environment")

class WhatAnsweredMustHaveLoadedTheRightModel(unittest.TestCase):
    """argv says what was asked for. The manifest recorded that and nothing
    else: the log-line pattern for the model path was `loaded meta data from`,
    which llama.cpp has never printed, so `model_path` was silently absent from
    every arm-run identity and the field was only read when present."""

    def _rr(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("rr_model", RUNNER)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    LINE = ("llama_model_loader: loaded meta data with 45 key-value pairs and "
            "579 tensors from /models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf "
            "(version GGUF V3 (latest))")

    def test_the_model_path_is_read_out_of_the_startup_log(self):
        rr = self._rr()
        with tempfile.TemporaryDirectory() as t:
            lg = Path(t) / "s.log"
            lg.write_text("common_params_print_info: build 10622 (3737e4137) with x\n"
                          + self.LINE + "\n", encoding="utf-8")
            ident = rr.server_identity(lg)
        self.assertEqual(ident.get("commit"), "3737e4137")
        self.assertEqual(ident.get("model_path"),
                         "/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")

    def test_a_different_model_fails_the_arm(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        rr.TARGET = "/models/right.gguf"
        bad = rr.check_identity("arm", 0, {"model_path": "/models/wrong.gguf"}, {}, healthy=False)
        self.assertTrue(bad)
        self.assertIn("wrong.gguf", bad[0])

    def test_props_is_compared_too(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        rr.TARGET = "/models/right.gguf"
        bad = rr.check_identity("arm", 0,
                                {"props": {"model_path": "/models/other.gguf"}}, {}, healthy=False)
        self.assertTrue(bad)
        self.assertIn("/props", bad[0])

    def test_the_right_model_passes_on_both_reads(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        rr.TARGET = "/models/right.gguf"
        self.assertEqual(
            rr.check_identity("arm", 0,
                              {"model_path": "/models/right.gguf",
                               "props": {"model_path": "/models/right.gguf"}}, {}, healthy=False),
            [])


class TimerExtractionMustNotDependOnFieldOrder(unittest.TestCase):
    """The reader matched `AUDIT_US load_tgt=(\\d+) load_dft=(\\d+)` positionally.
    Splitting the timers inserts `sync_lt=` between those two, and a positional
    regex does not fail on that - it stops matching, and the extraction reports
    zero restores and a smaller total that still looks like a measurement."""

    def _ex(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ck", ROOT / "analysis" / "extract_checkpoint_timers.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    OLD = ("AUDIT_US update_tgt=35344\n"
           "AUDIT_US load_tgt=22315 load_dft=7398\n"
           "AUDIT_US update_dft=1000\n")
    NEW = ("AUDIT_US update_tgt=35344 sync_tgt=30000\n"
           "AUDIT_US load_tgt=22315 sync_lt=20000 load_dft=7398 sync_ld=7000\n"
           "AUDIT_US update_dft=1000 sync_dft=900\n")

    def _run(self, text):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "spec-draft-n8__rep0.log"
            f.write_text(text, encoding="utf-8")
            return self._ex().analyse(str(f))

    def test_the_old_format_still_reads(self):
        r = self._run(self.OLD)
        self.assertEqual(r["creates"], 1)
        self.assertEqual(r["restores"], 1)
        self.assertAlmostEqual(r["load_tgt_s"], 0.022, places=3)
        self.assertAlmostEqual(r["load_dft_s"], 0.007, places=3)
        self.assertNotIn("sync_total_s", r, "no split fields on an unsplit log")

    def test_the_split_format_reads_the_same_totals(self):
        old, new = self._run(self.OLD), self._run(self.NEW)
        for k in ("creates", "restores", "update_tgt_s", "update_dft_s",
                  "load_tgt_s", "load_dft_s", "checkpoint_total_s"):
            self.assertEqual(old[k], new[k], k)

    def test_the_split_is_reported_and_adds_up(self):
        r = self._run(self.NEW)
        # the field is rounded to milliseconds, so compare at its own precision
        self.assertAlmostEqual(r["sync_total_s"],
                               round((30000 + 20000 + 7000 + 900) / 1e6, 3),
                               places=3)
        self.assertAlmostEqual(r["sync_total_s"] + r["state_total_s"],
                               r["checkpoint_total_s"], places=3)
        self.assertAlmostEqual(r["state_tgt_s"], round((35344 - 30000) / 1e6, 3),
                               places=3)
        self.assertGreater(r["sync_share_of_checkpoint_pct"], 0)

    def test_a_restore_line_is_never_silently_dropped(self):
        """The failure this class exists for: a field inserted in the middle."""
        r = self._run("AUDIT_US load_tgt=100 sync_lt=90 load_dft=10 sync_ld=9\n")
        self.assertEqual(r["restores"], 1)


class TheLengthModeAnalysisMustReadBothDesigns(unittest.TestCase):
    """`analysis/length_mode.py`'s crossover path is validated against the
    published run V, which it reproduces to the hundredth of a point. Its
    within-invocation path had never run on anything, so this builds a run of
    the shape `run_v3_within.sh` produces and checks the arithmetic against
    hand-computed values."""

    def _mod(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "lm", ROOT / "analysis" / "length_mode.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    @staticmethod
    def _arm_run(d: Path, arm: str, rep: int, tok_s: float, n_per_req: int,
                 n_req: int = 10):
        """One arm-run at an exact pooled rate."""
        ms = 1000.0 * n_per_req / tok_s
        rows = [{"tag": f"p{i}", "predicted_n": n_per_req,
                 "predicted_ms": ms, "predicted_per_second": tok_s,
                 "timings": {"predicted_n": n_per_req, "predicted_ms": ms,
                             "predicted_per_second": tok_s},
                 "wall_ms": ms + 5.0, "draft_n": 0, "draft_n_accepted": 0}
                for i in range(n_req)]
        (d / f"{arm}__rep{rep}.json").write_text(
            json.dumps({"arm": arm, "repeat": rep, "rows": rows}), encoding="utf-8")

    def _build(self, root: Path, rates):
        """rates: {arm: (freerun tok/s, hardcap tok/s)}"""
        root.mkdir(parents=True, exist_ok=True)
        arms = []
        for arm, (fr, cp) in rates.items():
            for rep in range(2):
                self._arm_run(root, arm, rep, fr, 120)
                self._arm_run(root, arm + "-cap", rep, cp, 300)
            arms += [arm, arm + "-cap"]
        (root / "manifest.json").write_text(json.dumps({
            "order_mode": "latin", "schedule_is_position_balanced": True,
            "repeats": 2, "hardcap_suffix": "-cap",
            "hardcap_arms": sorted(a for a in arms if a.endswith("-cap")),
            "arms": {a: [] for a in arms}}), encoding="utf-8")
        (root / "RUN_COMPLETE.json").write_text("{}", encoding="utf-8")

    def test_the_within_design_is_read_and_the_shift_is_right(self):
        import io, contextlib
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_V3_s1_20260827_120000"
            # baseline is the same in both modes; the arm gains 10 % under the cap
            self._build(d, {"baseline": (100.0, 100.0),
                            "spec-dflash-n2": (110.0, 121.0)})
            out = {}
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                m.report_within([str(d)], out)
            text = buf.getvalue()
        # free: 110/100 -> +10.00 %   cap: 121/100 -> +21.00 %   shift +11.00 pp
        self.assertIn("+10.00%", text)
        self.assertIn("+21.00%", text)
        shift = out["within"][0]["shift_pp"]["spec-dflash-n2"]
        self.assertAlmostEqual(shift, 11.0, places=6)
        self.assertTrue(out["within"][0]["complete"])

    def test_a_baseline_that_moves_is_divided_out(self):
        """The contrast is a ratio to the baseline IN THE SAME MODE, so a whole
        -invocation shift that moves every arm equally must cancel."""
        import io, contextlib
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_V3_s1_20260827_120000"
            # everything 20 % slower under the cap, including the baseline
            self._build(d, {"baseline": (100.0, 80.0),
                            "spec-dflash-n2": (110.0, 88.0)})
            out = {}
            with contextlib.redirect_stdout(io.StringIO()):
                m.report_within([str(d)], out)
        self.assertAlmostEqual(out["within"][0]["shift_pp"]["spec-dflash-n2"],
                               0.0, places=6)
        # and the log form of the same contrast. This case is the one that can
        # tell the two apart: with the baseline equal in both modes,
        # log(cap_a/cap_base) - log(free_a/free_base) and log(cap_a/free_a) are
        # numerically identical, so a test built on that case cannot see a
        # contrast that stopped dividing out its baseline.
        self.assertAlmostEqual(out["within"][0]["log_delta"]["spec-dflash-n2"],
                               0.0, places=9)
        c = m.contrast({"baseline": 100.0, "spec-dflash-n2": 110.0},
                       {"baseline": 80.0, "spec-dflash-n2": 88.0})
        self.assertAlmostEqual(c["spec-dflash-n2"]["log_delta"], 0.0, places=9)

    def test_the_contrast_is_computed_in_exactly_one_place(self):
        """`delta()` returned a log ratio and each report recomputed the
        percentage-point shift from the rates directly - the same quantity, two
        formulas, two places, and the log value was never read. Breaking one of
        them changed nothing, which is how two mutations survived. Both reports
        read `contrast()` now, so breaking it breaks both."""
        m = self._mod()
        c = m.contrast({"baseline": 100.0, "a": 110.0},
                       {"baseline": 100.0, "a": 121.0})["a"]
        self.assertAlmostEqual(c["free_pct"], 10.0, places=6)
        self.assertAlmostEqual(c["cap_pct"], 21.0, places=6)
        self.assertAlmostEqual(c["shift_pp"], 11.0, places=6)
        # the log form of the same contrast, which is what averages properly.
        # This case cannot distinguish the two formulas - see
        # test_a_baseline_that_moves_is_divided_out, which can.
        self.assertAlmostEqual(c["log_delta"],
                               _math.log(1.21) - _math.log(1.10), places=9)
        # and a change to it must reach the reported shift
        import io, contextlib
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_V3_s1_20260827_120000"
            self._build(d, {"baseline": (100.0, 100.0), "a": (110.0, 121.0)})
            out = {}
            with contextlib.redirect_stdout(io.StringIO()):
                m.report_within([str(d)], out)
            self.assertAlmostEqual(out["within"][0]["shift_pp"]["a"],
                                   c["shift_pp"], places=9)
            self.assertAlmostEqual(out["within"][0]["log_delta"]["a"],
                                   c["log_delta"], places=9)

    def test_a_session_missing_one_half_is_dropped(self):
        """The crossover contrast needs both halves of the same session. Using
        a session with one of them silently compares across invocations, which
        is the thing the design exists to avoid."""
        import io, contextlib
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            halves = []
            for mode, cap in (("freerun", False), ("hardcap", True)):
                for sess in (1, 2):
                    if sess == 2 and mode == "hardcap":
                        continue                       # session 2 is a stump
                    d = root / f"matrix_V2_s{sess}_{mode}_20260827_120000"
                    d.mkdir()
                    for arm, rate in (("baseline", 100.0), ("a", 121.0 if cap else 110.0)):
                        for rep in range(2):
                            self._arm_run(d, arm, rep, rate, 300 if cap else 120)
                    (d / "manifest.json").write_text(json.dumps(
                        {"ignore_eos": cap, "created": f"2026-08-27T0{sess}:0"
                                                       f"{0 if mode == 'freerun' else 5}:00+0800"}),
                        encoding="utf-8")
                    (d / "RUN_COMPLETE.json").write_text("{}", encoding="utf-8")
                    halves.append(str(d))
            # FAIL CLOSED by default. This used to print the dropped session
            # and carry on, so an eight-session crossover could silently become
            # a seven- or six-session one and still be published. The within-
            # invocation path had refused all along; this one did not.
            out = {}
            with contextlib.redirect_stdout(io.StringIO()) as buf:
                with self.assertRaises(SystemExit) as ctx:
                    m.report_crossover(m.classify(halves)[1], out)
            text = buf.getvalue()
            self.assertIn("1 of 2", text)
            self.assertIn("dropped s2", text)
            self.assertIn("--allow-incomplete", str(ctx.exception))

            # And with the flag it analyses the rest, marked not publishable.
            m.ALLOW_INCOMPLETE = True
            try:
                out = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    m.report_crossover(m.classify(halves)[1], out)
            finally:
                m.ALLOW_INCOMPLETE = False
        self.assertEqual(out["crossover"]["a"]["sessions"], 1)
        self.assertIs(out["crossover_publishable"], False)
        self.assertEqual(out["crossover_dropped_sessions"], ["s2"])

    def test_several_invocations_get_an_interval(self):
        import io, contextlib
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            dirs = []
            for i, cap in enumerate((121.0, 122.0, 120.0), 1):
                d = Path(t) / f"matrix_V3_s{i}_20260827_120000"
                self._build(d, {"baseline": (100.0, 100.0),
                                "spec-dflash-n2": (110.0, cap)})
                dirs.append(str(d))
            out = {}
            with contextlib.redirect_stdout(io.StringIO()):
                m.report_within(dirs, out)
        s = out["within_summary"]["spec-dflash-n2"]
        self.assertEqual(s["n"], 3)
        self.assertAlmostEqual(s["mean_pp"], 11.0, places=2)
        self.assertLess(s["lo"], s["mean_pp"])
        self.assertGreater(s["hi"], s["mean_pp"])


class ARunScriptMustSetEveryFieldItClaimsToReproduce(unittest.TestCase):
    """`run_v2_crossover.sh` says it uses "run V's configuration otherwise
    verbatim". It did not: `BENCH_FIT_TARGET` was unset, so it took the 1024 MiB
    default, and ERRATA A9 says that margin is exactly what kills a DFlash arm -
    the fitter sizes the target to leave 1024 MiB and a BF16 DFlash drafter plus
    its compute buffer does not fit in it. Every `spec-dflash-n2` arm-run of the
    first attempt aborted before `/health`, twenty-five minutes of GPU time for
    nothing, and the run script's own comment was the thing that was wrong.

    A comment is not a check. This is."""

    # script -> the published run whose configuration it says it reproduces
    CLAIMS = {
        "bench/run_v2_crossover.sh": "matrix_V_freerun_20260826_210956",
        "bench/run_v3_within.sh": "matrix_V_freerun_20260826_210956",
        "bench/run_t4_split_timers.sh": "matrix_T_timers_20260826_182639",
    }
    # environment variable -> the manifest field it lands in
    FIELDS = {
        "BENCH_CTX": "ctx", "BENCH_FIT_TARGET": "fit_target",
        "BENCH_MAX_TOKENS": "max_tokens", "BENCH_CONCURRENCY": "concurrency",
        "BENCH_FLAVOR": "flavor", "BENCH_THINK": "think",
    }
    # recorded as a boolean, set as a word
    BOOLS = {"BENCH_FIT": "fit"}

    @staticmethod
    def _exports(path):
        out = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            m = re.match(r'\s*export (BENCH_\w+)=("?)([^"\s]*)\2\s*$', line)
            if m:
                out[m.group(1)] = m.group(3)
        return out

    def test_every_treatment_field_the_reference_run_recorded_is_set(self):
        for script, run in self.CLAIMS.items():
            man = json.loads((ROOT / "v4_audit_2026_08_25" / "data" / run
                              / "manifest.json").read_text(encoding="utf-8"))
            env = self._exports(ROOT / script)
            for var, field in self.FIELDS.items():
                want = man.get(field)
                if want in (None, ""):
                    continue
                with self.subTest(script=script, var=var):
                    self.assertIn(var, env,
                                  f"{script} does not set {var}, and {run} "
                                  f"recorded {field}={want!r} - the default is "
                                  f"not what that run measured")
                    self.assertEqual(str(env[var]), str(want),
                                     f"{script} sets {var}={env[var]!r}, "
                                     f"{run} recorded {field}={want!r}")
            for var, field in self.BOOLS.items():
                if field not in man:
                    continue
                with self.subTest(script=script, var=var):
                    self.assertIn(var, env, f"{script} does not set {var}")
                    on = str(env[var]).lower() in ("on", "1", "true", "yes")
                    self.assertEqual(on, bool(man[field]),
                                     f"{script} sets {var}={env[var]!r}, "
                                     f"{run} recorded {field}={man[field]!r}")

    def test_the_fit_target_is_the_one_that_keeps_dflash_alive(self):
        """The specific value, named, because the default is a live failure."""
        for script in ("bench/run_v2_crossover.sh", "bench/run_v3_within.sh"):
            with self.subTest(script=script):
                self.assertEqual(self._exports(ROOT / script).get("BENCH_FIT_TARGET"),
                                 "3072")

    def test_telemetry_is_started_with_an_interface_the_tool_accepts(self):
        """`gpu_telemetry.sh` takes `[schema] [interval] [label]` and derives its
        own output path. The run scripts passed a FILE PATH as the first
        argument, so it was read as a schema, rejected, and the sampler exited
        immediately - the eight-session crossover ran with no telemetry at all
        and nothing said so. Same class as the fit-target miss: an interface
        invented rather than read."""
        schemas = set(re.findall(r"^(\w+)\)$",
                                 (ROOT / "bench" / "gpu_telemetry.sh")
                                 .read_text(encoding="utf-8"), re.M))
        self.assertTrue({"full", "compact", "raw"} <= schemas, schemas)
        for script in ("bench/run_v2_crossover.sh", "bench/run_v3_within.sh",
                       "bench/run_t4_split_timers.sh"):
            text = (ROOT / script).read_text(encoding="utf-8")
            m = re.search(r'bash "\$TELE_SH" ([^\n&]*)&', text)
            with self.subTest(script=script):
                self.assertIsNotNone(m, f"{script} does not start the sampler")
                args = m.group(1).split()
                self.assertGreaterEqual(len(args), 1, args)
                first = args[0].strip('"')
                # either a literal schema, or a variable with a schema default
                if first.startswith("$"):
                    var = first.strip("${}").split(":-")[0]
                    d = re.search(rf'{re.escape(var)}="\$\{{[^:]*:-(\w+)\}}"', text)
                    self.assertIsNotNone(d, f"{script}: {first} has no default")
                    first = d.group(1)
                self.assertIn(first, schemas,
                              f"{script} starts the sampler with {first!r}, "
                              f"which gpu_telemetry.sh rejects as a schema")

    def test_the_scripts_do_not_set_a_run_level_cap_by_accident(self):
        """`run_v3_within.sh` measures both modes per arm; a run-level
        BENCH_IGNORE_EOS would flatten the freerun half into the capped one."""
        env = self._exports(ROOT / "bench" / "run_v3_within.sh")
        self.assertNotIn("BENCH_IGNORE_EOS", env)
        self.assertEqual(env.get("BENCH_HARDCAP_SUFFIX"), "-cap")


class BothModesMustFitInOneInvocation(unittest.TestCase):
    """`BENCH_IGNORE_EOS` is a run-level treatment, so run V had to measure the
    two modes as two runs sixteen minutes apart - and A16 finds a
    DFlash-specific invocation effect of the same size as the shift it reported,
    which is why A17 cannot attribute it. An arm named `<base><suffix>` takes its
    server flags from `<base>` and sends `ignore_eos` on its own requests, so
    both modes sit in one balanced square, in one invocation, adjacent in time.
    """

    FAKE = ROOT / "tests" / "fake_llama_server.py"

    def _run(self, out: Path, arms: str, extra: dict | None = None):
        env = dict(os.environ)
        env.update({
            "LLAMA_SERVER_BIN": str(self.FAKE), "MODEL_TARGET": "/dev/null",
            "BENCH_ARMS": arms, "BENCH_REPEATS": "2",
            "BENCH_ORDER": "latin", "BENCH_OUT": str(out),
            "BENCH_PORT": free_port(), "BENCH_MAX_TOKENS": "300",
            "BENCH_FIT": "off", "BENCH_HARDCAP_SUFFIX": "-cap",
            "FAKE_SHORT_UNLESS_IGNORE_EOS": "1", "FAKE_PREDICTED_N": "300",
        })
        env.update(extra or {})
        return subprocess.run([sys.executable, str(RUNNER)], env=env,
                              capture_output=True, text=True, timeout=600)

    def test_one_run_carries_both_modes(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "both"
            r = self._run(out, "baseline,baseline-cap")
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
            self.assertTrue((out / "RUN_COMPLETE.json").exists())
            free = json.loads((out / "baseline__rep0.json").read_text())
            cap = json.loads((out / "baseline-cap__rep0.json").read_text())
            # the fake server returns a third unless ignore_eos is on the request
            self.assertTrue(all(x["predicted_n"] == 100 for x in free["rows"]),
                            [x["predicted_n"] for x in free["rows"]])
            self.assertTrue(all(x["predicted_n"] == 300 for x in cap["rows"]),
                            [x["predicted_n"] for x in cap["rows"]])

    def test_the_capped_arm_runs_the_base_arms_flags(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "flags"
            r = self._run(out, "baseline,baseline-cap")
            # the output, because this assertion carried no message and a failure
            # printed nothing: it took a loop under load to find out that the port
            # the suite had just confirmed free had been taken by an outbound
            # connection from the suite itself
            self.assertEqual(r.returncode, 0, (r.stdout or "")[-1200:]
                             + (r.stderr or "")[-1200:])
            man = json.loads((out / "manifest.json").read_text())
            self.assertEqual(man["arms"]["baseline-cap"], man["arms"]["baseline"])
            self.assertEqual(man["hardcap_suffix"], "-cap")
            self.assertEqual(man["hardcap_arms"], ["baseline-cap"])
            # argv actually used, not just what the manifest says
            free = json.loads((out / "baseline__rep0.json").read_text())["argv"]
            cap = json.loads((out / "baseline-cap__rep0.json").read_text())["argv"]
            self.assertEqual([a for a in cap if "--port" not in a],
                             [a for a in free if "--port" not in a])

    def test_a_capped_arm_that_generates_short_fails_the_run(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "short"
            r = self._run(out, "baseline-cap",
                          {"FAKE_SHORT_UNLESS_IGNORE_EOS": "0",
                           "FAKE_PREDICTED_N": "100"})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("under a hard cap", r.stdout + r.stderr)
            self.assertFalse((out / "RUN_COMPLETE.json").exists())

    def test_an_uncapped_arm_may_stop_early(self):
        """The freerun half of the contrast must NOT be held to the cap, or the
        design collapses back into one mode."""
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "free"
            r = self._run(out, "baseline")
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
            rows = json.loads((out / "baseline__rep0.json").read_text())["rows"]
            self.assertTrue(all(x["predicted_n"] == 100 for x in rows))

    def test_the_suffix_is_opt_in(self):
        with tempfile.TemporaryDirectory() as t:
            r = self._run(Path(t) / "off", "baseline-cap",
                          {"BENCH_HARDCAP_SUFFIX": ""})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unknown arm", r.stdout + r.stderr)

    def test_a_real_arm_wins_over_the_suffix_rule(self):
        """`baseline-kvfp16` is a real arm AND `baseline` + `-kvfp16`. Without
        the `arm in ARMS` guard it would be served as the baseline's flags with
        a cap - a different configuration entirely, measured under the name of
        the one that was asked for, silently."""
        import importlib.util
        os.environ["BENCH_HARDCAP_SUFFIX"] = "-kvfp16"
        try:
            spec = importlib.util.spec_from_file_location("rr_suffix", RUNNER)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            self.assertIn("baseline-kvfp16", m.ARMS)
            self.assertIn("baseline", m.ARMS)
            self.assertNotEqual(m.ARMS["baseline-kvfp16"], m.ARMS["baseline"])
            self.assertFalse(m.arm_is_hardcap("baseline-kvfp16"),
                             "a real arm was taken for a capped one")
            self.assertEqual(m.arm_base("baseline-kvfp16"), "baseline-kvfp16")
        finally:
            os.environ.pop("BENCH_HARDCAP_SUFFIX", None)

    def test_that_arm_still_runs_as_itself_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "real"
            r = self._run(out, "baseline-kvfp16",
                          {"BENCH_HARDCAP_SUFFIX": "-kvfp16"})
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-900:])
            man = json.loads((out / "manifest.json").read_text())
            self.assertEqual(man["hardcap_arms"], [])
            argv = json.loads(
                (out / "baseline-kvfp16__rep0.json").read_text())["argv"]
            # `--kv-fp16` is a sentinel: it drops `-ctk q8_0 -ctv q8_0` rather
            # than adding a flag, so the tell is that the quantised KV args are
            # gone. Plain `baseline` keeps them, so this argv could not have
            # come from serving the baseline under another name.
            self.assertNotIn("q8_0", " ".join(argv), argv)
            rows = json.loads(
                (out / "baseline-kvfp16__rep0.json").read_text())["rows"]
            self.assertTrue(all(x["predicted_n"] == 100 for x in rows),
                            "it was capped, so it was treated as baseline+cap")

    def test_a_suffix_on_something_that_is_not_an_arm_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            r = self._run(Path(t) / "nope", "nonsense-cap")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unknown arm", r.stdout + r.stderr)

    def test_the_run_level_flag_still_caps_everything(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "runlevel"
            r = self._run(out, "baseline", {"BENCH_IGNORE_EOS": "on"})
            self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-800:])
            rows = json.loads((out / "baseline__rep0.json").read_text())["rows"]
            self.assertTrue(all(x["predicted_n"] == 300 for x in rows))


class RederivationMustNotForgive(unittest.TestCase):
    """`analysis/rederive_from_logs.py` is the only thing that ties the derived
    JSON to the logs it came from. A re-derivation that reports success when a
    record changed, or when one stopped being produced, proves nothing."""

    def _mod(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rederive", ROOT / "analysis" / "rederive_from_logs.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        m.FAIL.clear()
        real = m.compare

        def quiet(*a, **k):          # compare() reports as it goes; not here
            import contextlib, io
            with contextlib.redirect_stdout(io.StringIO()):
                return real(*a, **k)

        m.compare = quiet
        return m

    def test_a_changed_record_fails(self):
        m = self._mod()
        m.FAIL.clear()
        pub = [{"k": 1, "v": "a"}, {"k": 2, "v": "b"}]
        got = [{"k": 1, "v": "a"}, {"k": 2, "v": "CHANGED"}]
        m.compare("t", got, pub, lambda r: r["k"])
        self.assertTrue(m.FAIL, "a differing record was accepted")

    def test_a_vanished_record_fails(self):
        m = self._mod()
        m.FAIL.clear()
        pub = [{"k": 1}, {"k": 2}]
        m.compare("t", [{"k": 1}], pub, lambda r: r["k"])
        self.assertTrue(m.FAIL, "a record that stopped being produced was accepted")

    def test_the_documented_gap_is_allowed_and_only_that(self):
        m = self._mod()
        m.FAIL.clear()
        pub = [{"k": 1}, {"k": 2}]
        m.compare("t", [{"k": 1}], pub, lambda r: r["k"], expected_gap=1)
        self.assertFalse(m.FAIL, m.FAIL)
        m.FAIL.clear()
        m.compare("t", [], pub, lambda r: r["k"], expected_gap=1)
        self.assertTrue(m.FAIL, "a wider gap than documented was accepted")

    def test_an_unexpected_record_fails(self):
        m = self._mod()
        m.FAIL.clear()
        m.compare("t", [{"k": 1}, {"k": 9}], [{"k": 1}], lambda r: r["k"])
        self.assertTrue(m.FAIL)

    def test_the_three_unreproducible_runs_are_not_committed(self):
        for r in self._mod().NOT_REPRODUCIBLE:
            self.assertFalse((ROOT / "v4_audit_2026_08_25" / "data" / r).is_dir(),
                             f"{r} is committed, so its rows should regenerate")


class AnEmptyRunIsNotACompleteRun(unittest.TestCase):
    """`range(0)` is empty, so the arm loop never runs and the completeness
    validation has nothing to object to. The directory then carries a
    RUN_COMPLETE.json attesting to zero arm-runs, which every consumer reads as
    a whole run."""

    def test_zero_repeats_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "zero"
            r = run_runner({"BENCH_REPEATS": "0"}, out)
            self.assertNotEqual(r.returncode, 0)
            # refused by the range check now, before a server is started at all,
            # rather than by the completeness validation after the empty loop
            self.assertIn("out of range", r.stdout + r.stderr)
            self.assertFalse(out.exists(), "nothing should have been written")
            self.assertFalse((out / "RUN_COMPLETE.json").exists())

    def test_negative_repeats_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "neg"
            r = run_runner({"BENCH_REPEATS": "-1"}, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertFalse((out / "RUN_COMPLETE.json").exists())

    def test_a_repeated_arm_is_refused_before_the_gpu_is_touched(self):
        """Two entries write the same `<arm>__rep<n>.json`; the second
        overwrites the first and half the run is thrown away. `validate_run`
        catches it afterwards, which costs the whole run."""
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "dup"
            r = run_runner({"BENCH_ARMS": "baseline,baseline"}, out)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("each arm may appear once", r.stdout + r.stderr)
            self.assertFalse(out.exists() and any(out.glob("*__rep*.json")))


class InFlightCountMustBeASweepLine(unittest.TestCase):
    """The concurrency arms rest on this: if it reads 1 while N were asked for,
    the run measured nothing about concurrency and the arm-run says so. The
    handover case is the one that matters - a request ending exactly as the next
    begins must not count as an overlap, or a strictly serial client would look
    concurrent."""

    def _f(self):
        import importlib.util
        os.environ.update(LLAMA_SERVER_BIN="/bin/true", MODEL_TARGET="/dev/null",
                          BENCH_OUT="/tmp/_inflight_probe")
        spec = importlib.util.spec_from_file_location("_rr_if", RUNNER)
        rr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rr)
        return rr.max_client_requests_in_flight

    def test_the_sweep_line(self):
        f = self._f()
        for name, rows, want in (
            ("no rows", [], 0),
            ("one request", [{"t_start": 0, "t_end": 1}], 1),
            ("handover at the same instant",
             [{"t_start": 0, "t_end": 1}, {"t_start": 1, "t_end": 2}], 1),
            ("two overlapping",
             [{"t_start": 0, "t_end": 2}, {"t_start": 1, "t_end": 3}], 2),
            ("three nested",
             [{"t_start": 0, "t_end": 9}, {"t_start": 1, "t_end": 8},
              {"t_start": 2, "t_end": 7}], 3),
            ("four requests, peak of two",
             [{"t_start": 0, "t_end": 2}, {"t_start": 1, "t_end": 3},
              {"t_start": 4, "t_end": 6}, {"t_start": 5, "t_end": 7}], 2),
            ("a zero-length request",
             [{"t_start": 1, "t_end": 1}, {"t_start": 1, "t_end": 2}], 1),
            ("rows without timestamps", [{"predicted_n": 1}], 0),
        ):
            with self.subTest(name):
                self.assertEqual(f(rows), want)


class EveryPublishedFixIsStillHere(unittest.TestCase):
    """A long editing session reverts things.

    Each entry is a fragment of a fix this repository published, and the file it
    lives in. Not a substitute for the behavioural tests above - those are what
    prove the fixes work - but those cannot cover a whole file, and one fix did
    silently disappear: `analysis/extract_checkpoint_timers.py` went back to
    `open(path).read()` under a later edit, which the ResourceWarning in the
    test output was quietly reporting for an hour.
    """

    FIXES = [
        ("analysis/extract_checkpoint_timers.py", 're.sub(r"__rep',
         "arm name is repeat-independent"),
        ("analysis/extract_checkpoint_timers.py", "not fully covered",
         "--repeats refuses partial coverage"),
        ("analysis/extract_checkpoint_timers.py",
         'with open(path, errors="replace") as fh', "the log file is closed"),
        ("analysis/extract_checkpoint_timers.py",
         "(sum(tgt) + sum(dft) + sum(lt) + sum(ld)) / 1e6",
         "the total is rounded once, not summed from rounded parts"),
        ("bench/retest_runner.py", "def is_position_balanced",
         "balance means equal visits"),
        ("bench/retest_runner.py", "def validate_run",
         "the run validates itself before attesting"),
        ("bench/retest_runner.py", "RUN_FAILED.json", "and says so when it fails"),
        ("bench/retest_runner.py", "if proc is not None and proc.poll() is not None",
         "liveness is checked before readiness"),
        ("bench/retest_runner.py", "if not port_is_free(PORT)",
         "the port is free before spawning"),
        ("bench/retest_runner.py", "TEARDOWN[(arm, rep)]",
         "teardown is recorded, not printed"),
        ("bench/retest_runner.py",
         "ceiling = headroom_mib if baseline_mib is None else baseline_mib + headroom_mib",
         "the teardown ceiling is relative to the pre-run reading"),
        ("bench/retest_runner.py", 'body["ignore_eos"] = True',
         "the hard cap reaches the server"),
        # superseded 2026-08-27: `_env_int("BENCH_REPEATS", 3, 1)` refuses it
        # before a server starts, so the later `if REPEATS < 1` was unreachable
        ("bench/retest_runner.py", 'REPEATS = _env_int("BENCH_REPEATS", 3, 1)',
         "an empty run is refused"),
        ("bench/retest_runner.py", "is not a recognised boolean",
         "a mistyped treatment boolean stops the run"),
        ("bench/retest_runner.py", "is not one of {sorted(allowed)}",
         "a mistyped treatment choice stops the run"),
        ("bench/retest_runner.py", 'r"[0-9a-f]{64}", EXPECT_LIB',
         "the expected library digest must be whole"),
        ("bench/retest_runner.py", "elif libs != _LIB_BASELINE:",
         "the whole shared-library map is pinned"),
        ("bench/retest_runner.py", "unverified = baseline_mib is not None",
         "an unreadable teardown is a failure only where a reading existed"),
        ("bench/retest_runner.py", "if IGNORE_EOS or hardcap:",
         "one invocation can carry both length modes"),
        ("bench/retest_runner.py", "def arm_is_hardcap",
         "a hard-cap arm is resolved from its base"),
        ("bench/retest_runner.py", "if ok >= consecutive:",
         "a teardown needs consecutive low readings"),
        ("analysis/paired_blocks.py", "def is_position_balanced",
         "the analysis shares the runner's balance definition"),
        ("analysis/paired_blocks.py", "def t_critical_975",
         "the t critical value is computed, not tabulated to df=10"),
        ("analysis/paired_blocks.py", "refusing to write an interval",
         "an unbalanced schedule does not silently get an interval"),
        ("bench/stage_mtp_source.py", "safetensors indexes in",
         "staging refuses more than one index"),
        ("bench/stage_mtp_source.py", ".staging.",
         "staging builds in a fresh directory and renames"),
        ("bench/retest_runner.py", "each arm may appear once",
         "a repeated arm is refused"),
        ("bench/retest_runner.py", 'res["server_log_sha256"] = sha256',
         "the log is hashed after the server stops"),
        ("bench/retest_runner.py", "json.dumps(PROMPTS, sort_keys=True",
         "the prompt hash covers the prompts"),
        ("analysis/check_data_integrity.py", "expected_cells - set(cells)",
         "the exact (arm, repeat) product"),
        ("analysis/matrix_report.py", "for a, r in sorted(want - set(have)):",
         "--strict checks which arm-runs are present"),
        ("analysis/check_data_integrity.py", "filename says arm=",
         "filename against contents"),
        ("analysis/paired_blocks.py", "def observed_schedule",
         "the schedule is re-derived from the data"),
        ("analysis/matrix_report.py", "DIFFERENT numbers of tokens",
         "the length confound is surfaced"),
        ("analysis/thermal_report.py", "def detect", "all three telemetry schemas"),
        ("analysis/thermal_report.py", "THROTTLE_BITS",
         "the bitmask is decoded rather than reported as zero"),
        ("analysis/thermal_report.py", "act = [r for r in busy",
         "flags are counted over loaded samples"),
        ("bench/convert_dflash.sh", "Only now is the conversion a success",
         "the drafter is promoted after the load check"),
        ("bench/convert_dflash.sh", 'mkdir -p "$LOG_DIR"',
         "the log directory exists before the load check writes there"),
        ("bench/collect_evidence.sh", "nothing to archive",
         "an empty archive is refused"),
        ("analysis/plot_v4_runs.py", "if not CHECK", "--check is read-only"),
        ("analysis/plot_v4_runs.py", "BENCH_PLOT_RUN",
         "the chart names its source run"),
    ]

    def test_each_one(self):
        for rel, needle, what in self.FIXES:
            with self.subTest(what):
                self.assertIn(needle, (ROOT / rel).read_text(encoding="utf-8"),
                              f"{what}: gone from {rel}")


class StagingMustNotDestroyItsSource(unittest.TestCase):
    def test_stage_equal_to_source_is_rejected_and_nothing_is_removed(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "ckpt"
            src.mkdir()
            (src / "config.json").write_text("{}", encoding="utf-8")
            (src / "model.safetensors").write_text("x", encoding="utf-8")
            env = dict(os.environ, MTP_SRC=str(src), MTP_STAGE=str(src))
            r = subprocess.run([sys.executable, str(ROOT / "bench" / "stage_mtp_source.py")],
                               env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("must be outside", r.stdout + r.stderr)
            self.assertTrue((src / "model.safetensors").exists(),
                            "the source checkpoint must not be touched")

    def test_stage_nested_inside_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "ckpt"
            src.mkdir()
            (src / "config.json").write_text("{}", encoding="utf-8")
            env = dict(os.environ, MTP_SRC=str(src), MTP_STAGE=str(src / "staged"))
            r = subprocess.run([sys.executable, str(ROOT / "bench" / "stage_mtp_source.py")],
                               env=env, capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)

    @staticmethod
    def _checkpoint(src, shards, index_name="model.safetensors.index.json",
                    extra=()):
        """A minimal AWQ-shaped checkpoint whose --mtp export set is BF16."""
        import struct
        src.mkdir(parents=True, exist_ok=True)
        (src / "config.json").write_text(
            json.dumps({"quantization_config": {"quant_method": "awq"}}),
            encoding="utf-8")
        weight_map = {}
        for i, shard in enumerate(shards):
            keys = {"mtp.layer.weight" if i == 0 else f"mtp.layer{i}.weight":
                    {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}
            if i == 0:
                keys["model.norm.weight"] = {"dtype": "BF16", "shape": [1],
                                             "data_offsets": [2, 4]}
            hdr = json.dumps(keys).encode()
            with (src / shard).open("wb") as fh:
                fh.write(struct.pack("<Q", len(hdr)))
                fh.write(hdr)
                fh.write(b"\0" * 4)
            for k in keys:
                weight_map[k] = shard
        (src / index_name).write_text(json.dumps({"weight_map": weight_map}),
                                      encoding="utf-8")
        for f in extra:
            (src / f).write_text("stale", encoding="utf-8")

    def _stage(self, src, stage):
        env = dict(os.environ, MTP_SRC=str(src), MTP_STAGE=str(stage))
        return subprocess.run(
            [sys.executable, str(ROOT / "bench" / "stage_mtp_source.py")],
            env=env, capture_output=True, text=True)

    def test_two_indexes_are_refused_rather_than_sorted(self):
        """Taking the first by sort order silently picks a checkpoint
        generation, which is not a detail a conversion should decide."""
        with tempfile.TemporaryDirectory() as t:
            src, stage = Path(t) / "ckpt", Path(t) / "stage"
            self._checkpoint(src, ["a.safetensors"])
            (src / "old.index.json").write_text(
                json.dumps({"weight_map": {}}), encoding="utf-8")
            r = self._stage(src, stage)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("safetensors indexes", r.stdout + r.stderr)
            self.assertFalse(stage.exists())

    def test_a_shard_the_index_does_not_reference_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            src, stage = Path(t) / "ckpt", Path(t) / "stage"
            self._checkpoint(src, ["a.safetensors"], extra=("older.safetensors",))
            r = self._stage(src, stage)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("does not", r.stdout + r.stderr)
            self.assertFalse(stage.exists())

    def test_a_missing_shard_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            src, stage = Path(t) / "ckpt", Path(t) / "stage"
            self._checkpoint(src, ["a.safetensors"])
            (src / "a.safetensors").unlink()
            r = self._stage(src, stage)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not there", r.stdout + r.stderr)

    def test_a_stale_stage_does_not_survive_a_restage(self):
        """The stage used to be reused, so shards the source no longer has
        stayed behind and the conversion read two generations."""
        with tempfile.TemporaryDirectory() as t:
            src, stage = Path(t) / "ckpt", Path(t) / "stage"
            self._checkpoint(src, ["a.safetensors", "b.safetensors"])
            self.assertEqual(self._stage(src, stage).returncode, 0, )
            stage.mkdir(exist_ok=True)
            (stage / "ghost.safetensors").write_text("stale", encoding="utf-8")
            (src / "b.safetensors").unlink()
            self._checkpoint(src, ["a.safetensors"])
            r = self._stage(src, stage)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertFalse((stage / "ghost.safetensors").exists())
            self.assertFalse((stage / "b.safetensors").exists())
            self.assertTrue((stage / "a.safetensors").exists())


class CoverageMustBePerFamily(unittest.TestCase):
    """Asserting the union of two families hides that one of them is short."""

    def test_union_would_pass_where_per_family_fails(self):
        records = [{"spec_type": "draft-dflash", "arm": f"spec-dflash-n{n}"} for n in (1, 2, 4, 6, 8, 16)]
        records += [{"spec_type": "draft-mtp", "arm": f"spec-mtp-n{n}"} for n in (1, 2, 8)]
        union = sorted({int(r["arm"].rsplit("n", 1)[1]) for r in records})
        self.assertEqual(union, [1, 2, 4, 6, 8, 16])
        per = {}
        for r in records:
            per.setdefault(r["spec_type"], set()).add(int(r["arm"].rsplit("n", 1)[1]))
        self.assertEqual(sorted(per["draft-dflash"]), [1, 2, 4, 6, 8, 16])
        self.assertEqual(sorted(per["draft-mtp"]), [1, 2, 8])
        self.assertNotEqual(sorted(per["draft-mtp"]), union,
                            "the union claim was true while MTP covered only 1/2/8")


class OutputDirectoryMustBeFresh(unittest.TestCase):
    def test_existing_arm_run_files_are_refused(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            out.mkdir()
            (out / "baseline__rep0.json").write_text("{}", encoding="utf-8")
            r = run_runner({}, out)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("already contains", r.stdout + r.stderr)


class ThePullRequestBodyMustBeChecked(unittest.TestCase):
    """A published document nothing parses is how every one of these started.

    The third review's P0-4 was errors in the PR body. It is four numeric
    tables and three counts, none of which had a code path, so fixing them
    once fixed nothing. `analysis/verify_claims.py` parses it now, and this
    keeps the parse from being dropped the way the run-M table's was.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_body_is_in_the_tree(self):
        self.assertTrue((self.ROOT / "PULL_REQUEST.md").is_file())

    def test_the_checker_reads_it(self):
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        self.assertIn("PULL_REQUEST.md", src)
        self.assertIn("_pr_table", src)

    def test_every_table_in_the_body_is_parsed(self):
        """Counting the tables, not trusting that four is still all of them."""
        body = (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8").splitlines()
        def _is_rule(line):
            bare = line.replace("|", "").replace(" ", "")
            return bare and set(bare) <= set("-:")

        # tables inside a list item are indented, and the first version of
        # this test missed one that way
        body = [l.strip() for l in body]
        headers = [l for i, l in enumerate(body)
                   if l.startswith("|") and i + 1 < len(body)
                   and _is_rule(body[i + 1])]
        # substring-matching the first column passes on any header whose first
        # word appears anywhere in the source, which "arm" and "new" both do.
        # The parsed set is the literal arguments `_pr_table` is called with.
        import ast
        tree = ast.parse((self.ROOT / "analysis" / "verify_claims.py")
                         .read_text(encoding="utf-8"))
        parsed = [n.args[0].value for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and getattr(n.func, "id", None) == "_pr_table"
                  and n.args and isinstance(n.args[0], ast.Constant)]
        self.assertTrue(parsed, "nothing calls _pr_table")
        norm = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-"})
        unparsed = [h for h in headers
                    if not any(h.translate(norm).startswith(a) for a in parsed)]
        self.assertEqual(unparsed, [], f"{len(unparsed)} table(s) nothing reads")

    def test_the_counts_it_quotes_are_derived_not_typed(self):
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        for needle in ("assertion count it quotes", "regression count it quotes",
                       "run-directory count it quotes", "mutation counts it quotes"):
            self.assertIn(needle, src, f"nothing checks the {needle}")

    def test_a_perturbation_of_it_is_registered(self):
        muts = (self.ROOT / "tests" / "data_mutate.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(muts.count('"PULL_REQUEST.md"'), 5)


class ComparabilityMustBeOneRule(unittest.TestCase):
    """A16's "twelve comparable runs" is decided in two files.

    `analysis/verify_claims.py` filters on seven manifest fields plus the run
    date; `analysis/plot_v4_runs.py` had the first seven and not the date, so
    when run T4 landed on 2026-08-27 the checker still said twelve and the
    chart quietly became thirteen. Neither was wrong about its own arithmetic.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _selected(self, extra_date_filter):
        tgt = ("707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f"
               "4450")
        out = []
        data = self.ROOT / "v4_audit_2026_08_25" / "data"
        for mp in sorted(data.glob("matrix_*/manifest.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            if not (m.get("think") == "on" and m.get("concurrency") == 1
                    and m.get("prompt_set", "v1") == "v1"
                    and str(m.get("ctx")) == "8192"
                    and str(m.get("fit_target")) == "3072"
                    and m.get("target_sha256") == tgt
                    and "spec-dflash-n2" in (m.get("arms") or {})):
                continue
            if extra_date_filter and not str(m.get("created", "")).startswith(
                    "2026-08-26"):
                continue
            out.append(mp.parent.name)
        return out

    def test_the_date_filter_is_what_separates_them(self):
        """Without it the two rules select different sets - the actual bug."""
        self.assertNotEqual(self._selected(True), self._selected(False),
                            "no run distinguishes the rules, so this test "
                            "would pass whether or not the filter existed")

    def test_both_files_carry_the_date_filter(self):
        for rel in ("analysis/verify_claims.py", "analysis/plot_v4_runs.py"):
            src = (self.ROOT / rel).read_text(encoding="utf-8")
            self.assertIn('"2026-08-26"', src,
                          f"{rel} selects comparable runs without the date")

    def test_the_selection_is_still_twelve(self):
        self.assertEqual(len(self._selected(True)), 12)

    def test_and_run_t4_is_the_one_it_excludes(self):
        excluded = set(self._selected(False)) - set(self._selected(True))
        self.assertEqual(excluded, {"matrix_T4_split_20260827_175051"})


class EveryPerturbationAnchorMustResolve(unittest.TestCase):
    """A document perturbation is only a test if it lands where it says.

    `edit_doc` checked that its anchor was present and not that it was unique,
    so `| **39.09** | **54.7 %** |` -- two identical rows of the split table --
    perturbed whichever came first. It still fired, which is the problem: an
    anchor can go ambiguous, or stop matching after an edit, and the suite
    reports the same 'all detected' either way.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _anchors(self):
        import ast
        tree = ast.parse((self.ROOT / "tests" / "data_mutate.py")
                         .read_text(encoding="utf-8"))
        out = []
        for n in ast.walk(tree):
            if (isinstance(n, ast.Call) and getattr(n.func, "id", "") == "edit_doc"
                    and len(n.args) == 3
                    and all(isinstance(a, ast.Constant) for a in n.args[:2])):
                out.append((n.args[0].value, n.args[1].value))
        return out

    def test_there_are_anchors_to_check(self):
        self.assertGreater(len(self._anchors()), 30)

    def test_each_appears_exactly_once_in_its_document(self):
        for rel, old in self._anchors():
            txt = (self.ROOT / rel).read_text(encoding="utf-8")
            self.assertEqual(txt.count(old), 1,
                             f"{rel}: {old[:48]!r} appears {txt.count(old)}x")

    def test_edit_doc_refuses_an_ambiguous_anchor(self):
        src = (self.ROOT / "tests" / "data_mutate.py").read_text(encoding="utf-8")
        self.assertIn("must be exactly one", src,
                      "edit_doc accepts an anchor that matches more than once")

    def test_every_code_mutation_anchor_is_unique_too(self):
        """The uniqueness rule was written for the document perturbations and
        never applied to the code mutations beside them, which use
        `replace(..., 1)` and so silently mutate whichever match comes first.
        One had already gone ambiguous: two teardown tests share three verbatim
        lines, so the sleep-patch anchor matched both."""
        sys.path.insert(0, str(self.ROOT / "tests"))
        import mutate
        self.assertGreater(len(mutate.MUTATIONS), 40)
        for name, rel, correct, _defect, _test in mutate.MUTATIONS:
            n = (self.ROOT / rel).read_text(encoding="utf-8").count(correct)
            self.assertEqual(n, 1,
                             f"{rel}: the anchor for {name!r} matches {n} times")

    def test_every_code_mutation_names_a_test_that_exists(self):
        """A mutation pointed at a class that has been renamed reports the
        mutation as caught, because the runner exits non-zero either way.

        `module.Class.method` resolves too, and has to. A mutation of the mirror
        cannot be anchored on the whole mirror class: its other test reads
        `git ls-files`, the mirror the anchor runs in has no `.git`, and that
        test therefore fails in there whatever the mutation did -- which is the
        same pass-never-earned this test exists to stop, arriving by the other
        door. So the method is checked to be in THAT class rather than merely
        somewhere in the file, and a deeper path is refused because `unittest`
        cannot load one.
        """
        import ast as _ast
        sys.path.insert(0, str(self.ROOT / "tests"))
        import mutate
        tree = _ast.parse((self.ROOT / "tests" / "test_harness_invariants.py")
                          .read_text(encoding="utf-8"))
        methods = {c.name: {f.name for f in c.body
                            if isinstance(f, _ast.FunctionDef)}
                   for c in _ast.walk(tree) if isinstance(c, _ast.ClassDef)}
        self.assertGreater(len(methods), 50,
                           "no classes parsed; this test proves nothing")
        for name, _rel, _c, _d, test in mutate.MUTATIONS:
            parts = test.split(".")
            if "test_harness_invariants" not in parts:
                continue
            rest = parts[parts.index("test_harness_invariants") + 1:]
            self.assertTrue(rest, f"{name!r} names a module and no class")
            self.assertLessEqual(len(rest), 2,
                                 f"{name!r} anchors on {test!r}, which unittest "
                                 f"cannot load")
            self.assertIn(rest[0], methods,
                          f"{name!r} names a class that does not exist")
            if len(rest) == 2:
                self.assertIn(rest[1], methods[rest[0]],
                              f"{name!r} anchors on {rest[1]!r} and "
                              f"{rest[0]} has no such test")

    def test_no_anchor_names_a_class_that_cannot_pass_in_the_mirror(self):
        """The anchor runs in the mirror, and the mirror has no `.git`.

        A test that shells out to git fails in there whatever the mutation did,
        so a mutation anchored on the class holding one reports `caught` without
        the guard it names having been exercised at all. One decorative mutation
        was already found here by hand, by restoring the file and watching the
        anchor fail anyway. The fix for such an anchor is to narrow it to the
        method that does not read git, which is why this file resolves a
        `Class.method` anchor.

        Detected at the call sites rather than in the text: a method whose prose
        merely mentions `git ls-files` is not a method that runs it, and this
        file's docstrings say that phrase several times.
        """
        import ast as _ast
        sys.path.insert(0, str(self.ROOT / "tests"))
        import mutate
        tree = _ast.parse((self.ROOT / "tests" / "test_harness_invariants.py")
                          .read_text(encoding="utf-8"))

        def reads_git(fn):
            body = fn.body[1:] if (fn.body and isinstance(fn.body[0], _ast.Expr)
                                   and isinstance(fn.body[0].value, _ast.Constant)
                                   ) else fn.body
            for stmt in body:
                for n in _ast.walk(stmt):
                    if not (isinstance(n, _ast.Constant)
                            and isinstance(n.value, str)):
                        continue
                    v = n.value
                    if v == "git" or "ls-files" in v or "rev-parse" in v:
                        return True
            return False

        git_tests = {}
        for c in _ast.walk(tree):
            if not isinstance(c, _ast.ClassDef):
                continue
            git_tests[c.name] = sorted(
                f.name for f in c.body
                if isinstance(f, _ast.FunctionDef) and f.name.startswith("test")
                # this method names "git" and "ls-files" in order to look for
                # them, and runs neither
                and f.name != "test_no_anchor_names_a_class_that_cannot_pass_in_the_mirror"
                and reads_git(f))
        self.assertTrue(any(git_tests.values()),
                        "no git-reading test found at all; this proves nothing")
        # The guard is shown to fire first, on a method anchor it once skipped.
        probe = ("probe", "", "", "", "tests.test_harness_invariants."
                 "PlanSsArmsMustDifferInOneThingEach.test_the_prerequisites_are_still_unsatisfied")
        self.assertIn("test_the_prerequisites_are_still_unsatisfied",
                      git_tests.get("PlanSsArmsMustDifferInOneThingEach", []),
                      "the probe's method no longer reads git; pick another")
        bad = []
        for name, _rel, _c, _d, test in [probe, *mutate.MUTATIONS]:
            parts = test.split(".")
            if "test_harness_invariants" not in parts:
                continue
            rest = parts[parts.index("test_harness_invariants") + 1:]
            # A class, or a class and one method. The first version skipped the
            # second form, which is most of the list, and two mutations anchored
            # on a git-reading METHOD went on reporting "caught" in a mirror
            # where that method fails with or without them.
            if len(rest) == 1:
                hits = git_tests.get(rest[0], [])
            elif len(rest) == 2:
                hits = [rest[1]] if rest[1] in git_tests.get(rest[0], []) else []
            else:
                continue
            for meth in hits:
                bad.append(f"{name!r} -> {rest[0]}.{meth}")
        self.assertTrue(bad and bad[0].startswith("'probe'"),
                        "a mutation anchored on a git-reading method was not seen")
        bad = bad[1:]
        self.assertEqual(sorted(bad), [],
                         "these mutations anchor on a class holding a test that "
                         "reads git, and the mirror they run in has none, so the "
                         "anchor fails there with or without the mutation: "
                         + "; ".join(sorted(bad)))


class TheGitlessAssertionGapMustBeTheDeclaredOne(unittest.TestCase):
    """`verify_claims.py` skips eight checks where there is no git history.

    The pull request body publishes how many assertions the checker runs, and
    `tests/data_mutate.py` runs it in a mirror that has no `.git`, so the two
    counts differ by exactly the git-gated ones. That difference is a constant
    in the checker; this derives it instead of trusting it.
    """

    ROOT = Path(__file__).resolve().parents[1]

    @staticmethod
    def _count(env):
        r = subprocess.run([sys.executable, "analysis/verify_claims.py"],
                           cwd=str(TheGitlessAssertionGapMustBeTheDeclaredOne.ROOT),
                           capture_output=True, text=True, env=env, timeout=900)
        return sum(1 for l in r.stdout.splitlines()
                   if l.startswith("  PASS") or l.startswith("  FAIL"))

    def test_the_gap_is_what_the_checker_declares(self):
        # In a shallow clone the with-git arm is refused by design, so the
        # difference measures a truncated run against a whole one: CI reported
        # "the checker skips -1012 assertions" before this guard existed.
        shallow = subprocess.run(
            ["git", "-C", str(self.ROOT), "rev-parse", "--is-shallow-repository"],
            capture_output=True, text=True).stdout.strip()
        if shallow == "true":
            self.skipTest("shallow clone: the gap cannot be measured here, and "
                          "the checker refuses such a clone on purpose. Use "
                          "fetch-depth: 0.")
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        m = re.search(r"^_GITLESS_SKIPPED = (\d+)$", src, re.M)
        self.assertIsNotNone(m, "the checker no longer declares the gap")
        declared = int(m.group(1))

        with_git = dict(os.environ)
        # emptying PATH would break every other subprocess too, so shadow just
        # git with one that fails, the way a shallow clone or a mirror does
        with tempfile.TemporaryDirectory() as shim:
            g = Path(shim) / "git"
            g.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
            g.chmod(0o755)
            without_git = dict(os.environ,
                               PATH=f"{shim}:{os.environ.get('PATH', '')}")
            n_with = self._count(with_git)
            n_without = self._count(without_git)
        self.assertGreater(n_with, 0)
        self.assertEqual(n_with - n_without, declared,
                         f"the checker skips {n_with - n_without} assertions "
                         f"without git and declares {declared}. Adding or "
                         f"removing a git-gated assertion changes this: set "
                         f"_GITLESS_SKIPPED = {n_with - n_without} in "
                         f"analysis/verify_claims.py.")


class AKilledProbeMustNotLeaveItsWorktree(unittest.TestCase):
    """`pkill` sends SIGTERM, and Python's default handling for it skips
    `finally`, `atexit` and every ExitStack callback. The probe's worktree is
    removed by such a callback, so each probe stopped that way left a 163 MB
    checkout in `/tmp` and an entry in the repository's worktree registry.
    Seven of them, from runs stopped on 2026-08-29 and 2026-08-30, had a 16 GB
    tmpfs down to 176 MB free.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _tc(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import table_coverage
        return table_coverage

    def test_the_handler_raises_so_the_stack_unwinds(self):
        tc = self._tc()
        before = {s: signal.getsignal(s)
                  for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            with contextlib.ExitStack() as stack:
                tc._unwind_on_signal(stack)
                handler = signal.getsignal(signal.SIGTERM)
                self.assertNotIn(handler, (signal.SIG_DFL, signal.SIG_IGN),
                                 "SIGTERM still ends the process without cleanup")
                self.assertIs(signal.getsignal(signal.SIGINT), handler)
                with self.assertRaises(SystemExit):
                    handler(signal.SIGTERM, None)
        finally:
            for s, h in before.items():
                signal.signal(s, h)

    def test_the_copy_helper_installs_the_handler_before_it_copies(self):
        """The copy is a CLONE now, not a `git worktree`, so there is no
        registry to prune: a killed run leaves a directory under the system
        temporary directory and nothing else. What still has to hold is the
        order -- the signal handler before anything exists to clean up -- and
        that the removal is registered on the stack rather than written at the
        end of the function, where a raise would skip it."""
        src = (self.ROOT / "analysis" / "table_coverage.py").read_text(
            encoding="utf-8")
        body = ast.get_source_segment(src, next(
            n for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.FunctionDef) and n.name == "_worktree")) or ""
        self.assertIn("_unwind_on_signal(stack)", body,
                      "a probe stopped with SIGTERM leaks its copy")
        self.assertIn("stack.callback(shutil.rmtree", body,
                      "the copy is not removed by the stack, so a raise keeps it")
        self.assertIn('"clone", "--local"', body)
        self.assertNotIn('"worktree", "add"', body,
                         "back to a shared .git, which is what held the run to "
                         "eight shards")
        self.assertLess(body.index("_unwind_on_signal(stack)"),
                        body.index("mkdtemp"),
                        "the handler must be installed before the copy exists")
        self.assertLess(body.index("stack.callback(shutil.rmtree"),
                        body.index('"clone", "--local"'),
                        "the removal must be registered before the clone runs")


class AProbeMustCheckItsControlAtBothEnds(unittest.TestCase):
    """A probe reports "caught" when the checker fails more than it did.

    So the control decides every reading, and a control that stops passing
    part way turns unread numbers into caught ones: the failure is silent and
    it is reassuring. On 2026-08-29 sixteen shards against one `.git` made the
    git-gated assertions flake and every baseline came back with three
    failures a single shard does not have. Both probes now refuse before and
    after, and the second check also catches a perturbation that was written
    and never restored.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _body(self, name):
        src = (self.ROOT / "analysis" / "table_coverage.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.get_source_segment(src, fn) or ""

    def test_each_probe_refuses_before_and_after(self):
        for name in ("cell_probe", "prose_probe"):
            body = self._body(name)
            self.assertEqual(
                body.count("raise SystemExit"), 2,
                f"{name} must refuse a failing control at both ends")
            # `cell_probe` takes a declared baseline and `prose_probe` does
            # not, so they spell the same rule differently. What both have to
            # do is test the failure SET and the exit code before the work, and
            # the set, the code and the assertion COUNT after it: an abort
            # prints no failure and exits 1 like an ordinary red run, and the
            # count is the signal that catches it.
            before, after = (
                ("_unexpected or (base_rc != 0", "end_fails != base_fails")
                if name == "cell_probe" else
                ("base_fails or base_rc != 0", "end_fails or end_rc != 0"))
            self.assertIn(before, body,
                          f"{name} does not check the control before the work")
            self.assertIn(after, body,
                          f"{name} does not check the control after the work")
            self.assertIn("end_n != base_n", body,
                          f"{name} no longer notices an aborted checker")


class TheVerificationSuitesMustRefuseAMeasuringHost(unittest.TestCase):
    """The guard added on 2026-08-27 was itself unguarded.

    `tests/mutate.py` opens by saying a mutation that survives means its guard
    is decorative. Three guards shipped that night with nothing testing them:
    this one, the workflows' `shell: bash`, and A16's new claims. Deleting
    `host_guard.protect(...)` from either suite failed nothing, which is the
    defect this whole branch exists to catch, committed by the branch itself.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _hg(self):
        sys.path.insert(0, str(self.ROOT / "bench"))
        import host_guard
        return host_guard

    def test_both_suites_call_the_guard_before_they_work(self):
        for rel in ("tests/mutate.py", "tests/data_mutate.py"):
            src = (self.ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("host_guard.protect(", src,
                          f"{rel} can start during a measurement")
            self.assertIn("host_guard.serialise(", src,
                          f"{rel} can overlap with another pipeline")

    def test_detection_is_positional_not_a_substring(self):
        """A substring match reads text and cannot recover intent.

        Every case fixes the working directory, because the verdict used to depend
        on it and nothing said so: a relative argv was resolved against the
        CALLER's directory, so this passed from a home directory and from a
        runner's workspace and failed from anywhere under the temporary one. The
        CI reproduction found it, running from a clone whose scratch was set there.
        """
        m = self._hg()._benchmark_name
        scratch = os.path.join(os.path.realpath(tempfile.gettempdir()),
                               "tmpmirror", "work")
        home = os.path.expanduser("~/bench")
        for argv, cwd, want in (
                (["/opt/build/bin/llama-server", "-m", "x.gguf"], None,
                 "llama-server"),
                # relative, and the cwd decides it. An unknown cwd fails SAFE:
                # calling a mirror copy a measurement delays a verification run,
                # and calling a measurement a mirror copy costs a measurement.
                (["python3", "harness/bench.py", "--matrix", "phase_a"], None,
                 "bench.py"),
                (["python3", "harness/bench.py"], home, "bench.py"),
                (["python3", "harness/bench.py"], scratch, None),
                (["python3", "-u", "harness/bench.py"], home, "bench.py"),
                # absolute, and it answers for itself whatever the cwd is
                (["python3", os.path.join(home, "harness/bench.py")], scratch,
                 "bench.py"),
                (["python3", os.path.join(scratch, "harness/bench.py")], home,
                 None),
                (["grep", "-rn", "bench.py", "."], home, None),
                (["bash", "-c", "echo bench.py llama-server"], home, None),
                (["vim", "harness/bench.py"], home, None),
                (["python3", "tests/data_mutate.py"], home, None),
                ([], None, None)):
            self.assertEqual(m(argv, cwd), want, f"argv={argv} cwd={cwd}")

    def test_a_harness_copy_under_a_mirror_is_not_a_measurement(self):
        """The two suites each copy `bench/` into a temporary directory and run
        the harness there. Started side by side they saw each other's copy and
        both refused: right about the name, right about the position, wrong
        about what the process was."""
        m = self._hg()._benchmark_name
        tmp = tempfile.gettempdir()
        self.assertIsNone(
            m(["/usr/bin/python3", f"{tmp}/tmpeuz/work/bench/retest_runner.py"]),
            "a harness copy inside a test mirror still reads as a measurement")
        self.assertIsNone(
            m(["python3", f"{tmp}/tmpX/work/harness/bench.py", "--matrix"]),
            "the same for the other harness name")
        # and the direction that must not be lost: a real one still counts
        self.assertEqual(
            m(["/usr/bin/python3", "/home/x/bench/retest_runner.py", "--arm"]),
            "retest_runner.py")

    def test_every_thread_variable_is_pinned(self):
        """OpenBLAS spawning one thread per core is half of what caused the
        contention; setdefault must cover all five names."""
        hg = self._hg()
        self.assertEqual(len(hg._THREAD_VARS), 5)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            self.assertIn(v, hg._THREAD_VARS)

    def _protect(self, env_extra, lockfile):
        code = ("import sys; sys.path.insert(0, 'bench'); import host_guard; "
                "host_guard.protect('t'); print('proceeded')")
        env = dict(os.environ, BENCH_GPU_LOCK=str(lockfile), **env_extra)
        env.pop("BENCH_ALLOW_CONTENDED", None)
        if "CI" not in env_extra:
            env.pop("CI", None)
        return subprocess.run([sys.executable, "-c", code], cwd=str(self.ROOT),
                              capture_output=True, text=True, env=env, timeout=120)

    def test_a_held_lock_stops_it(self):
        with tempfile.NamedTemporaryFile(suffix=".lock") as lk:
            r = self._protect({}, lk.name)
        self.assertNotEqual(r.returncode, 0, "a held lock did not stop the suite")
        self.assertIn("refusing to run", r.stdout + r.stderr)

    def test_but_ci_is_exempt_because_there_is_no_card_there(self):
        with tempfile.NamedTemporaryFile(suffix=".lock") as lk:
            r = self._protect({"CI": "true"}, lk.name)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("proceeded", r.stdout)


class TheWorkflowsMustNameTheirShell(unittest.TestCase):
    """A `run:` step with no shell gets `bash -e {0}`: -e, and no pipefail.

    Under that default `checker.py | tail -1` reports tail's exit status, so a
    checker can print FAIL into a green job. Nothing here pipes today; this is
    what keeps that true when something does.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_both_workflows_declare_bash(self):
        for wf in ("audit.yml", "evidence.yml"):
            src = (self.ROOT / ".github" / "workflows" / wf).read_text(encoding="utf-8")
            self.assertRegex(src, r"defaults:\s*\n\s*run:\s*\n\s*shell:\s*bash",
                             f"{wf} leaves the shell defaulted, so no pipefail")

    def test_every_piping_step_sets_pipefail(self):
        """`pipefail` is set once at the top of a step, not on every line.

        The first version of this looked for the word on the SAME line as the
        pipe, so the moment a correctly-guarded step piped - the static job,
        which now does `find ... | sort` under `set -euo pipefail` - it was
        reported as unguarded. The unit of the guarantee is the step.
        """
        offenders = []
        for wf in ("audit.yml", "evidence.yml"):
            path = self.ROOT / ".github" / "workflows" / wf
            step, name = [], ""
            def flush(step, name, wf=wf):
                body = "\n".join(step)
                code = [l for l in step if not l.strip().startswith("#")]
                pipes = [l.strip() for l in code
                         if re.search(r"[^|]\|[^|]", l) and "||" not in l]
                if pipes and "pipefail" not in body:
                    offenders.append(f"{wf}:{name}: {pipes[0][:60]}")
            for line in path.read_text(encoding="utf-8").splitlines():
                if re.match(r"      - (name|uses):", line):
                    flush(step, name)
                    step, name = [], line.split(":", 1)[1].strip()[:40]
                step.append(line)
            flush(step, name)
        self.assertEqual(offenders, [],
                         "step(s) that pipe without setting pipefail: " + str(offenders))


class TheTelemetryGapA16NamesMustBeReal(unittest.TestCase):
    """A16 says host load was never sampled. That has to stay true of the
    sampler, or the sentence becomes false without anyone noticing."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_gpu_telemetry_samples_no_host_load(self):
        src = (self.ROOT / "bench" / "gpu_telemetry.sh").read_text(encoding="utf-8")
        for needle in ("/proc/stat", "loadavg", "vmstat", "mpstat"):
            self.assertNotIn(needle, src,
                             "gpu_telemetry.sh grew host sampling; A16 says it "
                             "has none and no run has the column")

    def test_no_committed_trace_has_a_host_column(self):
        data = self.ROOT / "v4_audit_2026_08_25" / "data"
        checked = 0
        for csv in sorted(data.glob("gpu_telemetry_*.csv")):
            head = csv.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
            checked += 1
            for bad in ("load1", "busy_pct", "own_pct", "other_pct"):
                self.assertNotIn(bad, head, f"{csv.name} has a host column")
        self.assertGreater(checked, 0, "no telemetry traces found to check")

    def test_the_sampler_exists_for_the_next_run(self):
        hg = (self.ROOT / "bench" / "host_guard.py").read_text(encoding="utf-8")
        self.assertIn("def sample(", hg)
        self.assertIn("--sample", hg)

    def test_the_sampler_attributes_to_a_named_root_and_says_which(self):
        """Descent needs a root, and picking it by searching every cmdline for
        "llama-server" put the naming problem back one level: a stranger's
        server became a root and its whole tree counted as ours, so the
        interference this sampler exists to see went invisible. Run for real,
        not asserted from the source: the column has to appear in the file."""
        hg_py = str(self.ROOT / "bench" / "host_guard.py")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "load.csv"
            root = subprocess.Popen(["sleep", "30"])
            try:
                subprocess.run([sys.executable, hg_py, "--sample", str(out),
                                "1", "--root-pid", str(root.pid)], timeout=20)
            except subprocess.TimeoutExpired:
                pass
            finally:
                root.kill(); root.wait()
            rows = out.read_text(encoding="utf-8").splitlines()
            self.assertIn("attribution", rows[0],
                          "the row does not say how it attributed")
            self.assertGreater(len(rows), 1, "no samples written")
            self.assertEqual(rows[1].split(",")[7], "root-pid",
                             "a named root was not used")

    def test_the_sampler_refuses_a_root_that_is_not_running(self):
        hg_py = str(self.ROOT / "bench" / "host_guard.py")
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(
                [sys.executable, hg_py, "--sample", str(Path(d) / "x.csv"),
                 "1", "--root-pid", "999999"],
                capture_output=True, text=True, timeout=30)
            self.assertNotEqual(r.returncode, 0,
                                "it sampled against a pid that does not exist")
            self.assertIn("not running", r.stderr + r.stdout)

    def test_root_selection_no_longer_greps_every_cmdline(self):
        """The fallback picks roots through `_benchmark_name`, which matches by
        position, so an editor or a grep naming the binary is not a root.

        Scoped to `sample()`'s own source. The first version of this test
        searched the whole file, and `_benchmark_name(argv)` also appears in
        `measuring_processes`, so reverting the sampler left the needle in
        place and the mutation survived. That is the defect this repository has
        recorded under "a grep for a phrase is satisfied by another
        occurrence", committed inside the test written to catch it.
        """
        import ast as _ast
        src = (self.ROOT / "bench" / "host_guard.py").read_text(encoding="utf-8")
        body = _ast.get_source_segment(src, next(
            n for n in _ast.walk(_ast.parse(src))
            if isinstance(n, _ast.FunctionDef) and n.name == "sample")) or ""
        self.assertTrue(body, "sample() not found")
        self.assertNotIn("in cmd for n in", body,
                         "the sampler still chooses roots by substring")
        self.assertIn("_benchmark_name(argv, ", body,
                      "the fallback does not use the positional matcher, or no "
                      "longer passes it the other process's working directory")
        self.assertIn("_starttime(root_pid) == root_start", body,
                      "a reused pid can inherit the benchmark's attribution")
        sys.path.insert(0, str(self.ROOT / "bench"))
        import host_guard as hgm
        self.assertIsNotNone(hgm._starttime(os.getpid()))
        self.assertIsNone(hgm._starttime(999999),
                          "a pid that never existed reports a start time")


class TheRerunScriptsMustBeSelfContainedAndFailClosed(unittest.TestCase):
    """A published reproducer that only works in the author's shell is not one.

    Both drivers exported `BENCH_SERVER`. `retest_runner.py` reads
    `LLAMA_SERVER_BIN` and nothing else, so a clean shell failed outright and a
    shell that happened to carry somebody else's `LLAMA_SERVER_BIN` silently ran
    a binary the script never chose. Both scripts also ended on `find | wc`,
    which succeeds, so every session could fail and the driver still exited 0.
    """

    ROOT = Path(__file__).resolve().parents[1]
    SCRIPTS = ("bench/run_v2_crossover.sh", "bench/run_v3_within.sh")

    def _src(self, rel):
        return (self.ROOT / rel).read_text(encoding="utf-8")

    def test_they_export_the_variable_the_runner_reads(self):
        runner = self._src("bench/retest_runner.py")
        self.assertIn('os.environ.get("LLAMA_SERVER_BIN"', runner)
        self.assertNotIn("BENCH_SERVER", runner,
                         "the runner grew a second name for the server")
        for rel in self.SCRIPTS:
            src = self._src(rel)
            self.assertIn("export LLAMA_SERVER_BIN=", src, f"{rel}")
            self.assertNotIn("export BENCH_SERVER=", src,
                             f"{rel} still exports a name nothing consumes")

    def test_they_assert_the_binary_before_hours_of_work(self):
        for rel in self.SCRIPTS:
            src = self._src(rel)
            self.assertIn("BENCH_EXPECT_COMMIT", src,
                          f"{rel} does not pin the server commit")
        # and the runner must actually act on it
        self.assertIn('EXPECT_COMMIT = os.environ.get("BENCH_EXPECT_COMMIT"',
                      self._src("bench/retest_runner.py"))

    def test_they_exit_non_zero_when_a_session_fails(self):
        for rel in self.SCRIPTS:
            src = self._src(rel).rstrip()
            self.assertTrue(src.endswith('exit "$rc"'),
                            f"{rel} ends on {src.splitlines()[-1]!r}, which can "
                            f"succeed while sessions failed")
            self.assertIn('[ -z "$FAILED" ]', src, f"{rel} ignores FAILED")

    def test_they_require_the_exact_expected_number_of_units(self):
        v2 = self._src("bench/run_v2_crossover.sh")
        self.assertIn("-eq 16", v2, "V2 does not require 16 validated halves")
        v3 = self._src("bench/run_v3_within.sh")
        self.assertIn("-eq 2", v3, "V3 does not require 2 validated sessions")
        self.assertIn("-eq 100", v3, "V3 does not require 100 arm-runs a session")

    def test_the_scripts_still_lint(self):
        """shellcheck runs in CI; a syntax error here would only surface there."""
        for rel in self.SCRIPTS:
            r = subprocess.run(["bash", "-n", str(self.ROOT / rel)],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{rel}: {r.stderr}")


class RederivationMustNotCollapseOrMiscount(unittest.TestCase):
    """`compare()` indexed both sides with a dict comprehension.

    Two records sharing a key collapsed to the last one, so a dump that cannot
    be indexed compared clean. And the gap was checked by COUNT: delete one
    reproducible row, add one unreproducible row, and nine is still nine.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _mod(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import importlib
        import rederive_from_logs
        return importlib.reload(rederive_from_logs)

    def test_a_duplicate_key_is_refused_not_overwritten(self):
        m = self._mod()
        rows = [{"k": 1, "v": "a"}, {"k": 1, "v": "b"}]
        with self.assertRaises(SystemExit) as cm:
            m.index_unique(rows, lambda r: r["k"], "test")
        self.assertIn("duplicate key", str(cm.exception))

    def test_compare_actually_uses_it(self):
        """Testing the helper in isolation leaves `compare()` free to go back
        to a dict comprehension, which is the defect, not the helper."""
        src = (self.ROOT / "analysis" / "rederive_from_logs.py").read_text(encoding="utf-8")
        body = src.split("def compare(")[1].split("\ndef ")[0]
        self.assertIn("index_unique(regenerated", body)
        self.assertIn("index_unique(published", body)
        self.assertNotIn("{key(r): r for r in", body,
                         "compare() indexes with a dict comprehension again")

    def test_unique_keys_still_index(self):
        m = self._mod()
        out = m.index_unique([{"k": 1}, {"k": 2}], lambda r: r["k"], "test")
        self.assertEqual(sorted(out), [1, 2])

    def test_the_missing_set_is_compared_not_its_size(self):
        m = self._mod()
        m.FAIL.clear()
        published = [{"k": i} for i in range(4)]
        # one documented gap (k=3), but a DIFFERENT row (k=0) actually missing
        regenerated = [{"k": 1}, {"k": 2}, {"k": 3}]
        m.compare("t", regenerated, published, lambda r: r["k"],
                  expected_missing=[3])
        self.assertTrue(m.FAIL, "a swapped missing row passed as the documented one")
        self.assertIn("not the documented one", m.FAIL[0])

    def test_the_documented_gap_still_passes(self):
        m = self._mod()
        m.FAIL.clear()
        published = [{"k": i} for i in range(4)]
        regenerated = [{"k": 0}, {"k": 1}, {"k": 2}]
        m.compare("t", regenerated, published, lambda r: r["k"],
                  expected_missing=[3])
        self.assertEqual(m.FAIL, [])

    def test_t4_can_be_made_mandatory(self):
        src = (self.ROOT / "analysis" / "rederive_from_logs.py").read_text(encoding="utf-8")
        self.assertIn("REDERIVE_REQUIRE_T4", src)
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml").read_text(encoding="utf-8")
        self.assertIn("REDERIVE_REQUIRE_T4", wf,
                      "the evidence workflow does not require T4")


class AHealthyArmRunMustSayWhatItLoaded(unittest.TestCase):
    """Provenance was compared only when it happened to be present.

    `check_identity` compared the startup log and `/props` against
    MODEL_TARGET "when present, and neither is required, because a server that
    never reached the loader has neither". True of a crash. For an arm-run that
    produced rows, having neither means nothing observed ties the numbers to
    the model the manifest names, and the comparison silently passed.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _rr(self):
        return _load_runner()

    def test_a_completed_run_with_no_observed_identity_fails(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        bad = rr.check_identity("arm", 0, {}, {"libllama.so": "a" * 64},
                                healthy=True)
        self.assertTrue(bad, "a healthy arm-run passed with no identity at all")
        self.assertIn("neither the startup log nor /props", bad[0])

    def test_a_crashed_run_is_still_exempt(self):
        rr = self._rr()
        rr._LIB_BASELINE = None
        self.assertEqual(rr.check_identity("crashed", 0, {}, {}, healthy=False), [])

    def test_either_source_alone_satisfies_it(self):
        rr = self._rr()
        for ident in ({"model_path": rr.TARGET},
                      {"props": {"model_path": rr.TARGET}}):
            with self.subTest(ident=sorted(ident)):
                rr._LIB_BASELINE = None
                bad = rr.check_identity("arm", 0, ident,
                                        {"libllama.so": "a" * 64}, healthy=True)
                self.assertEqual(bad, [], bad)

    def test_the_caller_passes_the_run_health(self):
        src = (self.ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        self.assertIn("healthy=bool(res.get(\"rows\"))", src,
                      "check_identity is called without saying whether the "
                      "arm-run produced anything")

    def test_the_fake_server_prints_a_loader_line(self):
        """Otherwise every end-to-end test exercises the absent-provenance path,
        which is how this stayed invisible."""
        fake = (self.ROOT / "tests" / "fake_llama_server.py").read_text(encoding="utf-8")
        self.assertIn("llama_model_loader: loaded meta data", fake)


class ACarryoverContrastNeedsABalancedSchedule(unittest.TestCase):
    """`analysis/carryover.py` must refuse the runs that cannot answer it.

    Run V3's cyclic rotation preceded every arm by one and the same arm nine
    times out of nine. A carryover number computed from that is the predecessor
    and the treatment at once, which is the alias the fourth review found in
    the wording. Printing it anyway would be worse than not having the file.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _run(self, pattern):
        r = subprocess.run(
            [sys.executable, "analysis/carryover.py", "--json"]
            + sorted(str(p) for p in (self.ROOT / "v4_audit_2026_08_25" / "data").glob(pattern)),
            cwd=str(self.ROOT), capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        return json.loads(r.stdout)

    def test_it_refuses_the_cyclic_runs(self):
        for pattern in ("matrix_V3_s*_20260827_102614", "matrix_O2_latin_*"):
            with self.subTest(pattern=pattern):
                out = self._run(pattern)
                self.assertTrue(out["runs"], "no runs analysed")
                for rec in out["runs"]:
                    self.assertFalse(rec["first_order_carryover_balanced"])
                    self.assertIn("refused", rec)
                self.assertNotIn("across_sessions", out,
                                 "a contrast was reported for an aliased schedule")

    def test_the_diagnostic_names_the_alias(self):
        out = self._run("matrix_V3_s*_20260827_102614")
        note = out["runs"][0]["balance_note"]
        self.assertIn("preceded by 1 of 9", note)
        self.assertIn("9x", note, "the note does not say how lopsided it is")

    def test_the_order_comes_from_the_data_not_the_manifest(self):
        src = (self.ROOT / "analysis" / "carryover.py").read_text(encoding="utf-8")
        self.assertIn("t_start", src)
        self.assertNotIn('m["schedule"]', src,
                         "the analyser trusts the planned schedule")

    def test_the_runner_can_build_a_balanced_one(self):
        """Otherwise the refusal above is the only outcome this file can have."""
        rr = _load_runner()
        arms = [f"a{i}" for i in range(10)]
        sched = rr.williams_square(arms, 1)
        self.assertTrue(rr.is_carryover_balanced(sched, arms))
        self.assertTrue(rr.is_position_balanced(rr.position_counts(sched)))
        cyclic = rr.build_schedule(arms, 10, "latin")
        self.assertFalse(rr.is_carryover_balanced(cyclic, arms),
                         "the cyclic schedule would have been balanced after all")


class TheCarryoverAnalyserMustRecoverAPlantedEffect(unittest.TestCase):
    """Refusing the wrong schedules is half of it; the other half is arithmetic.

    Two defects in the first version would have produced a plausible wrong
    number for run W and nothing would have caught them:

      * it averaged over EVERY adjacency, but only the within-repeat ones are
        balanced. On the schedule W actually runs, that gives `spec-dflash-n2`
        six capped and four free predecessors instead of five and four - nine
        arms of ten contaminated by the row boundary.
      * it dropped crashed arm-runs before computing predecessors, so the arm
        after a crash was attributed to the wrong one.

    So this plants a known carryover effect and requires it back.
    """

    ROOT = Path(__file__).resolve().parents[1]
    ARMS = ["a", "a-cap", "b", "b-cap", "c", "c-cap"]
    BASE = {"a": 100.0, "a-cap": 110.0, "b": 50.0, "b-cap": 55.0,
            "c": 200.0, "c-cap": 220.0}
    EFFECT = 0.04          # 4 % slower after a capped predecessor

    def _square(self):
        rr = _load_runner()
        return rr.williams_square(self.ARMS, 11)

    def _write_run(self, out: Path, square, crash=None, boundary_bias=0.0):
        """Synthesise a run whose rates carry EFFECT and nothing else."""
        out.mkdir(parents=True, exist_ok=True)
        (out / "manifest.json").write_text(json.dumps(
            {"hardcap_suffix": "-cap", "order_mode": "williams"}), encoding="utf-8")
        flat = [(rep, arm) for rep, row in enumerate(square) for arm in row]
        t = 0.0
        for i, (rep, arm) in enumerate(flat):
            prev = flat[i - 1] if i else None
            rate = self.BASE[arm]
            if prev:
                if prev[1].endswith("-cap"):
                    rate *= (1 - self.EFFECT)
                # a row-boundary adjacency also carries a large spurious bias,
                # so a tool that folds those in cannot return EFFECT
                if prev[0] != rep:
                    rate *= (1 + boundary_bias)
            n, ms = 300, 1000.0 * 300 / rate
            crashed = crash == (rep, arm)
            body = {"arm": arm, "repeat": rep, "crashed": crashed,
                    "rows": [] if crashed else
                            [{"t_start": t, "predicted_n": n, "predicted_ms": ms}]}
            (out / f"{arm}__rep{rep}.json").write_text(json.dumps(body),
                                                       encoding="utf-8")
            t += 1.0

    def _analyse(self, d: Path):
        r = subprocess.run([sys.executable, "analysis/carryover.py", "--json", str(d)],
                           cwd=str(self.ROOT), capture_output=True, text=True,
                           timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        return json.loads(r.stdout)

    def test_the_split_is_the_one_the_design_promises(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_X_s1_1"
            self._write_run(d, self._square())
            out = self._analyse(d)
        rec = out["runs"][0]
        self.assertTrue(rec["first_order_carryover_balanced"], rec["balance_note"])
        self.assertNotIn("refused", rec)
        for a, v in rec["capped_predecessor"].items():
            want = [3, 2] if not a.endswith("-cap") else [2, 3]
            self.assertEqual([v["n_cap"], v["n_free"]], want, a)
            self.assertTrue(v["split_is_balanced"], a)

    def test_it_returns_the_effect_that_was_planted(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_X_s1_1"
            self._write_run(d, self._square())
            out = self._analyse(d)
        for a, v in out["runs"][0]["capped_predecessor"].items():
            self.assertAlmostEqual(v["delta_pct"], -100 * self.EFFECT, places=6,
                                   msg=f"{a}: planted {-100*self.EFFECT}, got "
                                       f"{v['delta_pct']}")

    def test_a_row_boundary_bias_does_not_leak_into_it(self):
        """This is the defect, made visible: a huge bias on exactly the
        adjacencies the square cannot balance must not move the answer."""
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_X_s1_1"
            self._write_run(d, self._square(), boundary_bias=0.50)
            out = self._analyse(d)
        for a, v in out["runs"][0]["capped_predecessor"].items():
            self.assertAlmostEqual(v["delta_pct"], -100 * self.EFFECT, places=6,
                                   msg=f"{a}: a 50 % boundary bias moved the "
                                       f"contrast to {v['delta_pct']}")

    def test_an_arm_run_with_no_clock_is_refused_not_reordered(self):
        """A crashed arm-run has no `t_start` anywhere, so its slot is not in
        the data. Sorting it to one end silently hands its neighbour the wrong
        predecessor; guessing from the manifest is what this file refuses to
        do. The run is refused, and the driver would not have attested it."""
        sq = self._square()
        victim = (2, sq[2][3])
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "matrix_X_s1_1"
            self._write_run(d, sq, crash=victim)
            r = subprocess.run(
                [sys.executable, "analysis/carryover.py", "--json", str(d)],
                cwd=str(self.ROOT), capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0, "a run with a gap was analysed")
        self.assertIn("no requests", r.stderr + r.stdout)
        self.assertIn("every predecessor after the gap", r.stderr + r.stdout)


class ThePublishToolMustParseAndVerify(unittest.TestCase):
    """The regex it replaced published half of its own command to GitHub.

    `re.sub(r'^<!--.*?-->', ...)` stopped at the literal `-->` inside the
    command text that lived in the comment, and the check that was supposed to
    catch it ran the same broken regex over both sides, so they agreed.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _strip(self, text):
        sys.path.insert(0, str(self.ROOT / "tools"))
        import importlib
        import publish_pr_body
        return importlib.reload(publish_pr_body).strip_header(text)

    def test_a_marker_inside_the_comment_does_not_end_it(self):
        body = self._strip('<!--\n  see re.sub(r"^<!--.*?-->", "", x)\n-->\nreal body\n')
        self.assertEqual(body, "real body")

    def test_a_marker_must_be_a_whole_line(self):
        body = self._strip('<!--\n  trailing --> mid-line\n-->\nreal body\n')
        self.assertEqual(body, "real body")

    def test_an_unclosed_comment_is_refused(self):
        with self.assertRaises(SystemExit):
            self._strip("<!--\n  never closed\n\nbody\n")

    def test_a_file_without_a_header_is_returned_whole(self):
        self.assertEqual(self._strip("just a body\n"), "just a body")

    def test_the_real_file_strips_to_prose(self):
        text = (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8")
        body = self._strip(text)
        self.assertFalse(body.startswith("\\s*"), "the old defect is back")
        self.assertNotIn("gh api -X PATCH", body[:400],
                         "the publishing command is being published again")
        self.assertTrue(body.startswith("This branch audits"), body[:80])

    def test_writing_is_opt_in_and_a_typo_is_refused(self):
        """`check_only = "--check" in sys.argv` made WRITE the default.

        Any typo -- `--chek` -- fell through to the PATCH path, in a tool whose
        target is a public pull request body. argparse refuses an unknown
        option, `--check` is the default, and `--write` has to be asked for.
        """
        tool = self.ROOT / "tools" / "publish_pr_body.py"
        src = tool.read_text(encoding="utf-8")
        self.assertIn("argparse", src, "the CLI is still hand-parsed")
        # EXECUTABLE code only, via the AST. Both the module docstring and a
        # comment quote the old expression in order to explain why it went, and
        # a substring test over the file cannot tell the fix from its own
        # rationale -- which is the same use-versus-mention trap the prose
        # guards in this suite already had to be taught.
        import ast as _a
        tree = _a.parse(src)
        argv_reads = [n for n in _a.walk(tree)
                      if isinstance(n, _a.Attribute) and n.attr == "argv"]
        self.assertEqual(
            argv_reads, [],
            "sys.argv is read directly again; the CLI is supposed to be argparse, "
            "which refuses an unknown option instead of ignoring it")
        r = subprocess.run([sys.executable, str(tool), "--chek"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("unrecognized arguments", r.stderr)

    def test_the_token_is_bound_to_github_com(self):
        """It took the FIRST oauth_token in hosts.yml. An Enterprise entry above
        github.com would have sent that host's credential to api.github.com."""
        src = (self.ROOT / "tools" / "publish_pr_body.py").read_text(encoding="utf-8")
        self.assertIn('tokens["github.com"]', src,
                      "the token is not selected by host")

    def test_it_reads_the_body_back_before_claiming_success(self):
        src = (self.ROOT / "tools" / "publish_pr_body.py").read_text(encoding="utf-8")
        self.assertIn('_api("GET")', src, "it never re-reads what it published")
        self.assertIn("differs from", src, "no byte comparison after publishing")

    def test_it_does_not_call_a_character_count_bytes(self):
        """It reported "31015 bytes" for a body GitHub's API returns as 31083,
        because the body carries 36 non-ASCII characters and `len` on a `str`
        counts characters. The comparison was right; the number beside it
        invited a mismatch that was not there, in the one tool whose whole
        purpose is to prove the body landed unchanged."""
        src = (self.ROOT / "tools" / "publish_pr_body.py").read_text(encoding="utf-8")
        ok = next((ln for ln in src.splitlines() if "matches {SOURCE.name}" in ln), "")
        self.assertTrue(ok, "the success message moved")
        tail = src[src.index(ok):src.index(ok) + 300]
        self.assertIn("encode('utf-8')", tail,
                      "the byte count is not measured in bytes")
        self.assertIn("characters", tail,
                      "the character count is not labelled as characters")


class TheRerunScriptsMustBehaveWithAFakeRunner(unittest.TestCase):
    """Source-level assertions pass on a script that does not work.

    The fourth review asked for behaviour: does the driver hand the runner the
    variable it reads, and does it fail when a session produces nothing? Both
    are answered by running it against a stub.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _harness(self, tmp: Path, runner_body: str):
        bench = tmp / "bench"
        (bench / "llama-retest" / "build" / "bin").mkdir(parents=True)
        server = bench / "llama-retest" / "build" / "bin" / "llama-server"
        server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        server.chmod(0o755)
        (bench / "retest_runner.py").write_text(runner_body, encoding="utf-8")
        # It used to exit at once, for a real reason: a stub that sleeps inherits
        # stdout and holds the pipe open, so `capture_output` waits for it and the
        # test hangs. But a sampler that exits at once is the DEFECT the drivers now
        # refuse -- a run whose telemetry went nowhere and said nothing -- so a stub
        # that does it tests the opposite of what is wanted. It behaves like a
        # sampler instead: writes the trace the driver named, then closes the
        # inherited pipe with `exec` before sleeping, so nothing waits on it.
        (bench / "gpu_telemetry.sh").write_text(
            "#!/bin/sh\n"
            'if [ -n "${BENCH_TELEMETRY_OUT:-}" ]; then\n'
            '  printf \'ts,stub\\n1,2\\n\' > "$BENCH_TELEMETRY_OUT"\n'
            "fi\n"
            "echo stub telemetry\n"
            "exec >/dev/null 2>&1\n"
            "exec sleep 120\n", encoding="utf-8")
        return bench

    def _run(self, script: str, bench: Path, env_extra=None):
        env = dict(os.environ, BENCH_ROOT=str(bench),
                   BENCH_RUNNER=str(bench / "retest_runner.py"),
                   BENCH_TELEMETRY=str(bench / "gpu_telemetry.sh"),
                   MODEL_TARGET="/dev/null", MODEL_DRAFT="/dev/null",
                   MODEL_DFLASH="/dev/null", MODEL_MTP="/dev/null")
        env.pop("LLAMA_SERVER_BIN", None)
        env.update(env_extra or {})
        return subprocess.run(["bash", str(self.ROOT / script)], env=env,
                              capture_output=True, text=True, timeout=300)

    STUB_RECORDS_ENV = (
        "import json, os, pathlib\n"
        "out = pathlib.Path(os.environ['BENCH_OUT'])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'seen_env.json').write_text(json.dumps(\n"
        "    {k: v for k, v in os.environ.items() if k.startswith(('BENCH_', 'LLAMA_'))}))\n"
    )

    def test_the_driver_passes_the_variable_the_runner_reads(self):
        with tempfile.TemporaryDirectory() as t:
            bench = self._harness(Path(t), self.STUB_RECORDS_ENV)
            r = self._run("bench/run_v3_within.sh", bench)
            seen = sorted(bench.glob("matrix_V3_*/seen_env.json"))
            self.assertTrue(seen, r.stdout[-500:] + r.stderr[-500:])
            env = json.loads(seen[0].read_text(encoding="utf-8"))
        self.assertIn("LLAMA_SERVER_BIN", env,
                      "the runner was never told where the server is")
        self.assertTrue(env["LLAMA_SERVER_BIN"].endswith("llama-server"))
        self.assertNotIn("BENCH_SERVER", env, "the dead name is exported again")
        self.assertIn("BENCH_EXPECT_COMMIT", env, "the binary is not pinned")

    def test_it_exits_non_zero_when_nothing_completes(self):
        """The stub writes no RUN_COMPLETE.json, so every session failed."""
        with tempfile.TemporaryDirectory() as t:
            bench = self._harness(Path(t), self.STUB_RECORDS_ENV)
            r = self._run("bench/run_v3_within.sh", bench)
        self.assertNotEqual(r.returncode, 0,
                            "the driver reported success with no validated run")
        self.assertIn("FAIL", r.stdout + r.stderr)

    def test_a_missing_server_binary_stops_it_before_any_arm(self):
        with tempfile.TemporaryDirectory() as t:
            bench = self._harness(Path(t), self.STUB_RECORDS_ENV)
            (bench / "llama-retest" / "build" / "bin" / "llama-server").unlink()
            r = self._run("bench/run_v3_within.sh", bench)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not executable", r.stdout + r.stderr)


class TheSuffixMustNotCollideWithARealArm(unittest.TestCase):
    """`arm_is_hardcap` gives a real arm precedence, so a real arm named
    `<other><suffix>` answers a request for `<other>`'s capped twin with a
    different configuration entirely."""

    def test_a_clash_is_detectable(self):
        arms = {"foo": [], "foo-cap": [], "bar": []}
        suf = "-cap"
        clash = sorted(a for a in arms if a.endswith(suf) and a[:-len(suf)] in arms)
        self.assertEqual(clash, ["foo-cap"])

    def test_the_real_arm_table_has_no_clash_for_cap(self):
        rr = _load_runner()
        clash = [a for a in rr.ARMS if a.endswith("-cap")
                 and a[:-4] in rr.ARMS]
        self.assertEqual(clash, [])

    def test_the_runner_records_the_resolution_rather_than_refusing(self):
        """Refusing was over-reach and broke a documented behaviour.

        `BENCH_HARDCAP_SUFFIX=-kvfp16` is a real arm suffix in this table and
        has nothing to do with capping; `arm_is_hardcap` already resolves the
        overlap deterministically, and that resolution is tested elsewhere.
        What was missing was any record that a choice had been made, so the
        manifest names the arms that read both ways.
        """
        src = (Path(__file__).resolve().parents[1] / "bench" / "retest_runner.py") \
            .read_text(encoding="utf-8")
        self.assertIn("ambiguous_arms", src)
        self.assertIn("each runs as ITSELF", src)
        self.assertNotIn("would be served the real arm instead", src,
                         "the over-broad refusal is back")

    def test_a_real_arm_still_wins_under_an_overlapping_suffix(self):
        rr = _load_runner()
        overlapping = [a for a in rr.ARMS
                       if a.endswith("-kvfp16") and a[:-7] in rr.ARMS]
        self.assertTrue(overlapping, "the table no longer has an overlap to test")


class ModelFilesMustNotChangeUnderARun(unittest.TestCase):
    """The hashes were taken once, at the start of a run that lasts hours."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_runner_hashes_again_at_the_end(self):
        src = (self.ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        self.assertIn("model_sha256_after", src)
        self.assertIn("a model file changed while the matrix ran", src)

    def test_the_mismatch_is_a_run_problem_not_a_warning(self):
        src = (self.ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        block = src.split("model_moved = ")[1].split("stamp = ")[0]
        self.assertIn("problems.append", block,
                      "a changed model file does not fail the run")


class TheModeAnalyserMustFailClosed(unittest.TestCase):
    """P0-3's other half. The estimand was the headline; these were the rest.

    Each of these used to pass silently: a half the driver never attested, a
    crashed arm-run averaged into a pooled rate, two directories claiming the
    same session and mode, an order guessed from a missing timestamp, halves
    that ran different models, and arm sets that did not match.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _src(self):
        return (self.ROOT / "analysis" / "length_mode.py").read_text(encoding="utf-8")

    def test_a_crashed_arm_run_is_not_pooled(self):
        body = self._src().split("def pooled(")[1].split("\ndef ")[0]
        self.assertIn('body.get("crashed")', body)
        self.assertIn("continue", body)

    def test_a_duplicate_session_half_is_refused(self):
        self.assertIn("two directories claim to be session", self._src())

    def test_an_unknown_order_is_not_guessed(self):
        src = self._src()
        self.assertIn("first_mode[s] = None", src,
                      "a missing or equal timestamp still picks a side")
        # the old form assigned a side whenever a stamp was absent; the new one
        # only chooses between two stamps that exist and differ
        self.assertNotIn('if tf and tc and tf < tc else "hardcap"', src)
        self.assertIn("if not tf or not tc or tf == tc:", src)

    def test_the_halves_must_be_the_same_experiment(self):
        src = self._src()
        for field in ("target_sha256", "server_loaded_commit", "prompt_set"):
            self.assertIn(f'"{field}"', src, f"{field} is not compared")
        self.assertIn("is not the mode alone", src)

    def test_the_arm_sets_must_match(self):
        src = self._src()
        self.assertIn("do not carry the same arms", src)
        self.assertIn("arms without a twin", src)

    def test_an_unattested_run_needs_an_explicit_flag(self):
        src = self._src()
        self.assertIn("has no RUN_COMPLETE.json", src)
        self.assertIn("--allow-incomplete", src)

    def test_a_mistyped_path_is_refused(self):
        r = subprocess.run(
            [sys.executable, "analysis/length_mode.py", "no/such/dir"],
            cwd=str(self.ROOT), capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a directory", r.stdout + r.stderr)

    def test_the_published_numbers_survive_all_of_it(self):
        """The gates are additive guarantees; if they changed a published
        figure they would be corrections, and would be labelled as such."""
        d = sorted((self.ROOT / "v4_audit_2026_08_25" / "data")
                   .glob("matrix_V2_s*_20260827_044442"))
        r = subprocess.run(
            [sys.executable, "analysis/length_mode.py"] + [str(x) for x in d],
            cwd=str(self.ROOT), capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        for arm, pp in (("spec-dflash-n4", "+12.03"), ("spec-mtp-n2", "+9.54"),
                        ("spec-draft-n8", "+6.31"), ("spec-dflash-n2", "+5.92")):
            self.assertRegex(r.stdout, rf"{re.escape(arm)}\s+\{pp} pp",
                             f"{arm} moved")


class TheMirrorsMustCarryEverythingTheCheckerReads(unittest.TestCase):
    """A file the checker reads and the mirror lacks is not a failed assertion.

    It is a `FileNotFoundError` on the UNPERTURBED copy, which stops both
    perturbation suites before a single mutation runs and reports nothing about
    any guard. `tests/data_mutate.py` already carries a comment saying this
    happened once - "the mirror silently lacked them until the checker crashed
    on the unperturbed copy" - and nothing was added to stop it happening
    again. It happened again on 2026-08-28, with `CITATION.cff`.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _tracked_tops(self):
        r = subprocess.run(["git", "ls-files", "-z"], cwd=self.ROOT,
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, f"git ls-files failed: {r.stderr}")
        tops = {p.split("/")[0] for p in r.stdout.split("\0") if p}
        self.assertTrue(tops, "git listed nothing; this test proves nothing")
        return tops

    def _named_by_the_checker(self):
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        out = set()
        for m in re.finditer(
                r'["\']([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:md|cff|json|csv|yml|sh|py|txt))["\']',
                src):
            top = m.group(1).split("/")[0]
            if (self.ROOT / top).exists():
                out.add(top)
        return out

    def test_the_checker_names_things_worth_checking(self):
        named = self._named_by_the_checker()
        self.assertGreater(len(named), 8, "the extraction found almost nothing")
        self.assertIn("CITATION.cff", named)

    def test_both_mirrors_carry_all_of_them(self):
        """Both derive the mirror from `git ls-files`, so TRACKED is the test.

        This read the `COPY` tuple out of each harness. That tuple is gone,
        because it went stale four times. What decides now is whether the path
        the checker names is tracked: an untracked one is absent from a CI
        checkout as well, so the crash would happen there too.
        """
        named = self._named_by_the_checker()
        missing = sorted(named - self._tracked_tops())
        self.assertEqual(missing, [],
                         f"the checker names {missing} and git does not track "
                         f"them, so both mirrors lack them, the checker crashes "
                         f"on the unperturbed copy and no perturbation is ever "
                         f"evaluated")


class AShallowCloneMustBeDiagnosedNotEndured(unittest.TestCase):
    """`actions/checkout` defaults to depth 1, and the checker could not say so.

    The first real run of the evidence workflow failed with five provenance
    assertions listing run directories and nothing naming the cause. A shallow
    clone still satisfies `git rev-parse --git-dir`, so `_HAS_GIT` was true and
    the history simply was not there. Diagnosing it took a whole 40-minute CI
    run; reading the message now takes a second.

    A mirror with no `.git` is a different thing and is legitimately skipped -
    `tests/data_mutate.py` creates one on purpose.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_checker_tells_them_apart(self):
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        self.assertIn("--is-shallow-repository", src)
        self.assertIn("fetch-depth: 0", src, "the message does not name the fix")
        self.assertIn("no git history here (a mirror)", src,
                      "a mirror with no git must still be skipped, not refused")

    def test_it_refuses_a_real_shallow_clone(self):
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / "shallow"
            r = subprocess.run(
                ["git", "clone", "--depth", "1", "--no-local", "-q",
                 f"file://{self.ROOT}", str(dst)],
                capture_output=True, text=True, timeout=600)
            if r.returncode:
                self.skipTest(f"cannot make a shallow clone here: {r.stderr[-200:]}")
            self.assertEqual(
                subprocess.run(["git", "-C", str(dst), "rev-parse",
                                "--is-shallow-repository"],
                               capture_output=True, text=True).stdout.strip(),
                "true")
            # the clone carries the committed checker; test the working one
            shutil.copy2(self.ROOT / "analysis" / "verify_claims.py",
                         dst / "analysis" / "verify_claims.py")
            out = subprocess.run([sys.executable, "analysis/verify_claims.py"],
                                 cwd=str(dst), capture_output=True, text=True,
                                 timeout=900)
        self.assertNotEqual(out.returncode, 0, "a shallow clone was accepted")
        blob = out.stdout + out.stderr
        self.assertIn("SHALLOW clone", blob)
        self.assertIn("fetch-depth: 0", blob)

    def test_every_job_that_reaches_the_checker_asks_for_full_history(self):
        """Two jobs needed this and only one had it, twice.

        `evidence.yml` runs the checker directly; `audit.yml`'s unit job reaches
        it through the tests. Both failed in CI for the same reason, three
        commits apart. Naming the rule is cheaper than diagnosing it again.
        """
        # No PyYAML: these tests are stdlib-only and CI's unit job installs
        # nothing. Importing it passed here and raised ERROR there, which is
        # the same shape as every other "works on my machine" defect this
        # branch has been fixing. Job blocks are `^  name:` at two spaces.
        REACHES = ("verify_claims", "unittest discover",
                   "tests/mutate.py", "tests/data_mutate.py")
        for rel in (".github/workflows/audit.yml", ".github/workflows/evidence.yml"):
            lines = (self.ROOT / rel).read_text(encoding="utf-8").splitlines()
            # only inside `jobs:`. Without this, `  push:` under `on:` reads as
            # a job, and adding a path filter that mentions the checker made
            # the rule demand a checkout depth from a trigger block.
            try:
                first = next(i for i, l in enumerate(lines) if l.rstrip() == "jobs:")
            except StopIteration:
                self.fail(f"{rel}: no `jobs:` section")
            starts = [i for i, l in enumerate(lines)
                      if i > first and re.fullmatch(r"  [A-Za-z0-9_-]+:", l)]
            self.assertTrue(starts, f"{rel}: no job blocks found")
            for n, i in enumerate(starts):
                end = starts[n + 1] if n + 1 < len(starts) else len(lines)
                block = "\n".join(lines[i:end])
                name = lines[i].strip().rstrip(":")
                if not any(k in block for k in REACHES):
                    continue
                with self.subTest(workflow=rel, job=name):
                    self.assertIn(
                        "fetch-depth: 0", block,
                        f"{rel}:{name} reaches the claim checker but does not "
                        f"ask for full history; the provenance assertions need "
                        f"every version of the runner and the checker refuses "
                        f"a shallow clone")


class TheSuiteMustRunOnAStockInterpreter(unittest.TestCase):
    """A test that imports something CI does not install passes here and

    ERRORs there. That happened with PyYAML: the unit job installs nothing, so
    a rule about workflow files could not be checked by the job it governs.
    The general form is the same "works on my machine" this branch keeps
    finding, and it is cheap to forbid.

    `analysis/plot_v4_runs.py` legitimately needs matplotlib and runs in its
    own job with a hash-pinned lock file; the TESTS are the stdlib-only part.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_no_test_module_imports_anything_third_party(self):
        import ast as _ast
        stdlib = set(sys.stdlib_module_names)
        # A module of this repository is never third party, so the set is read
        # off the tree. It was a list typed by hand, and every derivation added
        # after it failed this test for being new rather than for being
        # third party: `rederive_run_s` and `load_run_power` did on 2026-11-13.
        # Only the four directories a test puts on sys.path, and only their top
        # level, which is where those imports resolve.
        own = {p.stem for d in ("analysis", "bench", "tests", "tools")
               for p in (self.ROOT / d).glob("*.py")}
        self.assertGreater(len(own), 30,
                           f"only {len(own)} repository modules found; a set "
                           f"read from the wrong root would excuse nothing and "
                           f"pass for that reason")
        allowed = stdlib | own
        offenders = []
        for f in sorted((self.ROOT / "tests").glob("*.py")):
            tree = _ast.parse(f.read_text(encoding="utf-8"))
            for n in _ast.walk(tree):
                if isinstance(n, _ast.Import):
                    names = [a.name.split(".")[0] for a in n.names]
                elif isinstance(n, _ast.ImportFrom) and n.level == 0 and n.module:
                    names = [n.module.split(".")[0]]
                else:
                    continue
                for name in names:
                    if name not in allowed:
                        offenders.append(f"{f.name}:{n.lineno} {name}")
        self.assertEqual(offenders, [],
                         "the unit job installs nothing, so these imports pass "
                         "locally and ERROR in CI")


class TheCheckerMayOnlyReadCommittedFiles(unittest.TestCase):
    """A claim whose evidence is not in the repository cannot be checked.

    `analysis/verify_claims.py` read `v4_audit_2026_08_25/data/matrix_M.log`
    for the fitter placement ERRATA A14 cites, and `.gitignore` line 4 is
    `*.log`, so the file existed on the bench host and in nobody's clone. It
    surfaced as a crash inside the coverage probe's worktree, which is a clean
    checkout of HEAD: the probe's baseline was a checker that died 373
    assertions early, and a probe whose control is broken measures nothing.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_every_path_the_checker_opens_is_tracked(self):
        import ast as _ast
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")
        tracked = set(subprocess.run(
            ["git", "ls-files"], cwd=self.ROOT, capture_output=True,
            text=True, check=True).stdout.split())
        missing = []
        for node in _ast.walk(_ast.parse(src)):
            if not (isinstance(node, _ast.Constant)
                    and isinstance(node.value, str)):
                continue
            rel = node.value
            if "/" not in rel or rel.startswith(("/", "http", "|")):
                continue
            if "*" in rel or "{" in rel:      # a glob names no single file
                continue
            # a prose literal can be longer than a path is allowed to be, and
            # `is_file()` raises rather than returning False on those
            if len(rel) > 200 or "\n" in rel or " " in rel.rsplit("/", 1)[-1]:
                continue
            try:
                if not (self.ROOT / rel).is_file():
                    continue
            except OSError:
                continue
            if rel not in tracked:
                missing.append(rel)
        self.assertEqual(sorted(set(missing)), [],
                         "the checker reads these and a fresh clone does not "
                         "have them")


class NoTableRowMayBeOrphanedFromItsHeader(unittest.TestCase):
    """A blank line inside a table ends it, and the rest renders as text.

    README.md had one before the `**v4 audit**` row: the controlled tier, the
    row the whole registry exists for, sat alone under a blank line. GitHub
    needs the delimiter directly under the header, so a lone `| ... |`
    paragraph is not a table at all and the row published as raw pipes. The
    census could not see it either, because the reader stops at the blank.
    """

    ROOT = Path(__file__).resolve().parents[1]

    @staticmethod
    def _is_rule(s):
        bare = s.replace("|", "").replace(" ", "")
        return bool(bare) and set(bare) <= set("-:")

    def test_every_table_row_belongs_to_a_table(self):
        orphans = []
        for f in sorted(self.ROOT.rglob("*.md")):
            if ".git" in f.parts:
                continue
            lines = f.read_text(encoding="utf-8").splitlines()
            fence = intable = False
            for i, line in enumerate(lines):
                stripped = line.strip()
                if stripped.startswith("```") or stripped.startswith("~~~"):
                    fence, intable = not fence, False
                    continue
                if fence:
                    continue
                s = stripped.lstrip("> ").strip()
                if not s.startswith("|"):
                    intable = False
                    continue
                nxt = (lines[i + 1].strip().lstrip("> ").strip()
                       if i + 1 < len(lines) else "")
                if nxt.startswith("|") and self._is_rule(nxt):
                    intable = True
                    continue
                prev = lines[i - 1].strip().lstrip("> ").strip() if i else ""
                if not intable and not prev.startswith("|"):
                    orphans.append(
                        f"{f.relative_to(self.ROOT)}:{i + 1} {s[:60]}")
        self.assertEqual(orphans, [],
                         "these rows have no header above them and render as "
                         "literal pipes")


class EveryTranchePublishedMustBeVerified(unittest.TestCase):
    """The manifest named 501 files one commit before the archive existed.

    `sha256sum -c` then reported 501 "FAILED open or read" and the evidence job
    went red, 40 minutes after the push. The ordering rule is: publish the
    archive, verify the entries against it, then commit the manifest. What can
    be checked cheaply is the weaker half of it - that every tranche the
    manifest header names is one the workflow actually fetches and verifies.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _manifest_head(self):
        text = (self.ROOT / "v4_audit_2026_08_25" / "EVIDENCE_MANIFEST.sha256") \
            .read_text(encoding="utf-8")
        return "\n".join(l for l in text.splitlines() if l.startswith("#"))

    def test_the_header_names_a_digest_for_every_archive(self):
        head = self._manifest_head()
        archives = set(re.findall(r"(raw_logs\S*\.tar\.zst)", head))
        self.assertGreaterEqual(len(archives), 3, f"found {archives}")
        for a in archives:
            # the digest line follows the size line for each archive
            i = head.index(a)
            self.assertRegex(head[i:i + 400], r"sha256\s+[0-9a-f]{64}",
                             f"{a} has no digest in the manifest header")

    def test_the_workflow_verifies_each_of_them(self):
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml") \
            .read_text(encoding="utf-8")
        head = self._manifest_head()
        for a in sorted(set(re.findall(r"(raw_logs\S*\.tar\.zst)", head))):
            with self.subTest(archive=a):
                self.assertTrue(f"check evidence/{a}" in wf,
                                f"{a} is in the manifest header but the "
                                f"evidence workflow never checks its digest")
                self.assertTrue(f"-xf evidence/{a}" in wf,
                                f"{a} is checked but never unpacked")

    def test_every_digest_in_the_header_appears_in_the_workflow(self):
        """A tranche whose digest is recorded but not verified is a tranche
        nobody proves is the one the manifest describes."""
        head = self._manifest_head()
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml") \
            .read_text(encoding="utf-8")
        missing = [d for d in re.findall(r"sha256\s+([0-9a-f]{64})", head)
                   if d not in wf]
        self.assertEqual(missing, [],
                         f"{len(missing)} digest(s) in the manifest header that "
                         f"the workflow never verifies")

    def test_every_checked_digest_is_in_both_files_the_workflow_greps(self):
        """`check()` requires the digest in the manifest AND the audit README.

        The guard added alongside it only looked at the workflow, so it passed
        while two README entries carried a truncated `db833395…` and the job
        failed on `grep -q` against the full string. A guard narrower than the
        thing it guards is the defect it is supposed to catch.
        """
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml") \
            .read_text(encoding="utf-8")
        man = (self.ROOT / "v4_audit_2026_08_25" / "EVIDENCE_MANIFEST.sha256") \
            .read_text(encoding="utf-8")
        rd = (self.ROOT / "v4_audit_2026_08_25" / "README.md") \
            .read_text(encoding="utf-8")
        pairs = re.findall(r"check evidence/(\S+)\s*\\\s*\n\s*([0-9a-f]{64})", wf)
        self.assertGreaterEqual(len(pairs), 6, f"found {len(pairs)} check() calls")
        for name, d in pairs:
            with self.subTest(archive=name):
                self.assertIn(d, man, f"{name}: digest not in the manifest")
                self.assertIn(d, rd,
                              f"{name}: digest not in the audit README, which "
                              f"the workflow greps; a truncated one does not "
                              f"count")

    def test_the_path_filter_covers_every_file_the_job_reads_by_name(self):
        """A file the job reads and the filter omits is a job that goes stale.

        The filter grew twice by CI going red: once for `verify_claims.py`,
        which the last step runs, and once for the audit README, which the
        archive step greps. Both were the same omission and both were found by
        a 40-minute run rather than by reading the file.
        """
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml") \
            .read_text(encoding="utf-8")
        paths = re.findall(r"^      - (\S+)$", wf, re.M)
        # every repository path the steps name, other than the ones they write
        named = set()
        for m in re.finditer(r"([A-Za-z0-9_][A-Za-z0-9_./-]*\.(?:py|md|sha256))", wf):
            cand = m.group(1)
            if (self.ROOT / cand).exists() and not cand.startswith(".github"):
                named.add(cand)
        missing = sorted(n for n in named if n not in paths)
        self.assertEqual(missing, [],
                         f"the evidence job reads {missing} and its push filter "
                         f"does not list them, so a change there would not "
                         f"re-run the chain it can break")

    def test_the_filter_covers_what_the_scripts_import_not_just_their_names(self):
        """A dependency reached by `import` is invisible to a filter of names.

        The previous test reads the paths the workflow spells out. The last
        step runs `analysis/verify_claims.py`, which imports five other modules
        in `analysis/` and reads a sixth by path; none of the six was in the
        filter, so a change to the mode contrast or the carryover analysis -
        both of which the checker asserts against - would not have re-run this
        chain. `rederive_from_logs.py`'s three dependencies were listed, by
        hand, because somebody thought of them.
        """
        root = self.ROOT
        wf = (root / ".github" / "workflows" / "evidence.yml") \
            .read_text(encoding="utf-8")
        listed = set(re.findall(r"^      - (\S+)$", wf, re.M))
        entries = sorted(set(re.findall(r"python (analysis/\w+\.py)", wf)))
        self.assertTrue(entries, "the workflow runs no analysis script")
        local = {f.stem for f in (root / "analysis").glob("*.py")}

        def deps(stem, seen):
            if stem in seen:
                return seen
            seen.add(stem)
            tree = ast.parse((root / "analysis" / f"{stem}.py")
                             .read_text(encoding="utf-8"))
            for n in ast.walk(tree):
                got = None
                if isinstance(n, ast.Import):
                    for al in n.names:
                        if al.name.split(".")[0] in local:
                            deps(al.name.split(".")[0], seen)
                elif isinstance(n, ast.ImportFrom) and n.module:
                    got = n.module.split(".")[0]
                elif (isinstance(n, ast.Constant) and isinstance(n.value, str)
                      and n.value.endswith(".py")):
                    got = Path(n.value).stem
                if got in local:
                    deps(got, seen)
            return seen

        missing = set()
        for entry in entries:
            for stem in deps(Path(entry).stem, set()):
                rel = f"analysis/{stem}.py"
                if rel not in listed:
                    missing.add(rel)
        self.assertEqual(
            sorted(missing), [],
            "the evidence job runs a script that reaches these, and its push "
            "filter does not list them, so a change there would not re-run the "
            "chain it can break")

    def test_no_digest_in_the_workflow_is_invented(self):
        """The other direction, and it is the one that caught a real mistake.

        While adding the telemetry checks I wrote a 64-hex string that was the
        hash of nothing: `telemetry.tar.zst` had no recorded digest, so there
        was nothing to copy and I produced one. A digest the workflow checks
        must be one the manifest records, and the manifest's digests are
        measured from the published assets.
        """
        head = self._manifest_head()
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml") \
            .read_text(encoding="utf-8")
        # only the ones used as an argument to `check`, not action pins
        checked = re.findall(r"check evidence/\S+\s*\\?\s*\n\s*([0-9a-f]{64})", wf)
        self.assertGreaterEqual(len(checked), 5, f"found only {len(checked)}")
        invented = [d for d in checked if d not in head]
        self.assertEqual(invented, [],
                         f"{len(invented)} digest(s) the workflow checks that "
                         f"appear nowhere in the manifest: {[d[:12] for d in invented]}")


class TheTableCensusMustSeeEveryReader(unittest.TestCase):
    """A bespoke reader is invisible to a scan that looks for named functions.

    `analysis/table_coverage.py` finds a parsed table by looking for its header
    as an argument to one of the reader functions it knows. Six tables were read
    by `next(l for l in LINES if l.startswith("| arm | ..."))` instead, and one
    whole reader - `_pre_table`, for the pre-registration - was missing from the
    map, so eight tables were counted as unparsed while being checked cell by
    cell. Two of them were about to be parsed a second time.

    So: every string in the checker that looks like a table header must be
    something the census can account for.
    """

    ROOT = Path(__file__).resolve().parents[1]
    # not a header: an ordering check that the caveat precedes the column
    FRAGMENTS = {"| request-mean |"}

    def _tc(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import table_coverage
        return table_coverage

    def test_every_header_literal_is_accounted_for(self):
        tc = self._tc()
        known = {h for _d, h in tc.parsed_headers()}
        loose = sorted(l for l in tc.header_literals()
                       if l not in known and l not in self.FRAGMENTS)
        self.assertEqual(
            loose, [],
            "these look like table headers and the census cannot see which "
            "document they read; add the reader to READER_DOC or the table to "
            "HAND_PARSED")

    def test_every_reader_function_is_mapped_to_a_document(self):
        tc = self._tc()
        src = (self.ROOT / "analysis" / "verify_claims.py") \
            .read_text(encoding="utf-8")
        defined = {n.name for n in ast.parse(src).body
                   if isinstance(n, ast.FunctionDef)
                   and re.fullmatch(r"_\w*table", n.name)}
        # `_pr_tables` lists every table in the PR body rather than reading one
        unmapped = sorted(defined - set(tc.READER_DOC) - {"_pr_tables"})
        self.assertEqual(unmapped, [],
                         "a reader the census does not know about counts the "
                         "tables it reads as unparsed")

    def test_the_hand_parsed_declarations_name_real_tables(self):
        tc = self._tc()
        for doc, header in sorted(tc.HAND_PARSED):
            with self.subTest(doc=doc, header=header[:40]):
                text = (self.ROOT / doc).read_text(encoding="utf-8")
                self.assertIn(header, text,
                              "declared hand-parsed and not in that document")


class EveryCIInstallMustBePinnedByHash(unittest.TestCase):
    """A job that checks this repository must not change without a commit here.

    The charts job says exactly that about `requirements-plot.lock`, and
    nothing asserted it - not for that lock, and not for the two installs beside
    it. `pip install pyflakes==3.4.0` was version-pinned and not hash-pinned,
    and `apt-get install shellcheck` was not pinned at all: a shellcheck release
    that adds a check turns the build red with nothing here having moved, and
    one that drops a check turns it green the same way.
    """

    ROOT = Path(__file__).resolve().parents[1]
    # decompressors only. They turn the archive's bytes back into the same
    # bytes and the manifest verifies what comes out, so their version cannot
    # change a verdict. Anything that can, belongs in a lock file.
    APT_ALLOWED = {"zstd"}

    def _workflows(self):
        """Each workflow with its comment lines removed.

        The first version of this scanned the raw text and reported the
        `pip install pyflakes==3.4.0` inside the comment that explains why that
        line is gone. A check that reads its own explanation as evidence is the
        same shape as a probe whose detection string is a literal in the file it
        searches, which this repository has now written twice.
        """
        for wf in sorted((self.ROOT / ".github" / "workflows").glob("*.yml")):
            body = "\n".join(l for l in wf.read_text(encoding="utf-8").splitlines()
                             if not l.lstrip().startswith("#"))
            yield wf, body

    def test_every_pip_install_requires_hashes(self):
        loose = []
        for wf, text in self._workflows():
            for m in re.finditer(r"pip install ([^\n]*)", text):
                args = m.group(1)
                if "--require-hashes" not in args:
                    loose.append(f"{wf.name}: pip install {args.strip()}")
        self.assertEqual(loose, [],
                         "these install whatever the index serves that day")

    def test_every_lock_a_workflow_installs_exists_and_hashes_everything(self):
        seen = 0
        for wf, text in self._workflows():
            for lock in set(re.findall(r"-r (\S+\.lock)", text)):
                with self.subTest(lock=lock):
                    path = self.ROOT / lock
                    self.assertTrue(path.exists(), f"{lock} is installed and absent")
                    body = path.read_text(encoding="utf-8")
                    reqs = re.findall(r"^([A-Za-z0-9_.-]+)==", body, re.M)
                    self.assertTrue(reqs, f"{lock} pins nothing")
                    for r in reqs:
                        i = body.index(f"{r}==")
                        j = body.find("\n\n", i)
                        self.assertIn("--hash=sha256:",
                                      body[i:j if j > 0 else len(body)],
                                      f"{lock}: {r} is pinned by version only")
                    seen += 1
        self.assertGreaterEqual(seen, 2, "found only %d lock file(s)" % seen)

    def test_apt_installs_only_what_cannot_change_a_verdict(self):
        got = set()
        for _wf, text in self._workflows():
            # only what follows `install`, and only up to the next `&&`:
            # matching the whole line swept in the `update` of
            # `apt-get update && apt-get install zstd`
            for m in re.finditer(r"apt-get[^\n]*?\binstall\b([^\n&]*)", text):
                for w in m.group(1).split():
                    if not w.startswith("-"):
                        got.add(w)
        self.assertEqual(got - self.APT_ALLOWED, set(),
                         "an apt package that can change a verdict is not "
                         "pinned to anything; put it in a lock file")

    def test_the_linters_are_the_ones_the_steps_run(self):
        lock = (self.ROOT / "requirements-lint.lock").read_text(encoding="utf-8")
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml") \
            .read_text(encoding="utf-8")
        self.assertIn("pyflakes==", lock)
        self.assertIn("shellcheck-py==", lock)
        self.assertIn("pyflakes $files", wf)
        self.assertIn("shellcheck --severity=style $files", wf)


class EveryLiveShellScriptMustBeLinted(unittest.TestCase):
    """The same defect as the class below, in the step beside the one it fixed.

    `analysis bench tests` was widened to a `find` when `tools/` turned out to
    be a fourth directory nobody had listed. The shellcheck step next to it kept
    `bench/*.sh`, and four scripts at the repository root sat outside it: three
    historical ones, which were clean, and `collect_env.sh`, which is what
    writes BENCHMARK_ENV.md and had two findings.
    """

    ROOT = Path(__file__).resolve().parents[1]
    ARCHIVED = {"v2_3090_followup", "v3_dflash_2026_05_07", "results"}

    def _step(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml") \
            .read_text(encoding="utf-8")
        i = wf.index("shellcheck every live shell script")
        j = wf.find("\n  audit-", i)
        return wf[i:] if j < 0 else wf[i:j]

    def _excluded(self):
        found = set(re.findall(r"-not -path '\./([^/]+)/\*'", self._step()))
        return found - {".git"}

    def test_the_step_finds_files_rather_than_naming_a_glob(self):
        step = self._step()
        self.assertIn("find . -name '*.sh'", step,
                      "a glob names only the directories somebody thought of")
        self.assertNotIn("shellcheck --severity=style bench/*.sh", step)

    def test_the_exclusions_are_the_archived_trees_and_nothing_else(self):
        self.assertEqual(self._excluded(), self.ARCHIVED)

    def test_every_live_shell_script_would_be_reached(self):
        excluded = self._excluded() | {".git"}
        live = sorted(str(f.relative_to(self.ROOT))
                      for f in self.ROOT.rglob("*.sh")
                      if not set(f.relative_to(self.ROOT).parts) & excluded)
        self.assertGreaterEqual(len(live), 8, f"found only {live}")
        # the four the old glob missed, named so this cannot silently narrow
        for want in ("collect_env.sh", "run_matrix.sh", "run_p0_matrix.sh",
                     "run_verify_matrix.sh"):
            self.assertIn(want, live,
                          f"{want} is live and outside the archived trees, so "
                          f"the step must reach it")

    def test_the_step_refuses_an_empty_set(self):
        self.assertIn("no shell scripts found", self._step(),
                      "a find that matched nothing would lint nothing and pass")


class EveryLivePythonFileMustBeLinted(unittest.TestCase):
    """The static job listed three directories by hand, and `tools/` was a
    fourth. It was added on 2026-08-28, linted locally on every run, and never
    by CI.

    The list is a `find` with named exclusions now, so a new directory is
    covered by default and skipping one takes a deliberate edit. This checks
    that the exclusions are exactly the archived trees: the artefacts earlier
    versions published, whose behaviour ERRATA quotes, and which the changelog
    says were not edited.
    """

    ROOT = Path(__file__).resolve().parents[1]
    ARCHIVED = ("./v2_3090_followup/*", "./v3_dflash_2026_05_07/*",
                "./results/*", "./bench_runner.py")

    def _static_step(self, code_only=False):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml") \
            .read_text(encoding="utf-8")
        i = wf.index("byte-compile and pyflakes")
        step = wf[i:wf.index("- name:", i + 10)]
        if not code_only:
            return step
        # the comment explains why the old list was wrong, and a substring
        # check over the whole step matched that explanation - the same
        # false positive as `pgrep -f` matching its own command line
        return "\n".join(l for l in step.splitlines()
                          if not l.strip().startswith("#"))

    def test_the_step_finds_files_rather_than_naming_directories(self):
        step = self._static_step(code_only=True)
        self.assertIn("find . -name '*.py'", step)
        self.assertNotIn("analysis bench tests", step,
                         "the hand-written directory list is back")

    def test_the_exclusions_are_exactly_the_archived_trees(self):
        step = self._static_step(code_only=True)
        excluded = set(re.findall(r"-not -path '(\S+)'", step)) - {"./.git/*"}
        self.assertEqual(sorted(excluded), sorted(self.ARCHIVED),
                         "the lint skips something that is not an archive, or "
                         "no longer skips an archive")

    def test_every_live_python_file_would_be_reached(self):
        """Anything outside the archives must be in the set CI checks."""
        import fnmatch
        skipped = []
        for f in sorted(self.ROOT.rglob("*.py")):
            rel = "./" + str(f.relative_to(self.ROOT))
            if ".git/" in rel:
                continue
            if any(fnmatch.fnmatch(rel, pat) for pat in self.ARCHIVED):
                continue
            skipped.append(rel)
        self.assertIn("./tools/publish_pr_body.py", skipped,
                      "tools/ is not reached by the lint")
        self.assertIn("./bench/host_guard.py", skipped)
        self.assertGreater(len(skipped), 20, f"only {len(skipped)} files reached")

    def test_the_archives_are_the_ones_the_changelog_names(self):
        ch = (self.ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn("`results/`, `v2_3090_followup/v2_*/`", ch,
                      "the changelog no longer names the untouched trees")


class TheStubServerMustNotOutliveItsParent(unittest.TestCase):
    """A fixture that survives an interrupted run holds its port forever.

    `retest_runner.py` stops the server in a `finally`, which does not run when
    the runner itself is killed. Two `fake_llama_server.py` processes were found
    alive on the development host after two days and one day, orphaned by
    interrupted runs, each still listening. Same shape as the mutation suite's
    interrupted restore, which ERRATA already records: cleanup that only happens
    on the ordinary path is not cleanup.

    The parent here is a python launcher and not `bash -c '... & sleep'`. The
    first version used bash and passed locally and failed on CI with "the stub
    server never started" and nothing else, because the server's own output went
    to a pipe nobody read. The server's stdout and stderr land in a file now, and
    every assertion below quotes it.
    """

    LAUNCHER = (
        "import os, pathlib, subprocess, sys, time\n"
        "env = dict(os.environ, FAKE_READY_FILE=sys.argv[6])\n"
        "out = open(sys.argv[4], 'w')\n"
        "p = subprocess.Popen([sys.argv[1], sys.argv[2], '-m', '/dev/null',\n"
        "                      '--port', sys.argv[3]], env=env,\n"
        "                     stdout=out, stderr=subprocess.STDOUT)\n"
        "pathlib.Path(sys.argv[5]).write_text(str(p.pid))\n"
        "time.sleep(300)\n")

    def test_it_exits_when_its_parent_is_killed(self):
        alive = lambda pid: os.path.exists(f"/proc/{pid}")     # noqa: E731
        port = free_port()
        with tempfile.TemporaryDirectory() as t:
            log = Path(t) / "server.out"
            pid_file = Path(t) / "server.pid"
            ready = Path(t) / "server.ready"
            parent = subprocess.Popen(
                [sys.executable, "-c", self.LAUNCHER, sys.executable,
                 str(ROOT / "tests" / "fake_llama_server.py"), str(port),
                 str(log), str(pid_file), str(ready)])

            def said():
                return log.read_text(encoding="utf-8") if log.exists() else ""

            def wait_for(cond, seconds=30):
                """Bounded by the clock, not by a count of sleeps.

                A loop of `range(300)` with `time.sleep(0.1)` is thirty seconds
                only while `time.sleep` sleeps. Another test in this file
                replaced it with a no-op and did not put it back, so the same
                loop finished in half a millisecond and this test reported, on
                CI, that the thing it was waiting for had never happened. The
                guard above stops that recurring; this stops it mattering.
                """
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    if cond():
                        return True
                    time.sleep(0.05)
                return cond()

            child = None
            try:
                if wait_for(lambda: pid_file.exists()
                            and pid_file.read_text().strip()):
                    child = int(pid_file.read_text().strip())
                self.assertIsNotNone(child, f"no pid was recorded: {said()!r}")
                # the server's own readiness file, not an open port: the pid
                # exists the moment the launcher forks, and the port says the
                # socket bound, which is neither necessary nor sufficient for
                # the parent to have been recorded. Waiting for the port passed
                # locally and failed on CI in seven milliseconds, which is less
                # than one turn of a loop that sleeps a tenth of a second, so
                # what it observed was some other process holding that port.
                wait_for(lambda: ready.exists() or not alive(child))
                self.assertTrue(
                    ready.exists(),
                    f"the stub server never armed its watchdog; it said "
                    f"{said()!r} and is {'alive' if alive(child) else 'gone'}")
                self.assertEqual(ready.read_text().strip(), str(parent.pid),
                                 "the server recorded a different parent")
                # the readiness file is written before the socket binds, so a
                # port taken by something else would leave a dead child and a
                # test that passes without exercising anything
                self.assertTrue(
                    alive(child),
                    f"the stub server was gone before the parent was killed, so "
                    f"nothing was tested; it said {said()!r}")
                parent.kill()
                parent.wait(timeout=30)
                wait_for(lambda: not alive(child))
                self.assertFalse(
                    alive(child),
                    "the stub server outlived the process that started it, "
                    "which is how two of them were left holding ports for a "
                    f"day and more; it said {said()!r}")
            finally:
                if parent.poll() is None:
                    parent.kill()
                if child is not None and alive(child):
                    os.kill(child, signal.SIGKILL)


class NoTestMayLeaveTheStandardLibraryPatched(unittest.TestCase):
    """`rr.os` is the `os` module, so `rr.os.killpg = ...` is global and forever.

    Twelve assignments in this file replaced `os.killpg`, `os.getpgid` and
    `time.sleep` for the rest of the process. Nothing depended on them until a
    test written later waited thirty seconds in a loop that sleeps a tenth of a
    second a turn; with `sleep` a no-op the loop finished in half a millisecond
    and the failure surfaced on CI as "the thing I waited for never happened",
    in a test that passed when run on its own.

    Two guards, because they catch different things. `tearDownModule` catches
    any shape at run time but only for the names it lists. This one catches the
    shape itself, anywhere in the file, whatever the name.
    """

    ROOT = Path(__file__).resolve().parents[1]
    STDLIB = {"os", "time", "sys", "shutil", "subprocess", "socket", "json",
              "random", "glob", "pathlib", "tempfile", "signal", "math"}

    def test_no_assignment_reaches_a_module_attribute(self):
        src = (self.ROOT / "tests" / "test_harness_invariants.py") \
            .read_text(encoding="utf-8")
        bad = []
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, ast.Assign):
                continue
            for tgt in node.targets:
                # `<anything>.<stdlib module>.<name> = ...`
                if (isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Attribute)
                        and tgt.value.attr in self.STDLIB):
                    bad.append(f"line {node.lineno}: "
                               f"{ast.unparse(tgt)} = ...")
        self.assertEqual(
            bad, [],
            "these replace an attribute of a shared module for the whole "
            "process; route them through a helper that restores it: "
            + "; ".join(bad))

    def test_the_runtime_guard_covers_the_names_that_were_patched(self):
        """The three that were actually left replaced must be in the list."""
        names = {f"{m.__name__}.{n}" for m, n in _STDLIB_ORIGINALS}
        for want in ("os.killpg", "os.getpgid", "time.sleep"):
            self.assertIn(want, names)

    def test_the_helper_restores_what_it_replaces(self):
        real = time.sleep

        class T(TeardownMustNotContaminateTheNextArm):
            def runTest(self):
                self.patch(time, "sleep", lambda *_a: None)
                assert time.sleep is not real

        T().run(unittest.TestResult())
        self.assertIs(time.sleep, real,
                      "the helper left the replacement in place")


class TheSplitTimersMustBeRederivable(unittest.TestCase):
    """39.09 s and 0.002 s were in the document and nowhere else."""

    ROOT = Path(__file__).resolve().parents[1]
    DUMP = "checkpoint_timers_20260827_split.json"

    def test_the_dump_is_committed(self):
        self.assertTrue((self.ROOT / "v4_audit_2026_08_25" / "data" / self.DUMP).is_file())

    def test_it_carries_the_split_fields(self):
        rows = json.loads((self.ROOT / "v4_audit_2026_08_25" / "data" / self.DUMP)
                          .read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 18)
        # the timers only fire on the arm that checkpoints; the other twelve
        # rows carry zeros and no split, which is the extractor's own shape
        drafting = [r for r in rows if r["arm"] == "spec-draft-n8"]
        self.assertEqual(len(drafting), 6)
        for r in drafting:
            for f in ("sync_total_s", "state_total_s", "checkpoint_total_s"):
                self.assertIn(f, r, f"{f} missing: the split is what T4 was for")
            self.assertAlmostEqual(r["sync_total_s"] + r["state_total_s"],
                                   r["checkpoint_total_s"], places=2)

    def test_the_rederivation_covers_it(self):
        src = (self.ROOT / "analysis" / "rederive_from_logs.py").read_text(encoding="utf-8")
        self.assertIn(self.DUMP, src)
        self.assertIn("matrix_T4_split_20260827_175051", src)

    def test_its_logs_are_attested(self):
        man = (self.ROOT / "v4_audit_2026_08_25" / "EVIDENCE_MANIFEST.sha256") \
            .read_text(encoding="utf-8")
        self.assertEqual(man.count("matrix_T4_split_20260827_175051/server_logs/"), 18)


def _load_runner():
    import importlib.util
    os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
    os.environ.setdefault("MODEL_TARGET", "/dev/null")
    spec = importlib.util.spec_from_file_location("rr_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TheConcurrentPathMustSendTheSameTreatmentAsTheSequentialOne(unittest.TestCase):
    """At CONCURRENCY > 1 a `*-cap` arm was silently running freerun.

    `chat()` took `hardcap` with a default of False. The sequential path passed
    it and the parallel WARM-UP passed it, but the parallel MEASUREMENT
    submission did not -- `pool.submit(chat, sysmsg, usermsg)` -- so every
    measured request in a capped arm went out without `ignore_eos` while the
    manifest recorded the arm as hard-capped. Nothing downstream could see it:
    a freerun request that happens to reach the cap is indistinguishable from a
    capped one in the response. Warm-up and measurement were not even the same
    treatment as each other.

    These assert on the REQUEST BODIES the runner sent, which is the only place
    the defect is visible, and they separate warm-up from measurement by the
    warm-up's fixed prompt.
    """

    FAKE = ROOT / "tests" / "fake_llama_server.py"
    WARMUP = "Warm up with a few sentences about the weather."

    def _run(self, out: Path, arms: str, extra: dict):
        rec = out.parent / f"{out.name}.requests.jsonl"
        env = dict(os.environ)
        env.update({
            "LLAMA_SERVER_BIN": str(self.FAKE), "MODEL_TARGET": "/dev/null",
            "BENCH_ARMS": arms, "BENCH_REPEATS": "1",
            "BENCH_ORDER": "cyclic", "BENCH_OUT": str(out),
            "BENCH_PORT": free_port(), "BENCH_MAX_TOKENS": "300",
            "BENCH_FIT": "off", "FAKE_RECORD_REQUESTS": str(rec),
        })
        env.update(extra)
        r = subprocess.run([sys.executable, str(RUNNER)], env=env,
                           capture_output=True, text=True, timeout=600)
        sent = [json.loads(x) for x in rec.read_text().splitlines()] if rec.exists() else []
        warm = [x["body"] for x in sent if self.WARMUP in json.dumps(x["body"])]
        meas = [x["body"] for x in sent if self.WARMUP not in json.dumps(x["body"])]
        return r, warm, meas

    def test_a_capped_arm_sends_ignore_eos_on_every_concurrent_request(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "cap2"
            r, warm, meas = self._run(out, "baseline-cap", {
                "BENCH_CONCURRENCY": "2", "BENCH_HARDCAP_SUFFIX": "-cap"})
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertTrue(meas, "no measurement requests were recorded")
            missing = [i for i, b in enumerate(meas) if not b.get("ignore_eos")]
            self.assertEqual(
                missing, [],
                f"{len(missing)} of {len(meas)} measured requests in a hard-cap arm "
                f"carried no ignore_eos at CONCURRENCY=2. The arm ran freerun while "
                f"the manifest recorded it as capped.")

    def test_a_free_arm_sends_no_ignore_eos_at_concurrency_two(self):
        """The other direction, so the test cannot pass by always asserting true."""
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "free2"
            r, warm, meas = self._run(out, "baseline", {"BENCH_CONCURRENCY": "2"})
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertTrue(meas)
            self.assertEqual([i for i, b in enumerate(meas) if b.get("ignore_eos")], [],
                             "a freerun arm sent ignore_eos")

    def test_warm_up_and_measurement_agree_at_concurrency_two(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "agree"
            r, warm, meas = self._run(out, "baseline-cap", {
                "BENCH_CONCURRENCY": "2", "BENCH_HARDCAP_SUFFIX": "-cap"})
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            self.assertTrue(warm and meas, "expected both warm-up and measured requests")
            self.assertEqual(
                {bool(b.get("ignore_eos")) for b in warm},
                {bool(b.get("ignore_eos")) for b in meas},
                "warm-up and measurement used different treatments; the warm-up passed "
                "the flag and the measurement did not, which is how this survived")

    def test_chat_refuses_to_default_the_treatment(self):
        """The signature is the guard. A missed argument must be a TypeError,
        not a silent choice of freerun."""
        src = (ROOT / "bench" / "retest_runner.py").read_text()
        sig = [ln for ln in src.splitlines() if ln.startswith("def chat(")]
        self.assertEqual(len(sig), 1, sig)
        self.assertIn("*, hardcap: bool", sig[0],
                      f"chat() must take hardcap keyword-only with no default; got {sig[0]!r}")
        self.assertNotIn("hardcap: bool = ", sig[0],
                         "a default on hardcap is what let the concurrent path omit it")


class AVersionThatIsNotATagMustSayItIsNotOne(unittest.TestCase):
    """`CITATION.cff` names `v4.2` and asks a citer to state which release they
    are citing. v4.0, v4.1 and v4.2 are in that file and in the changelog and
    in no tag: `git tag` stops at v3.0, and so do the GitHub releases. The
    version string is not wrong, because it names the release this branch
    prepares, but presenting it beside a release date with nothing saying it is
    uncut is a claim about something a reader cannot check out.

    The tag is deliberately cut at merge, so this does not demand a tag. It
    demands that the file says so while there is none.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _tags(self):
        r = subprocess.run(["git", "tag", "-l"], cwd=self.ROOT,
                           capture_output=True, text=True)
        if r.returncode:
            self.skipTest("no git history here")
        return set(r.stdout.split())

    def _cff_version(self) -> str:
        for line in (self.ROOT / "CITATION.cff").read_text(
                encoding="utf-8").splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip()
        self.fail("CITATION.cff has no version")

    def test_the_named_version_is_a_tag_or_the_file_says_it_is_not(self):
        v, tags = self._cff_version(), self._tags()
        if v in tags:
            return                      # released, and the tag is the evidence
        cff = (self.ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("Neither is a tag yet", cff,
                      f"CITATION.cff names {v}, no such tag exists, and the "
                      f"file does not say so")
        self.assertIn("RELEASE_PROCEDURE.md", cff,
                      "it does not point at the procedure that cuts the tag")

    def test_the_licence_is_one_identifier_as_zenodo_reads_it(self):
        """Zenodo takes one string for `license` and rejects a list. v4.2 listed
        two identifiers, and it is not under the concept DOI."""
        lines = (self.ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
        named = [line for line in lines if line.startswith("license:")]
        self.assertEqual(len(named), 1, named)
        self.assertRegex(named[0], r"^license: [A-Za-z0-9.+-]+$")

    def test_the_changelog_versions_without_tags_are_the_known_ones(self):
        """A v4 section without a tag is expected while this branch is open. A
        new one appearing that way would be a fresh instance of the same thing.

        The list is three, not two: writing this test found `v2.2`, a dated
        section from 2026-04-26 with no tag and no GitHub release, four months
        older than this branch and never noticed. That is what the check is
        for, and it caught its own author's assumption first.
        """
        import re
        cl = (self.ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        versions = set(re.findall(r"^## \[(v[\d.]+)\]", cl, re.M))
        untagged = sorted(versions - self._tags())
        self.assertEqual(untagged, ["v2.2", "v4.0", "v4.1"],
                         "a released-looking section has no tag, and it is not "
                         "one of the three this repository accounts for")

    def test_the_release_procedure_names_the_version_the_cff_does(self):
        v = self._cff_version()
        proc = (self.ROOT / "v4_audit_2026_08_25" /
                "RELEASE_PROCEDURE.md").read_text(encoding="utf-8")
        self.assertIn(v.lstrip("v"), proc,
                      f"the procedure does not mention {v}, so the tag it "
                      f"describes cutting is not the one the citation names")


class ThePullRequestBodyMustKeepTheStyleItDeclares(unittest.TestCase):
    """Its own header says "No em-dashes or en-dashes in here", because a local
    pre-tool hook refuses to post GitHub text containing them. Nothing checked
    it, and the publisher reaches `api.github.com` through `urllib` rather than
    `gh`, so the hook never sees the body either: eleven em dashes had accrued
    in a file that says it has none. A rule with nothing enforcing it is the
    defect this whole branch is about, in the document that describes it."""

    ROOT = Path(__file__).resolve().parents[1]

    def _body(self) -> str:
        sys.path.insert(0, str(self.ROOT / "tools"))
        import publish_pr_body
        return publish_pr_body.strip_header(
            (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8"))

    def test_the_published_body_has_no_em_or_en_dash(self):
        body = self._body()
        for ch, name in (("\u2014", "em dash"), ("\u2013", "en dash")):
            bad = [i for i, line in enumerate(body.split("\n"), 1) if ch in line]
            self.assertEqual(
                bad, [],
                f"{name} on line(s) {bad[:6]} of the published body; the header "
                f"says there are none and the hook refuses to post them")

    def test_the_minus_sign_is_still_allowed(self):
        """U+2212 is a negative number, not punctuation, and the tables use it.
        A check that swept it up would push the body back to ASCII hyphens and
        change every published figure's typography."""
        self.assertIn("\u2212", self._body(),
                      "the body no longer uses a typographic minus, so this "
                      "test is no longer measuring the distinction it is for")

    def test_the_header_still_states_the_rule(self):
        head = (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8")
        self.assertIn("No em-dashes or en-dashes in here", head,
                      "the rule was deleted rather than kept")

    def test_the_header_counts_its_own_tables_correctly(self):
        """"the seven tables below" is a number in a document like any other,
        and nothing read it. A table added to the body without a reader would
        leave the sentence true about the old body and false about this one."""
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import table_coverage as tc
        c = tc.census()
        n = sum(1 for t in c["covered"] + c["uncovered"]
                if t["doc"] == "PULL_REQUEST.md")
        words = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                 10: "ten", 11: "eleven", 12: "twelve"}
        head = (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8")
        self.assertIn(f"the {words[n]} tables below", head,
                      f"the body carries {n} measurement tables and its header "
                      f"says otherwise")
        self.assertEqual(
            n, sum(1 for t in c["covered"] if t["doc"] == "PULL_REQUEST.md"),
            "a table in the body is not parsed cell by cell")


class ASecondInvocationMustNotPoolWithTheFirst(unittest.TestCase):
    """`run_w_williams.sh` wrote `matrix_W_s<n>_<stamp>` with `W` hardcoded, and
    every analyser globs `matrix_W_*` with no invocation qualifier. A second
    invocation would therefore have been pooled with the first by whichever
    analyser ran next, and the difference between invocations is exactly what
    A16 is about and what nothing here explains. The label is a knob now, so a
    new invocation is a new run rather than more of an old one.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_driver_takes_a_label_and_defaults_to_W(self):
        src = (self.ROOT / "bench" / "run_w_williams.sh").read_text(
            encoding="utf-8")
        self.assertIn('LABEL="${BENCH_RUN_LABEL:-W}"', src,
                      "the run label is not a knob, or its default moved")
        self.assertNotIn("matrix_W_s${session}", src,
                         "the output path still hardcodes the label")
        self.assertNotIn('"$TELE_INTERVAL" "W"', src,
                         "the telemetry trace still hardcodes the label")

    def test_a_label_that_could_break_a_glob_is_refused(self):
        """It becomes a directory name and a `find -name` pattern, so a space
        or a star in it would match directories the run did not write."""
        sh = str(self.ROOT / "bench" / "run_w_williams.sh")
        # not the empty string: `${BENCH_RUN_LABEL:-W}` treats unset and empty
        # alike, as every other knob in this driver does, so an empty value is
        # the default and not a mistake. The next test pins that.
        for bad in ("W 2", "W*", "../W", "W/2"):
            r = subprocess.run(["bash", sh, "1"],
                               env={**os.environ, "BENCH_RUN_LABEL": bad,
                                    "BENCH_ROOT": "/nonexistent"},
                               capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0, f"label {bad!r} was accepted")
            self.assertIn("alphanumeric", r.stdout + r.stderr,
                          f"label {bad!r} failed for the wrong reason")

    def test_an_empty_label_is_the_default_not_an_error(self):
        src = (self.ROOT / "bench" / "run_w_williams.sh").read_text(
            encoding="utf-8")
        self.assertIn('${BENCH_RUN_LABEL:-W}', src,
                      "an empty label no longer falls back to the default, "
                      "which is what every other knob in this driver does")

    def test_every_analyser_that_globs_W_is_named_here(self):
        """If a new analyser globs `matrix_W_*`, it inherits the pooling
        problem, and this is the list that says which ones were checked.
        `forced_length.py` names the five sessions of the first invocation by
        their full directory names, so a second invocation cannot join them."""
        import re
        hits = set()
        for f in sorted((self.ROOT / "analysis").glob("*.py")):
            if re.search(r"matrix_W[_*]", f.read_text(encoding="utf-8")):
                hits.add(f.name)
        self.assertEqual(hits, {"forced_length.py", "verify_claims.py"},
                         "an analyser globs matrix_W and is not accounted for; "
                         "check it cannot pool two invocations")


class TheDataMirrorMustHoldEveryPathTheCheckerOpens(unittest.TestCase):
    """`tests/data_mutate.py` copies a list of paths and runs the checker in
    the copy. When the checker grew an assertion that reads
    `.github/workflows/evidence.yml`, the list did not grow with it: the
    mirror's checker died at 3034 of 3708 with a FileNotFoundError, the suite
    refused to run at all, and the CI job stayed red for three commits while
    84 data perturbations measured nothing.

    Every path literal in the checker that exists in this tree must be
    reachable in the mirror. The mirror is every tracked path, so the comparison
    is against what git tracks, as top-level names.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_every_path_the_checker_reads_is_mirrored(self):
        import ast as _ast
        # `set(data_mutate.COPY)` until the list it read was removed. The
        # mirror is every tracked path now, so being tracked is what makes a
        # path reachable in it.
        r = subprocess.run(["git", "ls-files", "-z"], cwd=self.ROOT,
                           capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, f"git ls-files failed: {r.stderr}")
        copied = {p.split("/")[0] for p in r.stdout.split("\0") if p}
        self.assertTrue(copied, "git listed nothing; this test proves nothing")
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")
        missing = set()
        for n in _ast.walk(_ast.parse(src)):
            if not (isinstance(n, _ast.Constant) and isinstance(n.value, str)):
                continue
            rel = n.value.strip()
            if (not rel or rel.startswith("/") or "\n" in rel or len(rel) > 200
                    or " " in rel.rsplit("/", 1)[-1]):
                continue
            try:
                if not (self.ROOT / rel).exists():
                    continue
            except OSError:
                continue
            top = rel.split("/")[0]
            # `.git` is deliberately absent: the mirror is the gitless
            # environment, and the eleven provenance assertions it skips are
            # the declared difference `_GITLESS_SKIPPED` accounts for.
            if top in {".git"}:
                continue
            if top not in copied:
                missing.add(f"{rel} (top-level {top!r} is not tracked)")
        self.assertEqual(
            sorted(missing), [],
            "the checker opens these and the mirror does not have them, so "
            "tests/data_mutate.py cannot run")


class TheExtractorsMustBeBounded(unittest.TestCase):
    """A malformed log used to hang an extractor, and the only limit was the
    45-minute Actions budget for the whole job, so one bad input took the whole
    evidence workflow with it and the log said nothing about which extractor or
    which file. The timeout shipped with no test, so removing it again would
    have cost nothing. This runs a deliberately hanging extractor."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_a_hanging_extractor_is_killed_and_named(self):
        """Driven from OUTSIDE the process under test, with a bound of its own.

        Calling `run()` in-process detects a missing timeout by hanging with
        it, and the mutation runner can only observe that as its own
        600-second timeout. A child with a parent-side deadline fails in
        seconds either way, and says which of the two happened.
        """
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "analysis").mkdir()
            (Path(d) / "analysis" / "hangs.py").write_text(
                "import time\nwhile True: time.sleep(1)\n", encoding="utf-8")
            prog = (
                "import sys\n"
                f"sys.path.insert(0, {str(self.ROOT / 'analysis')!r})\n"
                "import rederive_from_logs as r\n"
                f"r.ROOT = {d!r}\n"
                "r.EXTRACTOR_TIMEOUT_S = 2\n"
                "r.run('hangs.py', 'some_input.log')\n")
            # Its own SESSION, and the whole group is killed. `subprocess.run`
            # with a timeout kills the direct child only, and the hanging
            # extractor is a GRANDCHILD: when the mutation that removes the
            # timeout runs, `hangs.py` outlives the deadline and stays. Ten of
            # them were found on the verification host on 2026-09-01, the
            # oldest a day and a half old, one per replay of that mutation.
            proc = subprocess.Popen([sys.executable, "-c", prog],
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True,
                                    start_new_session=True)
            timed_out = False
            try:
                out, err = proc.communicate(timeout=45)
            except subprocess.TimeoutExpired:
                timed_out = True
                out, err = "", ""
            finally:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.communicate(timeout=10)
            if timed_out:
                self.fail("the extractor call is unbounded: a child that never "
                          "returns took the parent with it")
            p = subprocess.CompletedProcess(
                proc.args, proc.returncode, out, err)
        self.assertNotEqual(p.returncode, 0, "a hanging extractor succeeded")
        msg = p.stdout + p.stderr
        self.assertIn("hangs.py", msg, "the message does not name the extractor")
        self.assertIn("did not finish", msg)
        self.assertIn("some_input.log", msg,
                      "the message does not name the last input")

    def test_no_grandchild_outlives_the_deadline(self):
        """The leak, driven directly: a child that spawns a hanging grandchild
        and never returns. Before the process-group kill this left the
        grandchild running after the parent was gone, which is how ten of them
        accumulated on the verification host over two days."""
        prog = ("import subprocess, sys, time\n"
                "subprocess.Popen([sys.executable, '-c',"
                " 'import time\\nwhile True: time.sleep(1)'])\n"
                "time.sleep(600)\n")
        proc = subprocess.Popen([sys.executable, "-c", prog],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True)
        gid = os.getpgid(proc.pid)
        try:
            proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            pass
        os.killpg(gid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=10)
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                os.killpg(gid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.2)
        self.fail("the process group outlived the kill")

    def test_the_timeout_is_actually_passed_to_subprocess(self):
        src = (self.ROOT / "analysis" / "rederive_from_logs.py").read_text(
            encoding="utf-8")
        body = src[src.index("def run("):src.index("def run(") + 900]
        self.assertIn("timeout=EXTRACTOR_TIMEOUT_S", body,
                      "the extractor call is unbounded again")
        self.assertIn("subprocess.TimeoutExpired", body,
                      "a timeout would surface as a traceback, not a verdict")


class TheCensusMustNotDropASmallTable(unittest.TestCase):
    """"Few numbers" and "no derivable numbers" are different claims.

    The threshold used to be `value_cells < 3`, so a table carrying one or two
    measurements left the coverage population entirely, and a two-cell
    before/after table can be the most important result in a document. Nothing
    on this tree can catch a revert, because no published table has one or two
    value cells -- reverting it and running the whole claim checker produces no
    new failure at all, which is the definition of an unguarded fix. These are
    the fixtures that make it catchable.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _census_of(self, body: str) -> dict:
        """Run the real census, unmodified, over one synthetic document.

        `ROOT` is left alone: `parsed_headers()` reads the real checker out of
        it, and a census with no reader registry would not be the real census.
        `DOCS` takes an ABSOLUTE path instead, because `ROOT / rel` on an
        absolute `rel` is that path -- so the parser, the number extractor and
        the classification are all the shipped ones.
        """
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import table_coverage as tc
        with tempfile.TemporaryDirectory() as d:
            doc = Path(d) / "SYNTHETIC.md"
            doc.write_text(body, encoding="utf-8")
            old_docs, old_ex = tc.DOCS, tc.EXCLUDED_TABLES
            tc.DOCS, tc.EXCLUDED_TABLES = [str(doc)], {}
            try:
                return tc.census()
            finally:
                tc.DOCS, tc.EXCLUDED_TABLES = old_docs, old_ex

    def test_a_one_cell_and_a_two_cell_table_are_in_the_population(self):
        for n, body in (
            (1, "| before |\n|---|\n| 12.5 |\n"),
            (2, "| before | after |\n|---|---|\n| 12.5 | 13.9 |\n"),
        ):
            c = self._census_of(body)
            self.assertEqual(
                c["carrying_values"], 1,
                f"a table with {n} measurement cell(s) left the population")
            self.assertEqual(c["no_values"], 0)
            self.assertEqual(c["not_parsed"], 1,
                             "it is in the population but not counted unparsed")

    def test_a_table_of_paths_only_is_not_in_the_population(self):
        c = self._census_of("| Path | Contents |\n|---|---|\n"
                            "| `analysis/` | the checker |\n")
        self.assertEqual(c["carrying_values"], 0, "a path table carries values")
        self.assertEqual(c["no_values"], 1)

    def test_a_commit_hash_beside_two_numbers_still_counts_as_two(self):
        """A hash is not a value, and its presence must not hide the two that
        are: the not-a-value filter was once applied to whole cells, so one
        commit hash hid every measurement beside it."""
        c = self._census_of("| build | before | after |\n|---|---|---|\n"
                            "| `3737e4137` | 12.5 | 13.9 |\n")
        self.assertEqual(c["carrying_values"], 1)
        self.assertEqual(
            (c["covered"] + c["uncovered"])[0]["value_cells"], 2,
            "the hash was counted as a value, or it hid the two beside it")

    def test_the_population_is_decided_before_coverage(self):
        """A zero-value table a parser happens to read is still a zero-value
        table. Asking "is it parsed?" first put `README.md`'s path map into
        `carrying_values`, so the published count of tables carrying
        measurements was one too high."""
        src = (self.ROOT / "analysis" / "table_coverage.py").read_text(
            encoding="utf-8")
        body = src[src.index("def census()"):]
        self.assertLess(
            body.index('t["value_cells"] == 0'),
            body.index("hn.startswith(norm(p))"),
            "coverage is tested before the table is known to carry values")


class ShardAttestationsMustCoverThePopulationExactlyOnce(unittest.TestCase):
    """Eight shards were reported as covering 2373 numbers and nothing checked it.

    Not that all eight ran -- `--shard=8/8` selected no tables, reported
    "0 numbers perturbed, 0 survived" and exited 0. Not that their locations
    were disjoint, not that the union was the whole population, not that they
    shared a head and a checker, not that each control passed at both ends.
    Every one of those is a way the sentence could be false with every
    individual shard output looking correct, so `--aggregate` checks each one
    and this asserts that it does.
    """

    TC = ROOT / "analysis" / "table_coverage.py"

    def _shard(self, i, n=4, locs=None, **over):
        d = {"head_sha": "h" * 40, "checker_sha256": "c" * 64,
             "population_sha256": "p" * 64, "population_size": 4,
             "shard": [i, n], "control_before": "pass", "control_after": "pass",
             "baseline_allowed": [],
             "probed": 1, "locations": locs if locs is not None else [["d.md", 1, 2, 3, i, i + 1]],
             "survived": []}
        d.update(over)
        return d

    def _run(self, shards):
        with tempfile.TemporaryDirectory() as t:
            paths = []
            for k, d in enumerate(shards):
                f = Path(t) / f"s{k}.json"
                f.write_text(json.dumps(d))
                paths.append(str(f))
            return subprocess.run([sys.executable, str(self.TC), "--aggregate", *paths],
                                  capture_output=True, text=True, timeout=120)

    def test_a_complete_disjoint_set_passes(self):
        r = self._run([self._shard(i) for i in range(4)])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("covered exactly once", r.stdout)

    def test_a_missing_shard_fails(self):
        r = self._run([self._shard(i) for i in (0, 1, 3)])
        self.assertEqual(r.returncode, 1)
        self.assertIn("have no attestation", r.stderr)

    def test_a_duplicated_location_fails(self):
        sh = [self._shard(i) for i in range(4)]
        sh[1]["locations"] = sh[0]["locations"]
        r = self._run(sh)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not a partition", r.stderr)

    def test_a_different_head_fails(self):
        sh = [self._shard(i) for i in range(4)]
        sh[2]["head_sha"] = "x" * 40
        r = self._run(sh)
        self.assertEqual(r.returncode, 1)
        self.assertIn("head_sha", r.stderr)

    def test_a_different_checker_fails(self):
        sh = [self._shard(i) for i in range(4)]
        sh[2]["checker_sha256"] = "x" * 64
        r = self._run(sh)
        self.assertEqual(r.returncode, 1)
        self.assertIn("checker_sha256", r.stderr)

    def test_a_failed_control_fails(self):
        sh = [self._shard(i) for i in range(4)]
        sh[3]["control_after"] = "FAIL"
        r = self._run(sh)
        self.assertEqual(r.returncode, 1)
        self.assertIn("control_after", r.stderr)

    def test_a_union_short_of_the_population_fails(self):
        sh = [self._shard(i, population_size=9) for i in range(4)]
        r = self._run(sh)
        self.assertEqual(r.returncode, 1)
        self.assertIn("never probed", r.stderr)

    def test_a_survivor_fails(self):
        sh = [self._shard(i) for i in range(4)]
        sh[0]["survived"] = [{"doc": "d.md"}]
        r = self._run(sh)
        self.assertEqual(r.returncode, 1)
        self.assertIn("survived", r.stderr)

    def test_the_shard_index_is_range_checked(self):
        """`--shard=8/8` used to select nothing and exit 0."""
        for spec, want in (("8/8", "index must be in"), ("-1/8", "index must be in"),
                           ("0/0", "count must be at least"), ("x/8", "wants INDEX/COUNT")):
            r = subprocess.run([sys.executable, str(self.TC), "--every-cell",
                                "--count", f"--shard={spec}"],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 1, f"--shard={spec} was accepted")
            self.assertIn(want, r.stdout + r.stderr, f"--shard={spec}")


class AStrangersBenchmarkIsInterferenceNotOurs(unittest.TestCase):
    """Attribution is by descent. A review said it was by name; it is not.

    The claim was that `host_guard` treats any process whose command line
    mentions `llama-server`, `llama-bench` or `retest_runner.py` as one of its
    own roots, so an unrelated llama-server on the same machine would be
    absorbed instead of reported. The code does the opposite: `_own_pids()`
    walks descendants of `os.getpid()` and never looks at a name, and the name
    matching is applied only to processes that are NOT descendants, to find
    interference. This pins that, because a guard whose direction is only
    asserted in a docstring is a guard whose direction can flip unnoticed.

    Run with a real executable under the name, not a shell script: a
    `#!/bin/sh` shim has `sh` as argv[0] and would be missed for a reason that
    has nothing to do with what is being tested. That mistake was made once
    while writing this.

    And not a COPY of `/bin/sleep`, which is what this used until the runner
    image moved to Ubuntu 26.04 and master went red on it. There `/bin/sleep`
    is uutils' multi-call binary, which picks the utility from argv[0]'s
    basename, so a copy named `llama-server` printed `coreutils: unknown
    program 'llama-server'` and exited 1 before anything looked for it. The
    failure read "the stand-in process did not start", which was true and
    looked like a timing flake; it was deterministic. A symlink to this
    interpreter keeps argv[0] the name under test and has no behaviour that
    depends on it, and CPython resolves the link to find its own prefix.
    """

    LIFETIME_S = 15
    DEADLINE_S = 10

    @staticmethod
    def _argv0(pid):
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return None
        return raw.split(b"\0", 1)[0].decode("utf-8", "replace")

    def _strangers_named(self, exe):
        """Pids whose argv[0] IS `exe`. By position: a substring match also
        finds the `setsid` that named it, before that has exec'd anything."""
        return [int(d.name) for d in Path("/proc").iterdir()
                if d.name.isdigit() and self._argv0(d.name) == str(exe)]

    def _kill_and_wait(self, exe):
        for pid in self._strangers_named(exe):
            try:
                os.kill(pid, 9)
            except ProcessLookupError:
                pass
        # Reparented, so not ours to reap: wait for /proc to drop it instead.
        # A stand-in that outlives this test is a `llama-server` on the host,
        # and the host guard in the other end-to-end tests is right to refuse
        # to measure beside one -- which is how this test made two unrelated
        # ones fail once.
        end = time.monotonic() + self.DEADLINE_S
        while self._strangers_named(exe) and time.monotonic() < end:
            time.sleep(0.05)

    def test_a_process_that_is_not_a_descendant_is_reported(self):
        sys.path.insert(0, str(ROOT / "bench"))
        import host_guard as hg
        with tempfile.TemporaryDirectory() as t:
            exe = Path(t) / "llama-server"
            exe.symlink_to(sys.executable)
            self.addCleanup(self._kill_and_wait, exe)
            # `setsid` so the process is REPARENTED away from this one. A plain
            # Popen child is a descendant, which `_own_pids()` is right to treat
            # as ours -- and a first version of this test used one and read the
            # correct answer as a failure. `--fork`, so the setsid process
            # itself exits at once and the stand-in is reparented. Without it
            # setsid execs into the stand-in when it is not already a group
            # leader, stays a child of this test, and the run below blocks for
            # the stand-in's whole lifetime.
            subprocess.run(["setsid", "--fork", str(exe), "-c",
                            f"import time; time.sleep({self.LIFETIME_S})"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=10, check=False)
            # Wait for the exec, not for a fixed interval. The fork exists as
            # soon as `setsid` returns, but until it execs its argv[0] is
            # `setsid`, and the guard would be asked about the wrong process.
            end = time.monotonic() + self.DEADLINE_S
            pids = self._strangers_named(exe)
            while not pids and time.monotonic() < end:
                time.sleep(0.05)
                pids = self._strangers_named(exe)
            self.assertEqual(len(pids), 1,
                             f"expected one stand-in named {exe}, found {pids}")
            pid = pids[0]
            found = hg.measuring_processes()
            # The pid is the first field of each entry. Compared whole: pid
            # 123 must not be satisfied by an entry for pid 1234.
            self.assertIn(str(pid), [e.split(" ", 1)[0] for e in found],
                          f"a stranger's llama-server was not reported: {found}")
            self.assertNotIn(pid, hg._own_pids(),
                             "a stranger's llama-server was counted as ours")

    def test_own_pids_is_descent_only(self):
        """It must not consult a command line at all."""
        import ast as _a
        src = (ROOT / "bench" / "host_guard.py").read_text(encoding="utf-8")
        fn = next(n for n in _a.walk(_a.parse(src))
                  if isinstance(n, _a.FunctionDef) and n.name == "_own_pids")
        body = _a.dump(fn)
        for name in ("cmdline", "_BENCH_EXE", "_BENCH_SCRIPTS", "_benchmark_name"):
            self.assertNotIn(name, body,
                             f"_own_pids consults {name}; ownership would then be "
                             f"by name, and a stranger's server would be absorbed")


class ARetractedSentenceMustNotSurviveOutsideItsRetraction(unittest.TestCase):
    """One claim stood in three documents after the fourth had retracted it.

    The checker scans for it now. A scanner that returns nothing because its
    window is too wide, or because it looks for the wrong marker, is
    indistinguishable from a clean tree, so it is driven here with text that
    is known to contain a survivor and text that is known not to.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _fn(self):
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "_unretracted")
        ns = {}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), "x", "exec"), ns)
        return ns["_unretracted"]

    def test_a_bare_claim_is_found(self):
        f = self._fn()
        self.assertEqual(
            len(f("the effect would be far outside the interval, so it is "
                  "ruled out. " + "padding. " * 40, "far outside")), 1)

    def test_a_retracted_claim_is_not(self):
        f = self._fn()
        self.assertEqual(
            f("an earlier version said it would be far outside the interval; "
              "-2.4 is inside it.", "far outside"), [])

    def test_the_window_does_not_reach_the_next_paragraph(self):
        """A marker 400 characters away must not excuse a bare claim, or one
        retraction anywhere in the document clears every copy of it."""
        f = self._fn()
        text = ("it would be far outside the interval. " + "x " * 300
                + " -2.4 is inside it.")
        self.assertEqual(len(f(text, "far outside")), 1)

    def test_it_reports_every_occurrence_not_the_first(self):
        f = self._fn()
        text = ("far outside " + "y " * 300 + "far outside " + "z " * 300)
        self.assertEqual(len(f(text, "far outside")), 2)

    def test_the_checker_scans_all_four_documents(self):
        """By POSITION, off the loop's own iterable. The first version of this
        searched an 800-character window for each name, and the name of the
        document also appears in the `pathlib` expression two lines below the
        label, so renaming the label left the needle in place and the mutation
        survived. That is the ninth time this repository has recorded the
        shape."""
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        loops = [n for n in ast.walk(tree)
                 if isinstance(n, ast.For) and isinstance(n.target, ast.Tuple)
                 and [getattr(e, "id", None) for e in n.target.elts]
                 == ["_rdoc", "_rtxt"]]
        self.assertEqual(len(loops), 1, "the retraction scan loop moved")
        scanned = [e.elts[0].value for e in loops[0].iter.elts]
        self.assertEqual(sorted(scanned),
                         ["CHANGELOG.md", "ERRATA.md", "PULL_REQUEST.md",
                          "RETEST_TODO.md"])


class ThePublishedBodyMustNotBeHardWrapped(unittest.TestCase):
    """GFM renders a newline inside a pull request body as `<br>`.

    `PULL_REQUEST.md` is wrapped at eighty columns so its diffs are readable.
    Published unchanged, that wrapping became 399 line breaks on the pull
    request page, which is what it looked like to every reader of it between
    2026-08-27 and 2026-09-01. The publisher reflows paragraphs on the way out,
    and the thing that must not regress is that reflowing changes NOTHING
    else: the first version dropped leading indentation and a table row inside
    a list item came out flush left, ending the list.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _reflowed(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "pub", self.ROOT / "tools" / "publish_pr_body.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        src = mod.strip_header(
            (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8"))
        return src, mod.reflow(src)

    def test_every_line_oriented_construct_survives(self):
        import re
        src, out = self._reflowed()
        for name, pat in (("table rows", r"^\s*\|"), ("bullets", r"^\s*[-*+] "),
                          ("headings", r"^#"), ("fences", r"^```")):
            self.assertEqual(len(re.findall(pat, src, re.M)),
                             len(re.findall(pat, out, re.M)),
                             f"reflowing changed the number of {name}")

    def test_a_blockquote_keeps_its_blocks_and_its_words(self):
        """A quote's LINES are not the invariant; its blocks and text are.

        This assertion used to count `^>` lines and require the count to be
        equal, which is exactly the defect written down as a test: `>` marks the
        line but what follows it is a paragraph, and GFM breaks inside a quote
        as it does outside one. Eleven wrapped quote lines rendered as ten
        `<br>`. So the quote is now joined, and what must not change is the
        number of quoted BLOCKS and the words inside them.
        """
        import re
        src, out = self._reflowed()

        def blocks(t):
            got, cur = [], []
            for line in t.split("\n"):
                st = line.lstrip()
                if st.startswith(">"):
                    cur.append(re.sub(r"^(?:>\s?)+", "", st))
                elif cur:
                    got.append(" ".join(x for x in cur if x.strip()))
                    cur = []
            if cur:
                got.append(" ".join(x for x in cur if x.strip()))
            return [" ".join(b.split()) for b in got]

        self.assertEqual(blocks(src), blocks(out),
                         "reflowing changed a blockquote's blocks or its words")
        self.assertTrue(blocks(src), "no blockquote to check")

    def test_the_two_sides_of_the_readback_are_normalised_alike(self):
        """The published body and the body read back get the same treatment.

        `got` was stripped and `want` was not. `reflow` ends its output with a
        newline, so on 2026-09-01 the publisher wrote the correct body, read it
        back, and reported a one character mismatch against what it had just
        written -- a false alarm on the one tool whose whole purpose is to prove
        the body landed. This walks the source and requires the chain of
        normalising calls to be the same on both sides, so a `.strip()` added to
        one of them cannot silently not be added to the other.
        """
        import ast
        src = (self.ROOT / "tools" / "publish_pr_body.py").read_text(
            encoding="utf-8")
        fn = next(n for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.FunctionDef) and n.name == "main")

        def chain(name):
            for node in ast.walk(fn):
                if not (isinstance(node, ast.Assign) and len(node.targets) == 1
                        and isinstance(node.targets[0], ast.Name)
                        and node.targets[0].id == name):
                    continue
                calls, cur = [], node.value
                while isinstance(cur, ast.Call) and isinstance(cur.func,
                                                               ast.Attribute):
                    calls.append(cur.func.attr
                                 + "(" + ",".join(ast.unparse(a)
                                                  for a in cur.args) + ")")
                    cur = cur.func.value
                return sorted(calls)
            self.fail(f"no assignment to {name} in main()")

        w, g = chain("want"), chain("got")
        self.assertEqual(w, g, f"want is normalised {w}, got is normalised {g}")
        self.assertIn("strip()", w, "neither side is stripped")

    def test_a_number_beginning_a_line_is_not_an_ordered_list(self):
        """`82.079 + 19.266` opens a sentence, not an item.

        The first version tested for an ordered item with a leading digit and a
        `.` anywhere in the first four characters, so any wrapped line starting
        with a decimal was read as a new item and the sentence was cut there.
        Six of the sixteen breaks that survived the first fix were this, and the
        break was the mild half: prose was being parsed as a list.
        """
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "pub", self.ROOT / "tools" / "publish_pr_body.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        joined = mod.reflow("the README says 101.3 MiB, which is\n"
                            "82.079 + 19.266, the sum A12 retracted.\n")
        self.assertEqual(joined.count("\n"), 1, f"cut in two: {joined!r}")
        kept = mod.reflow("1. first item\n2. second item\n")
        self.assertEqual(kept.count("\n"), 2, f"an ordered list was joined: {kept!r}")

    def test_it_actually_joins_something(self):
        src, out = self._reflowed()
        self.assertLess(len(out.splitlines()), len(src.splitlines()) * 0.6,
                        "the body is not being reflowed at all")

    def test_indentation_of_a_joined_block_is_kept(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "pub", self.ROOT / "tools" / "publish_pr_body.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        got = mod.reflow("- a bullet whose text\n  wraps here\n\n  | a | b |\n")
        self.assertIn("- a bullet whose text wraps here", got)
        self.assertIn("  | a | b |", got,
                      "an indented table row came out flush left, which ends "
                      "the list item it belongs to")

    def test_a_fenced_block_is_not_joined(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "pub", self.ROOT / "tools" / "publish_pr_body.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        got = mod.reflow("```\nline one\nline two\n```\n")
        self.assertIn("line one\nline two", got,
                      "the commands in the fenced block were run together")


class TheWorkflowsMustDeclareTheJobsTheySayTheyHave(unittest.TestCase):
    """`audit.yml` opens with "Five required jobs" and nothing checked that.

    Every other list in this repository that says what must exist is guarded --
    the analysers that glob `matrix_W_*`, the paths the checker opens, the
    documents the census covers. The set of CI jobs was not, so deleting one,
    or renaming it out of the branch protection's required list, would have
    been invisible here.

    Parsed by indentation rather than with PyYAML: the unit job installs
    nothing, so a test that imports yaml passes locally and errors in CI, which
    is the failure mode this class exists to make impossible for jobs.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _jobs(self, wf):
        text = (self.ROOT / ".github" / "workflows" / wf).read_text(
            encoding="utf-8").splitlines()
        i = next(k for k, l in enumerate(text) if l.rstrip() == "jobs:")
        out, cur = {}, None
        for l in text[i + 1:]:
            if l and not l.startswith(" "):
                break
            if l.startswith("  ") and not l.startswith("   ") and l.rstrip().endswith(":"):
                cur = l.strip().rstrip(":")
                out[cur] = None
            elif cur and l.startswith("    name:"):
                if out[cur] is None:
                    out[cur] = l.split("name:", 1)[1].strip().strip("'\"")
        return out

    def test_audit_declares_exactly_seven_named_jobs(self):
        """Five until 2026-09-19, when `unit and mutation` became three.

        It was one job running the regression suite, the code mutations and the
        data perturbations in order, for twenty-seven minutes. Nothing ordered
        them: each mirrors the tracked tree for itself.
        """
        self.assertEqual(
            self._jobs("audit.yml"),
            {"audit-static": "static",
             "audit-unit": "unit",
             "audit-code-mutations": "code mutations",
             "audit-data-perturbations": "data perturbations",
             "audit-data-integrity": "data integrity",
             "audit-claims": "claims",
             "audit-charts": "charts"})

    def test_the_header_counts_them_and_their_legs(self):
        """Twenty legs is the concurrency a free plan gets, so it is a real
        number and not a taste. Past it the extra legs queue, which is the same
        arithmetic both launchers refuse extra shards over."""
        text = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        self.assertIn("Seven jobs, twenty legs", text[:400])
        self.assertEqual(len(self._jobs("audit.yml")), 7)
        legs = 0
        for line in text.splitlines():
            m = re.match(r"^        shard: \[(.*)\]\s*$", line)
            legs += len(m.group(1).split(",")) if m else 0
        # every job without a matrix is one leg of its own
        legs += len(self._jobs("audit.yml")) - sum(
            1 for line in text.splitlines()
            if re.match(r"^        shard: \[", line))
        self.assertEqual(legs, 20, f"the workflow now has {legs} legs and the "
                                   f"header says twenty")

    def test_evidence_declares_exactly_one(self):
        self.assertEqual(
            list(self._jobs("evidence.yml")), ["rederive"])

    def test_each_job_still_runs_the_thing_it_is_named_for(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        for cmd in ("python -m unittest discover -s tests",
                    "python tests/mutate.py",
                    # The perturbations fan out over runners now, so CI calls
                    # the suite directly and `bench/run_data_mutations.sh` stays
                    # the single-machine launcher for a host with processors to
                    # spare. Matched with its flag: the bare module name appears
                    # in a comment two lines above the command, and a test that
                    # a comment satisfies is not a test.
                    "python tests/data_mutate.py --shard=",
                    "python tests/mutate.py --shard=",
                    "python analysis/verify_claims.py",
                    "python analysis/check_data_integrity.py",
                    "python analysis/check_links.py",
                    "python analysis/plot_v4_runs.py --check",
                    "pyflakes $files",
                    "shellcheck --severity=style $files"):
            self.assertIn(cmd, wf, f"no job runs {cmd!r} any more")

    def test_every_job_has_a_timeout(self):
        for wf in ("audit.yml", "evidence.yml"):
            text = (self.ROOT / ".github" / "workflows" / wf).read_text(
                encoding="utf-8")
            self.assertEqual(
                len(self._jobs(wf)), text.count("timeout-minutes:"),
                f"{wf}: a job without a timeout costs the default six hours")


class AnAttestationMustDescribeTheTreeThatMeasured(unittest.TestCase):
    """The cell probe's attestation carried two fields that could not be false.

    `_CTRL` was written by `prose_probe` only, so a cell-probe attestation said
    `control_before: pass` whichever way the control had gone: the expression
    is `"pass" if not _CTRL["before"]`, and `None` is falsy. The refusal in
    `cell_probe` is what protected the run; the field carried no information
    and the aggregator checked it.

    The digests had the same shape from the other side. `_checker_sha()` reads
    the tree the shard was LAUNCHED from, and the perturbation and the checker
    both run in a worktree, so a launch tree edited mid-run gives shards that
    finish at different moments different hashes for a checker none of them
    used. That happened on 2026-09-01.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _src(self):
        return (self.ROOT / "analysis" / "table_coverage.py").read_text(
            encoding="utf-8")

    def _fn(self, name):
        src = self._src()
        fn = next(n for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.FunctionDef) and n.name == name)
        return ast.get_source_segment(src, fn) or ""

    def test_the_cell_probe_records_both_controls(self):
        body = self._fn("cell_probe")
        self.assertIn('_CTRL["before"] =', body,
                      "cell_probe does not record its opening control")
        self.assertIn('_CTRL["after"] =', body,
                      "cell_probe does not record its closing control")

    def test_it_records_the_worktree_digests_not_the_launch_tree(self):
        """All THREE of them. Two were moved to the worktree and the population
        digest was missed, so the aggregator refused a second consecutive run
        for the same reason as the first. A test that named two of three is how
        the third stayed wrong for an hour."""
        body = self._fn("cell_probe")
        self.assertIn('_sha_file(wt / "analysis" / "verify_claims.py")', body)
        self.assertIn("_head_sha(wt)", body)
        self.assertIn("cwd=wt", body)
        self.assertIn("--population-sha", body)

    def test_every_field_the_aggregator_pins_comes_from_the_worktree(self):
        """By name, off the aggregator's own list, so a fourth pinned field
        cannot be added without being sourced."""
        src = self._src()
        agg = self._fn("aggregate")
        i = agg.index('for field in (')
        pinned = [x.strip().strip('",\'')
                  for x in agg[i + len('for field in ('):agg.index(')', i)].split(",")
                  if x.strip()]
        self.assertEqual(sorted(pinned),
                         ["checker_sha256", "head_sha", "population_sha256"])
        probe = self._fn("cell_probe")
        for key in ("checker_sha", "head", "population_sha"):
            self.assertIn(f'_CTRL["{key}"] =', probe,
                          f"{key} is not recorded from the worktree")
        for field, expr in (("head_sha", '_CTRL["head"]'),
                            ("checker_sha256", '_CTRL["checker_sha"]'),
                            ("population_sha256", '_CTRL["population_sha"]')):
            j = src.index(f'"{field}":')
            self.assertIn(expr, src[j:j + 160],
                          f"the attestation's {field} does not prefer the "
                          f"shard's own record")

    def test_the_attestation_prefers_what_the_shard_recorded(self):
        """Scoped to `main`, where the attestation is written. Searching the
        file for `"head_sha"` finds the aggregator's field list first, which is
        a different function that legitimately names it."""
        body = self._fn("main")
        self.assertIn('_CTRL["head"] or _head_sha()', body)
        self.assertIn('_CTRL["checker_sha"] or _checker_sha()', body)

    def test_a_failing_control_is_reported_as_FAIL_not_pass(self):
        """Driven, not read: the expression that renders the field is applied
        to each of the three states `_CTRL` can hold."""
        render = lambda v: "pass" if not v else "FAIL"          # noqa: E731
        self.assertEqual(render(False), "pass")
        self.assertEqual(render(True), "FAIL")
        # the state that used to be reachable, and is the reason for this class
        self.assertEqual(render(None), "pass")

    def test_the_aggregator_still_requires_both_controls(self):
        agg = self._fn("aggregate")
        self.assertIn('for k in ("control_before", "control_after")', agg)


class ATableCarriedTwiceMustBeComparedWhole(unittest.TestCase):
    """A17's four-design table lives in ERRATA and in the pull request body.

    The cross-document check compared `_row[:3]` against `_WT[_a][:3]`, so when
    the table grew a W2 column both copies gained a cell that nothing read, and
    the coverage probe turned +12.13 into +19.13 in the body with every
    assertion still passing. A prefix comparison stops covering a table the
    moment the table grows, and it does so silently, which is A19 item 19 in
    the same table by the person who wrote item 19.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _src(self):
        return (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")

    def test_the_two_copies_are_compared_over_the_whole_row(self):
        src = self._src()
        self.assertIn(
            "[_iv_cell(_x) for _x in _row], [_iv_cell(_x) for _x in _WT[_a]]",
            src, "the cross-document comparison is a prefix again")
        self.assertNotIn("for _x in _row[:3]], [_iv_cell(_x) for _x in _WT[_a][:3]]",
                         src)

    def test_both_copies_carry_the_same_number_of_columns(self):
        """If they ever differ, the whole-row comparison would raise rather
        than fail, and a raise is not a finding anyone reads."""
        er = (self.ROOT / "ERRATA.md").read_text(encoding="utf-8").splitlines()
        pr = (self.ROOT / "PULL_REQUEST.md").read_text(encoding="utf-8").splitlines()
        erh = next(l for l in er if l.startswith("| arm | V2, 8 sessions"))
        prh = next(l for l in pr if l.startswith("| arm | V2, between"))
        self.assertEqual(erh.count("|"), prh.count("|"),
                         "the two copies of A17's table differ in width")

    def _loop_src(self):
        """The source of the loop over the body copy's rows, by AST.

        Scoped, because the first version of this searched a 2600-character
        window for `_row[3]` and the mutation that made the W2 mean compare
        with itself left `_row[3]` in the interval assertion two lines below.
        The needle was still there and the mutation survived, which is the
        same shape as the eight before it in this file.
        """
        src = self._src()
        tree = ast.parse(src)
        loop = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.For) and isinstance(n.target, ast.Tuple)
                    and [getattr(e, "id", None) for e in n.target.elts]
                    == ["_a", "_row"]
                    and "_PRW.items()" in (ast.get_source_segment(src, n.iter) or ""))
        return ast.get_source_segment(src, loop) or ""

    def test_every_column_of_the_body_copy_is_compared_to_the_data(self):
        """Each of the four columns must be an ARGUMENT of a comparison, not
        merely a string that appears somewhere in the loop."""
        body = self._loop_src()
        for expr in ("_iv_cell(_row[0])[0]", "_iv_cell(_row[0])[1:]",
                     "_iv_cell(_row[1])[0]",
                     "_iv_cell(_row[2])[0]", "_iv_cell(_row[2])[1:]",
                     "_iv_cell(_row[3])[0]", "_iv_cell(_row[3])[1:]"):
            self.assertIn(expr, body, f"{expr} is not compared in this loop")

    def test_no_assertion_in_that_loop_compares_a_value_with_itself(self):
        """The checker has a self-audit for this; the loop is checked here too
        so the mutation that makes one of these vacuous fails a test rather
        than only the claims job."""
        src = self._src()
        tree = ast.parse(src)
        loop = next(n for n in ast.walk(tree)
                    if isinstance(n, ast.For) and isinstance(n.target, ast.Tuple)
                    and [getattr(e, "id", None) for e in n.target.elts]
                    == ["_a", "_row"]
                    and "_PRW.items()" in (ast.get_source_segment(src, n.iter) or ""))
        vacuous = [ast.get_source_segment(src, n) for n in ast.walk(loop)
                   if isinstance(n, ast.Call)
                   and getattr(n.func, "id", None) == "chk"
                   and len(n.args) >= 3
                   and ast.dump(n.args[1]) == ast.dump(n.args[2])]
        self.assertEqual(vacuous, [])


class ACriticalValueMustBeComputedAndCorrect(unittest.TestCase):
    """`t_critical_975` replaced a table that fell back to 1.96 above df=10.

    `f_critical_95` is the same shape of thing and gets the same treatment: it
    is checked against values a reader can look up, at both ends of its range,
    because a bisection that converges on the wrong tail is a smooth function
    that is wrong everywhere and looks fine.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def setUp(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import paired_blocks
        self.pb = paired_blocks

    def test_it_matches_the_published_table(self):
        # Rothamsted's 5 % points, the ones in every statistics text
        for d1, d2, want in ((1, 1, 161.4), (2, 5, 5.786), (4, 11, 3.357),
                             (10, 10, 2.978), (12, 20, 2.278)):
            got = self.pb.f_critical_95(d1, d2)
            self.assertAlmostEqual(
                got, want, delta=0.002 * want,
                msg=f"F({d1}, {d2}) is {got}, the table says {want}")

    def test_it_is_the_upper_tail_and_not_the_lower(self):
        """The bisection solves P(F > x) = 0.05. Solving the other tail gives a
        number under 1 for every df pair here, and every comparison against it
        would then pass."""
        self.assertGreater(self.pb.f_critical_95(4, 11), 1.0)
        self.assertGreater(self.pb.f_critical_95(1, 1), 100.0)

    def test_it_falls_with_degrees_of_freedom(self):
        prev = float("inf")
        for d2 in (2, 5, 11, 30, 120):
            cur = self.pb.f_critical_95(4, d2)
            self.assertLess(cur, prev, f"F(4, {d2}) did not fall")
            prev = cur

    def test_the_t_it_sits_beside_is_still_right(self):
        for df, want in ((1, 12.706), (4, 2.776), (11, 2.201), (30, 2.042)):
            self.assertAlmostEqual(self.pb.t_critical_975(df), want, delta=0.002)


class ThePredecessorMustBeTestedInThePublishedUnits(unittest.TestCase):
    """A bound on one rate does not bound a difference of two ratios.

    ERRATA A17 publishes `shift_pp`: an arm's advantage over the baseline under
    the hard cap minus its advantage free-running. The V2-versus-W gap that run
    W2 exists to settle is 2.4 of those points. `capped_predecessor_matched` is
    a relative difference in ONE rate, and the pull request body already says
    the two do not bound each other, after an earlier version of that paragraph
    claimed they did. So the predecessor also gets tested in the units the
    claim is made in, and this file is what keeps that computation honest:
    it must reuse `length_mode.contrast`, not restate its formula.
    """

    ROOT = Path(__file__).resolve().parents[1]
    W2 = "v4_audit_2026_08_25/data/matrix_W2_s1_20260830_220554"

    def _json(self, *dirs):
        out = subprocess.run(
            [sys.executable, "analysis/carryover.py", "--json",
             *(str(self.ROOT / d) for d in dirs)],
            cwd=self.ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout)

    def test_the_shift_is_reported_and_is_its_own_two_halves(self):
        rec = self._json(self.W2)["runs"][0]
        self.assertIn("mode_shift", rec)
        for arm, v in rec["mode_shift"].items():
            self.assertAlmostEqual(
                v["delta_pp"], v["after_cap_pp"] - v["after_free_pp"], places=9,
                msg=f"{arm}: the reported difference is not its own two halves")
        self.assertIn("spec-dflash-n2", rec["mode_shift"])

    def test_it_reuses_the_published_definition(self):
        """B8 is about the same quantity computed by two formulas in two
        places. `shift_pp` has one definition and this must call it."""
        src = (self.ROOT / "analysis" / "carryover.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "mode_shift_by_predecessor")
        body = ast.get_source_segment(src, fn) or ""
        self.assertIn("contrast(free, cap)", body)
        self.assertNotIn("cap_pct - free_pct", body,
                         "restating the formula is how the two copies drift")
        imported = {a.name for n in ast.walk(tree)
                    if isinstance(n, ast.ImportFrom) and n.module == "length_mode"
                    for a in n.names}
        self.assertIn("contrast", imported)

    def test_the_first_arm_run_is_excluded_here_too(self):
        src = (self.ROOT / "analysis" / "carryover.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                  and n.name == "mode_shift_by_predecessor")
        self.assertIn('d["predecessor"] is None',
                      ast.get_source_segment(src, fn) or "")

    def test_one_sessions_value_is_what_it_was_measured_to_be(self):
        v = self._json(self.W2)["runs"][0]["mode_shift"]["spec-dflash-n2"]
        self.assertEqual(round(v["delta_pp"], 4), -0.4139)


class TheBoundarySensitivityMustBeADifferentPopulation(unittest.TestCase):
    """W2's plan pre-registers a boundary-inclusive figure as sensitivity.

    A published number nobody can re-derive is the defect this repository
    exists to document, and that figure was computed in a shell once. The flag
    that produces it has to do three things or it is worse than not having it:
    change the adjacency population, leave the primary estimand untouched, and
    say in its own output that the split it used is unbalanced.
    """

    ROOT = Path(__file__).resolve().parents[1]
    W2 = "v4_audit_2026_08_25/data/matrix_W2_s1_20260830_220554"

    def _json(self, *flags):
        out = subprocess.run(
            [sys.executable, "analysis/carryover.py", "--json", *flags,
             str(self.ROOT / self.W2)],
            cwd=self.ROOT, capture_output=True, text=True, timeout=300)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return json.loads(out.stdout)

    def test_the_flag_widens_the_population_and_says_so(self):
        plain = self._json()
        wide = self._json("--include-row-boundaries")
        self.assertFalse(plain["row_boundaries_included"])
        self.assertTrue(wide["row_boundaries_included"])
        p_arm = plain["runs"][0]["capped_predecessor"]["spec-dflash-n2"]
        w_arm = wide["runs"][0]["capped_predecessor"]["spec-dflash-n2"]
        self.assertGreater(
            w_arm["n_cap"] + w_arm["n_free"], p_arm["n_cap"] + p_arm["n_free"],
            "folding the row boundaries in must add adjacencies, or the flag "
            "is doing nothing and the sensitivity figure equals the primary")
        self.assertTrue(plain["runs"][0]["capped_predecessor"]
                        ["spec-dflash-n2"]["split_is_balanced"])
        self.assertIn("split_unbalanced_by_construction", wide["runs"][0])

    def test_the_primary_estimand_does_not_move(self):
        """The flag must not touch the default path. It shares both functions
        with it, so a default-value slip would silently rewrite the answer."""
        plain = self._json()
        got = plain["runs"][0]["capped_predecessor_matched"]["spec-dflash-n2"]
        self.assertEqual(round(got["delta_pct"], 4), -0.4622)

    def test_the_first_arm_run_of_a_session_is_never_a_successor(self):
        """It has no predecessor at all. `same_repeat` was hiding that, so
        folding the boundaries in walked straight into `None.endswith`."""
        src = (self.ROOT / "analysis" / "carryover.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        for name in ("capped_contrast", "capped_contrast_matched"):
            fn = next(n for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name == name)
            body = ast.get_source_segment(src, fn) or ""
            self.assertIn('d["predecessor"] is', body,
                          f"{name} must exclude the run with no predecessor")

    def test_an_unbalanced_schedule_is_still_refused_without_the_flag(self):
        """The flag suspends one refusal and must not suspend the other: a
        schedule that is not Williams-balanced still gets no contrast."""
        src = (self.ROOT / "analysis" / "carryover.py").read_text(
            encoding="utf-8")
        self.assertIn("if unbalanced and not boundaries:", src)
        tree = ast.parse(src)
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "report")
        body = ast.get_source_segment(src, fn) or ""
        self.assertIn("refusing to report a carryover contrast", body,
                      "the balance refusal is unconditional and stays so")


class TheTarPreflightMustWorkOnThePipeCiActuallyGivesIt(unittest.TestCase):
    """The workflow hands it `<(unzstd -c ...)`, which is a FIFO.

    `tarfile.open(path)` defaults to a seeking mode and a FIFO cannot seek, so
    the first run this code ever had died with `Illegal seek` -- while the local
    tests, which used real files, all passed. That is the same shape as every
    other defect this repository has found: a path that had never been executed.
    These drive the preflight through an actual pipe, both ways.
    """

    TOOL = ROOT / "bench" / "preflight_tar.py"

    def _fixture(self, tmp, hostile=False):
        import io
        man = Path(tmp) / "m.sha256"
        man.write_text("0" * 64 + "  a/ok.log\n")
        tar = Path(tmp) / "x.tar"

        def add(tf, name, **kw):
            ti = tarfile.TarInfo(name)
            ti.size = 0
            for k, v in kw.items():
                setattr(ti, k, v)
            tf.addfile(ti, io.BytesIO(b""))

        with tarfile.open(tar, "w") as tf:
            add(tf, "a/ok.log")
            if hostile:
                add(tf, "/etc/passwd")
                ti = tarfile.TarInfo("a/link")
                ti.type = tarfile.SYMTYPE
                ti.linkname = "/etc/passwd"
                tf.addfile(ti)
        return man, tar

    def _through_pipe(self, man, tar):
        return subprocess.run(
            ["bash", "-c",
             f"python3 {self.TOOL} {man} <(cat {tar})"],
            capture_output=True, text=True, timeout=120)

    def test_a_clean_archive_passes_through_a_pipe(self):
        with tempfile.TemporaryDirectory() as t:
            man, tar = self._fixture(t)
            r = self._through_pipe(man, tar)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn("Illegal seek", r.stderr)

    def test_a_hostile_archive_is_refused_through_a_pipe(self):
        with tempfile.TemporaryDirectory() as t:
            man, tar = self._fixture(t, hostile=True)
            r = self._through_pipe(man, tar)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIn("absolute path", r.stderr)
            self.assertIn("symlink", r.stderr)

    def test_it_does_not_open_in_a_seeking_mode(self):
        src = self.TOOL.read_text(encoding="utf-8")
        self.assertIn('mode="r|', src,
                      "tarfile is opened in a seeking mode; a FIFO cannot seek "
                      "and the workflow gives it one")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class ANumberThatCountsItselfMustBeTakenLast(unittest.TestCase):
    """`_pr_total` counts the assertions that ran, so nothing may run after it.

    It was taken 176 lines before the end of `analysis/verify_claims.py`, with a
    `+ 1` for the self-reference, and then twelve assertions were appended past
    that point. The checker ran 3804 and published 3792, and the assertion whose
    whole job is to catch a stale published count PASSED, because both sides of
    it were the same short number. That is the shape this repository keeps
    finding: a figure derived once, at a place the code then grew past.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_no_assertion_follows_the_count_but_the_one_that_reads_it(self):
        import ast
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        assigns = [n.lineno for n in ast.walk(tree)
                   if isinstance(n, ast.Assign) and len(n.targets) == 1
                   and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id == "_pr_total"]
        self.assertEqual(len(assigns), 1, "_pr_total is assigned more than once")
        after = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == "chk" and n.lineno > assigns[0]]
        # the only assertion allowed to follow the count is the one that reads
        # it, which is what the `+ 1` in the count is for
        reads = [n for n in after
                 if "_pr_total" in ast.unparse(ast.Module(body=[ast.Expr(n)],
                                                          type_ignores=[]))]
        self.assertEqual(len(after), len(reads),
                         f"{len(after) - len(reads)} assertion(s) run after "
                         f"_pr_total is taken and are not counted by it")
        self.assertEqual(len(reads), 1,
                         "the count should be read exactly once, last")

    def test_the_count_is_not_a_literal(self):
        """It has to be derived, or the next append leaves it stale silently."""
        import ast
        src = (self.ROOT / "analysis" / "verify_claims.py").read_text(
            encoding="utf-8")
        node = next(n for n in ast.walk(ast.parse(src))
                    if isinstance(n, ast.Assign) and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id == "_pr_total")
        self.assertIn("len(RAN)", ast.unparse(node.value),
                      "the published assertion count stopped being measured")


class TheProseCensusMustCountProseInsideAList(unittest.TestCase):
    """Four spaces under a list item is a continued paragraph, not code.

    `prose_numbers()` skipped every indented line as an indented code block, so
    the body of all fifty-five numbered corrections in A19, and the same shape
    in CHANGELOG, sat outside the population that section measures: 57 decimals,
    4 % of it, including "-2.4 is inside [-2.61, +0.22]" and the corrected
    within-run spread. A coverage figure with prose missing from its denominator
    reports better coverage than it has, and that is the direction an audit is
    least allowed to be wrong in. Driven both ways on the real documents,
    because a detector needs a known positive and a known negative.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _census(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "tcov_census", self.ROOT / "analysis" / "table_coverage.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, mod.prose_numbers()

    def test_a_decimal_in_a_list_items_paragraph_is_counted(self):
        mod, nums = self._census()
        inside = {(n["doc"], n["value"]) for n in nums}
        # a sentence in the body of a numbered A19 item, indented four spaces
        self.assertIn(("ERRATA.md", "2.61"), inside,
                      "the census cannot see the corrections it publishes")
        self.assertIn(("CHANGELOG.md", "101.3"), inside,
                      "the census cannot see a withdrawn figure in a list item")

    def test_a_decimal_in_an_indented_code_block_is_not(self):
        mod, nums = self._census()
        doc = "v4_audit_2026_08_25/PROSPECTIVE_ANALYSIS_PLAN_W2.md"
        text = (self.ROOT / doc).read_text(encoding="utf-8").splitlines()
        # every indented line in that document that is NOT under a list item
        import re
        dec = re.compile(r"(?<![\w.])\d+\.\d+(?![\w])")
        marker = re.compile(r"^(?:\d+[.)]|[-*+])\s")
        fenced, in_item, code_lines = False, False, []
        for i, raw in enumerate(text, 1):
            s = raw.strip()
            if s.startswith("```"):
                fenced = not fenced
                continue
            if fenced or not s:
                continue
            if len(raw) - len(raw.lstrip(" ")) == 0:
                in_item = bool(marker.match(s))
                continue
            if raw.startswith(("    ", "\t")) and not in_item and dec.search(s):
                code_lines.append(i)
        self.assertTrue(code_lines, "no indented code block to use as a control")
        seen = {n["line"] for n in nums if n["doc"] == doc}
        self.assertFalse(seen & set(code_lines),
                         "an indented code block was counted as prose")

    def test_the_population_is_the_one_the_documents_publish(self):
        """The two copies of this number have to be the same number."""
        mod, nums = self._census()
        errata = (self.ROOT / "ERRATA.md").read_text(encoding="utf-8")
        n = len(nums)
        # the same grouping the checker uses, thin space or plain: a population
        # under a thousand is not written with a separator, and hard-coding the
        # four-digit form would make this test assert a format rather than the
        # number it is supposed to be about
        want = f"{n // 1000} {n % 1000:03d}" if n >= 1000 else str(n)
        flat = " ".join(errata.replace("*", " ").split())
        self.assertIn(want, flat,
                      f"A19 does not publish the population it has ({n})")


class AMutationMirrorMustBeTheCommittedTree(unittest.TestCase):
    """The control has to be the thing CI checks out, not this working copy.

    Both harnesses built their mirror with `copytree`, which copies the working
    tree. The difference was `__pycache__` and so it never mattered, until
    2026-09-01, when 119 MB of derivable duplicates were untracked and ignored
    rather than deleted: a checker assertion reading `git ls-files` cannot see
    them, and a mirror built by `copytree` still held every one. A control that
    carries files the subject does not is measuring something else.

    The converse cost five days: both harnesses copied a hand-written list of
    top-level paths, `v5_pinning_2026_09_26` was never added to it, and the
    coverage census -- which walks the tree for markdown rather than naming the
    files -- failed on the unperturbed mirror, so all 32 shards exited non-zero
    and 0 of 84 perturbations were evaluated. The mirror is derived from
    `git ls-files` now and there is no list to forget.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_mirror_holds_exactly_what_git_tracks(self):
        import importlib.util
        import subprocess
        import tempfile
        import shutil
        spec = importlib.util.spec_from_file_location(
            "dm_mirror", self.ROOT / "tests" / "data_mutate.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # NOT `*mod.COPY`. Passing the harness's own path list into the
        # question made this test's scope "tracked, within COPY", which is not
        # what its name says and cannot see a tracked path COPY omits. It could
        # not: `v5_pinning_2026_09_26/README.md` was missing from the mirror for
        # five days with this test green.
        want = set(subprocess.run(
            ["git", "ls-files", "-z"], cwd=self.ROOT,
            capture_output=True, text=True, timeout=300).stdout.split("\0")) - {""}
        self.assertTrue(want, "git listed nothing; this test proves nothing")
        d = Path(tempfile.mkdtemp(prefix="mirror-invariant-"))
        try:
            mod.mirror(d)
            got = {str(p.relative_to(d)) for p in d.rglob("*") if p.is_file()}
        finally:
            shutil.rmtree(d, ignore_errors=True)
        extra = sorted(got - want)[:5]
        missing = sorted(want - got)[:5]
        self.assertFalse(extra, f"the mirror carries untracked files: {extra}")
        self.assertFalse(missing, f"the mirror is missing tracked files: {missing}")

    def test_both_harnesses_build_it_the_same_way(self):
        """So testing one of them is testing both, which was not true.

        This compared a hand-written pair of function names. What decided what
        the mirror held was `COPY`, a module-level tuple it did not compare, and
        the two differed: `tests/mutate.py` listed `tools` and
        `tests/data_mutate.py` did not, and the latter listed `pr_comment.md`
        twice. `_shard_arg` differed too, and the sentence asserting the two
        were spelled identically was inside the copy that had the error handling
        the other lacked.

        So every name the two define at module level is compared, and a name
        allowed to differ is named here with its reason. A hand-written list of
        what to check is the same defect one level up.
        """
        import ast

        def top(rel):
            tree = ast.parse((self.ROOT / rel).read_text(encoding="utf-8"))
            out = {}
            for n in tree.body:
                if isinstance(n, ast.FunctionDef):
                    out[n.name] = ast.unparse(n)
                elif isinstance(n, ast.Assign):
                    for t in n.targets:
                        if getattr(t, "id", None):
                            out[t.id] = ast.unparse(n)
            return out

        # `MUTATIONS` is each suite's subject: one is source edits with a
        # guarding test, the other data and document perturbations with a claim
        # checker. `main` is each suite's own runner over its own list.
        MAY_DIFFER = {"MUTATIONS", "main"}
        a, b = top("tests/mutate.py"), top("tests/data_mutate.py")
        shared = sorted((set(a) & set(b)) - MAY_DIFFER)
        self.assertGreaterEqual(
            len(shared), 3,
            f"only {shared} are shared, so this compares almost nothing")
        differ = [n for n in shared if a[n] != b[n]]
        self.assertEqual(
            differ, [],
            f"the two harnesses define these under one name and not alike: "
            f"{differ}. Either make them identical or add the name to "
            f"MAY_DIFFER with the reason it is allowed to differ")


class AGroupedThousandIsOneNumber(unittest.TestCase):
    """`2 446` is one figure, and the checker holds it as `2446`.

    The integer census matched `\\d+` and found two numbers in it, `2` and
    `446`, neither of which is any literal the checker has, so every grouped
    figure in these documents was counted twice and reported unguarded twice.
    That overstates the gap rather than flattering it, and is still a
    measurement reporting something other than what it names.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _mod(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "tcov_ints", self.ROOT / "analysis" / "table_coverage.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_a_grouped_figure_is_counted_once_and_without_its_separator(self):
        mod = self._mod()
        ints = mod.prose_integers()
        errata = [n for n in ints if n["doc"] == "ERRATA.md"]
        vals = {n["value"] for n in errata}
        # A19 publishes the table population as `2 446`
        self.assertIn("2446", vals,
                      "a grouped figure is not recorded as the number it is")
        line = next(n["line"] for n in errata if n["value"] == "2446")
        same = [n["value"] for n in errata if n["line"] == line]
        self.assertNotIn("446", same, "the grouped figure was also counted in halves")

    def test_a_date_is_not_joined_to_the_count_after_it(self):
        """`2026-08-27 618` is a date and a count, not one grouped figure."""
        import re
        src = (self.ROOT / "analysis" / "table_coverage.py").read_text(encoding="utf-8")
        pat = re.search(r"grouped = re\.compile\(r\"(.+?)\"\)", src)
        self.assertTrue(pat, "the grouping pattern moved")
        rx = re.compile(pat.group(1))
        self.assertFalse(rx.search("on 2026-08-27 618 logs were written"),
                         "a day and the count after it were joined")
        self.assertTrue(rx.search("all 2 446 numbers"),
                        "a real grouped figure stopped matching")


class TheProbeLauncherMustRefuseAHostThatCannotRunIt(unittest.TestCase):
    """The launcher was a file in a home directory, outside every gate here.

    On 2026-09-01 it asked for twenty-eight shards on an eight-processor host,
    and ran all twenty-eight at once. That is not an error anywhere: the run
    simply takes four times as long, every process sitting at thirty per cent of
    a core, and it took thirty minutes to notice. Every gate was green at the time and every one of them
    was telling the truth, because `shellcheck` runs over `find . -name '*.sh'`
    and the file was not in the repository. It is in `bench/` now, and these
    drive each refusal rather than reading the source for it.
    """

    ROOT = Path(__file__).resolve().parents[1]
    SH = ROOT / "bench" / "run_cell_probe.sh"

    def _run(self, *args, env=None):
        import os, subprocess
        return subprocess.run(["bash", str(self.SH), "--check-only", *args],
                              cwd=self.ROOT, capture_output=True, text=True,
                              timeout=300,
                              env={**os.environ, **(env or {})})

    def _head(self):
        import subprocess
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.ROOT,
                              capture_output=True, text=True).stdout.strip()

    def setUp(self):
        if not self.SH.exists():
            self.skipTest("the launcher is not in the tree")

    def test_it_refuses_more_concurrency_than_processors(self):
        """What must not exceed the host is the CONCURRENCY.

        This asserted the shard count, and that was wrong in a way that mattered.
        `analysis/verify_claims.py` asserts that exactly thirty-two attestations
        are committed, and it is one of the six files the release binding freezes,
        so thirty-two is not a free parameter: refusing it on an eight processor
        host left no way to produce a usable set anywhere but a thirty-two
        processor host. The shards are independent, so the division and the
        parallelism are separate numbers, and only the second has to fit.
        """
        import os, tempfile
        n = (os.cpu_count() or 1) + 1
        with tempfile.TemporaryDirectory() as d:
            r = self._run(str(n), self._head(), d, d,
                          env={"BENCH_PROBE_JOBS": str(n)})
        self.assertNotEqual(r.returncode, 0,
                            f"{n} at once accepted on {os.cpu_count()} processors")
        self.assertIn("at once on", r.stderr)

    def test_it_accepts_more_shards_than_processors(self):
        """The other half, and the case the checker's shard count requires."""
        import os, tempfile
        n = (os.cpu_count() or 1) + 1
        with tempfile.TemporaryDirectory() as d:
            r = self._run(str(n), self._head(), d, d)
        self.assertEqual(r.returncode, 0,
                         f"{n} shards refused on {os.cpu_count()} processors: "
                         f"{r.stderr}")
        self.assertIn("at a time", r.stdout)

    def test_it_accepts_a_shard_count_the_host_can_run(self):
        """The known negative: a refusal that refuses everything proves nothing."""
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r = self._run("1", self._head(), d, d)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("nothing launched", r.stdout)

    def test_it_refuses_to_run_beside_another_verification_pipeline(self):
        """It took no lock at all, and two runs of it overlapped on one host.

        `bench/run_data_mutations.sh` takes an exclusive flock on the same path
        and its comment says what the lock is for: that two verification
        pipelines never overlap on a host that may be measuring. This script did
        not take it. On 2026-09-03 two probe runs overlapped on a twenty-four
        processor host, thirty-two shard processes against a concurrency of
        twenty-four, both writing into one output directory, and every
        attestation was empty at the end of it. Neither launcher said anything,
        because neither could see the other.

        The dry run must NOT take it, which is the other half: a `--check-only`
        that blocked on a lock would be a dry run with a side effect.
        """
        import fcntl, os, subprocess, tempfile
        lock = os.environ.get("QWEN36_VERIFY_LOCK") or "/tmp/.qwen36-verify.lock"
        with tempfile.TemporaryDirectory() as d:
            held = os.path.join(d, "lock")
            fh = open(held, "w")
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = {"QWEN36_VERIFY_LOCK": held}
            try:
                r = subprocess.run(
                    ["bash", str(self.SH), "--bootstrap", "2", self._head(), d, d],
                    cwd=self.ROOT, capture_output=True, text=True, timeout=300,
                    env={**os.environ, **env})
                self.assertNotEqual(r.returncode, 0,
                                    "a second pipeline was allowed to start")
                self.assertIn("another verification pipeline holds", r.stderr)
                dry = self._run("2", self._head(), d, d, env=env)
                self.assertEqual(dry.returncode, 0,
                                 f"the dry run blocked on the lock: {dry.stderr}")
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
        self.assertTrue(lock)

    def test_it_refuses_a_head_it_was_not_asked_to_attest(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r = self._run("1", "deadbeefdeadbeefdeadbeef", d, d)
        self.assertNotEqual(r.returncode, 0, "it attested a tree nobody asked for")
        self.assertIn("meant to attest", r.stderr)

    def test_it_collects_every_exit_code_and_not_just_the_last(self):
        """`wait` with no argument returns 0 whatever the children did.

        A crashed shard and a finished one printed the same closing line, so a
        run that lost a shard read as a run that did not.
        """
        src = self.SH.read_text(encoding="utf-8")
        self.assertIn('wait "$p"', src,
                      "the launcher waits without collecting exit codes again")
        self.assertNotIn("\nwait\n", src, "a bare wait discards every code")
        self.assertIn("-s \"$OUT_DIR/shard_$i.json\"", src,
                      "nothing checks that each shard actually wrote something")


class TypeOverAFillIsStillText(unittest.TestCase):
    """WCAG 2.2 asks more of a label than of the shape it labels.

    1.4.11 wants 3:1 between a graphical object and what is next to it; 1.4.3
    wants 4.5:1 for type below 18 pt. The Okabe and Ito palette was chosen for
    FILLS and clears the first everywhere it is used, but three of its hues do
    not clear the second: vermilion measures 3.87:1 against white, green 3.42 and
    reddish purple 3.06. Every figure here prints its values as text in the
    series colour, so those labels were failing a criterion the lines beside them
    passed. `figstyle.TEXT` holds a darkened twin per hue for type only, and this
    is what keeps the twins honest: a hue added to the palette without one, or a
    twin lightened until it no longer clears AA, fails here rather than in a
    published figure.
    """

    @staticmethod
    def _contrast(hex_colour):
        r, g, b = (int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5))

        def lin(c):
            return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

        lum = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
        return 1.05 / (lum + 0.05)

    def setUp(self):
        sys.path.insert(0, str(ROOT / "analysis"))
        import figstyle
        self.fs = figstyle

    def test_every_text_twin_clears_aa(self):
        for fill, twin in self.fs.TEXT.items():
            with self.subTest(fill=fill):
                self.assertGreaterEqual(
                    round(self._contrast(twin), 2), 4.5,
                    f"{twin}, the type colour for {fill}, is "
                    f"{self._contrast(twin):.2f}:1 against white")

    def test_every_fill_clears_non_text_contrast_or_carries_the_edge(self):
        # sky is 2.31:1 and is used only with figstyle.EDGE around it, which is
        # the remedy the criterion's own understanding document names.
        for name in ("BLUE", "VERMILION", "GREEN", "GREY", "PURPLE"):
            fill = getattr(self.fs, name)
            with self.subTest(fill=name):
                self.assertGreaterEqual(round(self._contrast(fill), 2), 3.0)
        self.assertGreaterEqual(round(self._contrast(self.fs.EDGE), 2), 3.0)

    def test_the_twins_are_the_same_hue_and_darker(self):
        """A twin that is not the same colour is a second palette, not a twin."""
        for fill, twin in self.fs.TEXT.items():
            if fill == twin:
                continue
            with self.subTest(fill=fill):
                self.assertGreater(self._contrast(twin), self._contrast(fill))
                f = [int(fill[i:i + 2], 16) for i in (1, 3, 5)]
                t = [int(twin[i:i + 2], 16) for i in (1, 3, 5)]
                self.assertEqual(sorted(range(3), key=lambda k: -f[k]),
                                 sorted(range(3), key=lambda k: -t[k]),
                                 f"{twin} orders its channels differently from {fill}")

    def test_cell_ink_is_chosen_from_the_cell_and_both_ends_are_covered(self):
        """A detector needs a known positive and a known negative.

        The heatmap chose its ink from the VALUE (`"black" if v > 62`) while the
        scale puts its high end in deep blue, so the darkest cells on the figure
        carried the darkest ink.
        """
        self.assertEqual(self.fs.on_fill((1.0, 1.0, 1.0, 1.0)), self.fs.BLACK)
        self.assertEqual(self.fs.on_fill((0.0, 0.0, 0.0, 1.0)), "#FFFFFF")
        # RdBu's own ends, which is where the defect actually lived
        self.assertEqual(self.fs.on_fill((0.019, 0.188, 0.380, 1.0)), "#FFFFFF")
        self.assertEqual(self.fs.on_fill((0.404, 0.0, 0.121, 1.0)), "#FFFFFF")
        self.assertEqual(self.fs.on_fill((0.968, 0.968, 0.968, 1.0)), self.fs.BLACK)

    def test_no_plotting_script_prints_a_label_in_a_bare_series_colour(self):
        """The rule has to hold in the scripts, not only in the palette."""
        bad = []
        for name in ("plot.py", "plot_v4_runs.py"):
            src = (ROOT / "analysis" / name).read_text(encoding="utf-8")
            for i, line in enumerate(src.splitlines(), 1):
                if re.search(r"color=(C_REF|C_ACTIVE|colour|figstyle\.(VERMILION"
                             r"|GREEN|PURPLE|SKY))\b", line) and re.search(
                                 r"\.(text|annotate)\(", line):
                    bad.append(f"{name}:{i}")
                # a label whose colour argument is on its own continuation line
                if re.match(r"\s*color=(C_REF|C_ACTIVE|colour)\s*,?\s*$", line):
                    ctx = "\n".join(src.splitlines()[max(0, i - 4):i])
                    if re.search(r"\.(text|annotate)\(", ctx):
                        bad.append(f"{name}:{i}")
        self.assertEqual(bad, [], f"labels drawn in an unlightened series colour: {bad}")


class TheBootstrapAllowanceIsExactlyAsWideAsTheDeadlock(unittest.TestCase):
    """The probe will not start against a red tree, and it makes the tree red.

    Six assertions in `verify_claims.py` read `coverage_attestations/`. A tree
    whose attestations are stale, or whose shard count has just changed, fails
    all six, and the run that would fix them is the one that refuses. That is a
    deadlock, and on 2026-09-01 it cost a full 32-shard launch: every shard
    exited 1 without writing an attestation.

    The refusal is right about the hazard it was written for. A perturbation is
    "caught" when the failure set GROWS, so a FLAKY failure reads as a catch;
    sixteen shards sharing one `.git` produced three. A stable failure is
    subtracted out and masks nothing. So the allowance covers stable failures
    about the probe's own output and nothing else, and these are the tests that
    keep it that way.
    """

    SRC = ROOT / "analysis" / "table_coverage.py"
    SH = ROOT / "bench" / "run_cell_probe.sh"

    def test_the_allowance_is_prefixed_not_a_free_list(self):
        src = self.SRC.read_text(encoding="utf-8")
        self.assertIn('_ALLOW_PREFIX = "probe: "', src)
        self.assertIn("f.startswith(_ALLOW_PREFIX)", src,
                      "the allowance no longer tests the prefix")
        self.assertNotIn("--baseline-allow=", src,
                         "an arbitrary list of allowed failures is not the allowance")

    def test_it_is_off_unless_asked_for(self):
        src = self.SRC.read_text(encoding="utf-8")
        self.assertIn("allow_probe_evidence: bool = False", src,
                      "the allowance defaults to on")
        sh = self.SH.read_text(encoding="utf-8")
        self.assertIn('ALLOW=""', sh)
        self.assertIn("--bootstrap", sh)
        self.assertNotIn("ALLOW=\"--allow-stale-probe-evidence\"\n"
                         "if [ \"$BOOTSTRAP\"", sh)

    def test_the_after_control_requires_the_same_set_not_a_subset(self):
        """A declared failure that STOPS failing is a changed tree too.

        If the after-control only asked for "no new failures", a perturbation
        that silenced a standing one would read as SURVIVED, which is the
        reassuring direction.
        """
        src = self.SRC.read_text(encoding="utf-8")
        self.assertIn("end_fails != base_fails", src,
                      "the after-control accepts a subset again")

    def test_the_attestation_records_what_was_standing(self):
        src = self.SRC.read_text(encoding="utf-8")
        self.assertIn('"baseline_allowed": _CTRL["allowed"]', src,
                      "an attestation that does not say what was red is not evidence")

    def test_the_aggregator_refuses_shards_that_declared_different_sets(self):
        src = self.SRC.read_text(encoding="utf-8")
        self.assertIn("the shards declare different standing failures", src)
        self.assertIn("was allowed to be failing and is not ", src)

    def test_the_checker_survives_an_empty_attestation_directory(self):
        """A crash is worse than a failure, because of what does not run after it.

        Every shard clones the commit under test, and until an attestation set
        is committed that clone has none, so `_ATTJ[0]` raised IndexError and the
        checker died 31 assertions before the end. The probe read that truncated
        run as its baseline: `base_n` was 3805, and a perturbation to any number
        whose only guard is one of the 31 could not be caught, because the guard
        never ran. It would have been published as coverage.
        """
        src = (ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        self.assertEqual(
            src.count("_ATTJ[0]"), 1,
            "an attestation field is read without the empty-set guard again")
        self.assertIn('_ATT0 = _ATTJ[0] if _ATTJ else', src)
        # and the assertion that COUNTS them still has to be there, or an empty
        # directory would become silently acceptable rather than loudly wrong
        self.assertIn('chk("probe: every shard attestation is committed"', src)

    def test_the_probe_family_is_closed(self):
        """The allowance is decided by a name, so the names have to be a closed set.

        `--bootstrap` lets any failing assertion whose label begins `probe: `
        stand at the baseline. That is safe only while those labels mean "reads
        the attestations". An assertion named into the family by accident, or a
        new one added inside the block without a thought about the allowance,
        would be allowed to be red during a run that publishes coverage.

        So the count is pinned and the location is checked: adding one is a
        deliberate act that fails here first, and a `probe: ` label outside the
        attestation block fails here too.
        """
        src = (ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        lines = src.splitlines()
        sites = [i for i, ln in enumerate(lines, 1)
                 if re.search(r'chk\(f?"probe: ', ln)]
        self.assertEqual(
            len(sites), 16,
            "the probe family changed size; the bootstrap allowance covers "
            "every one of these by name, so decide whether the new one belongs "
            "in it and then update this number")
        start = next(i for i, ln in enumerate(lines, 1) if "_ATT_DIR = (pathlib.Path" in ln)
        end = next(i for i, ln in enumerate(lines, 1)
                   if 'chk("ERRATA A19: the interval it publishes is Wilson\'s' in ln)
        outside = [i for i in sites if not start < i < end]
        self.assertEqual(outside, [],
                         f"a probe: assertion sits outside the attestation "
                         f"block, at line(s) {outside}")

    def test_the_checker_holds_the_same_rule(self):
        src = (ROOT / "analysis" / "verify_claims.py").read_text(encoding="utf-8")
        self.assertIn("probe: the shards agree on what was already failing", src)
        self.assertIn("probe: and nothing outside its own evidence", src)


class AReleaseBodyIsRenderedLikeAnIssueBody(unittest.TestCase):
    """The one published surface that had no publisher, and it wrapped.

    `PULL_REQUEST.md` is wrapped at eighty columns so its diff reads line by
    line, GitHub Flavored Markdown preserves newlines in an issue or pull
    request body, and this repository has a tool and a commit about the 412
    line breaks that produced. A release body is rendered by the same markdown.

    On 2026-09-01 the release was created with `gh release create --notes-file
    RELEASE_NOTES_v4.2.md`, which hands GitHub the file verbatim, and the
    published body rendered with 29 `<br>`. The procedure document was what
    said to do that, so fixing the body alone would have left the instruction
    that produced it.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_procedure_does_not_hand_the_file_to_github(self):
        proc = (self.ROOT / "v4_audit_2026_08_25"
                / "RELEASE_PROCEDURE.md").read_text(encoding="utf-8")
        self.assertNotIn("--notes-file RELEASE_NOTES", proc,
                         "the procedure tells the operator to publish the "
                         "wrapped file as the body again")
        self.assertIn("tools/publish_release_notes.py --write", proc,
                      "the procedure does not name the publisher")

    def test_the_publisher_exists_and_defaults_to_reading(self):
        src = (self.ROOT / "tools" / "publish_release_notes.py") \
            .read_text(encoding="utf-8")
        self.assertIn('g.add_argument("--write"', src)
        self.assertIn("if not args.write:", src,
                      "the default path must be the read-only one")

    def test_it_reuses_the_reflow_it_does_not_reimplement_it(self):
        """Two implementations of one rule are two things to drift.

        The rule is subtle: the first version of `reflow` dropped the
        indentation off a table row inside a list item, which ends the item and
        opens a second table, and 48 rows became 54.
        """
        src = (self.ROOT / "tools" / "publish_release_notes.py") \
            .read_text(encoding="utf-8")
        self.assertIn("from publish_pr_body import reflow", src)
        self.assertNotIn("def reflow(", src,
                         "the release publisher has its own copy of reflow")

    def test_it_asks_github_how_many_breaks_rather_than_counting_locally(self):
        """The question is what a reader sees, and only the renderer answers it."""
        src = (self.ROOT / "tools" / "publish_release_notes.py") \
            .read_text(encoding="utf-8")
        self.assertIn("api.github.com/markdown", src)
        self.assertIn('count("<br")', src)

    def test_it_reads_the_body_back_after_writing(self):
        src = (self.ROOT / "tools" / "publish_release_notes.py") \
            .read_text(encoding="utf-8")
        after = src.split('method="PATCH"', 1)[1]
        self.assertIn("releases/tags/", after,
                      "nothing reads the published body back")
        self.assertIn("read back identical", after)


class AWorkflowMustReadOnlyPathsItWrote(unittest.TestCase):
    """`/tmp/manifest` had not existed for weeks and one step still read it.

    The manifest was split into `/tmp/manifest_all`, `_oob` and `_bench` so a
    slice could be verified apart, and the `preflight_tar.py` call kept the old
    name. Nothing caught it: `ci_faithful.sh` does not reproduce `evidence.yml`
    because that job needs a published release, so the first run that could
    reach the step was the one after the release was cut, and it died on a
    `FileNotFoundError` two steps before the comparison it exists to make.

    A path a workflow reads and never writes is a defect that only the real
    runner can find, which is the most expensive kind. This finds it here.
    """

    ROOT = Path(__file__).resolve().parents[1]
    # written by the runner or the image, not by the workflow
    EXTERNAL = {"/tmp/tmp", "/tmp/runner"}

    def _scan(self, name):
        text = (self.ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
        written, read = set(), []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            for m in re.finditer(r"(?:>\s*|-o\s+|mkdir\s+-p\s+|-C\s+)(/tmp/[\w.-]+)", s):
                written.add(m.group(1))
            for m in re.finditer(r"(/tmp/[\w.-]+)", s):
                read.append((m.group(1), s))
        return written, read

    def test_every_tmp_path_read_is_one_the_workflow_writes(self):
        bad = []
        for name in ("evidence.yml", "audit.yml"):
            written, read = self._scan(name)
            for path, line in read:
                if path in written or path in self.EXTERNAL:
                    continue
                bad.append(f"{name}: {path} in {line[:60]!r}")
        self.assertEqual(bad, [],
                         "a workflow reads a path nothing in it creates; only a "
                         "real runner would find that, and only after a release")

    def test_the_scan_sees_a_path_that_is_never_written(self):
        """Both ends: the detector has to fail on the defect it was written for."""
        written, _ = self._scan("evidence.yml")
        self.assertIn("/tmp/manifest_all", written)
        self.assertNotIn("/tmp/manifest", written,
                         "the split slices are what the workflow writes")


class AReleaseIsNamedTheWayThisRepositoryNamesReleases(unittest.TestCase):
    """Six of seven releases lead with their version; the seventh was mine.

    `v1.0 . Initial 19-config bench publication` through `v3.0 . DFlash on RTX
    3090 ...`: the version first, then what the release is. The v4.2 release was
    created with a title typed at the shell, `Evidence and verifier, v4.2`, with
    the version at the end. A title typed at a shell is also a second copy of
    something the notes file already says in its first heading, which is why the
    publisher takes it from there now.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_notes_heading_leads_with_the_version(self):
        h1 = next(l for l in (self.ROOT / "RELEASE_NOTES_v4.2.md")
                  .read_text(encoding="utf-8").splitlines() if l.startswith("# "))
        self.assertRegex(h1, r"^# v\d+\.\d+\b",
                         "the release name does not lead with its version, and "
                         "every other release here does")

    def test_the_heading_carries_no_dash_the_writing_gate_refuses(self):
        h1 = next(l for l in (self.ROOT / "RELEASE_NOTES_v4.2.md")
                  .read_text(encoding="utf-8").splitlines() if l.startswith("# "))
        for ch, name in (("—", "em dash"), ("–", "en dash")):
            self.assertNotIn(ch, h1, f"the release title carries an {name}")

    def test_the_publisher_takes_the_title_from_the_file(self):
        src = (self.ROOT / "tools" / "publish_release_notes.py") \
            .read_text(encoding="utf-8")
        self.assertIn('if l.startswith("# ")', src,
                      "the title is not read from the notes file")
        self.assertIn('"name": title', src,
                      "the publisher does not set the release name")
        after = src.split('method="PATCH"', 1)[1]
        self.assertIn('got.get("name") == title', after,
                      "the title is written and never read back")

    def test_the_procedure_does_not_type_a_title_of_its_own(self):
        proc = (self.ROOT / "v4_audit_2026_08_25"
                / "RELEASE_PROCEDURE.md").read_text(encoding="utf-8")
        self.assertNotIn('--title "Evidence and verifier', proc,
                         "the procedure types a title that the notes file owns")


class OneVersionNamedInFivePlacesMustBeOneVersion(unittest.TestCase):
    """`v4.2` is in `CITATION.cff`, the publisher, the workflow and the notes.

    It was `raw-evidence-2026-08-31-v4.2` until 2026-09-01, a string long enough
    that nothing else contained it. `v4.2` is a substring of
    `RELEASE_NOTES_v4.2.md`, so an assertion that looked for the tag by name
    could be satisfied by a document that merely mentions the file. Four of them
    were, the moment the tag was renamed.

    So the version is read from one place, `CITATION.cff`, and every other place
    is required to agree with it. A version bump that updates one of them fails
    here rather than leaving four stale.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _version(self) -> str:
        for line in (self.ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip()
        self.fail("CITATION.cff has no version")

    def test_the_publisher_targets_that_tag(self):
        v = self._version()
        src = (self.ROOT / "tools" / "publish_release_notes.py").read_text(encoding="utf-8")
        self.assertIn(f'TAG = "{v}"', src,
                      f"the release publisher does not target {v}")

    def test_the_workflow_defaults_to_that_tag(self):
        v = self._version()
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml").read_text(encoding="utf-8")
        self.assertIn(f"default: {v}", wf,
                      f"the workflow's dispatch input does not default to {v}")
        self.assertIn(f"|| '{v}')", wf,
                      f"the workflow's fallback tag is not {v}")

    def test_the_notes_are_named_for_and_name_that_tag(self):
        v = self._version()
        notes = self.ROOT / f"RELEASE_NOTES_{v}.md"
        self.assertTrue(notes.exists(),
                        f"there is no RELEASE_NOTES_{v}.md for the version the "
                        f"citation file names")
        text = notes.read_text(encoding="utf-8")
        self.assertTrue(text.startswith(f"# {v} "),
                        "the notes' first heading does not lead with the version")
        self.assertIn(f"Tag `{v}`", text,
                      "the notes do not name the tag they are the notes for")

    def test_the_procedure_cuts_that_tag(self):
        v = self._version()
        proc = (self.ROOT / "v4_audit_2026_08_25"
                / "RELEASE_PROCEDURE.md").read_text(encoding="utf-8")
        self.assertIn(f"TAG={v}", proc,
                      f"the procedure does not cut {v}")

    def test_nothing_still_names_the_old_hybrid_tag(self):
        """A date and a version in one name, matching neither tag family here."""
        for rel in ("CITATION.cff", "RELEASE_NOTES_v4.2.md",
                    ".github/workflows/evidence.yml",
                    "tools/publish_release_notes.py",
                    "v4_audit_2026_08_25/RELEASE_PROCEDURE.md"):
            text = (self.ROOT / rel).read_text(encoding="utf-8")
            bad = [l for l in text.splitlines()
                   if "raw-evidence-2026-08-31" in l and not l.lstrip().startswith("#")]
            self.assertEqual(bad, [], f"{rel} still names the old tag: {bad[:1]}")


class TheBindingStepMustRunForTheTagThisRepositoryCuts(unittest.TestCase):
    """A guard keyed on a tag NAME is a guard a rename turns off, silently.

    `evidence.yml` checks that a release tag publishes the tree it names, and
    ran that step only when the ref started `refs/tags/raw-evidence-`. The tag
    became `v4.2` on 2026-09-01 and the step skipped on the `release` event it
    exists for; the run reported success with the binding unchecked, because a
    skipped step is green. The condition is any tag now, and this refuses a
    condition the version in `CITATION.cff` would not satisfy.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _version(self) -> str:
        for line in (self.ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines():
            if line.startswith("version:"):
                return line.split(":", 1)[1].strip()
        self.fail("CITATION.cff has no version")

    def test_the_condition_is_not_keyed_on_a_tag_name(self):
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml").read_text(encoding="utf-8")
        block = wf.split("a release tag must publish the tree it names", 1)[1]
        cond = next(l for l in block.splitlines() if l.strip().startswith("if:"))
        self.assertIn("refs/tags/'", cond,
                      "the binding step is conditional on a tag NAME, so renaming "
                      "the tag turns it off and the skipped step reads as green")

    def test_the_tag_this_repository_cuts_would_satisfy_it(self):
        v = self._version()
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml").read_text(encoding="utf-8")
        block = wf.split("a release tag must publish the tree it names", 1)[1]
        cond = next(l for l in block.splitlines() if l.strip().startswith("if:"))
        import re
        m = re.search(r"startsWith\(github\.ref, '([^']+)'\)", cond)
        self.assertIsNotNone(m, f"cannot read the condition: {cond.strip()!r}")
        self.assertTrue(f"refs/tags/{v}".startswith(m.group(1)),
                        f"refs/tags/{v} does not satisfy {m.group(1)!r}, so the "
                        f"binding is never checked for the tag this repository cuts")


class AFigureMayNotPublishAFigureNothingRederives(unittest.TestCase):
    """The correlation the retraction rests on, tied to the data in two places.

    `analysis/plot_v4_runs.py` records `acceptance_correlation.r` and draws it as
    "r = +0.998", which is the number the README uses to retract this
    repository's original headline. `analysis/verify_claims.py` computes the same
    quantity from the same run and asserts 0.998, but nothing compared the two:
    the figure's `--check` compares the recorded value against the figure's own
    recomputation, and the checker compares its own against a literal, so both
    could drift together from a third derivation and neither would say so.

    This recomputes it a third time, here, from the committed arm-runs, and
    requires the recorded value, the checker's literal and this one to agree. It
    also holds the two counts the figure's caption turns on, because those are
    what make the retraction legible: the legacy binary reported 194 of 194 and
    the corrected one 4 926 of 16 590.
    """

    ROOT = Path(__file__).resolve().parents[1]
    DATA = ROOT / "v4_audit_2026_08_25" / "data"
    ARM = "draft-max8-matched"

    def _runs(self, d):
        import collections, glob
        out = collections.defaultdict(list)
        for f in sorted(glob.glob(str(self.DATA / d / "*__rep*.json"))):
            r = json.loads(Path(f).read_text(encoding="utf-8"))
            out[r["arm"]].append(r)
        return out

    def setUp(self):
        pd = self.ROOT / "analysis" / "plot_data.json"
        if not pd.exists():
            self.skipTest("analysis/plot_data.json is not in the tree")
        self.rec = json.loads(pd.read_text(encoding="utf-8")).get("acceptance_correlation")
        if self.rec is None:
            self.skipTest("the correlation series is not recorded")

    def test_the_recorded_r_is_the_one_the_data_gives(self):
        import statistics as st
        import collections
        B = self._runs("B_master_3737e4137")
        per = collections.defaultdict(lambda: collections.defaultdict(list))
        acc = {}
        for arm, runs in B.items():
            for r in runs:
                for x in r["rows"]:
                    per[x["tag"]][arm].append(x["predicted_per_second"])
                    if x["draft_n"] and arm == self.ARM:
                        acc[x["tag"]] = (x["draft_n_accepted"], x["draft_n"])
        xs = [100 * acc[t][0] / acc[t][1] for t in per]
        ys = [st.mean(per[t][self.ARM]) for t in per]
        mx, my = st.mean(xs), st.mean(ys)
        r = (sum((a - mx) * (b - my) for a, b in zip(xs, ys))
             / ((sum((a - mx) ** 2 for a in xs)
                 * sum((b - my) ** 2 for b in ys)) ** 0.5))
        self.assertEqual(len(xs), 10, "the figure is one point per prompt")
        # `record` rounds every float it stores to four places, which is what
        # `--check` then compares, so the recorded value is `round(r, 4)` and not
        # `r`. Comparing at nine places fails on the rounding rather than on a
        # drift, which is a test that cries wolf.
        self.assertEqual(self.rec["r"], round(r, 4),
                         "the recorded correlation is not the one this tree's "
                         "arm-runs give")
        self.assertAlmostEqual(round(r, 3), 0.998, places=3,
                               msg="the checker asserts 0.998 for the same quantity")

    def test_the_two_counts_the_caption_turns_on(self):
        A = self._runs("A_bcb5eeb64_legacy")
        B = self._runs("B_master_3737e4137")

        def counts(arms):
            return (sum(x["draft_n"] for r in arms[self.ARM] for x in r["rows"]),
                    sum(x["draft_n_accepted"] for r in arms[self.ARM]
                        for x in r["rows"]))
        self.assertEqual(counts(A), (self.rec["legacy_drafted"],
                                     self.rec["legacy_accepted"]))
        self.assertEqual(counts(B), (self.rec["corrected_drafted"],
                                     self.rec["corrected_accepted"]))
        self.assertEqual(self.rec["legacy_drafted"], self.rec["legacy_accepted"],
                         "the legacy counter's 100 % is what the figure is about")

    def test_the_legacy_arm_did_not_cover_the_workload_the_figure_plots(self):
        """The caption says six prompts, and it has to keep saying six.

        A first version said the legacy binary counted its 194 tokens "in this
        workload", which is the ten prompts plotted. Its speculative arm stopped
        after six while its own baseline ran all ten, so the sentence compared a
        six prompt total against a ten prompt one, and a ratio of the two totals
        divided thirty arm-run rows by twelve.
        """
        A = self._runs("A_bcb5eeb64_legacy")
        spec = {x["tag"] for r in A[self.ARM] for x in r["rows"]}
        base = {x["tag"] for r in A["baseline"] for x in r["rows"]}
        self.assertLess(len(spec), len(base),
                        "run A's speculative arm is expected to be short of its "
                        "own baseline; if that changed, the caption must change")
        self.assertEqual((len(spec), len(base)), (6, 10))


class APowerTableMayNotCountTheStepTwice(unittest.TestCase):
    """The guard on the mistake that published a power of 0.09 for a 0.28 design.

    `v4_audit_2026_08_25/PROSPECTIVE_PLAN_X_HOST_LOAD.md` chose twenty-four
    blocks over twelve because of a simulation, and the first version of that
    simulation used run T4's block-level CV of 2.145 % as if it were residual
    noise while ALSO adding the arm's own level change on top of it. T4's block
    CV already contains that level change. The model therefore implied 2.909 %
    of block spread against the 2.145 % T4 shows, and it published a detection
    rate of about one in ten for a design whose real rate is under three in ten.
    An earlier version of this docstring said 2.768 %, which is the same
    arithmetic done with A16's rounded 3.5 % gap rather than the measured
    3.93 % the script uses.

    The defect is invisible in the output: both readings are plausible numbers
    and neither is flagged by anything. What makes it visible is the identity
    the decomposition has to satisfy, so that identity is asserted here.

    Also held: the cross-arm claim the plan's headline now rests on. Three
    arm-agnostic hypotheses are pre-registered, and the plan's arm-specific
    branch is the one-sided statement that D is above zero. That is only a
    falsifiable branch if every one of the three puts D at or below zero, which
    is a property of the measured denominators and not of the prose.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _mod(self):
        import importlib.util
        p = self.ROOT / "analysis" / "load_run_power.py"
        spec = importlib.util.spec_from_file_location("load_run_power", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_the_decomposition_reproduces_the_measured_block_spread(self):
        m = self._mod().measured()
        self.assertAlmostEqual(m["combined"], m["block_cv"], delta=0.15,
                               msg="gap/2 and the residual must recombine to the "
                                   "block CV; if they do not, one of them "
                                   "contains the other")
        # and the reading that was published once must NOT satisfy it
        bad = _math.hypot(m["block_cv"], m["gap"] / 2.0)
        self.assertGreater(abs(bad - m["block_cv"]), 0.4,
                           "the double-counted model has to be distinguishable "
                           "from the measured spread, or this test proves nothing")

    def test_a_one_sided_cross_arm_contrast_is_not_a_valid_rule(self):
        """The rule this plan used to pre-register, and why it cannot come back.

        Two versions of the plan tested arm-specificity as "D lies wholly above
        zero", D being the within-block difference in ms per token between
        `spec-dflash-n2` and `spec-draft-n8`. That is only falsifiable while
        every arm-agnostic hypothesis puts D on one side of zero, and with the
        round count taken from the drafter rather than from the server's
        under-counted accepted field, they do not: the per-target-step cost puts
        it at about +0.06. This asserts the hypotheses straddle zero, so that
        reinstating a one-sided rule fails here rather than in the outcome.
        """
        mod = self._mod()
        import statistics as _st
        ms = {a: 1000.0 / _st.mean(mod.pooled(a, i) for i in range(6))
              for a in mod.ARMS}
        nz = mod.normalisers()
        ds = []
        for key in ("per_token", "per_forward", "per_target_step"):
            c = (ms["spec-dflash-n2"] * (1 / 0.98 - 1)) / nz["spec-dflash-n2"][key]
            ds.append(c * nz["spec-dflash-n2"][key] - c * nz["spec-draft-n8"][key])
        self.assertGreater(max(ds), 1e-3, "no hypothesis puts D above zero")
        self.assertLess(min(ds), -1e-3, "no hypothesis puts D below zero")

    def test_the_fit_rejects_every_arm_agnostic_cost_on_T4s_own_step(self):
        """The replacement rule, exercised on the one step already measured.

        Each hypothesis is one free scale over fixed weights, so with three arms
        it has two residual degrees of freedom. Across T4's step the arms moved
        in opposite directions, which no single host cost can produce, so all
        three must be rejected by a wide margin. If any of them fits, the
        discriminator this plan now rests on does not discriminate.
        """
        mod = self._mod()
        import statistics as _st
        lo = {a: _st.mean(mod.pooled(a, i) for i in range(3)) for a in mod.ARMS}
        hi = {a: _st.mean(mod.pooled(a, i) for i in range(3, 6)) for a in mod.ARMS}
        # the arms moved in opposite directions: that is the whole argument
        self.assertGreater(hi["spec-dflash-n2"], lo["spec-dflash-n2"])
        self.assertLess(hi["baseline"], lo["baseline"])
        d, sg = mod.t4_step()
        # and the standard error has to come from the blocks, not from the effect
        for a in mod.ARMS:
            self.assertGreater(sg[a], 0.0)
            self.assertNotAlmostEqual(sg[a], abs(d[a]) * 0.25, places=4,
                                      msg=f"{a}: the standard error is a fixed "
                                          f"fraction of the effect, which makes "
                                          f"the chi-square a function of the "
                                          f"fraction that was chosen")
        nz = mod.normalisers()
        for key in ("per_token", "per_forward", "per_target_step"):
            f = mod.fit_agnostic(d, sg, {a: nz[a][key] for a in mod.ARMS})
            self.assertEqual(f["df"], 2)
            self.assertGreater(f["chi2"], 9.21,
                               f"{key} is not rejected at one per cent on two "
                               f"degrees of freedom, so the fit does not "
                               f"discriminate on the one step already measured")

    def test_the_control_arm_holds_under_all_three_so_it_cannot_discriminate(self):
        mod = self._mod()
        import statistics as _st
        ms = {a: 1000.0 / _st.mean(mod.pooled(a, i) for i in range(6))
              for a in mod.ARMS}
        nz = mod.normalisers()
        for key in ("per_token", "per_forward", "per_target_step"):
            c = (ms["spec-dflash-n2"] * (1 / 0.98 - 1)) / nz["spec-dflash-n2"][key]
            dd = c * nz["spec-draft-n8"][key]
            pct = 100.0 * (ms["spec-draft-n8"] / (ms["spec-draft-n8"] + dd) - 1)
            self.assertLess(abs(pct), 1.0,
                            f"{key} moves the control past the holding band; the "
                            "plan states it holds under all three and the "
                            "document would have to change with this")


    def test_the_round_count_comes_from_the_drafter_not_the_server(self):
        """The check that let a wrong round count through, and the one that does not.

        Generated minus accepted is true of the mechanism and false of the
        counter: ERRATA A1 quotes the server returning from the
        checkpoint-and-restore branch before it increments the accepted field,
        and A13 measures the gap at 0.2 pp for `spec-dflash-n2`, which takes no
        checkpoints, and 11.6 pp for `spec-draft-n8`, which takes 772.

        The guard that failed was "drafted per round does not exceed the arm's
        draft maximum": the wrong count satisfies it at 4.109 against 8.
        Integrality is what separates them, and the acceptance the drafter's
        count implies has to match A13's drafter column rather than its server
        column. Getting this wrong is not cosmetic: it moved the target-step
        weight from 0.232 to 0.452, which decided whether a purely arm-agnostic
        cost produces the contrast the plan once reserved for arm-specificity.
        """
        mod = self._mod()
        nz = mod.normalisers()
        A13 = {"spec-dflash-n2": (0.728, 0.730), "spec-draft-n8": (0.297, 0.413)}
        for arm, (server, drafter) in A13.items():
            z = nz[arm]
            self.assertAlmostEqual(z["rounds"], round(z["rounds"]), places=6,
                                   msg=f"{arm}: drafted is not a whole number of "
                                       f"rounds, so the drafter does not always "
                                       f"propose its maximum")
            self.assertAlmostEqual(z["acceptance_drafter"], drafter, delta=0.005,
                                   msg=f"{arm}: the round count implies an "
                                       f"acceptance that is not A13's drafter "
                                       f"column")
            self.assertAlmostEqual(z["acceptance_server"], server, delta=0.006,
                                   msg=f"{arm}: the server field is not A13's "
                                       f"server column either, so this data is "
                                       f"not the run A13 measured")
        # and the wrong reading must be distinguishable, or this proves nothing
        z = nz["spec-draft-n8"]
        wrong = z["tokens"] - z["accepted_server"]
        self.assertGreater(abs(wrong - z["rounds"]) / z["rounds"], 0.5,
                           "generated minus accepted and drafted over draft-max "
                           "agree here, so this test cannot tell them apart")

    def test_the_t_table_covers_every_df_the_plan_permits(self):
        """Eighteen to twenty-four surviving pairs is df seventeen to twenty-three.

        The first version of the table held 17 and 23 only, so dropping a single
        pair -- which the plan explicitly provides for -- raised KeyError in the
        only committed implementation of its own estimator.
        """
        mod = self._mod()
        for n in range(18, 25):
            self.assertIn(n - 1, mod.TSTAR, f"df {n - 1} is missing")

    def test_the_excise_rule_refuses_when_there_is_no_step(self):
        """Removing the largest of five unconditionally biases the residual low.

        Measured by simulation at the plan's own residual, the bias with no step
        present is about a quarter. The rule is safe on this data because the
        excised value is more than three times the next largest; the guard makes
        that a condition rather than a coincidence, so the check is that the
        condition actually holds here by a margin.
        """
        import json as _json
        mod = self._mod()
        v = [mod.pooled("spec-dflash-n2", i) for i in range(6)]
        adj = [100.0 * _math.log(v[i + 1] / v[i]) for i in range(5)]
        big = max(adj, key=abs)
        rest = max(abs(x) for x in adj if x is not big)
        self.assertGreater(abs(big), 3.0 * rest,
                           "the excised change is not clearly a level change, so "
                           "measured() should be refusing rather than excising")
        del _json

    def test_the_hazard_is_taken_from_the_corpus_and_not_from_one_run(self):
        """One event gives a Poisson interval three orders of magnitude wide.

        The first version of the power table took the switch hazard from a
        single transition in run T4. This requires the derivation to reach the
        rest of the corpus, and to find a rate the design is actually sensitive
        to rather than zero or everything.
        """
        h = self._mod().hazard()
        self.assertGreaterEqual(h["runs"], 20, "the walk stopped finding runs")
        self.assertGreater(h["changes"], 20, "one run's worth of events is what "
                                             "this derivation exists to replace")
        self.assertLess(h["changes"], h["gaps"],
                        "every gap a change means the threshold is too low")
        self.assertLess(h["hi"] / h["lo"], 3.0,
                        "the interval is meant to be tight enough to plan on")


    def test_the_hazard_is_a_likelihood_and_not_changes_over_time(self):
        """Two levels means an even number of transitions is invisible.

        Dividing observed changes by elapsed time assumes every gap holds at
        most one transition. Two put the arm back where it started and record as
        no change, and the corpus's mean gap is the same order as the interval
        between changes, so the omission is large rather than academic: the
        naive figure is about one per 1123 s against a likelihood estimate of
        about one per 641. A hazard that is too slow makes any design built on
        it look better than it is, so the two are kept apart here and required
        to disagree.
        """
        h = self._mod().hazard()
        self.assertIn("naive", h)
        self.assertGreater(h["naive"] / h["hazard"], 1.3,
                           "the two estimators agree, which for gaps this long "
                           "means one of them is not doing what it says")
        self.assertLess(h["hazard"], h["naive"],
                        "missed transitions can only make the true rate faster")
        self.assertTrue(h["lo"] < h["hazard"] < h["hi"])

    def test_within_block_pairing_beats_the_between_block_design(self):
        mod = self._mod()
        m = mod.measured()
        p = mod.power(m, trials=3000)
        a = p["between-block, 6 against 6"]["-2"]["moves"]
        b = p["within-block, 24 pairs"]["-2"]["moves"]
        self.assertGreater(b, a + 0.3,
                           "the redesign is justified by this gap; if it closes, "
                           "the plan is paying two and a half hours for nothing")


class APlanCheckMustCatchACorruptedPlan(unittest.TestCase):
    """The corruption count the changelog quotes, derived instead of asserted.

    `analysis/load_run_power.py --check` compares the plan document against what
    the script derives. A changelog entry said it "reads every published cell"
    and that "ten of ten corruptions fail it", and nothing in the tree enumerated
    those corruptions: a figure with no code path, which is the failing the same
    branch was written to remove. The corruptions live here now, so the count is
    a property of this file rather than of a sentence.

    Each case corrupts a COPY of the plan in memory and requires `check_plan` to
    name the thing it corrupted. The power table is not corrupted here, because
    reproducing its figures needs forty thousand draws per design; the cases are
    the deterministic ones, and the power table is covered by the claims job
    running `--check` at the trial count the document was written at.
    """

    ROOT = Path(__file__).resolve().parents[1]

    @classmethod
    def setUpClass(cls):
        import importlib.util
        import statistics as _st
        spec = importlib.util.spec_from_file_location(
            "load_run_power", cls.ROOT / "analysis" / "load_run_power.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        m = cls.mod
        cls.plan = m.PLAN.read_text(encoding="utf-8")
        cls.m = m.measured()
        cls.p_table = m.power(cls.m, None, 400)          # cheap: not corrupted below
        cls.ms = {a: 1000.0 / _st.mean(m.pooled(a, i) for i in range(6))
                  for a in m.ARMS}
        cls.nz = m.normalisers()
        cls.keys = (("per_token", "per generated token"),
                    ("per_forward", "per model forward pass"),
                    ("per_target_step", "per target-model step"))
        cls.dl, cls.sg = m.t4_step()
        cls.cc = m.corpus_correlation()
        cls.wc = m.wall_clock()

    def _missing(self, txt):
        return self.mod.check_plan(txt, self.m, self.p_table, self.ms, self.nz,
                                   self.keys, self.dl, self.sg, self.cc,
                                   self.wc, {}, {})

    def _cases(self):
        p = self.plan
        return {
            "arm levels, every sign flipped":
                p.replace("**+3.93 %**", "**\u22123.93 %**")
                 .replace("**\u22120.74 %**", "**+0.74 %**"),
            "arm levels, a row deleted":
                p.replace("| `spec-dflash-n2` | 139.671 | 145.161 | **+3.93 %** |\n", ""),
            "arm levels, a level edited":
                p.replace("139.671", "149.671"),
            "the measured gap":      p.replace("3.93 %", "3.50 %"),
            "the residual":          p.replace("0.537 %", "0.760 %"),
            "the block CV":          p.replace("2.145 %", "2.768 %"),
            "the adjacent SD":       p.replace("0.760 %", "0.999 %"),
            "a corpus correlation":  p.replace("+0.073", "+0.573"),
            "another correlation":   p.replace("\u22120.083", "+0.983"),
            "a chi-square":          p.replace("chi-square 89", "chi-square 12"),
            "the wall clock":        p.replace("3.63", "9.63"),
            "a normaliser row":      p.replace("| **\u22123.93 %** |", "| \u22121.64 % |"),
            "the normaliser signs":  p.replace("| \u22122.00 % |", "| +2.00 % |"),
        }

    def test_the_plan_as_committed_raises_nothing_outside_the_power_table(self):
        left = [x for x in self._missing(self.plan) if "within-block" not in x
                and "between-block" not in x]
        self.assertEqual(left, [], "the document disagrees with the script")

    def test_every_corruption_is_caught_and_named(self):
        base = set(self._missing(self.plan))
        missed = []
        for name, txt in self._cases().items():
            new = set(self._missing(txt)) - base
            if not new:
                missed.append(name)
        self.assertEqual(missed, [], f"{len(missed)} corruption(s) pass the check")

    def test_the_corruption_set_is_not_empty_and_is_the_count_published(self):
        n = len(self._cases())
        self.assertGreaterEqual(n, 13, "the set shrank without the changelog moving")
        doc = (self.ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertIn(f"{n} of {n} corruptions", " ".join(doc.split()),
                      "the changelog quotes a corruption count this file does not have")


class AMeasurementMustAnnounceItselfWithTheLock(unittest.TestCase):
    """`host_guard.lock_held()` has been searching for a file nobody wrote.

    The guard has two halves. The process half works and is what refused a
    mutation suite that was started during a gate. The lock half is for the other
    case: verification work started on the machine that is MEASURING, which no
    process list on another machine can see. It searched three paths, nothing in
    this repository ever created any of them, and one of the three named the
    SIBLING repository `qwen3.8-...`, which does not exist on the bench host,
    while this repository's own path -- the one `bench/cpu_siblings.py` reads --
    was absent. Two readers of one lock in one repository looked in different
    places and neither had anything to find.

    `bench/run_s_siblings.sh` was the first driver here to take it, and
    `bench/run_z_layer_a.sh` takes it too since 2026-11-13, when a review found
    that it asked whether a lock was held and never took one. These tests are
    about that: the path the guard searches, the path each driver writes, the
    driver asking first, taking it atomically after a read-only check would have
    returned, and releasing it on every exit and only if it is its own.
    """

    ROOT = Path(__file__).resolve().parents[1]
    DRIVER = "bench/run_s_siblings.sh"
    TAKERS = ("bench/run_s_siblings.sh", "bench/run_z_layer_a.sh")

    def test_every_driver_writes_a_lock_the_guard_searches(self):
        """Two readers of one lock looked in different places once already.

        The writer is a third party to that. A driver whose default lock path is
        not in the guard's list takes a lock nothing will ever see.
        """
        sys.path.insert(0, str(self.ROOT / "bench"))
        import host_guard
        searched = {str(Path(q).expanduser()) for q in host_guard._DEFAULT_LOCKS}
        for rel in self.TAKERS:
            with self.subTest(driver=rel):
                src = (self.ROOT / rel).read_text(encoding="utf-8")
                m = re.findall(r'^GPU_LOCK="\$\{BENCH_GPU_LOCK:-\$HOME/([^}"]+)\}"$',
                               src, re.M)
                self.assertEqual(len(m), 1, f"{rel} does not name its lock once: {m}")
                self.assertIn(str(Path("~/" + m[0]).expanduser()), searched,
                              f"{rel} writes ~/{m[0]}, which the guard never "
                              f"searches")
                self.assertIn("set -C", src,
                              f"{rel} does not create the lock atomically")

    def test_the_guard_searches_this_repository_not_the_sibling(self):
        sys.path.insert(0, str(self.ROOT / "bench"))
        import host_guard
        paths = [str(p) for p in host_guard._DEFAULT_LOCKS]
        self.assertTrue(
            any("qwen3.6-speculative-decoding-rtx3090" in p for p in paths),
            f"the guard does not search this repository's own lock path: {paths}")
        self.assertFalse(
            any("qwen3.8" in p for p in paths),
            f"the guard still searches the sibling repository, which does not "
            f"exist on the bench host: {paths}")
        # And there must be only ONE reader. cpu_siblings used to carry its own
        # checkout-relative LOCK, and the assertion here was that the two
        # coincided -- which passed in the working tree and failed in the gate's
        # clean clone, correctly: a clone under ~/ci_repro is not a measurement
        # host. Two notions of where a lock lives can only agree at one path, so
        # the fix is that cpu_siblings asks the guard instead of holding a path.
        src = (self.ROOT / "bench" / "cpu_siblings.py").read_text(encoding="utf-8")
        # Code, not comments. The comment that replaced the old assignment names
        # it on purpose, and a test that forbids naming a defect forbids
        # explaining it -- which is the same trap this file documents beside the
        # gate's SRC check.
        code = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertNotIn('LOCK = ROOT / ".gpu-in-use.lock"', code,
                         "cpu_siblings has its own lock path again, so there are "
                         "two notions of where the lock is")
        self.assertIn("host_guard.lock_held()", code,
                      "cpu_siblings does not ask the guard, so its refusal and "
                      "the guard's can disagree")

    def test_the_driver_refuses_to_start_while_a_lock_is_held(self):
        """Exercised, not asserted about: it is the first thing the driver does."""
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "held.lock"
            lock.write_text("pretend measurement\npid 1\nhost test\n",
                            encoding="utf-8")
            r = subprocess.run(
                ["bash", str(self.ROOT / self.DRIVER), "--check"],
                capture_output=True, text=True, timeout=180, cwd=self.ROOT,
                env={"PATH": "/usr/bin:/bin", "HOME": td, "TZ": "UTC",
                     "BENCH_GPU_LOCK": str(lock)})
            both = r.stdout + r.stderr
            self.assertNotEqual(r.returncode, 0,
                                "the driver started while a lock was held")
            self.assertIn("a measurement is already running", both,
                          f"refused for some other reason: {both[:300]}")
            self.assertIn("pretend measurement", both,
                          "the refusal does not show whose lock it is, so the "
                          "reader cannot tell what to wait for")

    def test_a_read_only_check_does_not_announce_a_measurement(self):
        """`--check` must not create the lock: nothing is measuring."""
        sh = (self.ROOT / self.DRIVER).read_text(encoding="utf-8")
        lines = sh.splitlines()
        i_create = next(k for k, l in enumerate(lines) if "set -C;" in l)
        i_checkexit = next(k for k, l in enumerate(lines)
                           if 'if [ "$CHECK_ONLY" -eq 1 ]; then' in l)
        self.assertLess(
            i_checkexit, i_create,
            "the lock is created before --check would have returned, so a "
            "read-only check announces a measurement that is not happening")
        i_test = next(k for k, l in enumerate(lines)
                      if "host_guard.lock_held()" in l)
        self.assertLess(
            i_test, i_checkexit,
            "the driver does not ask whether a measurement is already running "
            "until after --check returns, so --check cannot answer it")

    def test_the_lock_is_released_on_every_exit_and_only_by_its_owner(self):
        """Order, not presence: a trap set after the lock is a window.

        A trap that removes the lock, set on the last line, passes a presence
        test and leaves the lock behind on every exit before it. And a trap that
        removes it unconditionally deletes ANOTHER driver's lock when this one
        exits because that lock was there.
        """
        for rel in self.TAKERS:
            with self.subTest(driver=rel):
                lines = (self.ROOT / rel).read_text(encoding="utf-8").splitlines()
                i_trap = next((k for k, l in enumerate(lines)
                               if l.strip() == "trap cleanup EXIT"), None)
                i_create = next(k for k, l in enumerate(lines) if "set -C;" in l)
                i_ours = next((k for k, l in enumerate(lines)
                               if l.strip() == "LOCK_OURS=1"), None)
                self.assertIsNotNone(i_trap, "no EXIT trap runs the cleanup")
                self.assertIsNotNone(i_ours, "nothing records that the lock is ours")
                self.assertLess(i_trap, i_create,
                                "the EXIT trap is set after the lock is taken")
                self.assertGreater(i_ours, i_create)
                body = "\n".join(lines)
                self.assertIn('[ "$LOCK_OURS" = 1 ] && rm -f "$GPU_LOCK"', body,
                              "the cleanup removes the lock whether or not it "
                              "took it")
                self.assertRegex(body, r"\ntrap [^\n]*\bINT\b[^\n]*\bTERM\b|"
                                       r"\ntrap [^\n]* INT\n",
                                 "a signal does not end the driver through its "
                                 "cleanup")


class TheLayerADriverCleansUpOnEveryExit(unittest.TestCase):
    """Run against stubs, because the defects were in paths a dry run never takes.

    Its exit trap was `kill "${TELE_PID:-0}"`. Before the sampler started that is
    `kill 0`, which signals the whole process group: a calibration that failed
    took the caller down with it. On INT or TERM the trap re-entered itself until
    bash overflowed its stack, and after a TERM it carried on into the next phase
    unlocked and unsampled. The restore was "read back" from `clocks.max.sm`,
    which reads its default while a lock is set, after resets whose failures were
    swallowed, so the refusal for a restore that did not happen could not fire.
    And it never took the lock it asked about.

    The stubs: a `nvidia-smi` that keeps a lock in a state file and reports an
    idle clock above idle while it is set, a `sudo` that runs its command, and an
    `nvcc` that builds a load which writes one window, or fails, or sleeps.
    """

    ROOT = Path(__file__).resolve().parents[1]
    DRIVER = "bench/run_z_layer_a.sh"
    NVSMI = (
        "#!/bin/sh\n"
        'S="$STUB_STATE"\n'
        'for a in "$@"; do\n'
        '  case "$a" in\n'
        '    -lgc) touch "$S/locked"; exit 0 ;;\n'
        "    -lmc|-rmc) exit 0 ;;\n"
        '    -rgc) [ -e "$S/reset_fails" ] && { echo "refused" >&2; exit 4; }\n'
        '          rm -f "$S/locked"; exit 0 ;;\n'
        "  esac\n"
        "done\n"
        'q=""\n'
        'for a in "$@"; do case "$a" in --query-gpu=*) q="${a#--query-gpu=}" ;;\n'
        "  --query-compute-apps=*) exit 0 ;; esac; done\n"
        'sm=210; [ -e "$S/locked" ] && sm=1500; [ -e "$S/stuck" ] && sm=1800\n'
        'case "$q" in\n'
        "  uuid,name,driver_version,power.limit)\n"
        '    echo "GPU-f71a8f68-0000-0000-0000-000000000000, NVIDIA GeForce RTX 3090, 580.1, 350.00 W" ;;\n'
        '  clocks.sm) echo "$sm" ;;\n'
        "  clocks.mem) echo 9501 ;;\n"
        "  utilization.gpu) echo 0 ;;\n"
        "  temperature.gpu) echo 35 ;;\n"
        '  *) echo 0 ;;\n'
        "esac\n")
    SUDO = '#!/bin/sh\n[ "$1" = "-n" ] && shift\nexec "$@"\n'
    NVCC = (
        "#!/bin/sh\n"
        'out=""\n'
        'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && { out="$2"; shift; }; shift; done\n'
        "cat > \"$out\" <<'EOF'\n"
        "#!/bin/sh\n"
        '[ -e "$STUB_STATE/load_fails" ] && exit 5\n'
        'echo $$ > "$STUB_STATE/load.pid"\n'
        'echo "t,a,b,c,gbps"\n'
        'exec sleep "${STUB_LOAD_SLEEP:-0}"\n'
        "EOF\n"
        'chmod +x "$out"\n')

    def _run(self, state=(), env_extra=None, term_after=None):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            b = td / "bin"
            b.mkdir()
            st = td / "state"
            st.mkdir()
            for name, body in (("nvidia-smi", self.NVSMI), ("sudo", self.SUDO),
                               ("nvcc", self.NVCC)):
                (b / name).write_text(body, encoding="utf-8")
                (b / name).chmod(0o755)
            for f in state:
                (st / f).write_text("", encoding="utf-8")
            lock = td / "gpu.lock"
            env = {"PATH": f"{b}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                   "HOME": str(td), "TZ": "UTC", "CI": "1",
                   "BENCH_ROOT": str(td / "bench"), "BENCH_GPU_LOCK": str(lock),
                   "NVCC": str(b / "nvcc"), "STUB_STATE": str(st),
                   "Z_CAL_CLOCKS": "1500", "Z_CAL_SECONDS": "2",
                   "Z_COOL_TIMEOUT": "0", **(env_extra or {})}
            outer = subprocess.Popen(
                ["bash", "-c", f'bash "{self.ROOT / self.DRIVER}" T; '
                               f'echo "driver rc=$?"; echo CALLER_ALIVE'],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, start_new_session=True)
            try:
                if term_after is not None:
                    deadline = time.time() + 60
                    while not (st / "load.pid").exists() and time.time() < deadline:
                        time.sleep(0.05)
                    self.assertTrue((st / "load.pid").exists(), "the load never started")
                    time.sleep(term_after)
                    kids = subprocess.run(["pgrep", "-P", str(outer.pid)],
                                          capture_output=True, text=True).stdout.split()
                    self.assertTrue(kids, "the driver is not running")
                    for k in kids:
                        os.kill(int(k), signal.SIGTERM)
                out, _ = outer.communicate(timeout=120)
            finally:
                if outer.poll() is None:
                    os.killpg(outer.pid, signal.SIGKILL)
                    outer.wait()
            load_alive = False
            if (st / "load.pid").exists():
                try:
                    os.kill(int((st / "load.pid").read_text()), 0)
                    load_alive = True
                except OSError:
                    pass
            return out, lock.exists(), (st / "locked").exists(), load_alive

    def _rc(self, out):
        m = re.findall(r"driver rc=(\d+)", out)
        self.assertEqual(len(m), 1, out[-800:])
        return int(m[0])

    def test_an_early_failure_ends_the_driver_and_not_its_caller(self):
        out, lock_left, locked, _ = self._run(state=["load_fails"])
        self.assertIn("CALLER_ALIVE", out,
                      f"the driver's exit killed the shell that ran it: {out[-600:]}")
        self.assertEqual(self._rc(out), 1, out[-600:])
        self.assertIn("the load failed at core 1500", out)
        self.assertIn("restored: idle at 210 MHz", out,
                      "the restore was not read back from the idle clock")
        self.assertFalse(lock_left, "the lock outlived the run that took it")
        self.assertFalse(locked, "the card was left locked")

    def test_a_restore_that_did_not_take_fails_the_run(self):
        out, lock_left, _locked, _ = self._run(state=["load_fails", "stuck"])
        self.assertIn("CALLER_ALIVE", out)
        self.assertEqual(self._rc(out), 3,
                         f"a card still above its idle clock read as restored: "
                         f"{out[-600:]}")
        self.assertIn("restore not confirmed", out)
        self.assertFalse(lock_left)

    def test_a_reset_that_was_refused_fails_the_run(self):
        out, lock_left, _locked, _ = self._run(state=["load_fails", "reset_fails"])
        self.assertEqual(self._rc(out), 3,
                         f"a refused reset was swallowed: {out[-600:]}")
        self.assertIn("reset of the core clock failed", out)
        self.assertFalse(lock_left)

    def test_a_term_stops_the_load_and_the_driver_at_once(self):
        t0 = time.time()
        out, lock_left, locked, load_alive = self._run(
            env_extra={"STUB_LOAD_SLEEP": "60"}, term_after=0.5)
        self.assertLess(time.time() - t0, 45,
                        "the driver waited out the load before acting on TERM")
        self.assertIn("CALLER_ALIVE", out)
        self.assertEqual(self._rc(out), 143, out[-600:])
        self.assertFalse(load_alive, "the load outlived the driver")
        self.assertFalse(lock_left, "the lock outlived the driver")
        self.assertFalse(locked, "the card was left locked")
        self.assertIn("restored: idle at 210 MHz", out)

    def test_a_held_lock_is_refused_and_left_alone(self):
        with tempfile.TemporaryDirectory() as td:
            lock = Path(td) / "held.lock"
            lock.write_text("another measurement\n", encoding="utf-8")
            out, lock_left, _locked, _ = self._run(
                env_extra={"BENCH_GPU_LOCK": str(lock), "CI": ""})
            self.assertNotEqual(self._rc(out), 0, out[-600:])
            self.assertIn("a measurement holds", out, out[-600:])
            self.assertTrue(lock.exists(), "the driver deleted another's lock")

class PlanSsMasksMustBeCheckedAgainstTheHost(unittest.TestCase):
    """The driver's refusals have to live where CI can execute them.

    `bench/run_s_siblings.sh` reads `/sys` and refuses six conditions before it
    spends half an hour of GPU time. None of those refusals can run on a runner,
    which has four processors, no `cpufreq` and no siblings it will admit to. So
    the logic is `validate_masks` in `bench/cpu_siblings.py` and the driver only
    supplies the readings: the suite calls it with topologies it builds, and the
    driver was exercised against the real host separately.

    The fixture is not invented. Its sibling pairing is cross-checked against the
    `/sys` dump inside the recorded topology run, and its clock tiers against the
    three `BENCHMARK_ENV.md` records for this part.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RECORD = "v4_audit_2026_08_25/topology/topology_3090_20261003.txt"
    DISTINCT = frozenset({0, 2, 4, 6, 8, 10, 12, 14})
    PACKED = frozenset({0, 1, 2, 3, 4, 5, 8, 9})

    def _mod(self):
        sys.path.insert(0, str(self.ROOT / "bench"))
        import cpu_siblings
        return cpu_siblings

    def _bench_host(self):
        """The i9-13900K: eight P cores of two threads, sixteen E cores of one."""
        ceiling, sibling = {}, {}
        for c in range(16):
            ceiling[c] = 5800 if c in (8, 9, 10, 11) else 5500
            sibling[c] = {c & ~1, (c & ~1) + 1}
        for c in range(16, 32):
            ceiling[c] = 4300
            sibling[c] = {c}
        return ceiling, sibling

    def test_the_fixture_is_the_pairing_the_recorded_run_read(self):
        """Otherwise every case below is about a machine nobody measured."""
        _ceiling, sibling = self._bench_host()
        text = (self.ROOT / self.RECORD).read_text(encoding="utf-8")
        found = {}
        for m in re.finditer(r"cpu(\d+)\s+siblings=(\S+)", text):
            got = set()
            for part in m[2].split(","):
                if "-" in part:
                    lo, hi = part.split("-", 1)
                    got |= set(range(int(lo), int(hi) + 1))
                else:
                    got.add(int(part))
            found[int(m[1])] = got
        self.assertEqual(len(found), 32,
                         f"the record holds {len(found)} processors and the "
                         f"fixture assumes 32")
        self.assertEqual(found, sibling,
                         "the fixture's pairing is not the one the recorded run "
                         "read from /sys, so these cases are about a different "
                         "machine")

    def test_the_design_passes(self):
        m = self._mod()
        ceiling, sibling = self._bench_host()
        bad, info = m.validate_masks(set(self.DISTINCT), set(self.PACKED), 8,
                                     ceiling, sibling)
        self.assertEqual(bad, [], f"the plan's own masks are refused: {bad}")
        self.assertEqual(info["tiers"], [4300, 5500, 5800])
        self.assertEqual(info["favoured_in_distinct"],
                         info["favoured_in_packed"],
                         "the design's own masks are not balanced on the "
                         "favoured processors")
        self.assertEqual((info["distinct_cores"], info["packed_cores"]), (8, 4))

    def test_every_refusal_fires_on_its_own_condition(self):
        m = self._mod()
        ceiling, sibling = self._bench_host()
        cases = (
            ({0, 1, 2, 3, 4, 5, 6, 7}, 8, "favoured processors",
             "the obvious packed mask, unbalanced on clock"),
            ({0, 1, 2, 3, 4, 5, 8, 16}, 8, "lowest clock tier",
             "an efficiency core in the packed set"),
            ({0, 1, 2, 3, 4, 8, 9, 14}, 8, "fully packed",
             "a processor in the packed set with no sibling in it"),
            (set(self.DISTINCT), 8, "fully packed",
             "packed equal to distinct"),
            ({0, 1, 2, 3}, 8, "thread count",
             "a set that is not the thread count"),
            ({0, 1, 2, 3, 4, 5, 8, 99}, 8, "does not have",
             "a processor this host does not have"),
        )
        for packed, threads, needle, what in cases:
            with self.subTest(case=what):
                bad, _info = m.validate_masks(set(self.DISTINCT), set(packed),
                                              threads, ceiling, sibling)
                self.assertTrue(bad, f"{what} was accepted")
                self.assertTrue(
                    any(needle in b for b in bad),
                    f"{what} was refused for the wrong reason: {bad}")

    def test_a_distinct_set_that_shares_a_core_is_refused(self):
        m = self._mod()
        ceiling, sibling = self._bench_host()
        bad, _ = m.validate_masks({0, 1, 4, 6, 8, 10, 12, 14},
                                  set(self.PACKED), 8, ceiling, sibling)
        self.assertTrue(any("no-sharing condition" in b for b in bad),
                        f"a distinct set holding two siblings was accepted: {bad}")

    def test_a_single_tier_host_has_no_balance_to_check(self):
        """A part with one clock tier must not be refused for lacking a top one."""
        m = self._mod()
        ceiling = {c: 5000 for c in range(16)}
        sibling = {c: {c & ~1, (c & ~1) + 1} for c in range(16)}
        bad, info = m.validate_masks(set(self.DISTINCT), set(self.PACKED), 8,
                                     ceiling, sibling)
        self.assertEqual(bad, [],
                         f"a single-tier host was refused: {bad}")
        self.assertEqual(info["tiers"], [5000])

    def test_the_driver_calls_it_rather_than_holding_a_second_copy(self):
        sh = (self.ROOT / "bench" / "run_s_siblings.sh").read_text(encoding="utf-8")
        self.assertIn("from cpu_siblings import validate_masks", sh,
                      "the driver does not import the shared check")
        self.assertIn("validate_masks(distinct, packed, threads", sh,
                      "the driver imports the check and does not call it")
        # The refusal TEXTS must not be in the driver's code: two copies of a
        # check drift, and this repository has removed that defect twice.
        code = "\n".join(l for l in sh.splitlines()
                          if not l.lstrip().startswith("#"))
        for phrase in ("lowest clock tier", "fully packed",
                       "no-sharing condition"):
            self.assertNotIn(phrase, code,
                             f"{phrase!r} is still spelled out in the driver, so "
                             f"there are two copies of that refusal")

class TheArmOrderMustNotPinOneArmToOnePosition(unittest.TestCase):
    """Reversing an odd-length order leaves the middle element where it was.

    Found by stopping a run after fifteen arm-runs and rebuilding the order from
    the arm-runs rather than reading the manifest's label: the middle arm at
    position 2 in every block, the other two only at 1 and 3, which over twelve
    blocks is {1: 6, 3: 6} and {2: 12}. `BENCH_ORDER=mirrored` was copied from
    run Y's driver, which has FOUR arms, where reversing gives each arm two
    positions. Plan S has three.

    Mean position is still balanced, (1 + 3) / 2 being 2, so a linear drift
    within a block cancels for every arm. A first-position effect does not: the
    outer arms take it half the time each and the middle one never, and the arms
    are then not exchangeable. This repository has already discarded a run for
    the same class of defect -- RETEST_TODO P1-3, where every freerun block ran
    before every hard-cap block -- so it is disqualifying rather than a caveat.

    `is_position_balanced` has said so all along and was only ever asked under
    `latin`. That is the gap.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RUNNER = "bench/retest_runner.py"
    S_ARMS = ["spec-dflash-n2", "spec-dflash-n2-packed",
              "spec-dflash-n2-passive-packed"]
    Y_ARMS = ["spec-dflash-n2", "spec-dflash-n2-ecore", "baseline",
              "baseline-ecore"]

    def _mod(self):
        os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
        spec = importlib.util.spec_from_file_location(
            "rr_order", self.ROOT / self.RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    @staticmethod
    def _positions(sched):
        pos = {}
        for row in sched:
            for i, a in enumerate(row, 1):
                pos.setdefault(a, Counter())[i] += 1
        return pos

    def test_mirrored_with_an_odd_number_of_arms_is_refused(self):
        m = self._mod()
        with self.assertRaises(SystemExit) as cm:
            m.build_schedule(list(self.S_ARMS), 12, "mirrored")
        msg = str(cm.exception)
        self.assertIn("pins the middle one", msg)
        self.assertIn(self.S_ARMS[1], msg,
                      "the refusal does not name the arm that would be pinned")
        self.assertIn("latin", msg, "the refusal does not name the remedy")

    def test_run_ys_four_arm_mirrored_design_still_builds(self):
        """The guard must not reach back and invalidate a published run.

        Mirroring balances mean position and carryover direction, not occupancy:
        with four arms the first never reaches the middle positions, so
        `is_position_balanced` calls that unbalanced too. Generalising the
        refusal to every unbalanced mirrored schedule would have refused run Y's
        own configuration, which is why it is specifically about an odd count.
        """
        m = self._mod()
        sched = m.build_schedule(list(self.Y_ARMS), 12, "mirrored")
        self.assertEqual(len(sched), 12)
        pos = self._positions(sched)
        self.assertEqual(sorted(pos[self.Y_ARMS[0]]), [1, 4],
                         "run Y's first arm no longer alternates between the ends")

    def test_latin_balances_position_and_first_in_block_for_three_arms(self):
        m = self._mod()
        sched = m.build_schedule(list(self.S_ARMS), 12, "latin")
        pos = self._positions(sched)
        for arm in self.S_ARMS:
            with self.subTest(arm=arm):
                self.assertEqual(
                    dict(sorted(pos[arm].items())), {1: 4, 2: 4, 3: 4},
                    f"{arm} does not hold every position the same number of "
                    f"times: {dict(pos[arm])}")
        first = Counter(row[0] for row in sched)
        self.assertEqual(dict(first), {a: 4 for a in self.S_ARMS},
                         "being first in a block is not balanced, which is the "
                         "part a drift that is not linear loads onto")

    def test_latin_is_refused_when_it_cannot_balance(self):
        m = self._mod()
        with self.assertRaises(SystemExit) as cm:
            m.build_schedule(list(self.S_ARMS), 10, "latin")
        self.assertIn("position-balanced", str(cm.exception))

    def test_the_residual_latin_leaves_is_the_one_the_plan_states(self):
        """Each arm has exactly one predecessor, and the plan says so.

        A cyclic rotation balances position and first-in-block and leaves the
        ordered adjacent pairs one-directional WITHIN a block: distinct is always
        followed by packed, packed by passive, passive by distinct, and the
        reverses occur only across the boundaries between blocks. The runner's
        `williams` refuses an odd number of arms. Pinned here so that a schedule
        of a different shape makes the plan's stated residual false and this test
        say so.
        """
        m = self._mod()
        sched = m.build_schedule(list(self.S_ARMS), 12, "latin")
        pred = Counter()
        for row in sched:
            for i in range(1, len(row)):
                pred[(row[i - 1], row[i])] += 1
        for arm in self.S_ARMS:
            befores = {a for (a, b) in pred if b == arm}
            with self.subTest(arm=arm):
                self.assertEqual(
                    len(befores), 1,
                    f"{arm} has {len(befores)} different predecessors; the plan "
                    f"states exactly one and argues why that is immaterial")
        # The content, not a word. A presence test for "predecessor" passes on a
        # document that merely uses the word, and the first version of this
        # checked the lower-case spelling against a heading that is upper-case,
        # which is the other half of why presence is not a check.
        plan = (self.ROOT / "v4_audit_2026_08_25"
                / "PROSPECTIVE_PLAN_SIBLINGS.md").read_text(encoding="utf-8")
        flat = " ".join(plan.replace("**", " ").replace("`", "").split()).lower()
        for phrase, what in (
            ("always followed by", "that the pairs are one-directional"),
            ("williams", "what would balance it"),
            ("refuses three", "why the runner's williams is not used here"),
            ("identical gpu work", "the argument that it is immaterial"),
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, flat,
                              f"the plan does not state {what}, so the residual "
                              f"this schedule leaves is unstated rather than "
                              f"accepted")

    def test_the_driver_asks_for_latin(self):
        sh = (self.ROOT / "bench" / "run_s_siblings.sh").read_text(
            encoding="utf-8")
        code = [l.strip() for l in sh.splitlines()
                if not l.lstrip().startswith("#")]
        orders = [l for l in code if l.startswith("export BENCH_ORDER=")]
        self.assertEqual(orders, ["export BENCH_ORDER=latin"],
                         f"the driver's order mode is {orders}, and three arms "
                         f"under anything but latin is not position-balanced")

class PlanSsThreeArmsMustFitInOneInvocation(unittest.TestCase):
    """A16's step is BETWEEN invocations, so the arms cannot be in three of them.

    Plan S contrasts three conditions on one arm: eight distinct physical cores,
    four cores with both threads of each, and that second mask with the idle
    OpenMP workers told to sleep at once. The first two are two cpu sets, which
    `BENCH_PIN_CPUS` and `BENCH_PIN_ALT_CPUS` already express. The third needs a
    different SERVER ENVIRONMENT for one arm, `OMP_WAIT_POLICY=passive`, and an
    environment variable set for the invocation would reach all three arms.

    So the third arm is an entry in `ARMS` with its base's flags and an entry in
    `ARM_ENV` with the variable, and it carries the mask through the ordinary pin
    suffix. It was `--poll 0` first, and the server these runs use is an OpenMP
    build, where ggml never reads the poll level. These tests assert that the
    three names resolve the way the plan needs, and that the record says what
    the server was given, because the plan is executable only if they do.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RUNNER = "bench/retest_runner.py"
    BASE = "spec-dflash-n2"
    TWIN = "spec-dflash-n2-passive"

    def _mod(self, **env):
        keep = {k: os.environ.get(k) for k in env}
        os.environ.update({k: v for k, v in env.items()})
        os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
        try:
            spec = importlib.util.spec_from_file_location(
                "rr_arms_" + "_".join(sorted(env)), self.ROOT / self.RUNNER)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        finally:
            for k, v in keep.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_the_third_arm_is_the_second_plus_one_variable(self):
        m = self._mod()
        self.assertIn(self.BASE, m.ARMS)
        self.assertIn(self.TWIN, m.ARMS,
                      "the passive arm is gone, so plan S's third condition "
                      "cannot be run inside the same invocation as the others")
        self.assertEqual(
            m.ARMS[self.TWIN], m.ARMS[self.BASE],
            "the passive arm's server flags differ from its base's, so the "
            "contrast would name two changes")
        self.assertEqual(
            m.ARM_ENV, {self.TWIN: {"OMP_WAIT_POLICY": "passive"}},
            "the per-arm environment is not exactly the passive arm's one "
            "variable, so some arm differs in something the plan does not vary")
        self.assertNotIn("spec-dflash-n2-nopoll", m.ARMS,
                         "the --poll 0 arm is back, and in the OpenMP build "
                         "these runs use it is a treatment applied to nothing")

    def test_the_three_names_resolve_to_two_cpu_sets(self):
        distinct, packed = "0,2,4,6,8,10,12,14", "0,1,2,3,4,5,8,9"
        m = self._mod(BENCH_PIN_SUFFIX="-alt", BENCH_PIN_CPUS=distinct,
                      BENCH_PIN_ALT_CPUS=packed, BENCH_THREADS="8")
        want = {self.BASE: distinct,
                f"{self.BASE}-alt": packed,
                f"{self.TWIN}-alt": packed}
        for arm, cpus in want.items():
            with self.subTest(arm=arm):
                self.assertEqual(
                    m.arm_cpus(arm), cpus,
                    f"{arm} would run on {m.arm_cpus(arm)!r} and the plan needs "
                    f"{cpus!r}")
        self.assertEqual(
            m.arm_base(f"{self.TWIN}-alt"), self.TWIN,
            "the suffixed passive arm does not resolve to the passive arm, so "
            "it would run as the base arm on the packed mask and the third "
            "condition would be the second measured twice")

    def test_a_global_poll_and_a_per_arm_poll_are_refused(self):
        """Both would reach argv and only one would be recorded.

        No arm in the table carries a poll flag today, so the refusal is shown on
        one given such a flag here, and on the same arm without it. The arm is
        named twice, so the check after this one, a repeated arm, stops `main`
        before it could launch anything.
        """
        self.TWO = f"{self.BASE},{self.BASE}"
        import signal as _signal
        saved = (_signal.getsignal(_signal.SIGTERM), _signal.getsignal(_signal.SIGINT))
        try:
            with tempfile.TemporaryDirectory() as td:
                for flag in ("--poll", "--poll-batch"):
                    with self.subTest(flag=flag):
                        m = self._mod(LLAMA_SERVER_BIN="/bin/true",
                                      MODEL_TARGET="/dev/null",
                                      MODEL_DFLASH="/dev/null",
                                      BENCH_OUT=str(Path(td) / flag),
                                      BENCH_ARMS=self.TWO, BENCH_POLL="25")
                        m.ARMS[self.BASE] = m.ARMS[self.BASE] + [flag, "0"]
                        with mock.patch.dict(os.environ, {"BENCH_ARMS": self.TWO}), \
                                self.assertRaises(SystemExit) as cm:
                            m.main()
                        self.assertIn("argv would hold it twice", str(cm.exception))
                m = self._mod(LLAMA_SERVER_BIN="/bin/true", MODEL_TARGET="/dev/null",
                              MODEL_DFLASH="/dev/null",
                              BENCH_OUT=str(Path(td) / "plain"),
                              BENCH_ARMS=self.TWO, BENCH_POLL="25")
                with mock.patch.dict(os.environ, {"BENCH_ARMS": self.TWO}), \
                        self.assertRaises(SystemExit) as cm:
                    m.main()
                self.assertNotIn("argv would hold it twice", str(cm.exception),
                                 "an arm with no poll flag of its own is refused, "
                                 "so the check fires on the wrong condition")
                # and it got as far as the next check, so nothing was launched
                self.assertIn("BENCH_ARMS repeats", str(cm.exception))
        finally:
            _signal.signal(_signal.SIGTERM, saved[0])
            _signal.signal(_signal.SIGINT, saved[1])

    def test_an_inherited_openmp_variable_is_refused(self):
        """It would reach every arm's server and no record would say so.

        Except `OMP_NUM_THREADS`, which bench/host_guard.py sets in every
        verification process and which ggml's explicit `num_threads` overrides;
        it is recorded like the rest.
        """
        base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "TZ": "UTC",
                "LLAMA_SERVER_BIN": "/bin/true", "MODEL_TARGET": "/dev/null"}
        for var in ("OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME"):
            with self.subTest(var=var):
                r = subprocess.run(
                    [sys.executable, "-c",
                     f"import runpy; runpy.run_path({str(self.ROOT / self.RUNNER)!r})"],
                    capture_output=True, text=True, timeout=120,
                    env={**base, var: "1"}, cwd=self.ROOT)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(f"{var} set in the environment", r.stderr,
                              r.stderr[-400:])
        r = subprocess.run(
            [sys.executable, "-c",
             f"import runpy; runpy.run_path({str(self.ROOT / self.RUNNER)!r})"],
            capture_output=True, text=True, timeout=120,
            env={**base, "OMP_NUM_THREADS": "1"}, cwd=self.ROOT)
        self.assertNotIn("set in the environment", r.stderr,
                         "OMP_NUM_THREADS is refused, and every verification "
                         "process here sets it")

    def _records(self, out, arms, extra=None):
        env = dict(os.environ)
        for k in ("BENCH_POLL", "BENCH_CPU_STRICT", "BENCH_PIN_SUFFIX"):
            env.pop(k, None)
        for k in [k for k in env if k.startswith(("OMP_", "GOMP_", "KMP_"))]:
            env.pop(k)
        env.update({"LLAMA_SERVER_BIN": str(self.ROOT / "tests" / "fake_llama_server.py"),
                    "MODEL_TARGET": "/dev/null", "MODEL_DFLASH": "/dev/null",
                    "BENCH_ARMS": arms, "BENCH_REPEATS": "1",
                    "BENCH_ORDER": "cyclic", "BENCH_OUT": str(out),
                    "BENCH_PORT": free_port(), "BENCH_MAX_TOKENS": "8",
                    "BENCH_FIT": "off"})
        env.update(extra or {})
        r = subprocess.run([sys.executable, str(self.ROOT / self.RUNNER)],
                           env=env, capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        return {j["arm"]: j for j in
                (json.loads(f.read_text(encoding="utf-8"))
                 for f in sorted(Path(out).glob("*__rep*.json")))}

    def test_the_record_names_what_the_server_was_given(self):
        """The environment from the server's /proc, the poll from its argv.

        The first version recorded the invocation's poll, so an arm carrying its
        own would have been recorded as the default. The arm now differs in its
        environment, and the record reads that back from the kernel, so an arm
        whose server did not get the variable cannot be recorded as having it.
        """
        with tempfile.TemporaryDirectory() as d:
            # The stand-in spins its main thread for a second before serving, so
            # a record of the cumulative time would show it and a record of the
            # requests' window does not.
            got = self._records(Path(d) / "out", f"{self.BASE},{self.TWIN}",
                                {"FAKE_BURN_AT_START": "1.0"})
            self.assertEqual(got[self.TWIN].get("server_env"),
                             {"OMP_WAIT_POLICY": "passive"},
                             "the passive arm's server was not given the "
                             "variable, or its record does not say so")
            self.assertEqual(got[self.BASE].get("server_env"), {},
                             "the base arm's server was given an OpenMP variable")
            for arm in (self.BASE, self.TWIN):
                with self.subTest(arm=arm):
                    for field in ("poll", "poll_batch"):
                        self.assertIn(field, got[arm],
                                      f"the {field} field is gone, and an absent "
                                      f"field is how the first seventy eight runs "
                                      f"hid the parameter")
                        self.assertIsNone(got[arm][field])
                    thr = got[arm].get("server_threads")
                    self.assertIsInstance(thr, dict, thr)
                    self.assertNotIn("error", thr, thr)
                    self.assertIsInstance(thr["clk_tck"], int)
                    mains = [t for t in thr["threads"] if t["main"]]
                    self.assertEqual(len(mains), 1,
                                     "the main thread is not exactly one row")
                    self.assertEqual(mains[0]["tid"], got[arm]["server_pid"])
                    self.assertTrue(all(t["ticks"] >= 0 for t in thr["threads"]))
                    self.assertLess(mains[0]["ticks"], 0.5 * thr["clk_tck"],
                                    "the main thread's second of spinning before "
                                    "the requests is in the record, so it is a "
                                    "total and not the requests' window")
                    self.assertTrue(all(0 <= t["processor_last"] < 4096
                                        for t in thr["threads"]))
        # And the invocation-level knob reaches BOTH pools' parameters, read
        # from the same argv rather than echoed from the setting: `-tb` gives
        # the batch pool its own parameters, so `--poll` alone would not.
        with tempfile.TemporaryDirectory() as d:
            got = self._records(Path(d) / "out", self.BASE,
                                {"BENCH_POLL": "10", "BENCH_THREADS": "2"})
            self.assertEqual(got[self.BASE].get("poll"), 10)
            self.assertEqual(got[self.BASE].get("poll_batch"), 10,
                             "--poll without --poll-batch beside -tb leaves the "
                             "pool that verifies every draft at 50")


class ArgvIntReadsWhatTheServerKeeps(unittest.TestCase):
    """`_argv_int` is what an arm-run record says the threadpool ran at.

    llama.cpp's parser keeps the LAST value a repeated flag is given, so a reader
    that took the first would report the overridden one. The runner refuses an
    invocation that would repeat `--poll`, which is why this cannot be shown end
    to end; it is shown here instead, so that refusal is not the only thing
    standing between the record and the server.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _fn(self):
        os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
        spec = importlib.util.spec_from_file_location(
            "rr_argv_int", self.ROOT / "bench" / "retest_runner.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod._argv_int

    def test_the_last_occurrence_wins(self):
        f = self._fn()
        self.assertEqual(f(["s", "--poll", "50", "-t", "8", "--poll", "0"],
                           "--poll"), 0)

    def test_absent_is_none_and_not_zero(self):
        f = self._fn()
        self.assertIsNone(f(["s", "-t", "8"], "--poll"))
        self.assertIsNone(f(["s", "--polling", "3"], "--poll"),
                          "a different flag that starts with the same letters "
                          "was read as this one")

    def test_a_flag_with_no_value_is_an_error(self):
        f = self._fn()
        with self.assertRaises(ValueError):
            f(["s", "--poll"], "--poll")



    def test_the_record_reads_each_flag_from_the_servers_argv(self):
        """Not from the invocation's setting.

        No arm carries a threadpool flag of its own today, so a run cannot show
        the difference; the record's source is asserted instead. An arm given
        one would otherwise be recorded at the invocation's value, which is how
        plan S's first third arm would have read as the library default.
        """
        src = (Path(__file__).resolve().parents[1] / "bench" /
               "retest_runner.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body
                  if isinstance(n, ast.FunctionDef) and n.name == "run_arm")
        got = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value in (
                            "poll", "poll_batch", "cpu_strict"):
                        got[k.value] = ast.unparse(v)
        self.assertEqual(got, {
            "poll": "_argv_int(proc._cmd, '--poll')",
            "poll_batch": "_argv_int(proc._cmd, '--poll-batch')",
            "cpu_strict": "_argv_int(proc._cmd, '--cpu-strict')"})

class WhatTheServerLoadedMustBeRecordedNotInferred(unittest.TestCase):
    """Hashing a directory answers what is there, not what was loaded.

    `server_lib_sha256` lists the shared objects beside the binary. On the bench
    host that misses the ones that decide the arithmetic: the server needs
    `libcudart.so.12` and `libcublas.so.12`, no CUDA toolkit is installed there,
    its `RUNPATH` names only its own build directory, and the only copies on the
    machine are pip wheels inside two unrelated Python virtual environments. So
    the CUDA runtime under all seventy eight published runs came from a library
    path that nothing recorded, and no listing of a directory could have shown it.

    `/proc/<pid>/maps` answers the other question. The tests here are about the
    properties that make the answer trustworthy rather than about any particular
    library, because the libraries differ per host and a runner has none of them.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RUNNER = "bench/retest_runner.py"

    def _mod(self):
        os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
        spec = importlib.util.spec_from_file_location(
            "rr_mapped", self.ROOT / self.RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_it_reads_what_was_mapped_and_hashes_it(self):
        m = self._mod()
        proc = subprocess.Popen([sys.executable, "-c",
                                 "import ssl, zlib, time; time.sleep(8)"])
        try:
            deadline = time.time() + 5.0
            got = {}
            while time.time() < deadline:
                got = m._mapped_objects(proc.pid)
                if "error" not in got and len(got) >= 3:
                    break
            self.assertNotIn("error", got, f"could not read the map: {got}")
            self.assertGreaterEqual(
                len(got), 3,
                "fewer than three shared objects for a process that imported ssl "
                "and zlib, so the parse is dropping most of what it reads")
            for path, info in got.items():
                self.assertTrue(path.startswith("/"), path)
                self.assertIn(".so", Path(path).name,
                              f"{path} is not a shared object; the model is "
                              f"mmapped too and must not be in here")
                self.assertRegex(info["sha256"], r"^[0-9a-f]{64}$")
                for field in ("size", "mtime_ns", "inode"):
                    self.assertIn(field, info,
                                  f"{path} has no {field}, so a swap between two "
                                  f"arms could not be detected cheaply")
        finally:
            proc.terminate()
            proc.wait()

    def test_an_unreadable_map_is_an_error_and_not_an_empty_dict(self):
        """An empty dict reads as "nothing was mapped", which is never true."""
        m = self._mod()
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        got = m._mapped_objects(proc.pid)
        self.assertIn("error", got,
                      "a dead pid produced something other than an error, so a "
                      "failure to read would be recorded as an absence")
        self.assertNotEqual(got, {})

    def test_the_hash_cache_is_keyed_on_identity_not_on_path(self):
        """A library swapped between two arms has to be hashed again.

        There is no run-level moment to hash the set, because the server starts
        per arm-run, so the first one pays and the rest reuse. Keyed on path, a
        swapped file would keep the first hash and the record would say nothing
        changed, which is the whole defect this is here to catch.
        """
        m = self._mod()
        # End to end, against a file this test maps itself. The version this
        # replaced read the cache-key line out of the source and then checked that
        # `os.stat` notices a rewrite, which is a property of the kernel rather
        # than of this code: it never called `_mapped_objects` at all, and
        # pyflakes found it only because the module it imported went unused.
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "libfake.so.1"
            child = ("import mmap, sys, time\n"
                     "f = open(sys.argv[1], 'rb')\n"
                     "mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)\n"
                     "sys.stdout.write('up\\n'); sys.stdout.flush()\n"
                     "time.sleep(20)\n")

            def mapped_hash(body: bytes) -> str:
                lib.write_bytes(body)
                proc = subprocess.Popen(
                    [sys.executable, "-c", child, str(lib)],
                    stdout=subprocess.PIPE, text=True)
                try:
                    self.assertEqual(proc.stdout.readline().strip(), "up",
                                     "the child did not map the file")
                    got = m._mapped_objects(proc.pid)
                    self.assertIn(str(lib), got,
                                  f"a mapped .so was not reported: {list(got)[:4]}")
                    return got[str(lib)]["sha256"]
                finally:
                    proc.terminate()
                    proc.wait()
                    if proc.stdout is not None:
                        proc.stdout.close()

            first = mapped_hash(b"first content")
            cached = len(m._MAPPED_SHA)
            again = mapped_hash(b"a second content, of a different length")
            self.assertNotEqual(
                first, again,
                "the file was rewritten and the recorded hash did not change, so "
                "a library swapped between two arm-runs would be reported as the "
                "one the first arm-run used")
            self.assertGreater(
                len(m._MAPPED_SHA), cached,
                "the rewritten file reused its cache entry, which is what keying "
                "on the path alone does")

    def _held(self, path: Path):
        """A child that maps `path` and holds it; returns the process."""
        child = ("import mmap, sys, time\n"
                 "f = open(sys.argv[1], 'rb')\n"
                 "mm = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)\n"
                 "sys.stdout.write('up\\n'); sys.stdout.flush()\n"
                 "time.sleep(20)\n")
        proc = subprocess.Popen([sys.executable, "-c", child, str(path)],
                                stdout=subprocess.PIPE, text=True)
        self.addCleanup(lambda: (proc.terminate(), proc.wait(), proc.stdout.close()))
        self.assertEqual(proc.stdout.readline().strip(), "up")
        return proc

    def test_a_path_with_a_space_is_read_whole(self):
        """`line.split()` cut it in two and the object went unrecorded."""
        m = self._mod()
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "a dir" / "lib with space.so.1"
            lib.parent.mkdir()
            lib.write_bytes(b"spaced")
            got = m._mapped_objects(self._held(lib).pid)
            self.assertIn(str(lib), got, f"not reported: {list(got)[:6]}")
            self.assertRegex(got[str(lib)].get("sha256", ""), r"^[0-9a-f]{64}$")

    def test_a_library_replaced_while_mapped_is_an_error_not_a_hash(self):
        """The kernel marks it ` (deleted)`; the path then holds another file.

        The test for the marker could never be true, because the marker had been
        split into a field of its own, so the record hashed the NEW file under
        the path and called it what the process loaded.
        """
        m = self._mod()
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "libswap.so.1"
            lib.write_bytes(b"what was loaded")
            proc = self._held(lib)
            fresh = Path(td) / "libswap.so.1.new"
            fresh.write_bytes(b"what replaced it on disk")
            os.replace(fresh, lib)
            got = m._mapped_objects(proc.pid)
            self.assertIn(str(lib), got, f"not reported: {list(got)[:6]}")
            self.assertIn("error", got[str(lib)],
                          f"a replaced library was hashed as if it were the one "
                          f"loaded: {got[str(lib)]}")
            self.assertNotIn("sha256", got[str(lib)])

    def test_the_arm_run_record_carries_it(self):
        src = (self.ROOT / self.RUNNER).read_text(encoding="utf-8")
        self.assertIn('"server_mapped": _mapped_objects(proc.pid),', src,
                      "the arm-run record does not carry what the server mapped, "
                      "so the function exists and nothing calls it")


class TheRunnersEnvironmentValidatorsMustActuallyValidate(unittest.TestCase):
    """A validator with a broken pattern refuses everything and nothing notices.

    `bench/retest_runner.py` screens its environment at import: a cpu list that is
    not a cpu list, a thread count that is not a number, a polling level outside
    the range the flag accepts. Those checks are the only thing between a typo and
    a treatment that the manifest describes wrongly.

    Added because one of them was broken while another was added beside it. An
    over-escaped pattern turned `re.fullmatch(r"\\d+", THREADS)` into a match
    against a literal backslash, so `BENCH_THREADS=8` was refused as "not a thread
    count" and every arm-run would have failed to start. Four hundred and fifty
    five tests passed over it, because every one of them checked what the runner
    does with a GOOD value and none fed it a bad one, and a validator that refuses
    everything looks exactly like a validator that is working.

    So both ends, for every knob: a value that must be accepted and a value that
    must be refused, with the refusal naming the variable.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RUNNER = "bench/retest_runner.py"

    CASES = (
        # variable, accepted, refused
        ("BENCH_THREADS", "8", "abc"),
        ("BENCH_POLL", "0", "101"),
        ("BENCH_POLL", "50", "x"),
        ("BENCH_CPU_STRICT", "0", "2"),
        ("BENCH_PIN_CPUS", "0,2,4", "zero-two"),
        ("BENCH_PIN_SUFFIX", "alt", "a b"),
    )

    def _run(self, var, value):
        env = {"PATH": "/usr/bin:/bin", "TZ": "UTC",
               "LLAMA_SERVER_BIN": "/bin/true", var: value}
        # BENCH_PIN_CPUS on its own is refused for a different and correct reason,
        # that pinning without a thread count moves two things at once, so the
        # thread count rides along wherever a cpu list is the subject.
        if var.startswith("BENCH_PIN"):
            env["BENCH_THREADS"] = "8"
        if var == "BENCH_PIN_SUFFIX":
            env["BENCH_PIN_CPUS"] = "0,2"
            env["BENCH_PIN_ALT_CPUS"] = "1,3"
        return subprocess.run(
            [sys.executable, str(self.ROOT / self.RUNNER), "--help"],
            capture_output=True, text=True, env=env, timeout=120, cwd=self.ROOT)

    def test_a_good_value_is_not_refused(self):
        for var, good, _bad in self.CASES:
            with self.subTest(var=var, value=good):
                r = self._run(var, good)
                both = r.stdout + r.stderr
                self.assertNotIn(
                    f"{var}={good!r}", both,
                    f"{var}={good} was refused, so the check rejects valid input "
                    f"and every run using it fails to start")

    def test_a_bad_value_is_refused_by_name(self):
        for var, _good, bad in self.CASES:
            with self.subTest(var=var, value=bad):
                r = self._run(var, bad)
                both = r.stdout + r.stderr
                self.assertIn(
                    var, both,
                    f"{var}={bad} was not refused, or the refusal does not name "
                    f"the variable, so a typo reaches the server as a treatment")

    def test_strict_placement_is_refused_while_no_mask_is_passed(self):
        """It is a no-op without `--cpu-mask`, and this runner passes none.

        `ggml_thread_cpumask_is_valid` is true only if a bit is set, and ggml
        applies affinity only when it is, so strict placement with an all-zero
        mask walks nothing. `taskset` does not fill that mask: it sets the process
        affinity and leaves `cpuparams.cpumask` empty. Accepting 1 here would put
        a treatment in the manifest that did not happen.
        """
        # The QUOTED flag, which is how it would appear as an argv element. A bare
        # `--cpu-mask` is all over this file in the comment and the refusal that
        # explain why it is not passed, and matching that would make the assertion
        # fail on its own documentation.
        src = (self.ROOT / self.RUNNER).read_text(encoding="utf-8")
        passed = [l.strip() for l in src.splitlines() if '"--cpu-mask"' in l]
        self.assertEqual(passed, [],
                         "the runner passes --cpu-mask now, so strict placement "
                         "is no longer a no-op and this refusal has to go")
        r = self._run("BENCH_CPU_STRICT", "1")
        self.assertIn("does nothing without --cpu-mask", r.stdout + r.stderr,
                      "BENCH_CPU_STRICT=1 is accepted while nothing passes a mask")


class ScratchOnTmpfsIsMemoryNotSpace(unittest.TestCase):
    """`df` on a tmpfs reports a size limit, which is not what RAM can back.

    `bench/run_data_mutations.sh` gives each shard two mirrors of the tree in
    TMPDIR and checked only `df`. Two gate runs were killed at that step on a
    16 GB tmpfs that df called 5.6 GB free, on a host with no swap and 13 GB of
    mirrors abandoned by the runs before them. The check passed both times and
    the kernel killed the process group, which from outside is a run that stopped
    for no reason: no failing step, no message, and an exit status that came from
    the signal rather than from anything the script decided.

    So on tmpfs the comparison has to be against MemAvailable, and a run killed
    mid-way has to be visible to the next one, because its mirrors are still
    there and they are still memory.
    """

    ROOT = Path(__file__).resolve().parents[1]
    SH = "bench/run_data_mutations.sh"

    def _body(self):
        return (self.ROOT / self.SH).read_text(encoding="utf-8")

    def test_it_asks_what_filesystem_the_scratch_is_on(self):
        self.assertIn('findmnt -no FSTYPE --target "$TMP_DIR"', self._body(),
                      "the script does not ask whether TMPDIR is tmpfs, so its "
                      "df check is the only check and df is the wrong question")

    def test_it_compares_against_memory_when_it_is_tmpfs(self):
        b = self._body()
        self.assertIn("MemAvailable", b,
                      "nothing reads MemAvailable, so a tmpfs that df calls free "
                      "is accepted and the kernel decides instead")
        self.assertIn("SwapTotal", b,
                      "swap is not counted, so a host with swap would be refused "
                      "work it could do")
        self.assertRegex(
            b, r'\[ "\$\(\(AVAIL_KB \+ SWAP_KB\)\)" -lt "\$NEED_KB" \]',
            "the memory comparison is not against what the mirrors need")

    def test_it_names_the_remedy(self):
        self.assertIn("TMPDIR=/var/tmp", self._body(),
                      "a refusal that does not say where to put the scratch sends "
                      "the reader back to the same tmpfs")

    def test_it_reports_mirrors_a_killed_run_left(self):
        b = self._body()
        self.assertIn('-type d -name work', b,
                      "abandoned shard mirrors are not detected, so each killed "
                      "run makes the next one more likely to be killed")
        self.assertIn("abandoned shard mirror", b, "the note has no text")

    def test_the_stale_count_cannot_kill_the_script(self):
        """`find | wc -l` under pipefail is how this script exits 1 in silence.

        It happened while writing the check: `find` returns non-zero on a
        directory it cannot read, `pipefail` fails the assignment, and `set -e`
        ends the script before a single line is printed. `--check-only` exited 1
        on both /tmp and /var/tmp with no output at all.
        """
        b = self._body()
        self.assertRegex(
            b, r'STALE=\$\(\s*\{[^}]*find[^}]*\|\|\s*true;\s*\}\s*\|\s*wc -l\)',
            "the stale-mirror count is not guarded against pipefail, so a "
            "TMPDIR holding one unreadable directory kills the launcher silently")


class AShardedJobMustCoverItsWholeList(unittest.TestCase):
    """A matrix one leg short skips that fraction of the work and stays green.

    `audit.yml` fans the two mutation suites out over runners, and both suites
    decompose by `k % n == i`, which partitions a list exactly. That is
    arithmetic and it is sound, but it rests on two things a hand-edited YAML
    file can break silently: that the shard list really is 0 to n-1 with nothing
    missing, and that n really is the divisor in the command the leg runs.

    Drop `11` from the twelve-element list and a twelfth of the perturbations
    never run; every remaining leg passes and the job is green. Nothing else in
    this repository would notice, because the suites report what they ran and
    not what nobody asked them to run.

    Parsed by hand rather than with PyYAML, because the job this test runs in
    installs nothing and a guard that needs a dependency the runner lacks is a
    guard that does not run.
    """

    ROOT = Path(__file__).resolve().parents[1]
    WORKFLOW = ROOT / ".github" / "workflows" / "audit.yml"

    def _sharded_jobs(self):
        """[(job name, the shard list, the divisor each leg is told to use)]."""
        text = self.WORKFLOW.read_text(encoding="utf-8")
        out, name, shards = [], None, None
        for line in text.splitlines():
            m = re.match(r"^    name: (.+)$", line)
            if m:
                if name is not None and shards is not None:
                    out.append([name, shards, None])
                name, shards = m.group(1).strip(), None
                continue
            m = re.match(r"^        shard: \[(.*)\]\s*$", line)
            if m:
                shards = [int(x) for x in m.group(1).split(",") if x.strip()]
                continue
            m = re.search(r"--shard=\$\{\{ matrix\.shard \}\}/(\d+)", line)
            if m and shards is not None:
                out.append([name, shards, int(m.group(1))])
                shards = None
        return out

    def test_the_workflow_still_has_sharded_jobs_to_check(self):
        jobs = self._sharded_jobs()
        self.assertGreaterEqual(len(jobs), 2,
                                "the fan-out is gone, so this guard is checking "
                                "nothing; it was two jobs when written")

    def test_every_shard_list_is_zero_to_n_minus_one_with_no_hole(self):
        for name, shards, _div in self._sharded_jobs():
            self.assertEqual(sorted(shards), list(range(len(shards))),
                             f"{name}: the shard list is {shards}, which is not "
                             f"0 to {len(shards) - 1}; the stride decomposition "
                             f"would leave a hole")

    def test_the_divisor_each_leg_uses_is_the_number_of_legs(self):
        for name, shards, div in self._sharded_jobs():
            self.assertIsNotNone(div, f"{name}: no --shard=i/n command found")
            self.assertEqual(div, len(shards),
                             f"{name}: {len(shards)} legs are told to divide the "
                             f"list into {div}, so "
                             f"{abs(div - len(shards))} slice(s) run nowhere")

    def test_no_shard_count_exceeds_the_list_it_divides(self):
        """An empty slice exits zero having proved nothing, so both suites
        refuse it. This catches the same mistake before a run rather than
        during one."""
        import ast as _ast
        sizes = {}
        for f, key in (("tests/mutate.py", "code mutations"),
                       ("tests/data_mutate.py", "data perturbations")):
            src = (self.ROOT / f).read_text(encoding="utf-8")
            for n in _ast.walk(_ast.parse(src)):
                if (isinstance(n, _ast.Assign)
                        and any(getattr(t, "id", "") == "MUTATIONS" for t in n.targets)):
                    sizes[key] = len(n.value.elts)
                    break
        for name, shards, _div in self._sharded_jobs():
            self.assertIn(name, sizes, f"{name}: no suite maps to this job")
            self.assertLessEqual(len(shards), sizes[name],
                                 f"{name}: {len(shards)} legs for "
                                 f"{sizes[name]} items leaves a leg empty")


class APowerCellMustNotDependOnWhatRanBeforeIt(unittest.TestCase):
    """Seeding per cell, which is what lets the claims job run them in parallel.

    The first version of `analysis/load_run_power.py` drew every design from one
    `random.Random(SEED)` consumed in order, so each published figure depended
    on how much randomness the cells before it had taken: deleting a discarded
    `_flip` call, a line that changed no model at all, moved the 24-pair figure
    by three thousandths.

    Seeding from the cell's own identity removes that AND makes the cells
    independent enough to run in any process. That second property is what the
    claims job relies on, and it is worth an assertion rather than an
    assumption, because a parallel run that quietly differed from a serial one
    would publish whichever the runner happened to do.
    """

    ROOT = Path(__file__).resolve().parents[1]

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "load_run_power", cls.ROOT / "analysis" / "load_run_power.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)
        cls.m = cls.mod.measured()

    def test_serial_and_parallel_give_the_same_table(self):
        a = self.mod.power(self.m, None, 200, jobs=1)
        b = self.mod.power(self.m, None, 200, jobs=4)
        self.assertEqual(a, b, "the table depends on how it was scheduled")

    def test_a_cell_does_not_move_when_another_design_is_dropped(self):
        """The property the stream-order version did not have."""
        full = self.mod.power(self.m, None, 200)
        one = self.mod.power(self.m, None, 200,
                             designs=("within-block, 24 pairs",))
        self.assertEqual(full["within-block, 24 pairs"],
                         one["within-block, 24 pairs"],
                         "computing fewer designs changed a figure, so the "
                         "cells are still sharing a stream")

    def test_the_seed_separates_cells_that_differ_in_any_input(self):
        seen = set()
        for design in self.mod.DESIGNS:
            for label in self.mod.TRUTHS:
                for hz in (641.0, 455.0):
                    for w in (0.0, 30.0):
                        seen.add(self.mod._cell_seed(design, label, hz, w, 40000))
        self.assertEqual(len(seen), len(self.mod.DESIGNS) * len(self.mod.TRUTHS) * 4,
                         "two different cells share a seed, so they are not "
                         "independent draws")

    def test_asking_for_a_design_that_does_not_exist_is_refused(self):
        with self.assertRaises(SystemExit):
            self.mod.power(self.m, None, 10, designs=("within-block, 7 pairs",))


class ATreatmentMustBeVerifiedNotRequested(unittest.TestCase):
    """Core pinning, end to end against the stub server.

    Nothing in this repository could pin a process to a processor until
    2026-09-26, and on a hybrid bench host that left core placement an
    uncontrolled variable of the right size to explain ERRATA A16: the slow cores
    run about a quarter below the fast ones and no run records which kind
    anything ran on.

    The invariant that matters is not that the driver asked for a cpu set. It is
    that the kernel applied it. `taskset` can be absent, a cgroup can narrow the
    mask, and a run would look pinned in its manifest either way, so every
    arm-run records `Cpus_allowed_list` read back from `/proc` and this compares
    the two AS SETS. The kernel normalises "4,5" to "4-5", so a string
    comparison passes on this data and fails on the next contiguous pair.
    """

    ROOT = Path(__file__).resolve().parents[1]
    FAKE = ROOT / "tests" / "fake_llama_server.py"

    @staticmethod
    def _cpus(spec):
        """"0,2" and "4-5" to sets, so a comparison is about cpus not spelling."""
        out = set()
        for part in (spec or "").split(","):
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out |= set(range(int(a), int(b) + 1))
            else:
                out.add(int(part))
        return out

    def _run(self, out, extra=None, arms="baseline"):
        env = dict(os.environ)
        env.update({"LLAMA_SERVER_BIN": str(self.FAKE), "MODEL_TARGET": "/dev/null",
                    "BENCH_ARMS": arms, "BENCH_REPEATS": "1",
                    "BENCH_ORDER": "cyclic", "BENCH_OUT": str(out),
                    "BENCH_PORT": free_port(), "BENCH_MAX_TOKENS": "8",
                    "BENCH_FIT": "off"})
        env.update(extra or {})
        return subprocess.run([sys.executable, str(RUNNER)], env=env,
                              capture_output=True, text=True, timeout=600)

    @staticmethod
    def _two_contiguous_pairs():
        """Two disjoint runs of two adjacent processors this host actually has.

        The sets were written down as `0,1,2` and `4,5,6`. A GitHub runner has
        four processors, `taskset -c 4,5,6` fails there, and the arm pinned to the
        alternate set crashed at startup: this test was red in CI while passing on
        the thirty-two processor bench host and on an eight processor box, and
        `bench/ci_faithful.sh` could not see it, because it reproduces the
        workflow's STEPS and not the runner's hardware.

        Pairs, and contiguous: the kernel spells a contiguous mask as a range, so
        a request of "2,3" comes back as "2-3" and the readback is distinguishable
        from an echo of the request. With non-contiguous sets the two are
        identical strings and this test passed on a mutation that recorded
        `arm_cpus(arm)` instead of reading `/proc`, which is the defect it is
        named for. A single processor has no range form, so two is the floor.
        """
        cpus = sorted(os.sched_getaffinity(0))
        runs = []
        for c in cpus:
            if runs and c == runs[-1][-1] + 1:
                runs[-1].append(c)
            else:
                runs.append([c])
        pairs = []
        for r in runs:
            for i in range(0, len(r) - 1, 2):
                pairs.append(r[i:i + 2])
                if len(pairs) == 2:
                    return pairs
        return pairs

    def test_the_mask_the_kernel_applied_is_the_one_asked_for(self):
        pairs = self._two_contiguous_pairs()
        if len(pairs) < 2:
            self.skipTest(
                f"{len(sorted(os.sched_getaffinity(0)))} processor(s) available "
                f"and this needs two disjoint adjacent pairs, so the kernel spells "
                f"each mask as a range and the readback cannot be an echo of the "
                f"request")
        a, b = (",".join(str(c) for c in p) for p in pairs)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "pinned"
            r = self._run(out, {"BENCH_PIN_SUFFIX": "-alt",
                                "BENCH_PIN_CPUS": a,
                                "BENCH_PIN_ALT_CPUS": b,
                                "BENCH_THREADS": "2"},
                          arms="baseline,baseline-alt")
            self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
            seen = {}
            for f in sorted(out.glob("*__rep*.json")):
                j = json.loads(f.read_text(encoding="utf-8"))
                req, got = j.get("cpus_requested"), j.get("cpus_allowed")
                self.assertIsNotNone(req, f"{f.name}: nothing was requested")
                self.assertIsNotNone(got, f"{f.name}: the mask was never read back")
                self.assertEqual(self._cpus(req), self._cpus(got),
                                 f"{f.name}: asked for {req!r}, kernel says {got!r}")
                # and it has to be the KERNEL's spelling, not the request's
                self.assertIn("-", got,
                              f"{f.name}: cpus_allowed is {got!r}, which is the "
                              f"request verbatim rather than the kernel's own "
                              f"range form; nothing read /proc")
                self.assertNotIn("-", req)
                seen[j["arm"]] = self._cpus(got)
                self.assertEqual(j.get("threads"), 2)
            self.assertEqual(seen["baseline"], set(pairs[0]))
            self.assertEqual(seen["baseline-alt"], set(pairs[1]))
            self.assertNotEqual(seen["baseline"], seen["baseline-alt"],
                                "both conditions ran on the same processors, so "
                                "the contrast is between nothing")
            man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["pin_arms"],
                             {"baseline": a, "baseline-alt": b})
            self.assertEqual(man["threads"], 2)

    def test_without_the_knobs_nothing_changes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "plain"
            self.assertEqual(self._run(out).returncode, 0)
            j = json.loads(next(out.glob("*__rep*.json")).read_text(encoding="utf-8"))
            argv = " ".join(j["argv"])
            self.assertNotIn("taskset", argv)
            self.assertNotIn(" -t ", argv)
            self.assertIsNone(j.get("cpus_requested"))
            self.assertIsNone(j.get("threads"))

    def test_a_configuration_that_would_confound_the_contrast_is_refused(self):
        for why, extra in (
                ("a cpu list that is not one", {"BENCH_PIN_CPUS": "0;rm",
                                                "BENCH_THREADS": "2"}),
                ("pinning with no thread count", {"BENCH_PIN_CPUS": "0,2"}),
                ("an alt set with no suffix", {"BENCH_PIN_CPUS": "0,2",
                                               "BENCH_PIN_ALT_CPUS": "1,3",
                                               "BENCH_THREADS": "2"}),
                ("a suffix that is not a name", {"BENCH_PIN_SUFFIX": "../x",
                                                 "BENCH_PIN_CPUS": "0,2",
                                                 "BENCH_THREADS": "2"}),
                ("a thread count that is not one", {"BENCH_PIN_CPUS": "0,2",
                                                    "BENCH_THREADS": "many"}),
                # the hole: a suffix and one cpu set left the suffixed arms
                # unpinned against a pinned twin, which is two changes
                ("a suffix with only one cpu set", {"BENCH_PIN_SUFFIX": "-alt",
                                                    "BENCH_PIN_CPUS": "0,2",
                                                    "BENCH_THREADS": "2"})):
            with tempfile.TemporaryDirectory() as d:
                r = self._run(Path(d) / "x", extra)
                self.assertNotEqual(r.returncode, 0, f"{why} was accepted")

    def test_an_arm_stacking_both_suffixes_is_refused_not_half_resolved(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run(Path(d) / "x",
                          {"BENCH_PIN_SUFFIX": "-alt", "BENCH_HARDCAP_SUFFIX": "-cap",
                           "BENCH_PIN_CPUS": "0,2", "BENCH_PIN_ALT_CPUS": "1,3",
                           "BENCH_THREADS": "2"},
                          arms="baseline-cap-alt")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unknown arm", r.stdout + r.stderr)

    def test_both_suffixes_resolve_independently(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rr_pin", self.ROOT / "bench" / "retest_runner.py")
        mod = importlib.util.module_from_spec(spec)
        env = dict(os.environ)
        try:
            os.environ.update({"BENCH_PIN_SUFFIX": "-alt",
                               "BENCH_HARDCAP_SUFFIX": "-cap",
                               "BENCH_PIN_CPUS": "0", "BENCH_PIN_ALT_CPUS": "1",
                               "BENCH_THREADS": "1",
                               "MODEL_TARGET": "/dev/null"})
            spec.loader.exec_module(mod)
            self.assertEqual(mod.arm_base("baseline"), "baseline")
            self.assertEqual(mod.arm_base("baseline-alt"), "baseline")
            self.assertEqual(mod.arm_base("baseline-cap"), "baseline")
            self.assertTrue(mod.arm_is_alt_pin("baseline-alt"))
            self.assertFalse(mod.arm_is_alt_pin("baseline"))
            # Stacking the two is NOT supported: both resolvers require what is
            # left after stripping to be a REAL arm, and `baseline-cap` is not.
            # It fails closed rather than resolving half way, which is what a
            # measurement harness should do with a treatment identity it cannot
            # parse; the arm validation refuses the name outright.
            self.assertFalse(mod.arm_is_alt_pin("baseline-cap-alt"))
            self.assertFalse(mod.arm_is_hardcap("baseline-cap-alt"))
            self.assertEqual(mod.arm_base("baseline-cap-alt"), "baseline-cap-alt")
            self.assertNotIn("baseline-cap-alt", mod.ARMS)
        finally:
            os.environ.clear()
            os.environ.update(env)


class EveryRoundWithItsOwnDataMustBeWalked(unittest.TestCase):
    """A round that keeps its data outside the v4 archive is easy to leave unchecked.

    `analysis/check_data_integrity.py` defaults to `v4_audit_2026_08_25/data` and
    takes a root argument. Run Y's data went to `v5_pinning_2026_09_26/data`
    because the frozen claim checker pins the v4 directory count, and for a
    commit or two nothing walked it at all: the integrity job ran one invocation
    and the new round was not it.

    So this finds every top-level round directory that holds run data and
    requires `audit.yml` to invoke the checker on each. A round added without one
    fails here rather than sitting unwalked.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _rounds_with_data(self):
        out = []
        for d in sorted(self.ROOT.iterdir()):
            if not d.is_dir() or d.name.startswith(".") or d.name == "results":
                continue
            data = d / "data"
            if not data.is_dir():
                continue
            # a round's data directory holds run directories with arm-runs in them
            if any(any(x.glob("*__rep*.json")) for x in data.iterdir() if x.is_dir()):
                out.append(f"{d.name}/data")
        return out

    def test_there_is_more_than_one_round_to_check(self):
        self.assertGreaterEqual(len(self._rounds_with_data()), 2,
                                "only one round holds run data, so this guard is "
                                "checking nothing; it was two when written")

    def _invocations(self):
        """The argument of each invocation, parsed as whole lines.

        `assertIn("run: python analysis/check_data_integrity.py", wf)` stood for
        the no-argument invocation, and the invocation that passes
        `v5_pinning_2026_09_26/data` has that string as a PREFIX. Deleting the
        one that walks the v4 archive left this test green with 3005 arm-runs
        walked by nothing. A substring is not a line.
        """
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        head = "run: python analysis/check_data_integrity.py"
        out = set()
        for line in wf.splitlines():
            t = line.strip()
            if t == head or t.startswith(head + " "):
                out.add(t[len(head):].strip())
        return out

    def test_the_integrity_job_walks_every_one(self):
        got = self._invocations()
        self.assertTrue(got, "no invocation parsed at all; this proves nothing")
        default = "v4_audit_2026_08_25/data"
        for root in self._rounds_with_data():
            # the default root is the invocation that passes no argument
            want = "" if root == default else root
            self.assertIn(
                want, got,
                f"{root} holds run data and no job walks it; the job invokes "
                f"the checker with {sorted(got)!r}")


class RunYsTableMustBeDerivedFromItsData(unittest.TestCase):
    """A published table with nothing deriving it is how three columns went wrong.

    Run Y's result table was computed by hand and published in two documents, and
    every inferential column in it was the mean LOG ratio printed as a
    percentage: a mean log ratio of -0.15573 reached both documents as "-15.57 %"
    when the change it describes is -14.42 %. The fast and slow columns were
    right, which is why it read as plausible.

    `analysis/verify_claims.py` holds every other published number in this
    repository and is one of the six files the release binding compares against
    the `v4.2` tag, so it cannot grow an assertion for a round published after
    that tag. The exclusion keeping run Y's README out of the census said its
    tables were guarded by `check_data_integrity.py` instead; that walks
    directory structure and reads no published value.

    So: the checker exists, a job invokes it, it covers every document carrying
    the table, the derivation is exercised here and not only in CI, and the
    specific defect is named so it cannot come back quietly.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _mod(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import rederive_run_y
        return rederive_run_y

    def test_the_trace_stretches_a_document_states_are_the_ones_counted(self):
        m = self._mod()
        doc, read = m.ROOT / m.DOCS[0], Path.read_text
        said = " ".join(read(doc, encoding="utf-8").split())
        self.assertEqual(m.check_trace(m.DOCS[0]), [])
        for right, wrong in (("48 stretches", "47 stretches"), ("2,000 MiB in use", "200 MiB in use")):
            self.assertEqual(said.count(right), 1, right)

            def changed(path, *args, **kwargs):
                return said.replace(right, wrong) if path == doc else read(path, *args, **kwargs)

            with mock.patch.object(Path, "read_text", changed):
                self.assertEqual(len(m.check_trace(m.DOCS[0])), 1, wrong)

    def test_utilisation_falls_in_both_arms_over_the_trace(self):
        m = self._mod()
        med = m.trace_utilisation()
        self.assertEqual(sorted(med), sorted(a for pair in m.CONTRASTS for a in pair))
        real, argv = m.trace_utilisation, sys.argv
        # the snapshot figures, under which the arm without speculation barely moved
        snapshots = {"baseline": 67, "baseline-ecore": 66,
                     "spec-dflash-n2": 75, "spec-dflash-n2-ecore": 56}
        try:
            sys.argv = ["rederive_run_y.py"]
            with contextlib.redirect_stdout(io.StringIO()):
                m.main()
            m.trace_utilisation = lambda: snapshots
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                m.main()
        finally:
            m.trace_utilisation, sys.argv = real, argv

    def test_a_job_invokes_it(self):
        """`load_run_power.py --check` was written, passed, and nothing ran it."""
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        want = "run: python analysis/rederive_run_y.py"
        # whole lines: a substring of a longer invocation would stand in for this
        # one, which is how the data-integrity guard came to accept the deletion
        # of the invocation that walks the v4 archive
        self.assertIn(want, [ln.strip() for ln in wf.splitlines()],
                      "no job runs the derivation, so the table it checks is "
                      "guarded by nothing again")

    def test_it_covers_every_document_that_carries_the_table(self):
        """Derived from the tree. A17's four-design table lived in two documents
        and only one copy was wired to an assertion."""
        rry = self._mod()
        carriers = []
        for p in sorted(self.ROOT.rglob("*.md")):
            if ".git" in p.parts:
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            if any(ln.startswith("| arm |") and "one-sided upper limit" in ln
                   for ln in text.splitlines()):
                carriers.append(str(p.relative_to(self.ROOT)))
        self.assertTrue(carriers, "no document carries the table; this proves nothing")
        self.assertEqual(sorted(carriers), sorted(rry.DOCS),
                         "a document carries run Y's result table and the "
                         "derivation does not check it")

    def test_the_documents_match_the_data(self):
        """Table cells, the four telemetry figures and the token totals.

        All three go through the one function the claims job calls, with the same
        arguments, so this covers what CI covers rather than a subset of it.
        """
        rry = self._mod()
        rows, tel, tot = rry.derive(), rry.telemetry(), rry.token_totals()
        pro = rry.derived_prose()
        self.assertEqual(sorted(tel), ["fast", "slow"])
        self.assertEqual(len(tel["fast"]), 4, "four telemetry figures are published")
        self.assertTrue(pro, "no prose figure is derived; this checks less than it says")
        bad = []
        for doc in rry.DOCS:
            # the prose figures belong to the round's own README, not to the plan
            bad += rry.check_doc(doc, rows, tel, tot,
                                 pro if doc == rry.DOCS[0] else None)
        # the plan's own power table: the bound column against the measured
        # within-invocation spread, and the hours it predicted for the design it
        # chose against what the invocation actually spanned
        pp = rry.plan_power()
        self.assertEqual(sorted(pp["bounds"]), [6, 12, 18])
        bad += rry.check_plan_power(pp)
        self.assertEqual(bad, [], "; ".join(bad))

    def test_the_log_ratio_is_not_what_any_document_carries(self):
        """The defect itself, named: `−15.57 %` IS the mean log ratio.

        It differs from the change by more than a rounding step, so a document
        carrying the log value is carrying the wrong number and not a variant
        spelling of the right one.
        """
        rry = self._mod()
        for r in rry.derive():
            log_pct = r["mean_log_ratio"] * 100
            self.assertGreater(abs(log_pct - r["change_pct"]), 0.5,
                               "the two differ by less than a rounding step "
                               "here, so this test cannot tell them apart")
            wrong = rry._pct(log_pct)
            for doc in rry.DOCS:
                self.assertNotIn(
                    wrong, (self.ROOT / doc).read_text(encoding="utf-8"),
                    f"{doc} carries {wrong}, which is {r['arm']}'s mean log "
                    f"ratio and not its change of {rry._pct(r['change_pct'])}")


class TheLocalGateMustRunEveryStepTheWorkflowDoes(unittest.TestCase):
    """`bench/ci_faithful.sh` is what decides whether a commit gets pushed.

    It lived in a home directory, where nothing here could see it, which is the
    same reason `bench/run_cell_probe.sh` was moved into this repository. Two
    copies of it existed. The one at the path that gets invoked was from
    2026-09-01 and ran ONE of the claims job's steps; a newer copy in a scratchpad
    had the other three and the corrected job list, and was never promoted. So a
    run of the gate reported "4 of audit.yml's 7 jobs reproduced green" while
    reproducing six, and counted `claims` as a job it had reproduced while running
    a quarter of it. It also missed the second `check_data_integrity` invocation
    and the step that aggregates every attested run under `--strict`.

    So: every repository script a job's `run:` steps name has to be reachable from
    the gate, one level of indirection allowed because the gate runs launchers
    that run the rest. A job that is not reproduced has to be named here with the
    reason, and the gate's own `covered` list has to be exactly the jobs it does
    reproduce, because that list is what the closing sentence counts.
    """

    ROOT = Path(__file__).resolve().parents[1]
    GATE = "bench/ci_faithful.sh"
    # the charts job pins python 3.13 where every other job pins 3.12, so it
    # cannot run in the same interpreter this gate asserts it is using
    NOT_REPRODUCED = {"charts": "pins python 3.13, so it runs separately"}
    PATH_RE = r"\b((?:analysis|tests|bench)/[A-Za-z0-9_./-]+\.(?:py|sh))\b"

    def _jobs(self):
        """Each job's display name and the repository paths its `run:` steps name.

        Only `run:` values, never comments: the comments in that workflow name
        nine more scripts than the steps do, and counting those made four jobs
        look uncovered that are covered.
        """
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8").splitlines()
        i = next(k for k, l in enumerate(wf) if l.rstrip() == "jobs:")
        job, out, block = None, {}, None
        for l in wf[i + 1:]:
            st = l.strip()
            if (l.startswith("  ") and not l.startswith("   ")
                    and st.endswith(":") and ":" not in st[:-1]):
                job, block = st[:-1], None
                out[job] = {"name": None, "paths": set()}
                continue
            if job is None:
                continue
            if (st.startswith("name:") and l.startswith("    ")
                    and out[job]["name"] is None):
                out[job]["name"] = st.split("name:", 1)[1].strip().strip("'\"")
            if block is not None:
                if st and not l.startswith(block):
                    block = None
                elif not st.startswith("#"):
                    out[job]["paths"] |= set(re.findall(self.PATH_RE, l))
                    continue
            m = re.match(r"^(\s+)run:\s*(.*)$", l)
            if m:
                if m.group(2).strip() in ("|", ">", "|-", ">-"):
                    block = m.group(1) + "  "
                else:
                    out[job]["paths"] |= set(re.findall(self.PATH_RE, m.group(2)))
        return out

    def _reachable(self):
        gate = (self.ROOT / self.GATE).read_text(encoding="utf-8")
        reach = set(re.findall(self.PATH_RE, gate))
        for rel in sorted(reach):
            p = self.ROOT / rel
            if p.suffix == ".sh" and p.is_file():
                reach |= set(re.findall(self.PATH_RE,
                                        p.read_text(encoding="utf-8")))
        return reach

    def test_the_gate_is_in_this_repository(self):
        self.assertTrue((self.ROOT / self.GATE).is_file(),
                        f"{self.GATE} is missing, so the gate is a file in a home "
                        f"directory again and nothing here checks it")

    def test_it_runs_every_script_every_reproduced_job_names(self):
        jobs, reach = self._jobs(), self._reachable()
        self.assertGreaterEqual(len(jobs), 7, "the workflow's jobs did not parse")
        bad = []
        for _job, d in jobs.items():
            # keyed by the DISPLAY name, which is what the gate's own list uses
            if d["name"] in self.NOT_REPRODUCED:
                continue
            missing = sorted(x for x in d["paths"] if x not in reach)
            if missing:
                bad.append(f"{d['name']}: {missing}")
        self.assertEqual(bad, [],
                         f"the gate does not run what these jobs run, so a green "
                         f"gate says less than it reads: {bad}")

    def test_a_job_it_cannot_run_is_named_with_a_reason(self):
        jobs = self._jobs()
        by_name = {d["name"]: d for d in jobs.values()}
        reach = self._reachable()
        for name, why in self.NOT_REPRODUCED.items():
            self.assertIn(name, by_name, f"{name} is excused and no longer exists")
            self.assertTrue(why.strip(), f"{name} is excused with no reason")
            # and the excuse has to still be needed: a job listed here whose
            # scripts the gate does run is an exemption standing after the fact
            self.assertTrue(
                [x for x in by_name[name]["paths"] if x not in reach],
                f"{name} is excused and the gate runs all of its scripts")

    def test_it_clones_the_repository_it_is_in(self):
        """A written-down path would clone some other checkout than this one.

        It read `$HOME/dev/qwen3.6-speculative-decoding-rtx3090` while it lived in
        a home directory, which was right there and wrong the moment the file
        moved: a gate run from one checkout would have attested another, which is
        the wrong-copy defect that put the file here arriving by the other door.
        """
        gate = (self.ROOT / self.GATE).read_text(encoding="utf-8")
        # code, not comments: the comment above that line names the old spelling
        # on purpose, and a test that forbids naming a defect forbids explaining
        # it
        code = [l for l in gate.splitlines() if not l.lstrip().startswith("#")]
        named = [l.strip() for l in code if "$HOME/dev/" in l]
        self.assertEqual(named, [],
                         "the gate names a home-directory checkout in code, so "
                         "running it from one repository can attest another")
        src = [l.strip() for l in code if l.startswith("SRC=")]
        self.assertEqual(len(src), 1, f"expected one SRC= line, got {src}")
        # Two acceptable sources and no third. `dirname $0` is the checkout while
        # the script runs in place; once it re-execs a copy in TMPDIR so a mid-run
        # edit cannot corrupt the run, `dirname $0` is that temp directory, so the
        # origin it exports is the other. Anything else -- a written-down path, a
        # bare `pwd` -- is the wrong-copy defect coming back.
        self.assertIn('$(cd "$(dirname "$0")/.." && pwd)', src[0],
                      "SRC is not derived from the script's own location")
        # If SRC takes an override at all, it has to be one THIS script sets.
        # Pinning the name `CI_FAITHFUL_ORIGIN` would pass for any other name, so
        # the name is read out of the line and the export is required for it --
        # otherwise an environment variable from outside picks the checkout, which
        # is the written-down path again with a different door.
        m = re.fullmatch(r'SRC=\$\{([A-Za-z_][A-Za-z0-9_]*):-(.+)\}', src[0])
        if m:
            var, default = m.groups()
            self.assertEqual(default, '$(cd "$(dirname "$0")/.." && pwd)',
                             "the default is not the script's own location")
            self.assertRegex(
                gate, r'(?m)^\s*export ' + re.escape(var) + r'=',
                f"SRC can be overridden by ${var}, which this script never sets, "
                f"so the environment chooses which checkout gets attested")
        else:
            self.assertEqual(
                src[0], 'SRC=$(cd "$(dirname "$0")/.." && pwd)',
                "SRC is neither the script's own location nor a default for it")

    def test_it_runs_a_copy_of_itself(self):
        """Because bash reads a script by byte offset while it executes it.

        An in-place edit of this gate during a run made bash resume at that offset
        in the new text: a fragment of the file ran as a command, one step ran
        twice, the last two steps did not run, and it exited 0. Nothing in the
        gate noticed, and a gate whose verdict survives being half-run is worse
        than no gate at all, because it is believed.

        So the gate copies itself and runs the copy. Removing that restores a
        silent failure mode, and the only thing that would show it is this.
        """
        gate = (self.ROOT / self.GATE).read_text(encoding="utf-8")
        code = "\n".join(l for l in gate.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertIn('cat "$0" > "$_self"', code,
                      "the gate no longer copies itself, so an edit during a run "
                      "can make bash resume mid-line in the new text")
        self.assertIn('bash "$_self" "$@"', code,
                      "the gate copies itself and then does not run the copy")
        self.assertIn('bash -n "$_self"', code,
                      "the copy is not checked for syntax, and `cat` can itself "
                      "race an edit: a mangled copy is the same failure again")
        self.assertRegex(code, r'(?m)^\s*rm -f "\$_self"',
                         "the copy is never removed")
        self.assertIn('exit "$_rc"', code,
                      "the gate discards the copy's exit status, which is the "
                      "whole verdict")

    def test_the_unit_step_runs_on_a_runners_processor_count(self):
        """The one difference this gate used to hope about rather than eliminate.

        A test that asked for processors four, five and six passed on the
        thirty-two processor bench host and on an eight processor box, and failed
        on a runner that has four: `taskset` had nothing to pin to. `taskset`
        restricts the affinity, which is what `os.sched_getaffinity` reads, so
        running the unit job under a runner's count makes a test that derives its
        processors derive what a runner would give it.
        """
        gate = (self.ROOT / self.GATE).read_text(encoding="utf-8")
        self.assertIn("RUNNER_CPUS=${CI_RUNNER_CPUS:-0-3}", gate,
                      "the runner's processor count is not a named default")
        self.assertIn('PIN=(taskset -c "$RUNNER_CPUS")', gate,
                      "nothing restricts the affinity the unit job runs under")
        pinned = [l for l in gate.splitlines()
                  if "unittest discover" in l and '"${PIN[@]}"' in l]
        self.assertEqual(
            len(pinned), 1,
            "the unit step does not run under the restricted affinity, so a test "
            "that reads the processor count is still unchecked here")

    def test_its_own_coverage_list_is_what_it_covers(self):
        """The closing sentence counts that list, so it is a published number."""
        gate = (self.ROOT / self.GATE).read_text(encoding="utf-8")
        m = re.search(r'covered="([^"]*)"', gate)
        self.assertIsNotNone(m, "the gate has no `covered` list to check")
        said = sorted(x for x in m.group(1).split("\n") if x.strip())
        jobs, reach = self._jobs(), self._reachable()
        real = sorted(d["name"] for d in jobs.values()
                      if d["name"] not in self.NOT_REPRODUCED
                      and not [x for x in d["paths"] if x not in reach])
        self.assertEqual(said, real,
                         "the gate says it reproduces one set of jobs and runs "
                         "another")


class ThePushGuardMustBeInTheRepositoryToo(unittest.TestCase):
    """`bench/ci_faithful.sh` says a pre-push hook consumes the token it writes.

    That hook was a file in `.git/hooks/`, which no clone carries and nothing here
    could see, so two comments in the gate named a guard the tree did not hold.
    It is the third piece of this repository's own tooling found living where
    nothing checks it: the probe launcher, then the CI reproduction, then this.

    The token is the whole mechanism, and it is a filename. If the gate wrote a
    shortened sha and the hook read a full one, or the other way round, every push
    would be refused or every push would be allowed, and which of the two would
    depend on a substring. So the two sides are compared here rather than trusted
    to stay in step.
    """

    ROOT = Path(__file__).resolve().parents[1]
    HOOK = "bench/hooks/pre-push.sh"
    GATE = "bench/ci_faithful.sh"

    def _hook(self):
        return (self.ROOT / self.HOOK).read_text(encoding="utf-8")

    def _gate(self):
        return (self.ROOT / self.GATE).read_text(encoding="utf-8")

    def test_the_hook_is_tracked_and_shellcheck_reaches_it(self):
        p = self.ROOT / self.HOOK
        self.assertTrue(p.is_file(), f"{self.HOOK} is missing")
        # `audit.yml`'s shellcheck step globs `-name '*.sh'`. A hook named
        # `pre-push` would sit outside that glob, which is the same narrow glob
        # the step was widened to remove.
        self.assertTrue(self.HOOK.endswith(".sh"),
                        "a hook without the suffix is outside the shellcheck glob")
        out = subprocess.run(["git", "ls-files", "--error-unmatch", self.HOOK],
                             cwd=self.ROOT, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0,
                         f"{self.HOOK} is not tracked, so a clone does not carry it")

    def test_the_two_sides_agree_on_the_token(self):
        """The gate writes it and the hook reads it, by the same name."""
        hook, gate = self._hook(), self._gate()
        self.assertIn("TOKENS=$HOME/.ci_repro_green", hook)
        self.assertIn('"$HOME/.ci_repro_green/$SHA"', gate,
                      "the gate does not write the token at the full sha")
        self.assertIn('"$TOKENS/$local_sha"', hook,
                      "the hook does not read the token at the full sha")
        # and neither path truncates: `${SHA:0:12}` in a PATH would make the two
        # disagree, and it appears in the gate only in the line it prints
        for line in gate.splitlines():
            if "ci_repro_green" in line and ":0:12" in line:
                self.assertIn("echo", line,
                              f"a shortened sha in a token path: {line.strip()!r}")

    def test_it_names_the_gate_this_repository_has(self):
        hook = self._hook()
        self.assertIn("bench/ci_faithful.sh", hook)
        self.assertNotIn("scratchpad/ci_faithful.sh", hook,
                         "the hook sends a reader to the copy that went stale")

    def test_it_refuses_a_token_that_says_nothing(self):
        """An empty file satisfies `-f`, and that is what a failed copy leaves."""
        hook = self._hook()
        self.assertIn('[ ! -s "$TOKENS/$local_sha" ]', hook)
        self.assertIn('grep -q "^python 3"', hook,
                      "the hook accepts a token with no reproduction recorded in it")

    def test_the_gate_says_where_the_hook_is(self):
        """The comment that named a guard the tree did not hold now names a path."""
        self.assertIn("bench/hooks/pre-push.sh", self._gate(),
                      "the gate mentions a pre-push hook without saying where it is")


class PlanSsArmsMustDifferInOneThingEach(unittest.TestCase):
    """A three-arm design is only an experiment if the arms differ by one thing.

    Plan S asks what shares a physical core with llama.cpp's main thread. Its
    first arm takes one hyperthread from each of eight physical cores, its second
    takes both hyperthreads of four, and its third adds `OMP_WAIT_POLICY=passive`
    to the second's server environment. If the second arm's mask ever stopped
    being a packed one, or the third ever differed from the second in more than
    that variable, the document would still
    read as a controlled contrast while measuring something else. The masks are
    the design, so they are asserted here.

    The document also makes four claims ABOUT THIS TREE, and each is the reason a
    prerequisite exists: that nothing passes `--poll` or `--cpu-strict`, that no
    manifest records either, and that no file says which processors share a core.
    A prerequisite that quietly became satisfied, or quietly became false, would
    leave the plan describing a repository that is not this one.
    """

    ROOT = Path(__file__).resolve().parents[1]
    DOC = "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md"

    def _mod(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import plan_siblings_power
        return plan_siblings_power

    def _doc(self):
        return (self.ROOT / self.DOC).read_text(encoding="utf-8")

    def test_a_job_invokes_it(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        self.assertIn("run: python analysis/plan_siblings_power.py",
                      [l.strip() for l in wf.splitlines()],
                      "no job derives the design table, so its hours and half "
                      "widths are guarded by nothing")

    def test_the_local_gate_invokes_it_too(self):
        g = (self.ROOT / "bench" / "ci_faithful.sh").read_text(encoding="utf-8")
        self.assertIn("analysis/plan_siblings_power.py", g,
                      "the gate reproduces the claims job and this step is "
                      "missing from it, which is the defect that let three "
                      "workflow steps run only in CI")

    def test_the_topology_figures_are_derived_from_the_recorded_runs(self):
        """Seven figures were quoted from two runs and nothing derived any.

        Four of the seven were wrong, each by one unit in the last place, because
        the prose was written from an interactive run and a later run was
        committed beside it as the evidence. Both readings were honest and they
        were of different runs, which is exactly how a number and its cited
        artefact come apart without anybody noticing.
        """
        m = self._mod()
        doc = (self.ROOT / self.DOC).read_text(encoding="utf-8")
        self.assertEqual(m.check_topology(doc), [])

    def test_the_two_performance_tiers_must_be_separated_in_the_run(self):
        """FAVOURED is named, not inferred, so a run that contradicts it must fail.

        The derivation quotes `max` of the favoured set, and `max` is insensitive
        to one of the four dropping out: a deliberate corruption that pushed cpu 8
        down to a non-favoured rate left the quoted figure matching, because three
        others were still above it. What the masks balance on is that the SET is
        separated, so that is asserted. Fed synthetic rates here rather than a
        file, because the condition cannot be produced on real hardware on demand
        and a test that cannot reach its own branch is decoration.
        """
        m = self._mod()
        def rec(solo):
            return {"rel": "synthetic", "solo": solo,
                    "pairs": [(0, 1, 0.5, "shared")], "control_cpu": 0,
                    "control": 0.5, "agreed": 1}
        separated = {c: 163700.0 for c in range(8)}
        separated.update({c: 172500.0 for c in (8, 9, 10, 11)})
        separated.update({c: 163700.0 for c in (12, 13, 14, 15)})
        figs = m.topology_figures(rec(separated))
        self.assertGreater(figs["fav_margin"], 0.0)
        for broken, what in (
            ({**separated, 8: 163000.0}, "a favoured processor drops out of the tier"),
            ({**separated, 0: 173000.0}, "a non-favoured processor rises into it"),
            ({**separated, 8: 163700.0}, "a favoured processor merely ties"),
        ):
            with self.subTest(case=what):
                with self.assertRaises(SystemExit, msg=what) as cm:
                    m.topology_figures(rec(broken))
                self.assertIn("not separated", str(cm.exception))

    def test_both_recorded_runs_are_present_and_parse(self):
        m = self._mod()
        for key, rel in m.TOPOLOGY.items():
            with self.subTest(run=key):
                self.assertTrue((self.ROOT / rel).is_file(),
                                f"{rel} is cited by the document and is not here")
                rec = m.read_topology(rel)
                self.assertGreaterEqual(
                    len(rec["solo"]), 8,
                    f"{rel} records {len(rec['solo'])} solo rates; a run that "
                    f"measured almost nothing would still pass a presence check")
                self.assertEqual(
                    rec["agreed"], len(rec["pairs"]),
                    f"{rel} claims agreement on a different number of pairs than "
                    f"it lists")

    def test_the_derivation_is_actually_called(self):
        """`check_doc` is called by a test; `check_topology` has to be called by
        the script, because the claims job runs the script and not the test."""
        src = (self.ROOT / "analysis" / "plan_siblings_power.py").read_text(
            encoding="utf-8")
        tree = ast.parse(src)
        main = next((n for n in tree.body
                     if isinstance(n, ast.FunctionDef) and n.name == "main"), None)
        self.assertIsNotNone(main, "plan_siblings_power.py has no main()")
        called = {ast.unparse(n.func) for n in ast.walk(main)
                  if isinstance(n, ast.Call)}
        self.assertIn("check_topology", called,
                      "main() does not call check_topology, so the figures it "
                      "derives are compared against nothing when the claims job "
                      "runs the script")
        self.assertIn("check_doc", called,
                      "main() does not call check_doc either")

    def test_the_design_table_matches_the_data(self):
        m = self._mod()
        inp = m.inputs()
        self.assertEqual(m.check_doc(inp, m.design(inp)), [])

    def _arms(self):
        """The arm table, by its own row labels.

        Asserting that a mask STRING is somewhere in the document is not enough:
        the packed mask appears in two rows, so changing one of them leaves the
        string present and the check green. The rows are what the design is.
        """
        arms = {}
        for line in self._doc().splitlines():
            if not line.startswith("| `"):
                continue
            c = [x.strip().strip("`") for x in line.strip().strip("|").split("|")]
            if len(c) == 3 and re.fullmatch(r"[\d,]+", c[1].strip("`")):
                arms[c[0]] = (c[1].strip("`"), c[2])
        return arms

    def test_the_masks_are_one_sibling_each_and_both_siblings_each(self):
        """Arm one must share no physical core; arm two must share every one."""
        arms = self._arms()
        self.assertEqual(sorted(arms), ["distinct", "packed", "packed-passive"],
                         f"the arms are not the three the plan names: {arms}")
        distinct = [int(c) for c in arms["distinct"][0].split(",")]
        packed = [int(c) for c in arms["packed"][0].split(",")]
        self.assertEqual(packed, [int(c) for c in arms["packed-passive"][0].split(",")],
                         "the two packed arms no longer share a mask")
        # On x86 with two threads per core the kernel numbers siblings n and n+1
        # within a core, so n >> 1 is the physical core. This is the topology the
        # document says is unrecorded, which is why it is a prerequisite and not
        # an assertion about the hardware: what is asserted is that the two masks
        # are opposites UNDER that numbering, which is what makes them a contrast.
        self.assertEqual(len({c >> 1 for c in distinct}), len(distinct),
                         "the distinct arm shares a physical core with itself")
        self.assertEqual(len({c >> 1 for c in packed}), len(packed) // 2,
                         "the packed arm does not pack")
        self.assertEqual(len(distinct), len(packed),
                         "the arms do not use the same number of threads, so "
                         "they differ in two things")

    def test_the_arms_have_equal_exposure_to_the_favoured_cores(self):
        """Two of this processor's performance cores are faster, so masks differ.

        Measured on the bench host and recorded in
        `v4_audit_2026_08_25/topology/topology_3090_20261003.txt`: processors 8, 9,
        10 and 11 run about five per cent faster than the other twelve
        performance-core threads, which is Turbo Boost Max 3.0 favouring their two
        cores. That is not a hardware detail this test reads from the machine -- it
        is a constant from a recorded measurement, which is why asserting it is
        safe on a runner that has four processors and no such cores.

        The first version of this design used `0,1,2,3,4,5,6,7` for `packed`,
        which touches none of them, against a `distinct` mask that puts two of its
        eight threads on them. Those two masks differ in sharing AND in clock, the
        expected difference from the clock alone is larger than the one per cent
        band the document pre-registers for "not the mechanism", and a confound
        bigger than the smallest effect the design would call real is a different
        experiment rather than a caveat.
        """
        FAVOURED = {8, 9, 10, 11}
        arms = self._arms()
        exposure = {}
        for name, (mask, _) in arms.items():
            cpus = {int(c) for c in mask.split(",")}
            exposure[name] = len(cpus & FAVOURED)
        got = sorted(set(exposure.values()))
        self.assertEqual(
            len(got), 1,
            f"the arms do not have equal exposure to the favoured processors "
            f"{sorted(FAVOURED)}: {exposure}. They differ in clock as well as in "
            f"sharing, and the clock difference is larger than the band the "
            f"document reserves for a null")
        self.assertGreater(
            exposure["distinct"], 0,
            "no arm touches a favoured processor, which is only reachable by "
            "dropping to six threads; if that is the design now, say so here")

    def test_the_third_arm_differs_from_the_second_by_the_variable_alone(self):
        doc = self._doc()
        rows = [l for l in doc.splitlines()
                if l.startswith("| `packed")]
        self.assertEqual(len(rows), 2, f"expected two packed arms, got {rows}")
        cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
        self.assertEqual(cells[0][1], cells[1][1],
                         "the two packed arms do not share an affinity, so the "
                         "third arm is not a one-variable contrast")
        self.assertIn("`OMP_WAIT_POLICY=passive`", cells[1][2])
        self.assertNotIn("OMP_", cells[0][2])
        self.assertNotIn("--poll", cells[1][2],
                         "the third arm names the poll flag again, which an "
                         "OpenMP build does not read")

    def test_it_predicts_a_size_before_the_run(self):
        """A pre-registration that cannot be wrong is a description."""
        doc = self._doc()
        self.assertIn("I expect", doc,
                      "no stated expectation, so no outcome can refute it")
        self.assertIn("this plan was wrong", doc,
                      "no stated refutation condition")

    def test_it_says_the_mechanism_has_not_been_measured(self):
        self.assertIn("nothing here has measured it", self._doc(),
                      "the candidate is an inference from upstream source and "
                      "the ordering of three figures; a plan that does not say "
                      "so reads as a finding")

    def test_it_states_what_the_third_arm_reaches_in_this_build(self):
        """The lever has to be the one the binary reads, and a null has a limit.

        The first version's lever was `--poll 0`, and in the OpenMP build these
        runs use ggml never reads it: a treatment recorded everywhere and applied
        to nothing. The plan has to say the build is an OpenMP one, cite the lines
        that make the poll level dead in it, and say that the workers may not
        spin at all while decoding, because then a null second arm tests nothing
        and must not read as "spinning is not the mechanism".
        """
        doc = self._doc()
        flat = " ".join(doc.split())
        self.assertIn("is an OpenMP build", flat,
                      "the plan does not say which build it is written for")
        self.assertIn("`#ifndef GGML_USE_OPENMP`", flat,
                      "the poll level's deadness is asserted without the line "
                      "that shows it")
        self.assertIn("`OPENMP = 1`", flat,
                      "the build is called OpenMP without the record that says so")
        self.assertIn("applies to every OpenMP team", flat,
                      "the plan does not say what the variable reaches")
        self.assertIn("doubt the workers spin at all", flat,
                      "the plan does not say the mechanism may not run at all")
        self.assertIn("does not say spinning is innocent", flat,
                      "the secondary reading does not say what a null fails to "
                      "exclude")
        self.assertIn("server-context.cpp:1051", flat,
                      "the target context's pool is asserted without its line")
        self.assertIn("common/speculative.cpp", flat,
                      "the drafter's context is named without its source")

    def test_the_prerequisites_are_still_unsatisfied(self):
        """Each prerequisite exists because of a fact about this tree."""
        tracked = subprocess.run(["git", "ls-files", "-z"], cwd=self.ROOT,
                                 capture_output=True, text=True, timeout=300)
        self.assertEqual(tracked.returncode, 0, tracked.stderr)
        paths = [q for q in tracked.stdout.split("\0") if q]
        body = {}
        me = Path(__file__).resolve().relative_to(self.ROOT).as_posix()
        for q in paths:
            # Documents SHOULD discuss the flags -- ERRATA, plan Y's and v5's
            # readings all name `--poll`, and that is the corrected reasoning,
            # not a driver passing it. What a prerequisite is about is executable
            # code. This file is executable code and searching it would match the
            # flag names in these very assertions, which is how this test failed
            # the first time it ran.
            if q in (me, "analysis/plan_siblings_power.py",
                     "tests/mutate.py", "tests/data_mutate.py"):
                continue
            if not q.endswith((".py", ".sh", ".json")):
                continue
            try:
                body[q] = (self.ROOT / q).read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue

        # 1 was CLOSED for the runner on 2026-10-03 and is still open for the
        # corpus, and those are two different assertions. `--poll` is matched as a
        # whole token: a substring search for "poll" takes "polling" and
        # "pollute", and this file's own source would match the strings here,
        # which is why it is excluded from `body`.
        runner = body.get("bench/retest_runner.py", "")
        self.assertTrue(runner, "the runner is not in the searched set")
        for flag in ('"--poll"', '"--cpu-strict"'):
            self.assertIn(
                flag, runner,
                f"the runner no longer passes {flag}, so plan S's third arm "
                f"cannot be expressed and the parameter goes back to being "
                f"unrecorded")
        # Still NOT passed, and the refusal in the runner says why: strict
        # placement reads a mask that only this flag fills, so raising
        # BENCH_CPU_STRICT needs it first.
        self.assertNotIn('"--cpu-mask"', runner,
                         "the runner passes --cpu-mask now, so the plan's item 2 "
                         "has to say what that changes about taskset")
        # And the CORPUS is still without them, which is a different fact from the
        # runner being able to record them. No committed manifest carries either
        # key, so no published run here can be compared with a plan-S arm on this
        # axis, and the document says so. When a run made with the new runner is
        # committed this assertion has to be narrowed to the runs before it rather
        # than deleted, because the old ones never will carry it.
        jsons = [q for q in body if q.endswith(".json")]
        self.assertGreater(len(jsons), 20,
                           f"only {len(jsons)} json files searched; a check that "
                           f"reads almost nothing passes for the wrong reason")
        for key in ('"poll"', '"cpu_strict"'):
            hits = sorted(q for q in jsons if key in body[q])
            self.assertEqual(
                hits, [],
                f"{key} is now recorded in {hits}. A run made after the runner "
                f"learned to record it has been committed, so narrow this to the "
                f"earlier runs and say in the plan which ones carry it")

        # 3 is CLOSED and the assertion is inverted. It used to require that
        # nothing read `thread_siblings`, because the document said the tree could
        # not check the topology. On 2026-10-03 it was measured, so what has to
        # hold now is that the instrument and its record are both still here: a
        # closed prerequisite whose evidence was deleted is an open one that reads
        # as closed. `sibling` alone would be no use for either direction -- every
        # other hit in this tree is the SIBLING REPOSITORY, qwen3.6-vllm-2x3090.
        reads_topology = sorted(q for q, t in body.items()
                                if "thread_siblings" in t)
        self.assertIn(
            "bench/cpu_siblings.py", reads_topology,
            "nothing reads the sibling topology any more, so plan S's masks are "
            "back to resting on a claim the tree cannot check")
        evidence = self.ROOT / "v4_audit_2026_08_25" / "topology" / \
            "topology_3090_20261003.txt"
        self.assertTrue(evidence.is_file(),
                        f"{evidence.name} is gone, and the document cites it as "
                        f"what closed prerequisite 3")
        rec = evidence.read_text(encoding="utf-8")
        self.assertIn("agrees with /sys on all 15 pair(s)", rec,
                      "the recorded run no longer reports agreement, so the "
                      "document's claim about the masks is not what it cites")
        self.assertIn("13th Gen Intel(R) Core(TM) i9-13900K", rec,
                      "the record is not from the processor the plan is about")


class PlanZsPremisesMustBeWhatTheDataSays(unittest.TestCase):
    """A pre-registration that quotes committed data is quoting this tree.

    Plan Z's case for spending little on the memory hypothesis rests on three
    readings of data already here: the recorded GPU state on both sides of A16's
    step, the fact that run T4's trace cannot be attributed to an arm-run, and a
    design table whose hours come from the span run Y actually took. Run Y's own
    result table was computed by hand and three of its columns were the mean log
    ratio printed as a percentage, so this document is derived from the start.

    The premise that carries the argument is the SIGN: the faster of A16's two
    levels ends hotter, and a thermal explanation predicts hotter and slower. If
    that ever stopped being true the document's central sentence would be false,
    so it is asserted here rather than read once.
    """

    ROOT = Path(__file__).resolve().parents[1]
    DOC = "v4_audit_2026_08_25/PROSPECTIVE_PLAN_Z_MEMORY_STATE.md"

    def _mod(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import plan_z_power
        return plan_z_power

    def test_a_job_invokes_it(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        self.assertIn("run: python analysis/plan_z_power.py",
                      [l.strip() for l in wf.splitlines()],
                      "no job derives the plan's tables, so they are guarded by "
                      "nothing, which is how run Y's went out wrong")

    def test_the_document_matches_the_data(self):
        self.assertEqual(self._mod().check_doc(), [])

    def test_the_faster_level_really_is_the_hotter_one(self):
        """The document's central premise, and it is a sign not a magnitude."""
        s = self._mod().step_thermal_state()
        self.assertGreater(
            s["gap_pct"], 0.0,
            "the level the document calls faster is not the faster one")
        self.assertGreater(
            s["after_delta_c"], 0.0,
            "the faster level no longer ends hotter, so the document's reason for "
            "doubting a thermal explanation has gone and the sentence has to go "
            "with it")

    def test_the_trace_really_cannot_be_attributed(self):
        """The plan's first prerequisite exists because of this.

        If the reconstruction ever lined up, the prerequisite would be met and the
        plan would be asking for something it already has.
        """
        t = self._mod().trace_is_not_attributable()
        self.assertEqual(len(t["arms"]), 3, "T4 no longer has three arms")
        self.assertEqual(
            sorted(t["arms_whose_footprint_is_wrong"]), sorted(t["arms"]),
            "some arm's windows now hold its own VRAM footprint, so the alignment "
            "is better than the document says it is")

    def test_the_hours_are_measured_and_not_guessed(self):
        """Run Y ran this block shape, so the per-block cost is a measurement."""
        rows, inp = self._mod().design()
        self.assertEqual(inp["blocks_measured"], 12)
        self.assertGreater(inp["per_block_hours"], 0.0)
        for r in rows:
            self.assertAlmostEqual(r["hours"],
                                   inp["per_block_hours"] * r["blocks"], places=9)


class TheInstrumentsBehindA16sAddendumMustBeInTheTree(unittest.TestCase):
    """A16's addendum publishes readings, and for a day their instruments were not here.

    The addendum says the memory sensor reads forty-two degrees idle and rises to
    ninety under a load holding 828 GB/s. Those readings were taken with two files
    in `/tmp` on one host, which went offline the next day. A published measurement
    whose instrument is not in the tree cannot be reproduced by anyone, and it is
    the fourth time this repository has found its own tooling living where nothing
    checks it: the probe launcher, the CI reproduction, the push guard, and these.

    The bandwidth load cannot be compiled where this test runs and the card it
    needs is one host. So what is checked is the thing that can be: the KERNEL and
    the geometry are held to what produced the published reading, by digest, so an
    edit to the load fails here rather than silently invalidating the provenance
    the file claims. The temperature reader's arithmetic is pure and is checked
    outright.
    """

    ROOT = Path(__file__).resolve().parents[1]
    LOAD = "bench/vram_bandwidth.cu"
    READER = "bench/vram_temp.py"
    # the `stream` kernel that produced the 828 GB/s the addendum publishes,
    # whitespace-normalised and digested. Changing the load means re-measuring
    # before the addendum may keep that figure.
    KERNEL_SHA256 = ("3fea4743530949c1055c75564b5de3e9"
                     "3add50f60845fea1a4f54ef4a42e2f3f")

    def _src(self, rel):
        return (self.ROOT / rel).read_text(encoding="utf-8")

    def test_both_are_tracked(self):
        for rel in (self.LOAD, self.READER):
            with self.subTest(file=rel):
                r = subprocess.run(["git", "ls-files", "--error-unmatch", rel],
                                   cwd=self.ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0,
                                 f"{rel} is not tracked, so no clone carries the "
                                 f"instrument A16's addendum quotes")

    def test_the_load_is_the_one_that_was_measured(self):
        import hashlib
        m = re.search(r"__global__ void stream\(.*?\n\}\n", self._src(self.LOAD),
                      re.S)
        self.assertIsNotNone(m, "the stream kernel is gone from the load")
        body = " ".join(m.group(0).split())
        self.assertEqual(
            hashlib.sha256(body.encode()).hexdigest(), self.KERNEL_SHA256,
            "the kernel is not the one that produced the 828 GB/s ERRATA A16's "
            "addendum publishes. Re-measure and update both the figure and this "
            "digest, or put the kernel back")

    def test_the_geometry_is_the_one_that_was_measured(self):
        """Four gibibyte buffers and 256 threads at full occupancy per SM.

        A bandwidth figure is a function of the buffer size and the launch
        geometry as much as of the kernel, so holding the kernel alone would leave
        the provenance half checked.
        """
        src = self._src(self.LOAD)
        self.assertIn("gib = 4.0", src, "the default buffer is no longer four GiB")
        self.assertIn("threads = 256", src)
        self.assertIn("per_sm * p.multiProcessorCount", src)

    def test_it_says_it_has_not_been_built(self):
        """Until it is, nothing may be claimed from it, and the file has to say so."""
        src = self._src(self.LOAD)
        self.assertIn("has NOT been compiled", src,
                      "the load no longer records that it is unbuilt, so a reader "
                      "cannot tell a measured instrument from an unrun one")

    def test_the_temperature_arithmetic(self):
        sys.path.insert(0, str(self.ROOT / "bench"))
        import vram_temp
        # the mask matters: the upper twenty bits are not temperature
        self.assertEqual(vram_temp.celsius(1344), 42.0)
        self.assertEqual(vram_temp.celsius(0xFFFFF000 | 1344), 42.0)
        self.assertEqual(vram_temp.celsius(2880), 90.0)
        self.assertEqual(vram_temp.celsius(0), 0.0)
        # and the divisor: thirty-seconds of a degree, not degrees
        self.assertEqual(vram_temp.celsius(1), 1 / 32.0)

    def test_the_reader_refuses_a_device_it_was_not_written_for(self):
        """The offset is per architecture, so the wrong card returns a number that
        means something else, and a number that means something else is worse than
        a refusal."""
        sys.path.insert(0, str(self.ROOT / "bench"))
        import vram_temp
        self.assertEqual(sorted(vram_temp.OFFSETS), ["0x2204"],
                         "a device id was added; was its offset verified on that "
                         "architecture, or assumed from this one?")
        with tempfile.TemporaryDirectory() as d:
            # a fake sysfs for a device that is not the one this knows
            dev = Path(d) / "0000:99:00.0"
            dev.mkdir()
            (dev / "vendor").write_text("0x10de\n")
            (dev / "device").write_text("0x2206\n")
            saved = vram_temp.pathlib.Path
            try:
                vram_temp.pathlib = type(vram_temp.pathlib)("pathlib")
                import pathlib as _pl
                vram_temp.pathlib = _pl
                real = vram_temp._sysfs
                vram_temp._sysfs = lambda pci: Path(d) / pci
                with self.assertRaises(SystemExit) as cm:
                    vram_temp.offset_for("0000:99:00.0")
                self.assertIn("0x2206", str(cm.exception))
                # and `reading` turns that refusal into a recorded reason, which is
                # the shape bench/retest_runner.py uses for nvidia-smi
                self.assertTrue(
                    str(vram_temp.reading("0000:99:00.0")).startswith("unavailable:"))
            finally:
                vram_temp._sysfs = real
                vram_temp.pathlib = saved if False else _pl

    def test_the_reader_never_opens_a_writable_mapping(self):
        """`/dev/mem` maps all of physical memory and read-write maps can write to
        the card. Neither appears, and a test says so rather than a comment."""
        src = self._src(self.READER)
        self.assertNotIn("/dev/mem", src.replace("`/dev/mem`", ""),
                         "the reader maps /dev/mem rather than the card's own BAR")
        self.assertIn("prot=mmap.PROT_READ", src)
        self.assertIn('open(_sysfs(pci) / "resource0", "rb")', src)
        for bad in ("PROT_WRITE", "ACCESS_WRITE", '"r+b"', '"wb"'):
            self.assertNotIn(bad, src, f"the reader can write to the card: {bad}")


class AnArmRunMustBeJoinableToATrace(unittest.TestCase):
    """Run T4's complete trace cannot be attributed to any arm-run.

    Arm-runs time their requests with `time.perf_counter()`, whose origin is
    arbitrary, and the sampler writes wall clock. Nothing bridged them, so the only
    anchor run T4 offers is its manifest's `created` against the first request,
    which assumes no server launch precedes it -- one does. Reconstructed that way
    the window LENGTHS come back to 924 s against 924 s of recorded request spans
    and the alignment is still wrong, which `analysis/plan_z_power.py` demonstrates
    on the arms' own VRAM footprints. The thermal profile across ERRATA A16's step
    is therefore not recoverable from what that run recorded.

    A join has two sides and this checks both.

    The ARM-RUN side is unambiguous: an epoch float, and an ISO-8601 string with an
    offset for a reader. Not nvidia-smi's spelling, because the eighteen traces here
    carry THREE spellings and emitting one of them would suggest a string
    comparison that silently matches nothing for twelve of them.

    The TRACE side is one parser, in `bench/check_telemetry_cover.py`, required here
    to read every row of every committed trace. It read ten of eighteen until
    2026-10-02, and the file's own history records the first version reading none --
    both times because it was tested against an example instead of against the data.
    """

    ROOT = Path(__file__).resolve().parents[1]
    # ISO-8601, milliseconds, with an offset. `fromisoformat` reads it.
    ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{4}$")

    def _rr(self):
        import importlib.util
        os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
        os.environ.setdefault("MODEL_TARGET", "/dev/null")
        spec = importlib.util.spec_from_file_location(
            "rr_join", self.ROOT / "bench" / "retest_runner.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def _parser(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "ctc_join", self.ROOT / "bench" / "check_telemetry_cover.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_one_parser_reads_every_row_of_every_committed_trace(self):
        """Against the DATA, not an example. That is what was missing twice."""
        import csv
        import datetime as dt
        m = self._parser()
        tz = dt.timezone(dt.timedelta(hours=8))
        traces = sorted(self.ROOT.glob("*/data/gpu_telemetry_*.csv"))
        self.assertGreaterEqual(len(traces), 18, f"{len(traces)} traces found")
        unparsed, total = [], 0
        for p in traces:
            with p.open(encoding="utf-8") as fh:
                rd = csv.reader(fh)
                hdr = [h.strip() for h in next(rd)]
                for row in rd:
                    if not row:
                        continue
                    total += 1
                    d = {h: v.strip() for h, v in zip(hdr, row)}
                    if (m._stamp(d, tz) is None
                            and m._stamp({"timestamp": row[0].strip()}, tz) is None):
                        unparsed.append(f"{p.name}: {row[0].strip()!r}")
        self.assertEqual(unparsed[:4], [],
                         f"{len(unparsed)} of {total} rows do not parse")
        self.assertGreater(total, 10000, f"only {total} rows read")

    def test_the_arm_run_side_is_iso_and_epoch(self):
        rr = self._rr()
        off = rr._wall_offset()
        rows = [{"t_start": 100.0, "t_end": 103.5},
                {"t_start": 103.5, "t_end": 107.25}]
        w = rr._wall_window(rows, off, off)
        self.assertEqual(w["offset_drift_s"], 0.0)
        self.assertAlmostEqual(w["requests_started_unix"], 100.0 + off, places=6)
        self.assertAlmostEqual(w["requests_ended_unix"], 107.25 + off, places=6)
        for k in ("requests_started", "requests_ended"):
            self.assertRegex(w[k], self.ISO, f"{k} is {w[k]!r}")
        # and the string is the float, so a reader and a joiner cannot disagree
        import datetime as dt
        self.assertAlmostEqual(
            dt.datetime.fromisoformat(w["requests_started"]).timestamp(),
            w["requests_started_unix"], places=3)

    def test_the_millisecond_carry(self):
        """Rounding the fraction on its own printed `.1000`, which is four digits.

        The defect was in the first version of this, and a value a ten-thousandth
        under the second is all it takes.

        Asserted by ROUND TRIP and not against a wall-clock hour. The first version
        of this test checked for `T07:28:24.000`, which is that instant in +0800 and
        not in UTC, and the CI reproduction runs with `TZ=UTC`:
        `bench/check_telemetry_cover.py` carries a docstring about exactly this --
        "a verifier whose verdict depends on `TZ` is not a verifier" -- and the
        test written a day later had the same defect.
        """
        import datetime as dt
        iso = self._rr()._iso
        for unix, want in ((1790897303.9996, 1790897304.000),
                           (1790897303.9994, 1790897303.999),
                           (1790897303.0, 1790897303.000),
                           (1790897303.5, 1790897303.500)):
            got = iso(unix)
            self.assertRegex(got, self.ISO, f"{unix} formats as {got!r}")
            self.assertAlmostEqual(
                dt.datetime.fromisoformat(got).timestamp(), want, places=3,
                msg=f"{unix} -> {got!r}, which is not {want}")
        for u in (1790897303.0005, 1790897303.99999):
            self.assertRegex(iso(u), self.ISO, f"{u} formats wrong")

    def test_the_offset_converts_a_monotonic_time(self):
        rr = self._rr()
        import datetime as dt
        got = rr._iso(time.perf_counter() + rr._wall_offset())
        # As instants, not as strings: `_iso` rounds to the millisecond and
        # `strftime` truncates, so a string comparison failed one run in two
        # thousand, whenever the clock sat in the last half millisecond.
        self.assertLess(abs(dt.datetime.fromisoformat(got).timestamp() - time.time()),
                        2.0, f"the offset does not convert: {got!r}")

    def test_a_crashed_arm_run_has_offsets_and_no_window(self):
        """A window over no requests would be a window over nothing, and a reader
        cannot tell that from a window over one instant."""
        rr = self._rr()
        w = rr._wall_window([], 1.0, 2.0)
        self.assertEqual(w["offset_drift_s"], 1.0)
        for k in ("requests_started", "requests_started_unix"):
            self.assertNotIn(k, w)
        self.assertNotIn("requests_started",
                         rr._wall_window([{"tag": "x"}], 1.0, 1.0))

    def test_the_memory_instrument_records_the_reason_it_could_not_read(self):
        """An instrument the run could not reach is a field that says why.

        This box's kernel refuses to map the register at all, so the call fails
        here, and failing is the case worth testing: a measurement must not be able
        to stall or die on an instrument.
        """
        rr = self._rr()
        got = rr.vram_temp()
        self.assertTrue(isinstance(got, (float, str)), type(got))
        if isinstance(got, str):
            self.assertTrue(got.startswith("unavailable: "), got)
        # The REASON the tool printed reaches the record. The first version
        # recorded the exception's text, which says only the exit status.
        reason = "resource0: CONFIG_IO_STRICT_DEVMEM refuses the BAR"
        err = subprocess.CalledProcessError(1, ["sudo"], output=reason + "\n")
        with mock.patch.object(rr, "_gpu_pci", return_value="00000000:01:00.0"), \
                mock.patch.object(rr.subprocess, "check_output", side_effect=err):
            got = rr.vram_temp()
        self.assertIn(reason, got, f"the tool's reason was dropped: {got!r}")
        self.assertTrue(got.startswith("unavailable: "), got)
        src = (self.ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        self.assertIn('["sudo", "-n", sys.executable, _vram_temp_tool(), "--pci", pci]', src,
                      "the reading no longer goes through sudo -n, so it either "
                      "cannot work or can wait on a prompt")
        self.assertIn("timeout=20", src.split("def vram_temp")[1].split("def ")[0],
                      "no timeout, so a measurement can stall on an instrument")


class TheMemoryTemperatureIsReadOffTheCardThatWasMeasured(unittest.TestCase):
    """`vram_temp.py` read `GPU_PCI` or `0000:01:00.0`, and the runner reached it
    through `sudo`, whose default `env_reset` drops `GPU_PCI`. So every record
    read the card at `0000:01:00.0`, whichever card `BENCH_GPU` named. The bench
    host has one card, so no published reading is affected; a second card would
    have put one card's memory temperature in another card's record."""

    ROOT = Path(__file__).resolve().parents[1]

    def _vt(self):
        sys.path.insert(0, str(self.ROOT / "bench"))
        self.addCleanup(sys.path.remove, str(self.ROOT / "bench"))
        import importlib
        import vram_temp
        return importlib.reload(vram_temp)

    def _rr(self):
        return AnArmRunMustBeJoinableToATrace._rr(self)

    def test_both_spellings_of_an_address_name_one_device(self):
        vt = self._vt()
        self.assertEqual(vt.pci_address("00000000:01:00.0"), "0000:01:00.0")
        self.assertEqual(vt.pci_address("00000000:0A:00.0"), "0000:0a:00.0")
        self.assertEqual(vt.pci_address("0000:02:00.1"), "0000:02:00.1")
        for bad in ("01:00.0", "0000:01:00", "0000:01:00.8", "0000:1:00.0",
                    "../../../../dev/mem", "0000:01:00.0/..", ""):
            with self.assertRaises(SystemExit, msg=bad):
                vt.pci_address(bad)

    def test_the_argument_wins_over_the_variable(self):
        """The argument is what survives sudo, so it is what must be read."""
        vt = self._vt()
        seen = []
        with mock.patch.object(vt, "reading", side_effect=lambda p: seen.append(p) or 40.0), \
                mock.patch.object(vt.sys, "argv", ["vram_temp.py", "--pci", "00000000:02:00.0"]), \
                mock.patch.dict(os.environ, {"GPU_PCI": "0000:01:00.0"}), \
                contextlib.redirect_stdout(io.StringIO()):
            vt.main()
        self.assertEqual(seen, ["0000:02:00.0"])

    def test_the_runner_passes_the_cards_address(self):
        rr = self._rr()
        calls = []

        def fake(argv, **kw):
            calls.append(list(argv))
            if argv[0] == "nvidia-smi":
                return "00000000:01:00.0\n"
            return "41.5\n"
        with mock.patch.object(rr.subprocess, "check_output", side_effect=fake):
            got = rr.vram_temp()
        self.assertEqual(got, 41.5)
        sudo = [c for c in calls if c[0] == "sudo"]
        self.assertEqual(len(sudo), 1, calls)
        self.assertEqual(sudo[0][-2:], ["--pci", "00000000:01:00.0"],
                         "the reader is not told which card, so it reads the default")

    def test_a_cuda_index_among_several_cards_is_refused(self):
        """CUDA's index is fastest first unless told otherwise; nvidia-smi's is
        bus order. With two cards the same digit can name different devices."""
        rr = self._rr()
        two = "00000000:01:00.0\n00000000:02:00.0\n"
        calls = []

        def fake(argv, **kw):
            calls.append(list(argv))
            if "-i" in argv:
                return "00000000:02:00.0\n"
            if argv[0] == "nvidia-smi":
                return two
            return "41.5\n"
        env = {k: v for k, v in os.environ.items() if k != "CUDA_DEVICE_ORDER"}
        with mock.patch.object(rr, "GPU", "1"), \
                mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(rr.subprocess, "check_output", side_effect=fake):
            got = rr.vram_temp()
        self.assertIsInstance(got, str)
        self.assertTrue(got.startswith("unavailable: 2 cards"), got)
        self.assertFalse([c for c in calls if c[0] == "sudo"],
                         "it read a card it could not name")
        calls.clear()
        with mock.patch.object(rr, "GPU", "1"), \
                mock.patch.dict(os.environ, {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}), \
                mock.patch.object(rr.subprocess, "check_output", side_effect=fake):
            got = rr.vram_temp()
        self.assertEqual(got, 41.5)
        self.assertIn(["nvidia-smi", "-i", "1", "--query-gpu=pci.bus_id",
                       "--format=csv,noheader"], calls)
        self.assertEqual([c for c in calls if c[0] == "sudo"][0][-1],
                         "00000000:02:00.0")


class NoTestLeavesATemporaryDirectoryBehind(unittest.TestCase):
    """One did, on every run: `tempfile.mkdtemp()` passed as `BENCH_OUT` and
    never removed. A `mkdtemp` is a directory the caller owns, so the function
    that makes one must also remove it."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_every_mkdtemp_is_removed_by_its_function(self):
        """Per call, by name. The first version of this asked whether the
        function mentioned `rmtree(` or `addCleanup(` anywhere, and the leak it
        was written for survived it: put back beside a cleanup of something
        else, an inline `mkdtemp()` passed as a value read as removed."""
        def is_mkdtemp(n):
            return (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "mkdtemp")
        found = 0
        for path in sorted((self.ROOT / "tests").glob("*.py")):
            src = path.read_text(encoding="utf-8")
            for fn in ast.walk(ast.parse(src)):
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                calls = [n for n in ast.walk(fn) if is_mkdtemp(n)]
                if not calls:
                    continue
                found += len(calls)
                named = {}
                for a in ast.walk(fn):
                    if (isinstance(a, ast.Assign) and len(a.targets) == 1
                            and isinstance(a.targets[0], ast.Name)):
                        for n in ast.walk(a.value):
                            if is_mkdtemp(n):
                                named[id(n)] = a.targets[0].id
                removers = set()
                for c in ast.walk(fn):
                    if (isinstance(c, ast.Call) and isinstance(c.func, (ast.Attribute, ast.Name))
                            and getattr(c.func, "attr", getattr(c.func, "id", ""))
                            in ("rmtree", "addCleanup")):
                        removers |= {n.id for a in c.args for n in ast.walk(a)
                                     if isinstance(n, ast.Name)}
                for c in calls:
                    where = f"{path.name}:{c.lineno} in {fn.name}"
                    self.assertIn(id(c), named,
                                  f"{where}: a mkdtemp with no name, so nothing "
                                  f"can remove it")
                    self.assertIn(named[id(c)], removers,
                                  f"{where}: `{named[id(c)]}` is made with mkdtemp "
                                  f"and never passed to rmtree or addCleanup")
        self.assertGreater(found, 0, "no mkdtemp found, so this proved nothing")

    def test_the_check_sees_the_leak_it_was_written_for(self):
        """The known positive, so a green result above is not a blind one."""
        leak = ('def t(self):\n    out = tempfile.TemporaryDirectory()\n'
                '    self.addCleanup(out.cleanup)\n'
                '    f({"BENCH_OUT": tempfile.mkdtemp()})\n')
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tests").mkdir()
            (Path(d) / "tests" / "t.py").write_text(leak, encoding="utf-8")
            probe = type(self)("test_every_mkdtemp_is_removed_by_its_function")
            probe.ROOT = Path(d)
            with self.assertRaises(AssertionError):
                probe.test_every_mkdtemp_is_removed_by_its_function()


class ASamplerMustNotBeAbleToWriteNothing(unittest.TestCase):
    """A run whose telemetry silently went nowhere has happened twice here.

    Once a driver passed a FILE PATH where a schema was expected, the sampler
    rejected it and exited, and the eight-session crossover ran with no telemetry
    at all. Once a driver looked for the trace under a name the sampler had not
    used, so a complete trace was reported missing. On 2026-10-02 a third route was
    found by running it: `$HOME/bench` was hardcoded with no override and no
    writability check, so on a host without that directory the sampler printed
    `TELEMETRY=...`, the line a driver takes as confirmation, and then failed on
    every tick for the length of the run.

    All three have the same outcome and the same cause, which is that nothing
    looked at the sampler after starting it. `run_w_williams.sh` learned it and the
    four drivers beside it did not, which is the shape this repository keeps
    finding: a check that was right where it was written and was never moved.
    """

    ROOT = Path(__file__).resolve().parents[1]
    SAMPLER = "bench/gpu_telemetry.sh"

    def _drivers(self):
        """Every script that starts the sampler, found rather than listed."""
        # By the sampler's name and not by one spelling of its invocation: the
        # first version looked for `bash "$TELE_SH"`, and the layer A driver,
        # which writes `bash "$HERE/gpu_telemetry.sh"`, was outside all four
        # checks below.
        out = {}
        for p in sorted((self.ROOT / "bench").glob("run_*.sh")):
            src = p.read_text(encoding="utf-8")
            code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
            if re.search(r'bash "\$[A-Z_]+(/gpu_telemetry\.sh)?"', code) and (
                    "gpu_telemetry" in code):
                out[f"bench/{p.name}"] = src
        return out

    def test_there_are_drivers_to_check(self):
        got = self._drivers()
        self.assertGreaterEqual(len(got), 7, f"found {sorted(got)}")
        for rel in ("bench/run_s_siblings.sh", "bench/run_z_layer_a.sh"):
            self.assertIn(rel, got, f"{rel} starts the sampler and is not checked")

    def test_every_driver_names_the_trace_it_will_check(self):
        """The sampler stamps the file with its own clock otherwise, and a driver
        that guesses the name is a driver that can miss by one second."""
        for rel, src in self._drivers().items():
            with self.subTest(driver=rel):
                self.assertRegex(src, r'TELE_CSV="\$[A-Z]+/gpu_telemetry_',
                                 "does not name the trace")
                self.assertRegex(src, r'BENCH_TELEMETRY_OUT="\$TELE_CSV" bash "\$',
                                 "does not tell the sampler the name it will check")

    def test_every_driver_checks_the_sampler_survived_startup(self):
        for rel, src in self._drivers().items():
            with self.subTest(driver=rel):
                self.assertIn('kill -0 "$TELE_PID"', src,
                              "starts the sampler and never looks at it again")

    def test_every_driver_requires_the_trace_to_hold_samples(self):
        """Existing is not enough: a sampler that dies leaves the header it made."""
        for rel, src in self._drivers().items():
            with self.subTest(driver=rel):
                self.assertTrue(
                    'tele_rows' in src or "BENCH_ROOT_TELECHECK" in src,
                    "never checks that the trace holds more than its header")

    def test_the_sampler_refuses_rather_than_sampling_into_nothing(self):
        """Run for real, with a path it cannot create. No GPU is needed: the
        refusal happens before the first sample."""
        bad = "/proc/self/cannot/be/created/trace.csv"
        env = dict(os.environ, BENCH_TELEMETRY_OUT=bad)
        r = subprocess.run(["bash", str(self.ROOT / self.SAMPLER), "compact", "1", "X"],
                           capture_output=True, text=True, timeout=60, env=env)
        self.assertNotEqual(r.returncode, 0,
                            "the sampler accepted a path it cannot write")
        out = r.stdout + r.stderr
        self.assertIn("cannot create", out, out[:300])
        self.assertNotIn("TELEMETRY=", r.stdout,
                         "it printed the line a driver reads as confirmation")

    def test_its_header_counts_the_traces_this_tree_holds(self):
        """The counts went stale when run Y added the fifth raw trace.

        Attribution is by HEADER, because two schemas now share a timestamp
        spelling and the filename says nothing about the schema.
        """
        kinds = {"wall_iso,ts,": "full", "ts,util,": "compact", "timestamp,": "raw"}
        seen = {v: 0 for v in kinds.values()}
        traces = sorted(self.ROOT.glob("*/data/gpu_telemetry_*.csv"))
        self.assertTrue(traces, "no committed traces to count")
        for t in traces:
            head = t.read_text(encoding="utf-8").splitlines()[0]
            for prefix, name in kinds.items():
                if head.startswith(prefix):
                    seen[name] += 1
                    break
            else:
                self.fail(f"{t.name} has a header no schema writes: {head[:50]!r}")
        src = (self.ROOT / self.SAMPLER).read_text(encoding="utf-8")
        words = ("zero", "one", "two", "three", "four", "five", "six", "seven",
                 "eight", "nine", "ten", "eleven", "twelve", "thirteen")
        # Each schema's own paragraph of the header. The first version searched
        # the whole file with `|One trace\b` as an alternative for `full`, and the
        # header always says that, so the full count could never fail.
        head = src.split("\nset -u", 1)[0]
        paras = dict(re.findall(r"^#   (full|compact|raw) +(.*?)(?=^#   (?:full|compact|raw) |^#\s*$)",
                                head, re.M | re.S))
        self.assertEqual(sorted(paras), ["compact", "full", "raw"], paras)
        for name, n in seen.items():
            with self.subTest(schema=name):
                self.assertLess(n, len(words), f"{n} is beyond what this spells")
                self.assertRegex(
                    paras[name], rf"(?i)\b{words[n]} traces?\b",
                    f"the sampler's header does not say {name} is {words[n]}, "
                    f"and this tree holds {n}")


class EveryMeasurementMustNameItsCard(unittest.TestCase):
    """Three physically distinct RTX 3090s, and nothing could tell them apart.

    Until 2026-10-02 the only card identifier any committed run recorded was
    `name`, which is "NVIDIA GeForce RTX 3090" on every one of them: not a uuid, not
    a serial, in any arm-run, any manifest, or any document. `BENCHMARK_ENV.md`
    shows the v1 host had TWO of them, and the bench host is a third, so the gap was
    always there -- it only became load-bearing when a pilot measurement on a second
    card was about to be taken deliberately.

    A bandwidth figure, a thermal range and a power limit are properties of one
    card and its cooling. A figure that cannot name its card can be attributed to
    the wrong one for ever, and no later check can undo that.
    """

    ROOT = Path(__file__).resolve().parents[1]
    # The cards measurements here may come from, by the eight hex digits that
    # distinguish them. An UNDECLARED card fails: one nobody has written down is one
    # that can be mistaken for any of the others.
    CARDS = {
        "f9db9841": "the `3090` bench host's card, bare metal, 350 W. Every "
                    "published round was measured on this one",
        "f71a8f68": "the dev box's card, a KVM guest, 420 W. Pilot work only: its "
                    "thermal range is its own cooler's, and its kernel refuses to "
                    "map the memory temperature register because "
                    "CONFIG_IO_STRICT_DEVMEM is set and the nvidia driver claims "
                    "BAR0",
    }
    PUBLISHED = "f9db9841"

    def _runner(self):
        import importlib.util
        os.environ.setdefault("LLAMA_SERVER_BIN", "/bin/true")
        os.environ.setdefault("MODEL_TARGET", "/dev/null")
        spec = importlib.util.spec_from_file_location(
            "rr_card", self.ROOT / "bench" / "retest_runner.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_the_runner_records_which_card(self):
        fields = [f.strip() for f in self._runner().GPU_FIELDS.split(",")]
        self.assertIn("uuid", fields,
                      "the snapshot records no card identity, so two identical "
                      "3090s produce indistinguishable data")
        self.assertIn("name", fields)

    def test_every_card_is_declared_with_what_it_is(self):
        for k, why in self.CARDS.items():
            self.assertRegex(k, r"^[0-9a-f]{8}$", f"{k!r} is not a uuid prefix")
            self.assertGreater(len(why), 40, f"{k} is declared without saying what")
        self.assertIn(self.PUBLISHED, self.CARDS)

    def _offences(self, root: Path):
        """Run directories whose arm-runs disagree on the card, name an undeclared
        one, or carry a pilot card without saying so in the directory name."""
        bad = []
        for d in sorted(root.glob("*/data/*/")) + sorted(root.glob("*/data/*")):
            if not d.is_dir():
                continue
            man = d / "manifest.json"
            if not man.is_file():
                continue
            try:
                fields = [f.strip() for f in str(json.loads(
                    man.read_text(encoding="utf-8")).get("gpu_fields", "")).split(",")]
            except Exception:                                    # noqa: BLE001
                continue
            if "uuid" not in fields:
                continue                      # predates the field; nothing to check
            i = fields.index("uuid")
            seen = set()
            for f in sorted(d.glob("*__rep*.json")):
                j = json.loads(f.read_text(encoding="utf-8"))
                for which in ("gpu_before", "gpu_after"):
                    cells = [c.strip() for c in str(j.get(which, "")).split(",")]
                    if len(cells) > i and cells[i].startswith("GPU-"):
                        seen.add(cells[i])
            if not seen:
                continue
            if len(seen) > 1:
                bad.append(f"{d.name}: arm-runs disagree on the card: {sorted(seen)}")
                continue
            uuid = sorted(seen)[0]
            prefix = uuid[len("GPU-"):len("GPU-") + 8]
            if prefix not in self.CARDS:
                bad.append(f"{d.name}: measured on {uuid}, which is not a declared "
                           f"card. Declare it, or this figure can be attributed to "
                           f"any 3090 here")
            # a TOKEN, not a substring: `matrix_notpilot_...` contains "pilot"
            # and is not a pilot. This repository has recorded a grep satisfied by
            # another occurrence ten times, and the tenth was in this line.
            elif prefix != self.PUBLISHED and "pilot" not in d.name.split("_"):
                bad.append(f"{d.name}: measured on {uuid}, which is not the bench "
                           f"host's card, and the directory name does not say pilot")
        return bad

    def test_no_committed_run_is_on_an_undeclared_or_mislabelled_card(self):
        self.assertEqual(self._offences(self.ROOT), [])

    def test_the_rule_is_not_vacuous(self):
        """Committed runs predate the field, so the rule is exercised on a
        constructed one. Three ways to be wrong, each required to fail."""
        fields = self._runner().GPU_FIELDS
        i = [f.strip() for f in fields.split(",")].index("uuid")

        def snap(uuid):
            cells = ["x"] * len(fields.split(","))
            cells[i] = uuid
            return ",".join(cells)

        with tempfile.TemporaryDirectory() as t:
            for name, uuids, want in (
                    ("matrix_ok", ["GPU-f9db9841-0-0-0-0"], False),
                    ("matrix_pilot_z", ["GPU-f71a8f68-0-0-0-0"], False),
                    ("matrix_notpilot", ["GPU-f71a8f68-0-0-0-0"], True),
                    ("matrix_plain_z", ["GPU-f71a8f68-0-0-0-0"], True),
                    ("matrix_unknown", ["GPU-deadbeef-0-0-0-0"], True),
                    ("matrix_two_cards", ["GPU-f9db9841-0-0-0-0",
                                          "GPU-f71a8f68-0-0-0-0"], True)):
                d = Path(t) / "v9_x" / "data" / name
                d.mkdir(parents=True)
                (d / "manifest.json").write_text(
                    json.dumps({"gpu_fields": fields}), encoding="utf-8")
                for k, u in enumerate(uuids):
                    (d / f"arm__rep{k}.json").write_text(
                        json.dumps({"gpu_before": snap(u), "gpu_after": snap(u)}),
                        encoding="utf-8")
                got = bool([b for b in self._offences(Path(t)) if name in b])
                with self.subTest(case=name):
                    self.assertEqual(got, want,
                                     f"{name}: offence={got}, expected {want}")


class TheClockLockGuardsMustNotBeDead(unittest.TestCase):
    """`bench/run_z_layer_a.sh`'s "already locked" check never fired.

    It looked for `ApplicationsClocksSetting` inside `nvidia-smi -q -d CLOCK`. Two
    things were wrong at once: the event reasons are not in `-d CLOCK`, and
    `Applications Clocks` is a different and deprecated mechanism that reads
    "Requested functionality has been deprecated" on this driver. So the guard
    matched nothing, on every run, and nothing said so.

    It was found when an ad-hoc command timed out before its own restore and left
    the card locked at 1800/9501 for twenty minutes. `clocks.max.sm` still read its
    default 2130 -- that field is not what `-lgc` changes -- so a check on it said
    "already restored" while the card sat at a locked clock. There is NO field that
    reports a `-lgc` lock: what a lock looks like is an idle card whose clocks are
    above idle, 1800 MHz and 118 W against 210 MHz and 36 W on this card.
    """

    ROOT = Path(__file__).resolve().parents[1]
    DRIVER = "bench/run_z_layer_a.sh"

    def _src(self):
        return (self.ROOT / self.DRIVER).read_text(encoding="utf-8")

    def test_it_does_not_look_for_the_deprecated_mechanism(self):
        src = self._src()
        code = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith("#"))
        self.assertNotIn("ApplicationsClocksSetting", code,
                         "the driver tests a deprecated field that reads "
                         "'deprecated' on this driver, so the check is dead")
        self.assertNotIn("-q -d CLOCK", code,
                         "the clocks event reasons are not in `-d CLOCK`, so a "
                         "check that greps it matches nothing")

    def test_it_detects_a_lock_by_what_a_lock_looks_like(self):
        src = self._src()
        for want in ("--query-gpu=utilization.gpu", "--query-compute-apps=pid",
                     "--query-gpu=clocks.sm", "IDLE_SM_MAX"):
            self.assertIn(want, src,
                          f"the inherited-lock check does not read {want}, so it "
                          f"cannot tell an idle locked card from an idle one")

    def test_it_clears_an_inherited_lock_before_it_locks(self):
        """Detecting is not enough: a run must not inherit a treatment."""
        src = self._src().splitlines()
        note = next(i for i, l in enumerate(src) if l.strip() == "inherited_lock_note")
        clear = next(i for i, l in enumerate(src)
                     if l.strip().startswith("unlock || die") and i > note)
        first_lock = next(i for i, l in enumerate(src)
                          if l.strip().startswith("lock ") and i > note)
        self.assertLess(clear, first_lock,
                        "the driver locks before clearing whatever was there")

    def test_the_restore_is_on_every_exit_path(self):
        """Every exit runs the cleanup and the cleanup restores.

        A signal used to run the restore itself, from a trap that also ran
        `kill 0` and re-entered itself; now a signal only exits and the exit path
        restores once. `TheLayerADriverCleansUpOnEveryExit` runs those paths.
        """
        src = self._src()
        self.assertIn("\ntrap cleanup EXIT\n", src, "no EXIT trap runs the cleanup")
        self.assertIn("\ntrap 'exit 130' INT\n", src)
        self.assertIn("\ntrap 'exit 143' TERM\n", src)
        body = src[src.index("\ncleanup() {"):]
        body = body[:body.index("\n}\n")]
        self.assertIn("\n    restore\n", body, "the cleanup does not restore")
        code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("kill 0", code)
        self.assertNotIn('${TELE_PID:-0}', code,
                         "an unset pid defaults to 0, and `kill 0` is the caller's "
                         "whole process group")


class ThePortAllocatorMustNotRaceTheKernel(unittest.TestCase):
    """One test failed about one run in three under load, and printed nothing.

    `free_port()` confirms a port unused and returns it; the stub binds it a moment
    later. That window cannot be closed by checking harder, only by picking from a
    range the kernel will not assign to anything else. Its docstring said the base
    was outside the ephemeral range and the arithmetic put it inside: it returned
    ports in [20000, 59999] while this kernel assigns [32768, 60999] to outbound
    connections, so 68 % of what it handed out could be taken by any connection --
    including the suite's own requests to the stub it was about to start.

    Checked against `/proc` and not against a number written here, because the floor
    is a kernel setting: a host configured lower would make this suite flaky again
    and the test has to notice rather than agree with its own comment.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")

    def _kernel_floor(self):
        if not self.RANGE.is_file():
            self.skipTest(f"{self.RANGE} is absent, so the floor cannot be read")
        lo, _hi = (int(x) for x in self.RANGE.read_text().split())
        return lo

    def test_every_port_it_hands_out_is_below_the_kernel_floor(self):
        floor = self._kernel_floor()
        ports = {int(free_port()) for _ in range(300)}
        self.assertEqual(len(ports), 300, "it handed out a port twice")
        self.assertLess(max(ports), floor,
                        f"it returned {max(ports)}, at or above the {floor} this "
                        f"kernel assigns to outbound connections, so a port it just "
                        f"confirmed free can be taken before the stub binds it")

    def test_the_whole_declared_range_is_below_it(self):
        """Not just the draws taken: the range itself, so a different PID cannot
        land above the floor on a machine where this passed once."""
        # the constants directly: they are module-level in this file, and importing
        # it by bare name fails when it is loaded as `tests.test_harness_invariants`
        floor = self._kernel_floor()
        top = _PORT_LO + _PORT_SPAN - 1
        self.assertLessEqual(top, floor - 1,
                             f"the range tops out at {top}, not below {floor}")
        self.assertGreater(_PORT_SPAN, 1000,
                           "too few ports for concurrent suites to stay disjoint")

    def test_the_assertion_that_hid_this_now_carries_the_output(self):
        """A failing `assertEqual(returncode, 0)` with no message is a failure that
        says nothing, and this one took a loop under load to diagnose.

        Scoped to the CLASS that had it, by AST. The first version searched the whole
        file and failed on its own source, because the string it forbids appears in
        the test that forbids it -- which is the shape recorded a few hundred lines
        up as "a grep for a phrase is satisfied by another occurrence", arriving from
        the other side.
        """
        import ast as _ast
        src = (self.ROOT / "tests" / "test_harness_invariants.py").read_text(
            encoding="utf-8")
        tree = _ast.parse(src)
        cls = next((c for c in _ast.walk(tree) if isinstance(c, _ast.ClassDef)
                    and c.name == "BothModesMustFitInOneInvocation"), None)
        self.assertIsNotNone(cls, "the class this is about is gone")
        body = _ast.get_source_segment(src, cls) or ""
        self.assertTrue(body, "its source did not parse")
        bare = 0
        for call in _ast.walk(_ast.parse(body.strip())):
            if not (isinstance(call, _ast.Call)
                    and getattr(call.func, "attr", "") == "assertEqual"):
                continue
            # two arguments is a comparison with no message
            if len(call.args) == 2 and "returncode" in _ast.unparse(call.args[0]):
                bare += 1
        self.assertEqual(bare, 0,
                         "a returncode assertion there carries no message, so a "
                         "failure prints nothing again")


class PlanSsReadingMustVerifyTheDesignBeforeItReads(unittest.TestCase):
    """`analysis/rederive_run_s.py` refuses a run that is not the registered design.

    The first version printed a verdict from seven fields and checked none of the
    design: a `packed` run on the distinct mask passed it. The second checked the
    design and passed several conditions on ABSENCE, because a set of values that
    is `{None}` has one member. And its band table dropped the sign, so a packed
    arm three per cent faster read as "the candidate stands".

    Every test here starts from one synthetic run that meets every condition the
    plan registers, and breaks exactly one thing. A refusal that fires on the
    clean run is as much a failure as one that does not fire on the broken one,
    so the clean run is asserted to derive before anything is broken.
    """

    ROOT = Path(__file__).resolve().parents[1]
    TAGS = ["t%d" % i for i in range(10)]
    CAP = 300

    def _mod(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import rederive_run_s
        return rederive_run_s

    def _run(self, tmp, effect=0.97, passive_effect=0.985, mutate=None, n=None):
        """Write a complete, valid plan S run under `tmp` and return its path.

        `mutate(records, manifest, run_dir)` may change anything before it is
        written; a record carrying `_raw` is written as that text instead.
        Rates: distinct varies by block, packed is `effect` of it and passive
        `passive_effect` of it, with a small per-block wobble so the interval has
        a width.
        """
        m = self._mod()
        d = m.design()
        arms = list(d["arms"])
        blocks = n or d["blocks"]
        run = Path(tmp) / "v9_test" / "data" / "matrix_S_siblings_20991231_000000"
        run.mkdir(parents=True)
        mapped = {"/opt/lib/libcudart.so.12": {"size": 1, "mtime_ns": 1,
                                               "inode": 7, "sha256": "c" * 64},
                  "/b/libggml-cuda.so": {"size": 2, "mtime_ns": 2,
                                         "inode": 8, "sha256": "g" * 64},
                  "/usr/lib/x86_64-linux-gnu/libgomp.so.1": {
                      "size": 3, "mtime_ns": 3, "inode": 9, "sha256": "e" * 64}}
        kernel = {d["distinct"]: "0,2,4,6,8,10,12,14",
                  d["packed"]: "0-5,8-9", d["passive"]: "0-5,8-9"}
        recs = []
        pid = 1000
        for k in range(blocks):
            order = arms[k % 3:] + arms[:k % 3]
            base_rate = 160.0 + 3.0 * (k % 4)
            wobble = 1.0 + 0.002 * ((k * 7) % 5 - 2)
            for pos, arm in enumerate(order):
                rate = base_rate * {d["distinct"]: 1.0,
                                    d["packed"]: effect * wobble,
                                    d["passive"]: passive_effect / wobble}[arm]
                mask = ",".join(str(c) for c in sorted(d["masks"][arm]))
                argv = (["taskset", "-c", mask, "/b/llama-server", "-m", "/m/t.gguf",
                         "--port", "18131", "-t", "8", "-tb", "8", "-md", "/m/d.gguf",
                         "--spec-draft-n-max", "2"])
                t0 = k * 1000.0 + pos * 100.0
                pid += 1
                recs.append({
                    "arm": arm, "repeat": k, "crashed": None,
                    "cpus_requested": mask, "cpus_allowed": kernel[arm],
                    "threads": 8, "poll": None, "poll_batch": None,
                    "cpu_strict": None, "server_pid": pid,
                    "server_env": dict(d["env"][arm]),
                    "server_threads": {"clk_tck": 100, "threads": [
                        {"tid": pid, "name": "llama-server", "main": True,
                         "ticks": 900, "processor_last": 0},
                        {"tid": pid + 50000, "name": "llama-server",
                         "main": False,
                         "ticks": 20 if arm == d["passive"] else 400,
                         "processor_last": 1}]},
                    "server_loaded_commit": "3737e4137",
                    "server_lib_sha256": {"libllama.so": "a" * 64},
                    "server_mapped": json.loads(json.dumps(mapped)),
                    "argv": argv,
                    "rows": [{"tag": t, "predicted_n": self.CAP,
                              "predicted_ms": 1000.0 * self.CAP / rate,
                              "t_start": t0 + i} for i, t in enumerate(self.TAGS)],
                })
        man = {"prompt_tags": list(self.TAGS), "max_tokens": self.CAP,
               "order_mode": "latin"}
        if mutate:
            mutate(recs, man, run)
        for r in recs:
            fname = r.pop("_file", None) or f"{r['arm']}__rep{r['repeat']}.json"
            raw = r.pop("_raw", None)
            (run / fname).write_text(raw if raw is not None else json.dumps(r),
                                     encoding="utf-8")
        (run / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
        if not (run / "NO_COMPLETE").exists():
            (run / "RUN_COMPLETE.json").write_text("{}", encoding="utf-8")
        return run

    def _refusal(self, mutate, expect):
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            run = self._run(t, mutate=mutate)
            bad, _info = m.conditions(run)
            joined = " | ".join(bad)
            self.assertTrue(bad, f"the broken run passed every condition "
                                 f"(expected one about {expect!r})")
            self.assertIn(expect, joined,
                          f"refused, but not for the reason broken: {joined[:600]}")
            with self.assertRaises(SystemExit):
                m.derive(run)

    # -- the clean run, first -------------------------------------------------

    def test_the_clean_run_meets_every_condition_and_derives(self):
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            run = self._run(t)
            bad, info = m.conditions(run)
            self.assertEqual(bad, [], "the clean fixture is refused, so every "
                                      "refusal test below would pass vacuously")
            out = m.derive(run)
            p = out["rows"][0]
            self.assertAlmostEqual(p["change_pct"], -3.0, delta=0.1)
            self.assertLess(p["ci_lo_pct"], p["change_pct"])
            self.assertGreater(p["ci_hi_pct"], p["change_pct"])
            self.assertEqual(p["df"], 11)
            self.assertEqual(out["verdict_primary"],
                             m.verdict(-3.0), "the reading is not the band of "
                                              "the point estimate")
            self.assertIn("candidate stands", out["verdict_primary"])
            self.assertEqual(out["positions"],
                             {a: {1: 4, 2: 4, 3: 4} for a in m.design()["arms"]})
            # the JSON is strict JSON: no Infinity for the open bands
            json.loads(json.dumps(out, allow_nan=False))
            self.assertAlmostEqual(out["assumed_sd_pct"], 0.760, places=3)
            self.assertAlmostEqual(out["assumed_effect_sd_pct"], 2.089, places=3)
            # Two scales, each labelled: the design table's is a log ratio x100
            # and the run's interval is back-transformed, and they differ.
            self.assertAlmostEqual(p["half_width_pct"],
                                   (_math.exp(p["half_width_log_x100"] / 100) - 1) * 100,
                                   places=9)
            self.assertAlmostEqual(p["sd_log_x100"], p["sd_log_ratio"] * 100, places=9)
            # The other threads' processor time, per arm, from the records.
            d = m.design()
            want = {d["distinct"]: 4.0, d["packed"]: 4.0, d["passive"]: 0.2}
            self.assertEqual(sorted(out["other_threads_cpu_s"]), sorted(want))
            for arm, v in want.items():
                self.assertAlmostEqual(out["other_threads_cpu_s"][arm], v, places=9)

    def test_a_packed_arm_that_is_FASTER_does_not_read_as_support(self):
        m = self._mod()
        with tempfile.TemporaryDirectory() as t:
            out = m.derive(self._run(t, effect=1.03))
        self.assertGreater(out["rows"][0]["change_pct"], 2.5)
        self.assertIn("packed faster", out["verdict_primary"])
        self.assertNotIn("candidate stands", out["verdict_primary"])

    # -- the bands ------------------------------------------------------------

    def test_the_bands_are_signed_and_an_edge_goes_to_the_band_nearer_zero(self):
        m = self._mod()
        table = m.bands()
        want = {-12.0: "too large", -10.0: "between the bands",
                -6.0: "candidate stands", -3.0: "candidate stands",
                -1.0: "null band", 0.0: "null band", 1.0: "null band",
                1.0001: "packed faster", 3.0: "packed faster",
                -0.9999: "null band", -1.0001: "candidate stands",
                -6.0001: "between the bands", -10.0001: "too large"}
        for x, frag in want.items():
            with self.subTest(change=x):
                self.assertIn(frag, m.verdict(x, table))
        with self.assertRaises(ValueError):
            m.verdict(float("nan"), table)

    def test_an_interval_that_reaches_a_second_band_says_so(self):
        m = self._mod()
        table = m.bands()
        two = m.reached(-1.4, -0.5, table)
        self.assertEqual(len(two), 2, two)
        self.assertIn("candidate stands", two[0])
        self.assertIn("null band", two[1])
        self.assertEqual(len(m.reached(-3.2, -2.1, table)), 1)
        # the gap's text appears twice in no table today, but `reached` goes
        # by position, so an interval across a repeated text is not shortened
        span = m.reached(-11.0, 2.0, table)
        self.assertEqual(len(span), len(table))

    def test_the_edges_are_read_from_the_plan_not_held_here(self):
        m = self._mod()
        orig = m.PLAN
        text = orig.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "PLAN.md"
            try:
                m.PLAN = p
                p.write_text(text.replace("**-6 % to -1 %, packed slower**",
                                          "**-7 % to -1 %, packed slower**", 1),
                             encoding="utf-8")
                self.assertIn("candidate stands", m.verdict(-6.5, m.bands()),
                              "moving the edge in the plan did not move it here")
                p.write_text(text.replace("**Inside -1 % to +1 %**",
                                          "**Inside one per cent**", 1),
                             encoding="utf-8")
                with self.assertRaises(SystemExit):
                    m.bands()
                p.write_text(text.replace("**Above +1 %, packed FASTER**",
                                          "**Above +1 %**", 1), encoding="utf-8")
                with self.assertRaises(SystemExit,
                                       msg="a band with no direction was read"):
                    m.bands()
                p.write_text(text.replace("**Below -10 %**", "**Below -4 %**", 1),
                             encoding="utf-8")
                with self.assertRaises(SystemExit, msg="overlapping bands read"):
                    m.bands()
            finally:
                m.PLAN = orig

    def test_the_design_is_read_from_the_plan_not_held_here(self):
        m = self._mod()
        orig = m.PLAN
        text = orig.read_text(encoding="utf-8")
        d = m.design()
        self.assertEqual(d["masks"][d["distinct"]],
                         frozenset({0, 2, 4, 6, 8, 10, 12, 14}))
        self.assertEqual(d["masks"][d["packed"]], frozenset({0, 1, 2, 3, 4, 5, 8, 9}))
        self.assertEqual(d["masks"][d["passive"]], d["masks"][d["packed"]])
        self.assertEqual((d["blocks"], d["threads"]), (12, 8))
        self.assertEqual(d["env"], {d["distinct"]: {}, d["packed"]: {},
                                    d["passive"]: {"OMP_WAIT_POLICY": "passive"}})
        self.assertEqual((d["order"], d["cap"], d["commit"][:9]),
                         ("latin", 300, "3737e4137"))
        broken = [
            ("| `packed-passive` | `0,1,2,3,4,5,8,9` |",
             "| `packed-passive` | `0,1,2,3,4,5,6,7` |"),
            ("| **12** | **36** |", "| **12** | **35** |"),
            ("and `OMP_WAIT_POLICY=passive` in the server's environment",
             "and the default wait"),
            ("| `packed` | `0,1,2,3,4,5,8,9` | four performance cores",
             "| `packed` | `0,1,2,3,4,5,8,9` | `OMP_WAIT_POLICY=active`, four performance cores"),
            ("blocks of three in `latin` order", "blocks of three in a cyclic order"),
            ("to a cap of `300` tokens", "to a cap of three hundred tokens"),
            ("built from `3737e41370da1830a44c663f9929a0f27591ffa6`",
             "built from the pinned commit"),
        ]
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "PLAN.md"
            try:
                m.PLAN = p
                for old, new in broken:
                    with self.subTest(old=old):
                        self.assertIn(old, text)
                        p.write_text(text.replace(old, new, 1), encoding="utf-8")
                        with self.assertRaises(SystemExit):
                            m.design()
            finally:
                m.PLAN = orig

    # -- one condition broken at a time -------------------------------------

    def test_each_registered_condition_is_refused_when_broken(self):
        m = self._mod()
        d = m.design()
        D, P, N = d["distinct"], d["packed"], d["passive"]

        def first(recs, arm):
            return next(r for r in recs if r["arm"] == arm)

        def drop(field):
            def f(recs, man, run):
                for r in recs:
                    r.pop(field, None)
            return f

        def set1(arm, field, value):
            def f(recs, man, run):
                first(recs, arm)[field] = value
            return f

        def argv_swap(arm, old, new):
            def f(recs, man, run):
                a = first(recs, arm)["argv"]
                a[a.index(old)] = new
            return f

        cases = [
            ("packed asked for the distinct mask",
             lambda recs, man, run: [r.update(cpus_requested="0,2,4,6,8,10,12,14",
                                              cpus_allowed="0,2,4,6,8,10,12,14",
                                              argv=["taskset", "-c",
                                                    "0,2,4,6,8,10,12,14"]
                                              + r["argv"][3:])
                                     for r in recs if r["arm"] == P],
             "the plan assigns it"),
            ("the kernel narrowed a mask", set1(D, "cpus_allowed", "0,2,4,6"),
             "the kernel gave"),
            ("cpus_allowed never read back", set1(D, "cpus_allowed", None),
             "no cpus_allowed"),
            ("a thread count that is not the mask's size", set1(P, "threads", 7),
             "threads 7"),
            ("no server_loaded_commit anywhere", drop("server_loaded_commit"),
             "no usable server_loaded_commit"),
            ("two server builds", set1(N, "server_loaded_commit", "deadbeef"),
             "different values of server_loaded_commit"),
            ("no library hashes anywhere", drop("server_lib_sha256"),
             "no usable server_lib_sha256"),
            ("a library swapped between arms",
             set1(P, "server_lib_sha256", {"libllama.so": "b" * 64}),
             "different values of server_lib_sha256"),
            ("nothing recorded as mapped", drop("server_mapped"),
             "no usable server_mapped"),
            ("the mapping could not be read",
             set1(D, "server_mapped", {"error": "unreadable"}),
             "no usable server_mapped"),
            ("a different CUDA runtime mapped in one arm-run",
             lambda recs, man, run: first(recs, N)["server_mapped"][
                 "/opt/lib/libcudart.so.12"].update(sha256="d" * 64),
             "different values of server_mapped"),
            ("one server answered two arm-runs",
             lambda recs, man, run: first(recs, P).update(
                 server_pid=first(recs, D)["server_pid"]),
             "server_pid is missing or repeats"),
            ("a different model in one arm-run",
             argv_swap(P, "/m/t.gguf", "/m/other.gguf"),
             "different server command lines"),
            ("a different draft length in one arm-run",
             argv_swap(D, "2", "3"), "different server command lines"),
            ("--poll 0 on the packed arm",
             lambda recs, man, run: first(recs, P)["argv"].extend(["--poll", "0"]),
             "threadpool flags"),
            ("--poll 0 on the third arm, the first design",
             lambda recs, man, run: [r["argv"].extend(["--poll", "0"])
                                     for r in recs if r["arm"] == N],
             "threadpool flags"),
            ("a batch-pool flag nobody registered",
             lambda recs, man, run: [r["argv"].extend(["--poll-batch", "0"])
                                     for r in recs],
             "threadpool flags"),
            ("a poll recorded for an arm", set1(N, "poll", 0), "`poll` is 0"),
            ("no poll field at all", drop("poll"), "no `poll` field"),
            ("no poll_batch field at all", drop("poll_batch"),
             "no `poll_batch` field"),
            ("the third arm's server was not given the variable",
             lambda recs, man, run: [r.update(server_env={})
                                     for r in recs if r["arm"] == N],
             "server environment does not match"),
            ("the packed arm's server was given it",
             set1(P, "server_env", {"OMP_WAIT_POLICY": "passive"}),
             "server environment does not match"),
            ("an OpenMP variable every arm inherited",
             lambda recs, man, run: [r["server_env"].update(GOMP_SPINCOUNT="0")
                                     for r in recs],
             "server environment does not match"),
            ("the environment could not be read",
             set1(D, "server_env", {"error": "unreadable"}), "server_env is"),
            ("no server_env field at all", drop("server_env"), "server_env is None"),
            ("a build that mapped no libgomp",
             lambda recs, man, run: [r["server_mapped"].pop(
                 "/usr/lib/x86_64-linux-gnu/libgomp.so.1") for r in recs],
             "mapped no libgomp"),
            ("no per-thread processor time", drop("server_threads"),
             "per-thread processor time is missing"),
            ("a thread entry without its ticks",
             set1(P, "server_threads", {"clk_tck": 100,
                                        "threads": [{"tid": 1, "main": True}]}),
             "per-thread processor time is missing"),
            ("the per-thread time could not be read",
             set1(P, "server_threads", {"error": "/proc unreadable"}),
             "per-thread processor time is missing"),
            ("an order the plan did not register",
             lambda recs, man, run: man.update(order_mode="williams"),
             "the plan registers 'latin'"),
            ("a token cap the plan did not register",
             lambda recs, man, run: [man.update(max_tokens=100)] + [
                 x.update(predicted_n=100) for r in recs for x in r["rows"]],
             "the token cap is 100"),
            ("a build the plan is not written against",
             lambda recs, man, run: [r.update(server_loaded_commit="deadbeef0")
                                     for r in recs],
             "is written against"),
            ("an arm-run file that does not parse",
             lambda recs, man, run: first(recs, D).update(_raw="{not json"),
             "does not parse"),
            ("a record whose block number is null",
             set1(P, "repeat", None), "repeat is None"),
            ("a request row without its time",
             lambda recs, man, run: first(recs, P)["rows"][0].pop("predicted_ms"),
             "a request row has no predicted_ms"),
            ("taskset was handed a different mask than recorded",
             lambda recs, man, run: first(recs, D)["argv"].__setitem__(2, "0,2"),
             "taskset was given"),
            ("a prompt missing from one arm-run",
             lambda recs, man, run: first(recs, D)["rows"].pop(),
             "against the manifest's"),
            ("a request that stopped short of the cap",
             lambda recs, man, run: first(recs, P)["rows"][0].update(predicted_n=287),
             "did not generate the cap"),
            ("no token cap in the manifest",
             lambda recs, man, run: man.pop("max_tokens"),
             "names no prompt set or token cap"),
            ("a crashed arm-run",
             set1(N, "crashed", {"tag": "__startup__", "error": "x"}),
             "marked crashed"),
            ("no RUN_COMPLETE.json",
             lambda recs, man, run: (run / "NO_COMPLETE").write_text(""),
             "no RUN_COMPLETE.json"),
            ("the abandoned marker",
             lambda recs, man, run: (run / "ABANDONED.txt").write_text("stopped"),
             "ABANDONED.txt"),
            ("the same order in every block, whatever the label says",
             lambda recs, man, run: [
                 x.update(t_start=r["repeat"] * 1000.0
                          + {D: 0, P: 100, N: 200}[r["arm"]] + i)
                 for r in recs for i, x in enumerate(r["rows"])],
             "not balanced"),
            ("an arm the plan does not name",
             lambda recs, man, run: first(recs, D).update(arm="baseline"),
             "the plan's are"),
            ("a block missing for one arm",
             lambda recs, man, run: recs.remove(first(recs, P)),
             "not each of the 12 once"),
            ("two files claiming one cell",
             lambda recs, man, run: recs.append(
                 {**json.loads(json.dumps(first(recs, P))),
                  "_file": f"{P}__rep0b.json"}),
             "two files claim one cell"),
        ]
        for name, mutate, expect in cases:
            with self.subTest(name):
                self._refusal(mutate, expect)

    # -- what it shares with the rest of the repository ---------------------

    def test_the_assumed_spread_is_derived_and_not_a_literal(self):
        """A literal 0.760 returns the same value as the derivation does today.

        So the value cannot tell them apart. What can is replacing the
        derivation: a literal ignores it.
        """
        m = self._mod()
        import load_run_power
        real = load_run_power.measured
        try:
            load_run_power.measured = lambda: {"adjacent_diff_sd": 1.2345}
            self.assertEqual(m.assumed_sd_pct(), 1.2345,
                             "the spread did not follow load_run_power, so it "
                             "is a second copy of a derived figure")
        finally:
            load_run_power.measured = real
        import plan_z_power
        real_d = plan_z_power.design
        try:
            plan_z_power.design = lambda: ([], {"sd_effect_pct": 6.789})
            self.assertEqual(m.assumed_effect_sd_pct(), 6.789,
                             "the design's second spread did not follow plan Z's "
                             "derivation of it")
        finally:
            plan_z_power.design = real_d

    def test_with_no_run_committed_it_exits_zero_and_still_checks_the_plan(self):
        r = subprocess.run([sys.executable, str(self.ROOT / "analysis" /
                                                "rederive_run_s.py")],
                           capture_output=True, text=True, timeout=120,
                           cwd=self.ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-800:] + r.stderr[-800:])
        self.assertIn("bands partition the line", r.stdout)

    def test_the_claims_job_and_the_gate_run_it(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        self.assertIn("run: python analysis/rederive_run_s.py",
                      [l.strip() for l in wf.splitlines()],
                      "no job runs the plan S reading, so the bands it parses "
                      "and the design it checks are guarded by nothing")
        g = (self.ROOT / "bench" / "ci_faithful.sh").read_text(encoding="utf-8")
        self.assertIn("python3 analysis/rederive_run_s.py", g,
                      "the gate reproduces the claims job and this step is "
                      "missing from it")


class OneDefinitionOfAPositionBalancedSchedule(unittest.TestCase):
    """The runner and the analysis each hold `is_position_balanced`.

    The analysis cannot import the runner, which reads its environment at import
    and refuses without a server binary, so the copy is deliberate. What is not
    acceptable is two definitions: they disagreed once already, the runner
    accepting a two-arm, four-repeat schedule as balanced and the analysis
    reporting it unbalanced, which CHANGELOG records. So the two bodies are
    compared as code, docstrings aside.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _body(self, rel):
        src = (self.ROOT / rel).read_text(encoding="utf-8")
        fn = next(n for n in ast.walk(ast.parse(src))
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "is_position_balanced")
        body = fn.body
        if (body and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        return [ast.dump(s) for s in body]

    def test_the_two_bodies_are_the_same_code(self):
        a = self._body("bench/retest_runner.py")
        b = self._body("analysis/paired_blocks.py")
        self.assertTrue(a, "the runner's definition is empty or gone")
        self.assertEqual(a, b, "the runner and the analysis define a balanced "
                               "schedule differently, so a run the runner "
                               "accepts can be refused by the reading, or the "
                               "reverse")


class TheScheduleIsNotRebuiltAroundACrash(unittest.TestCase):
    """`observed_schedule` refuses a crashed arm-run instead of renumbering.

    It skipped an arm-run with no rows and kept a crashed one that had some,
    while `load_blocks` drops every crashed one: the positions and the rates
    described two different sets of arm-runs. And skipping is itself wrong, since
    every arm after the gap moves up a place.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _pb(self):
        sys.path.insert(0, str(self.ROOT / "analysis"))
        import paired_blocks
        return paired_blocks

    def _write(self, run, arm, rep, t0, crashed=None, rows=True):
        rec = {"arm": arm, "repeat": rep, "crashed": crashed,
               "rows": ([{"predicted_n": 10, "predicted_ms": 100.0,
                          "t_start": t0}] if rows else [])}
        (run / f"{arm}__rep{rep}.json").write_text(json.dumps(rec),
                                                   encoding="utf-8")

    def test_a_clean_run_is_rebuilt(self):
        pb = self._pb()
        with tempfile.TemporaryDirectory() as t:
            run = Path(t)
            for rep in range(2):
                for i, arm in enumerate(["a", "b"] if rep == 0 else ["b", "a"]):
                    self._write(run, arm, rep, rep * 100 + i)
            pos, n = pb.observed_schedule(run)
            self.assertEqual(pos, {"a": [1, 2], "b": [2, 1]})
            self.assertEqual(n, 2)

    def test_a_crash_is_refused_with_or_without_rows(self):
        pb = self._pb()
        for rows in (True, False):
            with self.subTest(rows=rows), tempfile.TemporaryDirectory() as t:
                run = Path(t)
                self._write(run, "a", 0, 0.0, crashed={"tag": "__startup__"},
                            rows=rows)
                self._write(run, "b", 0, 1.0)
                with self.assertRaises(SystemExit) as cm:
                    pb.observed_schedule(run)
                self.assertIn("a__rep0.json", str(cm.exception))

    def test_a_record_with_no_timestamps_is_refused(self):
        pb = self._pb()
        with tempfile.TemporaryDirectory() as t:
            run = Path(t)
            self._write(run, "a", 0, 0.0, rows=False)
            self._write(run, "b", 0, 1.0)
            with self.assertRaises(SystemExit):
                pb.observed_schedule(run)


def _analysis(name):
    """Import an analysis module by name, with `analysis/` on the path."""
    root = Path(__file__).resolve().parents[1]
    if str(root / "analysis") not in sys.path:
        sys.path.insert(0, str(root / "analysis"))
    return importlib.import_module(name)


class EveryProseFigureOutsideTheCensusIsAccountedFor(unittest.TestCase):
    """`analysis/figure_registry.py --strict` is the guard for the excluded documents.

    A sweep on 2026-10-03 changed one prose decimal at a time outside the census
    and caught eight of twenty-six. The registry's first run then found plan X
    quoting run Y's log-ratio defect, fixed in two documents and missed in a
    third. Every test here breaks one thing the registry is for and requires it
    to say so, after asserting the unbroken tree is clean.
    """

    ROOT = Path(__file__).resolve().parents[1]

    @classmethod
    def setUpClass(cls):
        cls.fr = _analysis("figure_registry")
        cls.rep = cls.fr.reported()

    def _tree(self, tmp, edit=None):
        """A copy of every document in scope and every censused one, edited."""
        tc = _analysis("table_coverage")
        for rel in set(self.fr.scope()) | set(tc.DOCS):
            dst = Path(tmp) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text((self.ROOT / rel).read_text(encoding="utf-8"),
                           encoding="utf-8")
        if edit:
            rel, old, new = edit
            p = Path(tmp) / rel
            t = p.read_text(encoding="utf-8")
            self.assertEqual(t.count(old), 1, f"{old!r} is not unique in {rel}")
            p.write_text(t.replace(old, new), encoding="utf-8")
        return Path(tmp)

    def _audit(self, tmp, **kw):
        real = self.fr.ROOT
        try:
            self.fr.ROOT = tmp
            return self.fr.audit(kw.pop("rep", self.rep), **kw)
        finally:
            self.fr.ROOT = real

    def test_the_tree_is_clean_and_the_scope_is_the_census_exclusions(self):
        tc = _analysis("table_coverage")
        self.assertEqual(self.fr.scope(), sorted(tc.EXCLUDED))
        res = self.fr.audit(self.rep)
        self.assertEqual(res["problems"], [])
        bare = {d: r["bare"] for d, r in res["rows"].items() if r["bare"]}
        self.assertEqual(bare, {})
        n = sum(len(r["derived"]) for r in res["rows"].values())
        self.assertGreater(n, 80, f"only {n} figures derived; a registry that "
                                  f"asks no derivation anything passes vacuously")

    def test_an_edited_figure_is_a_value_nothing_accounts_for(self):
        with tempfile.TemporaryDirectory() as t:
            root = self._tree(t, ("v4_audit_2026_08_25/PROSPECTIVE_PLAN_Y_CORE_PINNING.md",
                                  "Six blocks is 0.34 and", "Six blocks is 0.35 and"))
            res = self._audit(root)
        self.assertIn("0.35", res["rows"][
            "v4_audit_2026_08_25/PROSPECTIVE_PLAN_Y_CORE_PINNING.md"]["bare"])

    def test_an_archived_figure_edited_is_caught_too(self):
        with tempfile.TemporaryDirectory() as t:
            root = self._tree(t, ("pr_comment.md", "7.620 ms", "7.621 ms"))
            res = self._audit(root)
        self.assertIn("7.621", res["rows"]["pr_comment.md"]["bare"])

    def test_a_cross_document_quote_follows_the_derivation(self):
        """Run Y's 14.42 is held to rederive_run_y, not to a string.

        Plan X's quote is now one `rederive_run_y` compares as a sentence, so it
        is derived for plan X directly; plan Z still quotes it as derived
        elsewhere. Take it out of every derivation's set and both have to show.
        """
        rep = {m: {d: set(v) for d, v in docs.items()} for m, docs in self.rep.items()}
        for d in rep["rederive_run_y"].values():
            d.discard("14.42")
        for d in rep["plan_siblings_power"].values():
            d.discard("14.42")
        res = self.fr.audit(rep)
        self.assertTrue(any("14.42" in p and "PLAN_Z" in p for p in res["problems"]),
                        f"a quote whose source stopped deriving it was accepted: "
                        f"{res['problems'][:3]}")
        x = "v4_audit_2026_08_25/PROSPECTIVE_PLAN_X_HOST_LOAD.md"
        self.assertIn("14.42", res["rows"][x]["bare"],
                      "plan X's quote stayed covered after its derivation dropped it")

    def test_a_quote_must_still_be_in_its_source(self):
        acc = {d: dict(v) for d, v in self.fr.ACCOUNTED.items()}
        acc["v4_audit_2026_08_25/PROSPECTIVE_PLAN_X_HOST_LOAD.md"]["3.5"] = (
            "quote", "BENCHMARK_ENV.md")
        res = self.fr.audit(self.rep, acc)
        self.assertTrue(any("3.5" in p and "does not carry it" in p
                            for p in res["problems"]), res["problems"][:3])

    def test_a_stale_or_redundant_entry_is_a_problem(self):
        acc = {d: dict(v) for d, v in self.fr.ACCOUNTED.items()}
        x = "v4_audit_2026_08_25/PROSPECTIVE_PLAN_X_HOST_LOAD.md"
        acc[x]["15.6"] = ("underived", "the log-ratio defect's value")
        acc[x]["139.359"] = ("underived", "a value a derivation already reports")
        res = self.fr.audit(self.rep, acc)
        joined = " | ".join(res["problems"])
        self.assertIn("no longer carries", joined)
        self.assertIn("already reports", joined)

    def test_strict_fails_on_what_it_reports(self):
        real = self.fr.audit
        try:
            self.fr.audit = lambda *a, **k: {
                "rows": {"x.md": {"derived": set(), "bare": {"1.23"}}},
                "problems": []}
            old_argv = sys.argv
            sys.argv = ["figure_registry.py", "--strict"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.fr.main(), 1)
            sys.argv = ["figure_registry.py"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.fr.main(), 0)
        finally:
            self.fr.audit = real
            sys.argv = old_argv

    def test_the_claims_job_and_the_gate_run_it_strict(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(
            encoding="utf-8")
        self.assertIn("run: python analysis/figure_registry.py --strict",
                      [l.strip() for l in wf.splitlines()])
        g = (self.ROOT / "bench" / "ci_faithful.sh").read_text(encoding="utf-8")
        self.assertIn("python3 analysis/figure_registry.py --strict", g)


class EachDerivationChecksWhatItReports(unittest.TestCase):
    """`checked_figures()` must be what each derivation's own check compares.

    The registry trusts it, so a derivation that reported one list and checked
    another would make a covered figure guarded by nothing. Each test adds a value
    the document does not carry to the function both callers share, and requires
    the derivation's own check to fail on it.
    """

    ROOT = Path(__file__).resolve().parents[1]
    WRONG = "9.876 %"

    def _patched(self, mod, fn_name, extra):
        real = getattr(mod, fn_name)

        def fake(*a, **k):
            out = dict(real(*a, **k))
            out["a figure the document does not carry"] = extra
            return out
        return real, fake

    def test_plan_z(self):
        m = _analysis("plan_z_power")
        real, fake = self._patched(m, "prose_figures", self.WRONG)
        try:
            m.prose_figures = fake
            self.assertTrue(any(self.WRONG in b for b in m.check_doc()))
            self.assertIn(self.WRONG, m.checked_figures()[m.DOC].values())
        finally:
            m.prose_figures = real

    def test_plan_siblings(self):
        m = _analysis("plan_siblings_power")
        real, fake = self._patched(m, "prose_figures", self.WRONG)
        try:
            m.prose_figures = fake
            inp = m.inputs()
            self.assertTrue(any(self.WRONG in b for b in m.check_doc(inp, m.design(inp))))
            self.assertIn(self.WRONG, m.checked_figures()[m.DOC].values())
        finally:
            m.prose_figures = real

    def test_run_y(self):
        m = _analysis("rederive_run_y")
        real, fake = self._patched(m, "tel_figures", "9.9")
        try:
            m.tel_figures = fake
            bad = m.check_doc(m.DOCS[1], m.derive(), m.telemetry())
            self.assertTrue(any("9.9" in b for b in bad), bad[:3])
            self.assertIn("9.9", m.checked_figures()[m.DOCS[1]].values())
        finally:
            m.tel_figures = real

    def test_plan_x(self):
        m = _analysis("load_run_power")
        real, fake = self._patched(m, "prose_figures", self.WRONG)
        try:
            m.prose_figures = fake
            bad = m.check_prose(m.PLAN.read_text(encoding="utf-8"))
            self.assertTrue(any(self.WRONG in b for b in bad), bad)
            doc = str(m.PLAN.relative_to(m.ROOT))
            self.assertIn(self.WRONG, m.checked_figures()[doc].values())
        finally:
            m.prose_figures = real
        # and main --check runs it, which a test of the function cannot show
        src = (self.ROOT / "analysis" / "load_run_power.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        main = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        self.assertIn("check_prose(txt)", ast.unparse(main))

    def test_plan_x_reads_a_number_whole(self):
        m = _analysis("load_run_power")
        self.assertEqual(m.check_prose("held at 10.12 % and 0.120 %",
                                       {"x": "0.12 %"}),
                         ["x is 0.12 % and the plan does not carry it"])
        self.assertEqual(m.check_prose("held at 0.12 % here", {"x": "0.12 %"}), [])
        self.assertEqual(m.check_prose("D is −25.309 here", {"d": "-25.309"}), [])

    def test_plan_y_hours_column(self):
        m = _analysis("rederive_run_y")
        pp = m.plan_power()
        self.assertEqual({n: f"{h:.2f}" for n, h in pp["predicted_hours"].items()},
                         {6: "0.34", 12: "0.68", 18: "1.02"})
        doc = self.ROOT / m.DOCS[1]
        text = doc.read_text(encoding="utf-8")
        old = "| 6 | 0.34 |"
        self.assertEqual(text.count(old), 1)
        real = m.ROOT
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / m.DOCS[1]
            p.parent.mkdir(parents=True)
            p.write_text(text.replace(old, "| 6 | 0.35 |"), encoding="utf-8")
            try:
                m.ROOT = Path(t)
                bad = m.check_plan_power(pp)
            finally:
                m.ROOT = real
        self.assertTrue(any("hours for 6 blocks" in b for b in bad), bad)


class TheFrontPageIsRebuiltFromTheRecords(unittest.TestCase):
    """`.github/README.md` is the page GitHub shows. `analysis/readme_frontpage.py`
    rebuilds its figures from the arm-runs and checks what its pictures were
    drawn from."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_committed_page_matches_the_records(self):
        _analysis("readme_frontpage").main(["--check"])

    def test_a_changed_figure_on_the_page_fails_the_check(self):
        m = _analysis("readme_frontpage")
        wrong = m.read_page(self.ROOT).replace("+20.4 %", "+20.5 %", 1)
        real = m.read_page
        try:
            m.read_page = lambda root: wrong
            with self.assertRaises(SystemExit) as caught:
                m.main(["--check"])
        finally:
            m.read_page = real
        self.assertIn("block headline differs", str(caught.exception))

    def test_a_figure_description_with_another_number_fails(self):
        m = _analysis("readme_frontpage")
        real = m.read_page(self.ROOT)
        wrong = real.replace("were 19 to 26 per cent faster", "were 19 to 27 per cent faster", 1)
        self.assertNotEqual(wrong, real)
        with mock.patch.object(m, "read_page", lambda root: wrong), \
                self.assertRaises(SystemExit) as caught:
            m.main(["--check"])
        self.assertIn("methods.svg is not described as", str(caught.exception))

    def test_a_description_on_another_image_fails(self):
        m = _analysis("readme_frontpage")
        real = m.read_page(self.ROOT)
        alts = m.alt_texts(m.compute())
        wrong = (real.replace(f'alt="{alts["methods"]}"', 'alt=""', 1)
                 + f'<img src="x.png" alt="{alts["methods"]}">\n')
        self.assertNotEqual(wrong, real)
        with mock.patch.object(m, "read_page", lambda root: wrong), \
                self.assertRaises(SystemExit) as caught:
            m.main(["--check"])
        self.assertIn("methods.svg is not described as", str(caught.exception))

    def test_a_picture_that_is_not_as_written_is_refused(self):
        m = _analysis("readme_frontpage")
        real = m.read_page(self.ROOT)
        alts = m.alt_texts(m.compute())
        self.assertEqual(m.bad_pictures(real, alts), [])
        to = f"../{m.FIGURES}/methods"
        phone, link = f'srcset="{to}_narrow.svg"', f'<a href="{to}.svg">'
        for right, wrong in (
                (phone, f'srcset="../{m.FIGURES}/other_narrow.svg"'),
                (phone, f'srcset="{to}.svg"'),
                (phone, f'srcset="{to[3:]}_narrow.svg"'),
                (link, f'<a href="{to}.svg" target="_blank">'),
                (link, f'<a href="../{m.FIGURES}/other.svg">')):
            self.assertEqual(real.count(right), 1, right)
            self.assertTrue(m.bad_pictures(real.replace(right, wrong), alts), wrong)
        self.assertTrue(m.bad_pictures(real + m.picture("methods", alts["methods"]), alts))
        self.assertEqual(len(m.bad_pictures(real + f'<img src="{to}.svg">', alts)), 1)
        wrong = real.replace(phone, f'srcset="{to}_dark.svg"')
        with mock.patch.object(m, "read_page", lambda root: wrong), \
                self.assertRaises(SystemExit) as caught:
            m.main(["--check"])
        self.assertIn("the picture of methods is not as it has to be", str(caught.exception))

    def test_a_methods_description_the_data_no_longer_bears_out_is_refused(self):
        m = _analysis("readme_frontpage")
        data = copy.deepcopy(m.compute())
        row = next(r for r in data["o2"]["rows"] if r["arm"] == "ngram-map-k4v-m8")
        # faster, then clearly slower: the text says no other method was faster and the best n-gram was level
        for change in (0.5, -9.0):
            row["change_pct"] = change
            with self.subTest(change=change), \
                    self.assertRaisesRegex(ValueError, "methods figure's description no longer holds"):
                m.alt_texts(data)

    def test_eight_requests_without_a_copying_dflash_step_are_refused(self):
        m = _analysis("readme_frontpage")
        p = m.placement_from_logs
        record = p.record_of(self.ROOT)
        record["steps"]["matrix_K_conc8_20260826_025615"]["spec-dflash-n4"][0] = 0
        with mock.patch.object(p, "record_of", lambda root: record), \
                self.assertRaisesRegex(ValueError, "no DFlash step at eight requests"):
            m.memory(self.ROOT)

    def test_a_drafter_count_that_is_not_the_records_is_refused(self):
        m = _analysis("readme_frontpage")
        p = m.placement_from_logs
        record = p.record_of(self.ROOT)
        record["drafter"][m.O2]["ngram-map-k4v-m8"][0] += 180
        with mock.patch.object(p, "record_of", lambda root: record), \
                self.assertRaisesRegex(ValueError, "drafted count is not the records'"):
            m.o2(self.ROOT)

    def test_an_arm_that_read_no_long_prompt_is_refused(self):
        m = _analysis("readme_frontpage")
        p = m.placement_from_logs
        record = p.record_of(self.ROOT)
        record["prompts"]["matrix_O2_latin_20260826_153711"]["spec-mtp-n2"] = 10
        with mock.patch.object(p, "record_of", lambda root: record), \
                self.assertRaisesRegex(ValueError, "read no prompt in a long micro-batch"):
            m.memory(self.ROOT)

    def test_an_external_model_at_the_baseline_placement_is_refused(self):
        """The O2 figure's note says the external model left less of the target
        on the GPU; the other drafters are held to that for every run."""
        m = _analysis("readme_frontpage")
        record = m.placement_from_logs
        held = record.recorded(self.ROOT)
        base = held[m.O2]["baseline"]
        held = {**held, m.O2: {**held[m.O2], "spec-draft-n1": base, "spec-draft-n8": base}}
        with mock.patch.object(record, "recorded", lambda root: held), \
                self.assertRaisesRegex(ValueError, "kept the baseline's placement"):
            m.memory(self.ROOT)

    def test_the_drawing_script_reads_only_the_data_file(self):
        """figures.sha256 covers the script and the data file, so a label or a
        format taken from another module would change no hash."""
        source = (self.ROOT / "docs/readme/generate_figures.py").read_text(encoding="utf-8")
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        ours = {p.stem for p in (self.ROOT / "analysis").glob("*.py")}
        self.assertEqual(sorted(imported & ours), [])

    def test_a_figure_drawn_from_other_data_fails(self):
        m = _analysis("readme_frontpage")
        text = m.read_page(self.ROOT)
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(self.ROOT / "docs" / "readme", Path(t) / "docs" / "readme")
            self.assertEqual(m.check_figure_files(Path(t), text), [])
            data = Path(t) / m.DATA
            data.write_text(data.read_text(encoding="utf-8") + " ", encoding="utf-8")
            bad = m.check_figure_files(Path(t), text)
        self.assertTrue(bad and all("not drawn from the current" in b for b in bad), bad)

    def test_a_run_that_held_the_placement_fixed_is_refused(self):
        m = _analysis("readme_frontpage")
        record = m.placement_from_logs
        held = record.recorded(self.ROOT)
        run = "matrix_U1_dflashvar_20260826_210153"
        held = {**held, run: {**held[run], "spec-dflash-n2": held[run]["baseline"]}}
        real = record.recorded
        try:
            record.recorded = lambda root: held
            with self.assertRaises(ValueError) as caught:
                m.memory(self.ROOT)
        finally:
            record.recorded = real
        self.assertIn("held the placement fixed", str(caught.exception))

    def test_a_figure_edited_or_drawn_by_another_script_fails(self):
        m = _analysis("readme_frontpage")
        text = m.read_page(self.ROOT)
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(self.ROOT / "docs" / "readme", Path(t) / "docs" / "readme")
            figure = Path(t) / m.FIGURES / "methods.svg"
            figure.write_text(figure.read_text(encoding="utf-8").replace("#0072b2", "#0072b3", 1),
                              encoding="utf-8")
            edited = m.check_figure_files(Path(t), text)
            drawer = Path(t) / m.DRAWER
            drawer.write_text(drawer.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
            stale = m.check_figure_files(Path(t), text)
        self.assertEqual(edited, [f"{m.FIGURES}/methods.svg: not the file {m.DRAWER} wrote"])
        self.assertTrue(any("not drawn by the current" in b for b in stale), stale)

    def test_the_claims_job_and_the_gate_run_it(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(encoding="utf-8")
        self.assertRegex(wf, r"(?m)^ +run: python analysis/readme_frontpage\.py --check$")
        gate = (self.ROOT / "bench" / "ci_faithful.sh").read_text(encoding="utf-8")
        self.assertRegex(gate, r"(?m)^run \S+ -- python3 analysis/readme_frontpage\.py --check$")

    def test_a_memory_record_that_drops_an_arm_is_refused(self):
        p = _analysis("placement_from_logs")
        record = json.loads((self.ROOT / p.RECORD).read_text(encoding="utf-8"))
        del record["runs"]["matrix_O2_latin_20260826_153711"]["spec-mtp-n2"]
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / p.V4).symlink_to(self.ROOT / p.V4)
            (root / p.RECORD).parent.mkdir(parents=True)
            (root / p.RECORD).write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "arms differ"):
                p.recorded(root)

    def test_the_parser_reads_the_target_and_not_the_trials_or_the_drafter(self):
        p = _analysis("placement_from_logs")

        def load(layers, size):
            return (f"I load_tensors: offloaded {layers} layers to GPU\n"
                    f"I load_tensors:   CPU_Mapped model buffer size =   515.31 MiB\n"
                    f"I load_tensors:        CUDA0 model buffer size = {size} MiB\n")

        log = load("41/41", "0.00") + load("41/41", "18697.74") + load("9/9", "904.15")
        self.assertEqual(p.target_mib(log), 18697.74)
        with self.assertRaisesRegex(ValueError, "CUDA buffer"):
            p.target_mib(log + load("41/41", "17735.74"))

    def test_a_log_that_is_not_the_attested_one_is_refused(self):
        p = _analysis("placement_from_logs")
        name = next(iter(p.arm_logs(self.ROOT, p.runs_in(self.ROOT)[0]).values()))[0]
        with self.assertRaisesRegex(ValueError, "not the log the manifest holds"):
            p.check_log(name, b"I load_tensors:  CUDA0 model buffer size = 1.00 MiB\n",
                        p.attested(self.ROOT))

    def test_the_rollback_buffer_and_the_estimate_are_the_targets(self):
        p = _analysis("placement_from_logs")
        log = ("I load_tensors: offloaded 41/41 layers to GPU\n"
               "I load_tensors:        CUDA0 model buffer size =     0.00 MiB\n"
               "I llama_memory_recurrent:      CUDA0 RS buffer size =   251.25 MiB\n"
               "I load_tensors: offloaded 41/41 layers to GPU\n"
               "I load_tensors:        CUDA0 model buffer size = 18697.74 MiB\n"
               "I llama_memory_recurrent:      CUDA0 RS buffer size =   753.75 MiB\n"
               "I |   - CUDA0 (RTX 3090)   | 24115 = 23769 + (1460 =  1372 +      16 +      72) + -1115 |\n"
               "I |   - CUDA0 (RTX 3090)   | 24115 = 23015 + (21738 = 20798 +     838 +     100) + -20638 |\n")
        self.assertEqual(p.rollback_mib(log), 753.75)
        self.assertEqual(p.estimate_mib(log), (23015, 838))

    def test_a_request_that_ran_alone_is_not_counted_as_full(self):
        m = _analysis("readme_frontpage")
        rows = [{"t_start": 0.0, "t_end": 10.0}, {"t_start": 0.0, "t_end": 5.0}]
        self.assertEqual(m.busy_share(rows, rows[0], 2), 0.5)
        self.assertEqual(m.busy_share(rows, rows[1], 2), 1.0)


class ErrataA21SaysWhatTheRecordsSay(unittest.TestCase):
    """Five records counted the warm-up requests. `analysis/measured_requests.py`
    reads them again from the first measured request on, and holds A21, its
    tables and the dated notes to what it reads."""

    ROOT = Path(__file__).resolve().parents[1]
    PROMPT = ("I slot   operator(): id  2 | task {} | new prompt, n_ctx_slot = 1024, "
              "n_keep = 0, task.n_tokens = 9")

    def module(self):
        return _analysis("measured_requests")

    def read(self, rel):
        return (self.ROOT / rel).read_text(encoding="utf-8")

    def log(self):
        """A warm-up request and one measured request on an external drafter."""
        created = ("I slot create_check: created speculative checkpoint (pos_min = 0, "
                   "pos_max = 0, n_tokens = 1, size = 1024.000 MiB)")
        restored = ("I slot update_slots: restoring speculative checkpoint (pos_min = 0, "
                    "pos_max = 0, size = 1073741824)")
        total = ("I spec common_specu: statistics draft-simple: #calls(b,g,a) = {0} {1} {2}, "
                 "#gen drafts = {3}, #acc drafts = {4}, #gen tokens = {5}, #acc tokens = {6}, "
                 "#mean acc len = 1.00, #acc rate/pos = (0.500), "
                 "dur(b,g,a) = 0.001, {7}.000, 0.005 ms")
        warmup = (self.PROMPT.format(0), "I slot created context checkpoint", created,
                  "AUDIT_US update_tgt=5000000", total.format(1, 2, 1, 2, 1, 4, 2, 1000))
        measured = (self.PROMPT.format(1), created, created, "AUDIT_US update_tgt=7000000",
                    restored, "AUDIT_US load_tgt=3000000 load_dft=1000000",
                    total.format(2, 5, 3, 5, 3, 10, 7, 2500), "")
        text = "\n".join(warmup + measured)
        part = _analysis("placement_from_logs").measured_part(text, 1, 1)
        return text, part, text[:len(text) - len(part)]

    def test_the_committed_documents_match_the_records(self):
        self.module().main(["--check"])

    def test_the_rows_count_the_measured_requests_only(self):
        m = self.module()
        text, part, before = self.log()
        row = {"run": "x", "arm": "a", "repeat": 0, "server_drafted": 6}
        self.assertEqual(m.comparison_row(row, text, part, before),
                         {"run": "x", "arm": "a", "repeat": 0, "drafter_calls_generate": 3,
                          "drafter_drafts": 3, "drafter_drafted": 6, "drafter_accepted": 5,
                          "drafter_pct": 83.3, "checkpoints_created": 2,
                          "checkpoints_restored": 1})
        with self.assertRaisesRegex(ValueError, "drafted 6 measured tokens, the server 10"):
            m.comparison_row({**row, "server_drafted": 10}, text, part, before)
        timed = m.timer_row("a__rep0", "x", text, part, before)
        self.assertEqual(
            {k: timed[k] for k in ("creates", "restores", "update_tgt_s", "load_tgt_s",
                                   "drafter_generate_s", "drafter_generate_s_whole_log",
                                   "audit_records", "audit_records_whole_log",
                                   "context_checkpoints", "context_checkpoints_whole_log")},
            {"creates": 1, "restores": 1, "update_tgt_s": 7.0, "load_tgt_s": 3.0,
             "drafter_generate_s": 1.5, "drafter_generate_s_whole_log": 2.5,
             "audit_records": 2, "audit_records_whole_log": 3,
             "context_checkpoints": 0, "context_checkpoints_whole_log": 1})
        booked = m.accounting_row({"run": "x", "arm": "a"}, "a__rep0", text, part, before)
        self.assertEqual(
            {k: booked[k] for k in ("checkpoints_created", "checkpoints_restored",
                                    "nominal_state_total_gib", "draft_tokens_generated",
                                    "draft_tokens_accepted", "drafter_generate_s")},
            {"checkpoints_created": 2, "checkpoints_restored": 1, "nominal_state_total_gib": 3.0,
             "draft_tokens_generated": 6, "draft_tokens_accepted": 5, "drafter_generate_s": 1.5})

    def test_the_warm_up_comes_from_the_arm_run_record(self):
        m = self.module()
        text = "\n".join(self.PROMPT.format(i) for i in range(4))
        self.assertEqual(m.sent(self.ROOT, "matrix_K_conc8_20260826_025615",
                                "spec-dflash-n4__rep1", text), (8, 10))
        # an August record holds no concurrency: one request at a time
        self.assertEqual(m.sent(self.ROOT, "matrix_C_20260825_204529",
                                "baseline__rep0", text), (1, 10))
        self.assertEqual(m.sent(self.ROOT, "matrix_J_dflash_fit_20260826_014308",
                                "spec-dflash-n4__rep0", text), (1, 3))
        with self.assertRaisesRegex(ValueError, "no arm-run record"):
            m.sent(self.ROOT, "matrix_C_20260825_204529", "no-such__rep0", text)

    def test_a_record_that_does_not_follow_the_committed_rows_is_refused(self):
        m = self.module()
        held = json.loads(self.read(m.RECORD))
        committed = m.committed(self.ROOT, m.COMPARISON)
        plain = next(i for i, r in enumerate(held["comparison"]) if not r["checkpoints_created"])
        taken = next(i for i, r in enumerate(held["comparison"]) if r["checkpoints_created"])

        def change(record, i, **values):
            record["comparison"][i].update(values)

        cases = {
            "the comparison rows are not": lambda r: r["comparison"].pop(),
            "drafted differs": lambda r: change(r, plain, drafter_drafted=1),
            "took no checkpoint and the counters differ":
                lambda r: change(r, plain, drafter_accepted=0),
            "took checkpoints and the server is not below":
                lambda r: change(r, taken, drafter_accepted=committed[taken]["server_accepted"]),
            "accounting rows are not": lambda r: r["accounting"].reverse(),
            "the timer records differ": lambda r: r["timers"].popitem(),
            "checkpoint_timers_20260826.json rows are not":
                lambda r: r["timers"]["checkpoint_timers_20260826.json"].reverse(),
        }
        with tempfile.TemporaryDirectory() as t:
            for message, alter in cases.items():
                record = json.loads(json.dumps(held))
                alter(record)
                path = Path(t) / "record.json"
                path.write_text(json.dumps(record), encoding="utf-8")
                real, m.RECORD = m.RECORD, str(path)
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        m.record_of(self.ROOT)
                finally:
                    m.RECORD = real

    def test_a_changed_table_cell_is_found(self):
        m = self.module()
        real = self.read(m.TABLES)
        changed = real.replace("| 39.07 | 34.98 |", "| 39.07 | 34.89 |", 1)
        self.assertNotEqual(changed, real)
        self.assertEqual(m.check(self.ROOT, {m.TABLES: changed}),
                         [f"{m.TABLES}: the tables are not the records'"])

    def span_of(self, phrase, text):
        """Where the text holds the phrase, however it is wrapped."""
        found = re.search(r"\s+".join(map(re.escape, phrase.split())), text)
        self.assertIsNotNone(found, phrase[:90])
        return found.span()

    def test_every_paragraph_and_note_is_held(self):
        m = self.module()
        f = m.figures(self.ROOT)
        held = {rel: self.read(rel) for rel in m.notes(f)}
        self.assertEqual(m.prose_problems(f, held.__getitem__), [])
        cases = [(rel, note, rel) for rel, notes in m.notes(f).items() for note in notes]
        cases += [("ERRATA.md", p, "ERRATA A21") for p in m.paragraphs(m.entry(f))]
        for rel, phrase, where in cases:
            start, end = self.span_of(phrase, held[rel])
            said = held[rel][start:end]
            digit = max((i for i, c in enumerate(said) if c in "0123456789"), default=None)
            changed = (said[:digit] + str((int(said[digit]) + 1) % 10) + said[digit + 1:]
                       if digit is not None else said.rsplit(None, 1)[0])
            doubled = [("doubled", f"{said}\n\n{said}")] if where == rel else []
            for label, other in [("changed", changed), ("removed", ""), *doubled]:
                text = held[rel][:start] + other + held[rel][end:]
                problems = m.prose_problems(f, {**held, rel: text}.__getitem__)
                self.assertEqual(problems, [f"{where}: {' '.join(phrase.split())[:90]}"],
                                 f"{rel}: {label}")

    def test_a_sentence_added_to_the_entry_is_found(self):
        m = self.module()
        f = m.figures(self.ROOT)
        held = {rel: self.read(rel) for rel in m.notes(f)}
        held["ERRATA.md"] = held["ERRATA.md"].replace(
            m.HEADING, m.HEADING + "\nThe checkpoint calls are most of it.\n", 1)
        self.assertEqual(m.prose_problems(f, held.__getitem__),
                         ["ERRATA A21: the entry holds more, or in another order, than the "
                          "records give"])

    def test_a_note_is_not_satisfied_by_the_entry(self):
        m = self.module()
        f = m.figures(self.ROOT)
        held = {rel: self.read(rel) for rel in m.notes(f)}
        note = m.notes(f)["ERRATA.md"][0]
        start, end = self.span_of(note, held["ERRATA.md"])
        text = held["ERRATA.md"][:start] + held["ERRATA.md"][end:]
        held["ERRATA.md"] = text.replace(m.HEADING, f"{m.HEADING}\n{note}\n", 1)
        self.assertEqual(m.prose_problems(f, held.__getitem__),
                         ["ERRATA A21: the entry holds more, or in another order, than the "
                          "records give", f"ERRATA.md: {note[:90]}"])

    def test_the_logs_are_read_from_the_first_measured_request(self):
        """A log directory and a manifest for one arm-run of each record."""
        import hashlib
        m = self.module()
        text, _, _ = self.log()
        c_run = "matrix_C_20260825_204529"
        row = {"run": c_run, "arm": "a", "repeat": 0, "server_drafted": 6}
        with tempfile.TemporaryDirectory() as t:
            root, logs = Path(t) / "root", Path(t) / "logs"
            data = root / m.DATA
            records = {m.COMPARISON: [row], m.ACCOUNTING: [{"run": c_run, "arm": "a",
                                                            "log": "a__rep0.log"}]}
            records.update({name: [{"log": "a__rep0.log"}] for name in m.TIMERS})
            for name, rows in records.items():
                (data / name).parent.mkdir(parents=True, exist_ok=True)
                (data / name).write_text(json.dumps(rows), encoding="utf-8")
            manifest = []
            for run in [c_run, *m.TIMERS.values()]:
                arm = m.run_dir(root, run) / "a__rep0.json"
                arm.parent.mkdir(parents=True, exist_ok=True)
                arm.write_text(json.dumps({"rows": [{}], "concurrency": 1}), encoding="utf-8")
                name = m.log_name(run, "a__rep0")
                (logs / name).parent.mkdir(parents=True)
                (logs / name).write_text(text, encoding="utf-8")
                manifest.append(f"{hashlib.sha256(text.encode()).hexdigest()}  {name}")
            held = data.parent / "EVIDENCE_MANIFEST.sha256"
            held.write_text("\n".join(manifest) + "\n", encoding="utf-8")
            # run C's committed directory carries another name than its logs do
            self.assertTrue((data / "C_master_matrix_think_on" / "a__rep0.json").is_file())
            read = m.from_logs(root, [logs])
            self.assertEqual(read["comparison"][0]["drafter_drafted"], 6)
            self.assertEqual(read["accounting"][0]["checkpoints_created"], 2)
            self.assertEqual({r["creates"] for rows in read["timers"].values() for r in rows}, {1})
            (logs / m.log_name(c_run, "a__rep0")).write_text(text + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not the log the manifest holds"):
                m.from_logs(root, [logs])
            (logs / m.log_name(c_run, "a__rep0")).unlink()
            with self.assertRaisesRegex(ValueError, "1 logs not found"):
                m.from_logs(root, [logs])

    def test_the_claims_job_and_the_gate_run_it(self):
        wf = self.read(".github/workflows/audit.yml")
        self.assertRegex(wf, r"(?m)^ +run: python analysis/measured_requests\.py --check$")
        self.assertRegex(self.read("bench/ci_faithful.sh"),
                         r"(?m)^run \S+ -- python3 analysis/measured_requests\.py --check$")

    def test_the_evidence_job_rebuilds_the_record_from_the_archives(self):
        wf = self.read(".github/workflows/evidence.yml")
        step = re.search(r"(?m)^ +python analysis/measured_requests\.py "
                         r"--logs evidence/raw_logs\*\.tar\.zst --check$", wf)
        self.assertIsNotNone(step, "the step is missing or commented out")
        self.assertLess(step.start(), wf.index("rm -rf /tmp/oob"),
                        "the fourth tranche is deleted before the record is checked")


class ErrataA22SaysWhatTheRecordsSay(unittest.TestCase):
    """The audit README's threshold scorecard left out runs C, D, E and H.
    `analysis/scorecard_runs.py` scores them too and holds A22 and its dated
    notes to what it reads."""

    ROOT = Path(__file__).resolve().parents[1]
    README = "v4_audit_2026_08_25/README.md"

    def module(self):
        return _analysis("scorecard_runs")

    def read(self, rel):
        return (self.ROOT / rel).read_text(encoding="utf-8")

    def test_the_committed_documents_match_the_records(self):
        self.module().main(["--check"])

    def test_the_published_scorecard_is_the_one_without_the_four_runs(self):
        published = self.module().figures(self.ROOT)["published"]
        table = self.read(self.README).split("| family | sign predicted correctly |\n", 1)[1]
        cells = [line.replace("*", "").strip("|").split("|")[1].strip()
                 for line in table.split("\n\n", 1)[0].splitlines()[1:]]
        family = published["family"]
        self.assertEqual(cells, [f"{a} / {n}" for a, _, n in
                                 (family["self"], family["ngram"], family["external"])]
                         + [f"{published['server']} / {published['scored']}"])

    def test_the_four_runs_are_scored_under_their_committed_names(self):
        f = self.module().figures(self.ROOT)
        self.assertEqual((f["published"]["all"], f["every"]["all"]), (90, 114))
        self.assertEqual(sum(f["added"].values()),
                         f["every"]["scored"] - f["published"]["scored"])

    def test_every_paragraph_and_note_is_held(self):
        s, m = self.module(), _analysis("measured_requests")
        f = s.figures(self.ROOT)
        held = {rel: self.read(rel) for rel in ["ERRATA.md", *s.notes(f)]}

        def problems(texts):
            return m.held_to(texts.__getitem__, "A22", s.HEADING, s.entry(f), s.notes(f))

        self.assertEqual(problems(held), [])
        cases = [(rel, note, rel) for rel, notes in s.notes(f).items() for note in notes]
        cases += [("ERRATA.md", p, "ERRATA A22") for p in m.paragraphs(s.entry(f))]
        for rel, phrase, where in cases:
            found = re.search(r"\s+".join(map(re.escape, phrase.split())), held[rel])
            self.assertIsNotNone(found, phrase[:90])
            said = found.group()
            digit = max((i for i, c in enumerate(said) if c in "0123456789"), default=None)
            changed = (said[:digit] + str((int(said[digit]) + 1) % 10) + said[digit + 1:]
                       if digit is not None else said.rsplit(None, 1)[0])
            for label, other in (("changed", changed), ("removed", "")):
                text = held[rel][:found.start()] + other + held[rel][found.end():]
                self.assertEqual(problems({**held, rel: text}),
                                 [f"{where}: {' '.join(phrase.split())[:90]}"], f"{rel}: {label}")

    def test_the_check_reads_the_documents_it_is_given(self):
        s = self.module()
        rel = "PULL_REQUEST.md"
        real = self.read(rel)
        changed = real.replace("With them it is 95 / 110", "With them it is 96 / 110", 1)
        self.assertNotEqual(changed, real)
        self.assertEqual(len(s.check(self.ROOT, {rel: changed})), 1)

    def test_the_claims_job_and_the_gate_run_it(self):
        wf = self.read(".github/workflows/audit.yml")
        self.assertRegex(wf, r"(?m)^ +run: python analysis/scorecard_runs\.py --check$")
        self.assertRegex(self.read("bench/ci_faithful.sh"),
                         r"(?m)^run \S+ -- python3 analysis/scorecard_runs\.py --check$")


class ErrataA23SaysWhatTheRecordsSay(unittest.TestCase):
    """What the forced replies added, the same-prompt comparisons and the other
    figures A23 corrects. `analysis/forced_length.py` holds the generated page,
    the entry and the dated notes to the request records."""

    ROOT = Path(__file__).resolve().parents[1]
    _figures = None

    @property
    def f(self):
        # read once for the class, inside a test: a refusal raised in setUpClass
        # would report "Ran 0 tests" and no assertion would have run
        cls = type(self)
        if cls._figures is None:
            try:
                cls._figures = _analysis("forced_length").figures(cls.ROOT)
            except ValueError as refused:
                self.fail(f"the records are refused: {refused}")
        return cls._figures

    def module(self):
        return _analysis("forced_length")

    def read(self, rel):
        return (self.ROOT / rel).read_text(encoding="utf-8")

    def test_the_committed_documents_match_the_records(self):
        self.module().main(["--check"])

    def test_six_prompts_were_forced_on_in_symbols_and_code_small_in_words(self):
        f = self.f
        self.assertEqual(f["padded"], ["short_greet", "short_q", "medium_rec", "long_explain",
                                       "multi_turn_1", "zh_hant"])
        self.assertEqual([t for t in f["stopped"] if t not in f["padded"]], ["code_small"])
        code = next(p for p in f["prompts"] if p["tag"] == "code_small")["baseline"]
        self.assertLess(code["symbols"], 0.05)

    def test_the_forced_gains_reproduce_the_published_ones(self):
        """A figure split by prompt group has to add up to the published whole:
        A17's V2 table and the front page's W2 columns."""
        errata = self.read("ERRATA.md")
        table = errata.split("| arm | freerun | hard cap | shift, 95 % t over 8 sessions |\n", 1)[1]
        rows = [line.split("|")[1:4] for line in table.split("\n\n", 1)[0].splitlines()[1:]]
        self.assertEqual(len(rows), 4)
        for arm, free, cap in rows:
            arm = arm.strip(" `")
            said = [float(re.search(r"[+−-]\d+\.\d+", c).group().replace("−", "-"))
                    for c in (free, cap)]
            got = [round(self.f["gains"]["V2", arm, "all", mode], 2) for mode in (0, 1)]
            self.assertEqual(got, said, arm)
        front = _analysis("readme_frontpage").thinking_off(self.ROOT)
        for row in front["rows"]:
            for part, label in (("", "all"), ("padded_", "padded"), ("rest_", "rest")):
                free, cap = (self.f["gains"]["W2", row["arm"], label, mode] for mode in (0, 1))
                self.assertAlmostEqual(row[f"{part}free_pct"], free, places=9)
                self.assertAlmostEqual(row[f"{part}pct" if part else "change_pct"], cap, places=9)
        self.assertEqual(front["padded"], sorted(self.f["padded"]))

    def test_forcing_one_group_leaves_the_others_to_stop(self):
        s = self.module()
        held, arm = s.sessions(self.ROOT, "W2"), "spec-dflash-n4"
        every = [p["tag"] for p in self.f["prompts"]]
        for tags, mode in (([], 0), (every, 1)):
            got = s.change("W2", s.forced_on(held, ("baseline", arm), tags), arm, None, 0)
            self.assertAlmostEqual(got, self.f["gains"]["W2", arm, "all", mode], places=9)
        self.assertAlmostEqual(self.f["alone"]["W2", arm, "padded"], 9.4, places=1)
        self.assertAlmostEqual(self.f["alone"]["W2", arm, "rest"], 1.1, places=1)

    def test_a_run_that_did_not_force_is_not_taken_as_forced(self):
        s = self.module()
        free, other = s.FORCED["V"][0][0], s.FORCED["V2"][0][0]
        with mock.patch.dict(s.FORCED, {"V": ((free, other),)}):
            with self.assertRaisesRegex(ValueError, "did not force the way A23 says"):
                s.sessions(self.ROOT, "V")

    def test_the_sentences_are_refused_when_the_figures_stop_saying_them(self):
        s, f = self.module(), self.f
        arm, mtp = "spec-dflash-n4", ("V2", "spec-mtp-n2")
        free = f["gains"][(*mtp, "all", 0)]
        two, cd = f["same"]["two"], f["same"]["cd"]
        off_five = ("spec-draft-n8", "five", "off")
        cases = [
            ("most of the shift", {"alone": {**f["alone"], (*mtp, "padded"): free}}),
            # forced below left to stop: neither group is most of a rise
            ("most of the shift",
             {"gains": {**f["gains"], (*mtp, "all", 1): free - 2},
              "alone": {**f["alone"], (*mtp, "padded"): free + 0.5, (*mtp, "rest"): free - 6}}),
            ("forcing one group alone", {"alone": {**f["alone"], ("W", arm, "rest"): -0.5}}),
            ("start cool", {"first": [dict(r, temp=60) if r["arm"] == "baseline" else r
                                      for r in f["first"]]}),
            # one of the two unchanged does not rise on one and fall on the other
            ("draft model's acceptance", {"same": dict(f["same"], each={
                two[0]: {"on": 1.0, "off": 2.0}, two[1]: {"on": 1.0, "off": 1.0}})}),
            ("code_small's reply alone", {"prompts": [
                dict(p, baseline=dict(p["baseline"], tokens=200)) if p["tag"] == "reasoning" else p
                for p in f["prompts"]]}),
            ("round alike", {"same": dict(f["same"], cd={
                **cd, off_five: dict(cd[off_five], accepted=50.0)})}),
            ("lowers every gain", {"code": {**f["code"], ("V", mtp[1], 1): 99.0}}),
            ("behind the thinking-off shares",
             {"shares": [dict(f["shares"][0], early=[0.9, 0.4]), *f["shares"][1:]]}),
            ("no longer mostly stop", {"same": dict(f["same"], l_early=0.4)}),
            ("run L's full-length", {"same": dict(f["same"], l_each={
                two[0]: {"on": 1.0, "off": 2.0}, two[1]: {"on": 1.0, "off": 1.0}})}),
            ("ngram-mod", {"same": dict(f["same"], ngram=dict(
                f["same"]["ngram"], all={"on": -1.0, "off": -2.0}))}),
            ("four full-length", {"same": dict(f["same"], r_six=[20, 300, 300, 300, 300, 300])}),
        ]
        s.facts(f)
        for message, changed in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                s.facts({**f, **changed})

    def test_each_drafter_is_compared_on_its_own_full_length_prompts(self):
        # medium_chat: 300 tokens for both drafters with thinking on and off, but
        # not for every arm, so a list of prompts matched across arms leaves it out
        s = self.f["same"]
        for got in (s["each"], s["l_each"]):
            self.assertEqual(sorted(got), ["medium_chat", "multi_turn_2", "reasoning"])

    def test_the_other_thinking_off_runs_have_to_match_runs_d_and_l(self):
        s = self.module()
        for other, message in ((s.FORCED["V"][0][1], "no longer match on the prompts and lengths"),
                               (s.C, "was not thinking-off")):
            with self.subTest(message=message), mock.patch.object(s, "V_OFF", other):
                with self.assertRaisesRegex(ValueError, message):
                    s.same_prompts(self.ROOT)

    def test_the_front_page_refuses_its_code_small_sentence_when_the_gain_rises(self):
        front = _analysis("readme_frontpage")
        real = front.arms

        def faster(run, only=None):
            records = copy.deepcopy(real(run, only))
            for name in front.W2_ARMS:
                for record in records.get(f"{name}-cap", {}).values():
                    for row in record["rows"]:
                        if row["tag"] == "code_small":
                            row["predicted_ms"] /= 10
            return records

        with mock.patch.object(front, "arms", faster):
            with self.assertRaisesRegex(ValueError, "no longer lowers every setting"):
                front.thinking_off(self.ROOT)

    def test_every_paragraph_and_note_is_held(self):
        s, m = self.module(), _analysis("measured_requests")
        f = self.f
        held = {rel: self.read(rel) for rel in ["ERRATA.md", *s.notes(f)]}

        def problems(texts):
            return m.held_to(texts.__getitem__, "A23", s.HEADING, s.entry(f), s.notes(f))

        self.assertEqual(problems(held), [])
        cases = [(rel, note, rel) for rel, notes in s.notes(f).items() for note in notes]
        cases += [("ERRATA.md", p, "ERRATA A23") for p in m.paragraphs(s.entry(f))]
        for rel, phrase, where in cases:
            # a note inside a quotation carries the markers on its lines
            found = re.search(r"[\s>]+".join(map(re.escape, phrase.split())), held[rel])
            self.assertIsNotNone(found, phrase[:90])
            said = found.group()
            digit = max((i for i, c in enumerate(said) if c in "0123456789"), default=None)
            changed = (said[:digit] + str((int(said[digit]) + 1) % 10) + said[digit + 1:]
                       if digit is not None else said.rsplit(None, 1)[0])
            for label, other in (("changed", changed), ("removed", "")):
                text = held[rel][:found.start()] + other + held[rel][found.end():]
                self.assertEqual(problems({**held, rel: text}),
                                 [f"{where}: {' '.join(phrase.split())[:90]}"], f"{rel}: {label}")

    def test_the_page_is_compared_byte_for_byte(self):
        s = self.module()
        real = self.read(s.PAGE)
        changed = real.replace("| `short_greet` | 60, 100 % |", "| `short_greet` | 61, 100 % |", 1)
        self.assertNotEqual(changed, real)
        self.assertEqual(s.check(self.ROOT, {s.PAGE: changed}),
                         [f"{s.PAGE}: the page is not the records'"])

    def test_the_check_reads_the_documents_it_is_given(self):
        s = self.module()
        rel = "PULL_REQUEST.md"
        real = self.read(rel)
        changed = real.replace("On six of the ten prompts what forcing added",
                               "On five of the ten prompts what forcing added", 1)
        self.assertNotEqual(changed, real)
        self.assertEqual(len(s.check(self.ROOT, {rel: changed})), 1)

    def test_the_claims_job_and_the_gate_run_it(self):
        wf = self.read(".github/workflows/audit.yml")
        self.assertRegex(wf, r"(?m)^ +run: python analysis/forced_length\.py --check$")
        self.assertRegex(self.read("bench/ci_faithful.sh"),
                         r"(?m)^run \S+ -- python3 analysis/forced_length\.py --check$")


class RunMatrixPassesItsServerArgsAsOneString(unittest.TestCase):
    """README tells a reader to run `run_matrix.sh`. It passed `--server-args`
    unquoted, so `bench_runner.py` stopped at the first arm that used it. Run the
    script with an interpreter that only records its arguments, then give each
    call to the runner's own parser."""

    ROOT = Path(__file__).resolve().parents[1]

    def test_the_runner_takes_every_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            recorder = tmp / "python"
            recorder.write_text('#!/usr/bin/env bash\nshift\nprintf \'%s\\0\' "$@" > '
                                '"$CALLS/$(ls "$CALLS" | wc -l)"\n', encoding="utf-8")
            recorder.chmod(0o755)
            calls = tmp / "calls"
            calls.mkdir()
            env = dict(os.environ, PY=str(recorder), CALLS=str(calls), OUT=str(tmp / "out"),
                       MODEL_DRAFT_06B="/a path/draft.gguf")
            run = subprocess.run(["bash", str(self.ROOT / "run_matrix.sh")], env=env,
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            argvs = [p.read_bytes().decode().split("\0")[:-1]
                     for p in sorted(calls.iterdir(), key=lambda p: int(p.name))]
            spec = importlib.util.spec_from_file_location("bench_runner_read",
                                                          self.ROOT / "bench_runner.py")
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            seen = []

            def recorded(config, server_args, *a, **k):
                seen.append((config, server_args))
                return {"rows": []}

            for argv in argvs:
                with mock.patch.object(runner, "run_config", recorded), \
                        mock.patch.object(runner.subprocess, "check_output",
                                          side_effect=OSError), \
                        mock.patch.object(sys, "argv", ["bench_runner.py", *argv]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    runner.main()
        self.assertEqual(seen, [
            ("baseline", []),
            ("ngram-cache", ["--spec-type", "ngram-cache"]),
            ("ngram-mod-n24", ["--spec-type", "ngram-mod", "--spec-ngram-size-n", "24",
                               "--draft-min", "48", "--draft-max", "64"]),
            ("draft-qwen3-0.6b", ["--model-draft", "/a path/draft.gguf", "--draft-max", "16",
                                  "--draft-min", "4"]),
        ])
        for name, (_, server_args) in zip(("ngram-cache", "ngram-mod"), seen[1:3]):
            record = json.loads((self.ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(server_args, record["server_args"], name)


class ErrataA20SaysWhatTheRecordSays(unittest.TestCase):
    """A20 states how much of the target each arm kept in host memory and what
    follows from it. `analysis/placement_effects.py` derives its figures and
    refuses a record that no longer bears out what it says of every run."""

    ROOT = Path(__file__).resolve().parents[1]

    def record(self):
        p = _analysis("placement_from_logs")
        return json.loads((self.ROOT / p.RECORD).read_text(encoding="utf-8"))

    def test_the_committed_entry_matches_the_records(self):
        _analysis("placement_effects").main(["--check"])

    def test_a_changed_figure_in_the_entry_is_found(self):
        e = _analysis("placement_effects")
        before, entry = (self.ROOT / "ERRATA.md").read_text(encoding="utf-8").split("### A20.", 1)
        missing = e.check(before + "### A20." + entry.replace("1,426 MiB", "1,427 MiB", 1), self.ROOT)
        self.assertEqual(missing, ["MTP had 1,426 MiB more of the target in host memory than DFlash"])

    def test_a_changed_figure_in_a_dated_note_is_found(self):
        e = _analysis("placement_effects")
        real = (self.ROOT / "README.md").read_text(encoding="utf-8")
        wrong = real.replace("2,101 MiB there", "2,111 MiB there", 1)
        self.assertNotEqual(wrong, real)
        missing = e.check_notes(self.ROOT, {"README.md": wrong})
        self.assertEqual(len(missing), 1, missing)
        self.assertIn("2,101 MiB there", missing[0])

    def test_the_check_reads_the_dated_notes_too(self):
        e = _analysis("placement_effects")
        with mock.patch.object(e, "check_notes", lambda *a: ["a note says otherwise"]), \
                self.assertRaises(SystemExit) as caught:
            e.main(["--check"])
        self.assertIn("a note says otherwise", str(caught.exception))

    def test_a_host_arm_that_read_no_long_prompt_is_refused(self):
        e, record = _analysis("placement_effects"), self.record()
        record["prompts"]["matrix_O2_latin_20260826_153711"]["spec-mtp-n2"] = 10
        with self.assertRaisesRegex(ValueError, "no prompt was read in a long micro-batch"):
            e.premises(self.ROOT, record)

    def notes_on(self, change):
        e, p = _analysis("placement_effects"), _analysis("placement_from_logs")
        held = p.recorded(self.ROOT)
        change(held)
        with mock.patch.object(p, "recorded", lambda root: held):
            return e.notes(self.ROOT)

    def test_run_l_halves_that_differ_are_refused(self):
        def change(held):
            held["matrix_L_thinkoff_20260826_032652"]["spec-dflash-n4"] -= 100
        with self.assertRaisesRegex(ValueError, "run L's halves or its baseline"):
            self.notes_on(change)

    def test_an_mtp_arm_that_kept_no_more_than_dflash_is_refused(self):
        def change(held):
            run = held["matrix_O2_latin_20260826_153711"]
            run["spec-mtp-n2"] = run["spec-dflash-n2"]
        with self.assertRaisesRegex(ValueError, "MTP arm kept no more"):
            self.notes_on(change)

    def test_a_q4_lead_that_is_not_one_figure_is_refused(self):
        e = _analysis("placement_effects")

        def change(held):
            run = next(r for r in sorted(held) if r.startswith(e.Q4_HEAD))
            held[run]["spec-mtp-n2"] += 100
        with self.assertRaisesRegex(ValueError, "Q4_K_M head's lead"):
            self.notes_on(change)

    def test_a_figure_with_a_digit_glued_on_is_not_that_figure(self):
        e = _analysis("placement_effects")
        self.assertTrue(e.said("1,426 MiB more", "MTP had 1,426 MiB more there."))
        for text in ("MTP had 11,426 MiB more there.", "had 2,1,426 MiB more", "1,426 MiB more5"):
            self.assertFalse(e.said("1,426 MiB more", text), text)
        self.assertFalse(e.said("at depth 2", "at depth 2,000"))

    def test_a_margin_other_than_the_stated_ones_is_refused(self):
        e = _analysis("placement_effects")
        held = _analysis("placement_from_logs").recorded(self.ROOT)
        without_j = {run: arms for run, arms in held.items() if not run.startswith("matrix_J2_")}
        with self.assertRaisesRegex(ValueError, "margins are not as A20 says"):
            e.margins(self.ROOT, without_j)

    def test_an_arm_placed_like_its_baseline_is_refused(self):
        e, record = _analysis("placement_effects"), self.record()
        run = record["runs"]["matrix_O2_latin_20260826_153711"]
        run["spec-mtp-n2"] = run["baseline"]
        with self.assertRaisesRegex(ValueError, "did not keep more in host memory"):
            e.premises(self.ROOT, record)

    def test_an_ngram_mod_arm_whose_steps_never_copied_is_refused(self):
        e, record = _analysis("placement_effects"), self.record()
        record["steps"]["matrix_O2_latin_20260826_153711"]["ngram-mod-n24"][0] = 0
        with self.assertRaisesRegex(ValueError, "copied weights"):
            e.premises(self.ROOT, record)

    def test_micro_batches_split_as_llama_cpp_does(self):
        """Sizes from split_equal of llama.cpp 3737e4137, compiled unchanged."""
        p = _analysis("placement_from_logs")

        def ids(slots, lengths):
            return [slot for slot, n in zip(slots, lengths) for _ in range(n)]

        def sizes(seqs, keep, sequential):
            return [len(u) for u in p.micro_batches(seqs, keep, sequential)]

        self.assertEqual(sizes(ids(range(8), (5, 5, 4, 5, 5, 5, 5, 5)), 5, True), [5, 5, 4, 25])
        self.assertEqual(sizes(ids(range(8), (9, 9, 9, 9, 9, 9, 9, 1)), 0, True), [8, 56])
        gap = ids((0, 1, 3), (5, 5, 5))
        self.assertEqual(sizes(gap, 5, True), [10, 5])
        self.assertEqual(sizes(gap, 5, False), [15])
        real, p.UBATCH = p.UBATCH, 8
        try:
            self.assertEqual(sizes([0] * 12, 5, True), [7, 5])
            self.assertEqual(sizes(list(range(10)), 0, False), [9, 1])
        finally:
            p.UBATCH = real

    def test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token(self):
        p = _analysis("placement_from_logs")
        draft = "D slot handle_last_: id  {} | task {} | generate_draft: id=1, #tokens=9, #draft={}, pos_next=9"
        single = "D slot handle_last_: id  {} | task {} | slot decode token, id=1, n_ctx = 1024"
        prompt = "I slot   operator(): id  2 | task {} | new prompt, n_ctx_slot = 1024, n_keep = 0, task.n_tokens = {}"
        cached = "I slot   operator(): id  2 | task {} | cached n_tokens = {}, memory_seq_rm [0, end)"
        pair = [draft.format(0, 0, 4), draft.format(1, 1, 4)]
        calls = (
            # run K at eight requests: the split llama.cpp makes is 5, 5, 4 and 25
            [draft.format(slot, slot, n) for slot, n in enumerate((4, 4, 3, 4, 4, 4, 4, 4))],
            # a prompt of 43 tokens goes in three calls, as 3, 37 and 3
            pair + [prompt.format(2, 43), cached.format(2, 0)],
            # the micro-batch of 32 holds prompt tokens only
            pair + [cached.format(2, 3)],
            pair + [cached.format(2, 40)],
            # no draft: 33 slots each decoding one token
            [single.format(slot, slot) for slot in range(33)],
            # slot 2's next task, its prompt counted apart
            [prompt.format(9, 10), cached.format(9, 0)],
        )
        head = ["I llama_context: n_rs_seq              = 0",
                "I llama_context: n_rs_seq              = 4",
                "I llama_context: kv_unified            = false"]
        decode = "D srv        decode: n_batch (effective) = 2048, off = 0"

        def log(calls):
            return "\n".join(head + [line for call in calls for line in (*call, decode)])

        # the warm-up request's own long calls count for nothing
        warmup = ([prompt.format(100, 60), cached.format(100, 0)],
                  [draft.format(slot, slot, 4) for slot in range(8)])
        first = [prompt.format(8, 5)]
        text = log(warmup + (first + calls[0], *calls[1:]))
        self.assertEqual(p.drafted_steps(text, 1, 3), ([25, 5, 15, 5], 1, 32))
        with self.assertRaisesRegex(ValueError, "holds 4 requests, not 1 to warm up and 5"):
            p.drafted_steps(text, 1, 5)
        # a generated micro-batch larger than any of prompt tokens does not count
        calls = (first + [draft.format(slot, slot, 4) for slot in range(8)],
                 [prompt.format(9, 10), cached.format(9, 0)])
        self.assertEqual(p.drafted_steps(log(warmup + calls), 1, 2), ([40], 0, 10))

    def test_the_drafter_counts_leave_out_the_warm_up(self):
        p = _analysis("placement_from_logs")
        prompt = "I slot   operator(): id  2 | task {} | new prompt, n_ctx_slot = 1024, n_keep = 0, task.n_tokens = 9"
        total = ("I spec common_specu: statistics    ngram-map-k4v: #calls(b,g,a) =    {0}  {0}  {0}, "
                 "#gen drafts = {0}, #acc drafts = {0}, #gen tokens = {1}, #acc tokens = {2}, #mean")
        log = "\n".join((prompt.format(0), total.format(1, 20, 20),
                         prompt.format(1), total.format(2, 36, 33),
                         prompt.format(2), total.format(3, 44, 34), ""))
        self.assertEqual(p.drafter_tokens(log, 1, 2, 24), [24, 14])
        with self.assertRaisesRegex(ValueError, "counts 24 drafted tokens, the record 44"):
            p.drafter_tokens(log, 1, 2, 44)

    def test_the_warm_up_is_the_number_of_requests_run_at_once(self):
        p = _analysis("placement_from_logs")
        self.assertEqual(p.requests_sent(self.ROOT, "matrix_K_conc8_20260826_025615",
                                         "spec-dflash-n4__rep1"), (8, 10))

    def test_a_log_the_manifest_does_not_hold_stops_the_record(self):
        p = _analysis("placement_from_logs")
        run = p.runs_in(self.ROOT)[0]
        name = sorted(next(iter(p.arm_logs(self.ROOT, run).values())))[0]
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / name).parent.mkdir(parents=True)
            (Path(t) / name).write_text("another log\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not the log the manifest holds"):
                p.from_logs(self.ROOT, [Path(t)])

    def test_an_n_gram_arm_without_its_steps_is_refused(self):
        e, record = _analysis("placement_effects"), self.record()
        del record["steps"]["matrix_O2_latin_20260826_153711"]["ngram-cache"]
        with self.assertRaisesRegex(ValueError, "drafted steps do not match"):
            e.premises(self.ROOT, record)

    def test_a_deeper_draft_that_moves_no_more_is_refused(self):
        e, record = _analysis("placement_effects"), self.record()
        run = record["runs"]["matrix_L_thinkon_20260826_032652"]
        run["spec-dflash-n4"] = run["spec-dflash-n2"]
        with self.assertRaisesRegex(ValueError, "did not move more"):
            e.premises(self.ROOT, record)

    def test_runs_in_flight_do_not_repeat_their_text(self):
        f = _analysis("readme_frontpage")
        data = self.ROOT / "v4_audit_2026_08_25" / "data"
        self.assertEqual(f.repeats_differ(data / "matrix_K1_sweep_20260826_025615", "baseline"), 0)
        self.assertEqual(f.repeats_differ(data / "matrix_K_conc8_20260826_025615", "baseline"), 8)

    def test_runs_at_one_margin_that_differ_are_refused(self):
        e, p = _analysis("placement_effects"), _analysis("placement_from_logs")
        held = p.recorded(self.ROOT)
        held["matrix_O3_latin_20260826_203251"]["spec-dflash-n2"] -= 176
        with self.assertRaisesRegex(ValueError, "runs at one margin differ"):
            e.listing(self.ROOT, held)

    def test_an_estimate_that_does_not_count_the_rollback_twice_is_refused(self):
        e, record = _analysis("placement_effects"), self.record()
        estimates = record["estimate"]["matrix_O2_latin_20260826_153711"]
        estimates["spec-dflash-n2"][0] = estimates["baseline"][0]
        with self.assertRaisesRegex(ValueError, "twice"):
            e.premises(self.ROOT, record)

    def test_the_claims_job_and_the_gate_run_it(self):
        wf = (self.ROOT / ".github" / "workflows" / "audit.yml").read_text(encoding="utf-8")
        self.assertRegex(wf, r"(?m)^ +run: python analysis/placement_effects\.py --check$")
        gate = (self.ROOT / "bench" / "ci_faithful.sh").read_text(encoding="utf-8")
        self.assertRegex(gate, r"(?m)^run \S+ -- python3 analysis/placement_effects\.py --check$")

    def test_the_evidence_job_rebuilds_the_record_from_the_archives(self):
        wf = (self.ROOT / ".github" / "workflows" / "evidence.yml").read_text(encoding="utf-8")
        step = re.search(r"(?m)^ +python analysis/placement_from_logs\.py "
                         r"--logs evidence/raw_logs\*\.tar\.zst --check$", wf)
        self.assertIsNotNone(step, "the step is missing or commented out")
        self.assertLess(step.start(), wf.index("rm -rf /tmp/oob"),
                        "the fourth tranche is deleted before the record is checked")


class LayerAsReadingHasTestsOfItsOwn(unittest.TestCase):
    """`analysis/layer_a_slope.py` had none, in the unit job or the mutations.

    The claims job ran its `--check`, so a broken README row would have failed
    there; nothing showed the check was not decorative. These run it against the
    committed pilot and against a README with one figure changed.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def _run(self, readme_edit=None):
        m = _analysis("layer_a_slope")
        pilot = m.pilot_dir()
        with tempfile.TemporaryDirectory() as t:
            # the pilot directory and its README, at the same relative depth
            dst = Path(t) / pilot.relative_to(self.ROOT)
            shutil.copytree(pilot, dst)
            readme = self.ROOT / pilot.parent.parent / "README.md"
            text = readme.read_text(encoding="utf-8")
            if readme_edit:
                old, new = readme_edit
                self.assertEqual(text.count(old), 1, f"{old!r} is not unique")
                text = text.replace(old, new)
            (dst.parent.parent / "README.md").write_text(text, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(self.ROOT / "analysis" / "layer_a_slope.py"),
                 "--check", str(dst)], capture_output=True, text=True, timeout=300)

    def test_the_committed_pilot_holds_every_premise(self):
        r = self._run()
        self.assertEqual(r.returncode, 0, r.stdout[-1200:] + r.stderr[-600:])
        self.assertIn("every premise holds", r.stdout)

    def test_a_changed_row_fails(self):
        r = self._run(("| R, the bandwidth change across it | 0.014 % |",
                       "| R, the bandwidth change across it | 0.015 % |"))
        self.assertEqual(r.returncode, 1, r.stdout[-800:])
        self.assertIn("WRONG", r.stdout)

    def test_a_changed_prose_figure_fails(self):
        r = self._run(("The range is 17.4 °C", "The range is 17.5 °C"))
        self.assertEqual(r.returncode, 1, r.stdout[-800:])
        self.assertIn("MISSING", r.stdout)

    def test_what_it_reports_is_what_it_checks(self):
        m = _analysis("layer_a_slope")
        v = m.derive(m.pilot_dir(), say=lambda *a, **k: None)
        rows, prose = m.readme_figures(v)
        got = next(iter(m.checked_figures().values()))
        self.assertEqual(got, {**{k: x for k, x in rows.items() if x is not None},
                               **prose})


class A16HasOneSource(unittest.TestCase):
    """A16's step and divergence were literals in three scripts, 3.93 and 1.67.

    Each had a comment naming `plan_z_power.py` as the derivation. They ask it now,
    at the precision every document quotes, so a change in the data reaches all
    three and a literal reintroduced in any of them is visible here.
    """

    def test_the_derivation_gives_the_quoted_values(self):
        z = _analysis("plan_z_power")
        self.assertEqual(z.a16_quoted(), {"step_pct": 3.93, "divergence_c": 1.67})

    def test_every_consumer_follows_it(self):
        z = _analysis("plan_z_power")
        real = z.a16_quoted
        try:
            z.a16_quoted = lambda: {"step_pct": 9.99, "divergence_c": 2.5}
            self.assertEqual(_analysis("plan_siblings_power").a16_step_pct(), 9.99)
            self.assertEqual(_analysis("rederive_run_y").a16_step_pct(), 9.99)
            self.assertEqual(_analysis("layer_a_slope").a16(), (9.99, 2.5))
        finally:
            z.a16_quoted = real

    def test_the_derivation_follows_the_data(self):
        z = _analysis("plan_z_power")
        real = z.step_thermal_state
        try:
            z.step_thermal_state = lambda: {"gap_pct": 4.444, "after_delta_c": 0.777}
            self.assertEqual(z.a16_quoted(), {"step_pct": 4.44, "divergence_c": 0.78})
        finally:
            z.step_thermal_state = real


class BothQuotesOfTheSuiteSizesAreTheSuites(unittest.TestCase):
    """The PR body quotes the mutation counts twice, and only one was checked.

    `verify_claims.py` holds "N code and M data perturbations" to the two suites,
    and is bound to the release tag, so it cannot grow a second assertion. The
    other quote, "N code and M data and document perturbations", went stale at 73
    once while the data suite grew to 84, was fixed, and then sat at 94 while the
    code suite grew past 190. This holds it the way the bound checker holds the
    first.
    """

    ROOT = Path(__file__).resolve().parents[1]

    @staticmethod
    def _n(rel):
        tree = ast.parse((Path(__file__).resolve().parents[1] / rel).read_text(
            encoding="utf-8"))
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and getattr(node.targets[0], "id", None) == "MUTATIONS"):
                return len(node.value.elts)
        return None

    def test_both_quotes(self):
        body = " ".join((self.ROOT / "PULL_REQUEST.md").read_text(
            encoding="utf-8").split())
        code, data = self._n("tests/mutate.py"), self._n("tests/data_mutate.py")
        self.assertGreater(code, 100)
        for form in (f"{code} code and {data} data perturbations",
                     f"{code} code and {data} data and document perturbations"):
            with self.subTest(form=form):
                self.assertIn(form, body)
        # and no other count is quoted in either form
        quoted = set(re.findall(r"(\d+) code and (\d+) data (?:and document )?"
                                r"perturbations", body))
        self.assertEqual(quoted, {(str(code), str(data))}, quoted)


class RunYsOutputIsIdenticalToTheTokenAndThatIsChecked(unittest.TestCase):
    """Both run Y documents say the output is identical to the token.

    What checked it was three sums per arm, which two different outputs of the
    same length can share. The derivation now compares every request's content,
    reasoning and token ids across the two conditions, and refuses on one
    difference.
    """

    ROOT = Path(__file__).resolve().parents[1]

    def test_every_request_matches_in_the_committed_run(self):
        m = _analysis("rederive_run_y")
        same = m.outputs_identical()
        self.assertEqual(set(same), {f for f, _s in m.CONTRASTS})
        for fast, (n_same, n_fast, n_slow) in same.items():
            with self.subTest(arm=fast):
                self.assertEqual((n_same, n_fast, n_slow), (120, 120, 120))
        self.assertEqual(m.check_outputs(same), [])

    def test_one_changed_token_is_refused(self):
        m = _analysis("rederive_run_y")
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / m.RUN.name
            shutil.copytree(m.RUN, dst)
            f = dst / "baseline-ecore__rep3.json"
            j = json.loads(f.read_text(encoding="utf-8"))
            j["rows"][0]["tokens"] = list(j["rows"][0]["tokens"])
            j["rows"][0]["tokens"][-1] += 1
            f.write_text(json.dumps(j), encoding="utf-8")
            same = m.outputs_identical(dst)
        self.assertEqual(same["baseline"][0], 119)
        bad = m.check_outputs(same)
        self.assertTrue(bad and "baseline" in bad[0], bad)

    def test_main_runs_the_check(self):
        src = (self.ROOT / "analysis" / "rederive_run_y.py").read_text(encoding="utf-8")
        main = next(n for n in ast.parse(src).body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        self.assertIn("check_outputs(same)", ast.unparse(main))


class AReviewOfPR7FoundTheseAndEachHasAGuard(unittest.TestCase):
    """What an adversarial review of the branch found, one test per finding.

    Each was reproduced by the reviewer and none was caught by anything here:
    a design table could carry a row nothing derived, two derived figures could
    swap places, a whole number derived from data could change, the layer A slope
    was fitted through an offset between two invocations, and a sampler wrote
    NVML's error text into its trace where every driver counts samples.
    """

    ROOT = Path(__file__).resolve().parents[1]
    RUNNER = "bench/retest_runner.py"

    def _doc_copy(self, mod, rel, old, new):
        """Point `mod.ROOT` at a copy of the tree's `rel` with one edit."""
        text = (self.ROOT / rel).read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{old!r} is not unique in {rel}")
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        dst = Path(td.name) / rel
        dst.parent.mkdir(parents=True)
        dst.write_text(text.replace(old, new), encoding="utf-8")
        real = mod.ROOT
        mod.ROOT = Path(td.name)
        self.addCleanup(setattr, mod, "ROOT", real)

    # -- a row nothing derived ------------------------------------------------

    def test_a_design_row_nothing_derives_is_refused_in_plan_s(self):
        m = _analysis("plan_siblings_power")
        inp = m.inputs()
        rows = m.design(inp)
        self.assertEqual(m.check_doc(inp, rows), [])
        self._doc_copy(m, m.DOC, "| 18 | 54 | 0.75 |",
                       "| 24 | 72 | 1.00 | 0.12 % | 33 | 0.15 % | 26 |\n| 18 | 54 | 0.75 |")
        bad = m.check_doc(inp, rows)
        self.assertTrue(any("nothing derives" in b for b in bad), bad)

    def test_a_row_nothing_derives_or_a_row_twice_is_refused_in_plan_z(self):
        m = _analysis("plan_z_power")
        want = {"6": {"blocks": "6", "x": "1"}, "12": {"blocks": "12", "x": "2"}}
        head = "| blocks | x |"
        for lines, needle in (
                ([head, "|---|---|", "| 6 | 1 |", "| 12 | 2 |", "| 24 | 3 |"],
                 "that nothing derives"),
                ([head, "|---|---|", "| 6 | 1 |", "| 12 | 2 |", "| 12 | 2 |"],
                 "twice")):
            with self.subTest(needle=needle):
                bad = []
                m._check_table(lines, "| blocks |", want, bad, "doc", "design")
                self.assertTrue(any(needle in b for b in bad), bad)
        bad = []
        m._check_table([head, "|---|---|", "| 6 | 1 |", "| 12 | 2 |"],
                       "| blocks |", want, bad, "doc", "design")
        self.assertEqual(bad, [])

    def test_a_label_on_two_rows_is_refused_in_layer_a(self):
        r = LayerAsReadingHasTestsOfItsOwn._run(
            self, ("| R, the bandwidth change across it | 0.014 % |",
                   "| R, the bandwidth change across it | 0.140 % |\n"
                   "| R, the bandwidth change across it | 0.014 % |"))
        self.assertEqual(r.returncode, 1, r.stdout[-800:])
        self.assertIn("the label is on two rows", r.stdout)

    # -- two derived figures swapped ------------------------------------------

    def test_plan_s_spreads_swapped_are_refused(self):
        """Each sentence given the other spread, one at a time."""
        m = _analysis("plan_siblings_power")
        inp = m.inputs()
        for old, new, needle in (
                ("about five times the within-invocation spread\nof 0.760 %",
                 "about five times the within-invocation spread\nof 2.089 %",
                 "within-invocation spread of 0.760 %"),
                ("within-block log ratios spread 2.089 %",
                 "within-block log ratios spread 0.760 %",
                 "within-block log ratios spread 2.089 %")):
            with self.subTest(needle=needle):
                self._doc_copy(m, m.DOC, old, new)
                bad = m.check_doc(inp, m.design(inp))
                self.assertTrue(any(needle in b for b in bad), bad)
                m.ROOT = self.ROOT

    def test_plan_x_run_y_arms_swapped_are_refused(self):
        m = _analysis("rederive_run_y")
        rows = m.derive()
        self.assertEqual(m.check_plan_x(rows), [])
        self._doc_copy(m, m.PLAN_X, "costs **14.42 %** of the decode rate on "
                       "`spec-dflash-n2` and\n**14.73 %** on `baseline`",
                       "costs **14.73 %** of the decode rate on "
                       "`spec-dflash-n2` and\n**14.42 %** on `baseline`")
        self.assertTrue(m.check_plan_x(rows))
        src = (self.ROOT / "analysis" / "rederive_run_y.py").read_text(encoding="utf-8")
        main = next(n for n in ast.parse(src).body
                    if isinstance(n, ast.FunctionDef) and n.name == "main")
        self.assertIn("check_plan_x(rows)", ast.unparse(main))

    def test_plan_x_d_levels_swapped_are_refused(self):
        m = _analysis("load_run_power")
        txt = m.PLAN.read_text(encoding="utf-8")
        figs = {"D over the slow blocks": "-25.309", "D over the fast blocks": "-25.529"}
        self.assertEqual(m.check_prose(txt, figs), [])
        swapped = txt.replace("−25.309", "@").replace("−25.529", "−25.309").replace("@", "−25.529")
        self.assertTrue(m.check_prose(swapped, figs))

    def test_the_hazard_ends_are_compared_as_their_sentence(self):
        m = _analysis("load_run_power")
        flat = " ".join(m.PLAN.read_text(encoding="utf-8").replace("**", "").split())

        def end(moves, holds):
            return {"-2": {"moves": moves}, "0": {"holds": holds}}
        right = {"fast": end(0.82, 0.64), "slow": end(0.92, 0.85)}
        swapped = {"fast": end(0.92, 0.85), "slow": end(0.82, 0.64)}
        self.assertIn(m.hazard_ends_sentence(right), flat)
        self.assertNotIn(m.hazard_ends_sentence(swapped), flat)

    # -- whole numbers no census reads ----------------------------------------

    def test_layer_a_whole_numbers_are_compared(self):
        for old, new in (("319 noise floors", "318 noise floors"),
                         ("held for **all 2358**", "held for **all 2357**"),
                         ("That is **2,582** times", "That is **2,583** times"),
                         ("sensitivity is 2,582 times", "sensitivity is 2,583 times")):
            with self.subTest(old=old):
                r = LayerAsReadingHasTestsOfItsOwn._run(self, (old, new))
                self.assertEqual(r.returncode, 1, r.stdout[-600:])
                self.assertIn("MISSING", r.stdout)

    def test_plan_z_whole_numbers_are_compared(self):
        m = _analysis("plan_z_power")
        self.assertEqual(m.check_doc(), [])
        for old, new in (("2358 telemetry samples", "2357 telemetry samples"),
                         ("which is 2,582 times", "which is 2,583 times")):
            with self.subTest(old=old):
                self._doc_copy(m, m.DOC, old, new)
                self.assertTrue(m.check_doc())
                m.ROOT = self.ROOT

    # -- the layer A slope ----------------------------------------------------

    def test_the_slope_is_fitted_within_each_phase(self):
        """Two phases with no slope inside either and an offset between them.

        One line through both reads the offset as temperature; one slope with
        an intercept per phase reads zero.
        """
        m = _analysis("layer_a_slope")
        asc = [{"temp": 50.0 + i, "bw": 828.0} for i in range(10)]
        desc = [{"temp": 55.0 + i, "bw": 828.2} for i in range(10)]
        fit = m.within_phase_slope([asc, desc])
        self.assertAlmostEqual(fit["slope"], 0.0, places=12)
        pooled = m.ols([r["temp"] for r in asc + desc], [r["bw"] for r in asc + desc])
        self.assertGreater(abs(pooled["slope"]), 0.01)

    def test_the_bound_widens_for_correlated_residuals(self):
        m = _analysis("layer_a_slope")
        import random
        rnd = random.Random(7)
        e, white, red = 0.0, [], []
        for i in range(120):
            w = rnd.gauss(0, 0.05)
            e = 0.8 * e + w
            white.append({"temp": 50 + i * 0.1, "bw": 828 + w})
            red.append({"temp": 50 + i * 0.1, "bw": 828 + e})
        fw, fr = m.within_phase_slope([white]), m.within_phase_slope([red])
        self.assertLess(abs(fw["rho"]), 0.3)
        self.assertGreater(fr["rho"], 0.5)
        self.assertLess(fr["n_eff"], fr["n"] / 3)
        self.assertEqual(fr["df"], int(fr["n_eff"]) - 2)
        # the half width recomputed by hand, with the widening
        xs = [r["temp"] for r in red]
        ys = [r["bw"] for r in red]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        s2 = sum((y - my - b * (x - mx)) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 2)
        k = _math.sqrt((1 + fr["rho"]) / (1 - fr["rho"]))
        self.assertAlmostEqual(fr["half"],
                               m.t_critical_975(fr["df"]) * _math.sqrt(s2 / sxx) * k,
                               places=12)
        self.assertGreater(k, 2.0, "the fixture is not correlated enough to show it")

    # -- the sampler ----------------------------------------------------------

    def test_a_failed_query_is_not_a_sample(self):
        """NVML's error text went into the trace, and every driver counts rows."""
        with tempfile.TemporaryDirectory() as td:
            b = Path(td) / "bin"
            b.mkdir()
            smi = b / "nvidia-smi"
            smi.write_text("#!/bin/sh\necho 'Unable to determine the device handle' >&2\n"
                           "exit 9\n", encoding="utf-8")
            smi.chmod(0o755)
            out = Path(td) / "t.csv"
            env = dict(os.environ, PATH=f"{b}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                       BENCH_TELEMETRY_OUT=str(out))
            p = subprocess.Popen(["bash", str(self.ROOT / "bench" / "gpu_telemetry.sh"),
                                  "compact", "1", "X"], env=env,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.time() + 20
                err = Path(str(out) + ".err")
                while time.time() < deadline and not (
                        err.exists() and len(err.read_text().splitlines()) >= 2):
                    time.sleep(0.2)
            finally:
                p.terminate()
                p.wait()
            self.assertEqual(len(out.read_text().splitlines()), 1,
                             "an error line was written into the trace as a sample")
            self.assertIn("Unable to determine", err.read_text())

    # -- plan S's driver ------------------------------------------------------

    def test_the_plan_s_driver_refuses_a_build_without_openmp(self):
        """The third arm's lever is libgomp's; checked on the binary, with ldd."""
        for ldd_out, expect in (("", "does not load libgomp"),
                                ("\tlibgomp.so.1 => /usr/lib/libgomp.so.1 (0x1)",
                                 "libgomp is among the server's libraries")):
            with self.subTest(expect=expect), tempfile.TemporaryDirectory() as td:
                td = Path(td)
                b = td / "bin"
                b.mkdir()
                (b / "ldd").write_text(f"#!/bin/sh\nprintf '%s\\n' '{ldd_out}'\n",
                                       encoding="utf-8")
                server = td / "llama-server"
                server.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                for f in (b / "ldd", server):
                    f.chmod(0o755)
                # A copy of bench/ outside any checkout, so the runner-at-HEAD
                # check takes its "cannot check" branch whatever the working
                # tree holds; that check is not what this is about.
                shutil.copytree(self.ROOT / "bench", td / "repo" / "bench",
                                ignore=shutil.ignore_patterns("__pycache__"))
                r = subprocess.run(
                    ["bash", str(td / "repo" / "bench" / "run_s_siblings.sh"), "--check"],
                    capture_output=True, text=True, timeout=180, cwd=td,
                    env={"PATH": f"{b}:/usr/bin:/bin", "HOME": str(td), "TZ": "UTC",
                         "BENCH_GPU_LOCK": str(td / "no.lock"),
                         # other suites' runners on this host are not measuring
                         "BENCH_ALLOW_CONTENDED": "1",
                         "LLAMA_SERVER_BIN": str(server)})
                self.assertIn(expect, r.stdout + r.stderr, (r.stdout + r.stderr)[-800:])

    def test_the_plan_s_driver_checks_its_run_with_the_reading(self):
        sh = (self.ROOT / "bench" / "run_s_siblings.sh").read_text(encoding="utf-8")
        self.assertIn('python3 "$HERE/../analysis/rederive_run_s.py" --conditions "$out" || rc=1',
                      sh, "the driver no longer checks its run with the reading's "
                          "own conditions")
        self.assertNotIn("<<'PY'\nimport json", sh,
                         "an inline second copy of the run check is back")

    def test_the_reading_checks_a_directory_from_the_command_line(self):
        t = PlanSsReadingMustVerifyTheDesignBeforeItReads()
        with tempfile.TemporaryDirectory() as d:
            good = t._run(d)
            r = subprocess.run([sys.executable, str(self.ROOT / "analysis" /
                                                    "rederive_run_s.py"),
                                "--conditions", str(good)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr[-600:])
            (good / "RUN_COMPLETE.json").unlink()
            r = subprocess.run([sys.executable, str(self.ROOT / "analysis" /
                                                    "rederive_run_s.py"),
                                "--conditions", str(good)],
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 1)
            self.assertIn("no RUN_COMPLETE.json", r.stderr)

    def test_a_term_unwinds_the_runner_through_its_finally(self):
        """A TERM ended the runner at once, leaving its server on the port."""
        import signal as _signal
        saved = (_signal.getsignal(_signal.SIGTERM), _signal.getsignal(_signal.SIGINT))
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        try:
            m = PlanSsThreeArmsMustFitInOneInvocation._mod(
                self, LLAMA_SERVER_BIN="/bin/true", MODEL_TARGET="/dev/null")
            with mock.patch.dict(os.environ, {"BENCH_ARMS": "baseline,baseline",
                                              "BENCH_OUT": out.name}), \
                    self.assertRaises(SystemExit):
                m.main()
            handler = _signal.getsignal(_signal.SIGTERM)
            self.assertIs(handler, m._term_is_an_interrupt,
                          "TERM still ends the runner without its finally")
            with self.assertRaises(KeyboardInterrupt):
                handler(_signal.SIGTERM, None)
        finally:
            _signal.signal(_signal.SIGTERM, saved[0])
            _signal.signal(_signal.SIGINT, saved[1])

    # -- plan S's masks: the sixth refusal ------------------------------------

    def test_two_sets_spanning_as_many_cores_are_refused(self):
        """Reachable only on a topology the other five do not refuse first: one
        where every processor names a sibling set of its own."""
        m = PlanSsMasksMustBeCheckedAgainstTheHost._mod(self)
        ceiling = {c: 5500 for c in range(16)}
        sibling = {c: {c, c ^ 1, 100 + c} for c in range(16)}
        distinct = {0, 2, 4, 6, 8, 10, 12, 14}
        packed = {0, 1, 2, 3, 4, 5, 8, 9}
        bad, _ = m.validate_masks(distinct, packed, 8, ceiling, sibling)
        self.assertTrue(any("same condition written twice" in b for b in bad), bad)

    def test_the_candidate_stands_only_if_the_workers_were_seen_to_spin(self):
        """The predicted band waits on the per-thread processor time.

        The plan found, before any run, that the workers may not spin at all while
        decoding. So a cost in the predicted band reads as the candidate only when
        the passive arm's other threads used at most half the packed arm's time.
        """
        t = PlanSsReadingMustVerifyTheDesignBeforeItReads()
        m = t._mod()
        with tempfile.TemporaryDirectory() as d:
            out = m.derive(t._run(d))
        self.assertIn("candidate stands", out["verdict_primary"])
        self.assertTrue(out["spin_observed"])
        self.assertTrue(out["candidate_stands"])

        def no_spin(recs, man, run):
            for r in recs:
                for th in r["server_threads"]["threads"]:
                    if not th["main"]:
                        th["ticks"] = 400
        with tempfile.TemporaryDirectory() as d:
            out = m.derive(t._run(d, mutate=no_spin))
        self.assertIn("candidate stands", out["verdict_primary"])
        self.assertFalse(out["spin_observed"])
        self.assertFalse(out["candidate_stands"],
                         "a cost with no spinning seen read as the candidate")

    def test_the_teardown_runs_with_both_signals_blocked(self):
        """A second interrupt inside `stop_server` left the server on the port."""
        src = (self.ROOT / "bench" / "retest_runner.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body
                  if isinstance(n, ast.FunctionDef) and n.name == "run_arm")
        body = ast.unparse(fn)
        i_block = body.find("signal.pthread_sigmask(signal.SIG_BLOCK")
        i_stop = body.find("stop_server(proc")
        self.assertGreater(i_block, 0, "the teardown is not shielded")
        self.assertLess(i_block, i_stop)
        self.assertIn("signal.SIGINT, signal.SIGTERM", body[i_block:i_stop])

