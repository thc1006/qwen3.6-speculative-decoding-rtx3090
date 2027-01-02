"""Prove the test suite has teeth.

Runs in a MIRROR of the tree, never in place. The first version edited the real
source files and restored them in a `finally`, which does not run when the
process is killed - `timeout`, a `pkill`, a cancelled CI job - and which also
clobbers any edit made to the same file while it holds its backup. Both
happened: `bench/retest_runner.py` was committed with
`body.pop("ignore_eos", None)` where it should read `body["ignore_eos"] = True`,
and `analysis/extract_checkpoint_timers.py` silently lost its `with open(...)`.
`tests/test_harness_invariants.EveryPublishedFixIsStillHere` exists because of
the first and caught it.

A green suite on correct code says nothing about the suite. This breaks each fix
in turn — restoring the exact defect that was published — and requires the test
guarding it to fail. If a mutation survives, the guard is decorative and this
exits non-zero.

One mutation already escaped when this was first run: reverting the completeness
check was masked by an independent tag-set check, so the count check itself was
untested. The isolating fixture in `test_uniform_truncation_fails_on_the_row_count_alone`
exists because of that.

Run: python tests/mutate.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# There is no sidecar any more. Mutations run in a mirror under a temporary
# directory, so an interrupted run leaves the real checkout untouched and there
# is nothing to recover. The recovery path that used to live here read a
# relative path out of `.mutate-in-progress` and wrote it under ROOT without
# resolving it first, which a stale or crafted `../..` entry could have used to
# write outside the repository - a fail-open recovery for a failure mode the
# mirror removed.

# (description, file, correct fragment, defect to restore, test that must fail)
MUTATIONS = [
    # --- run W2's preparation -----------------------------------------------
    ("the W driver hardcodes its run label again, so a second invocation pools",
     "bench/run_w_williams.sh",
     '    out="$BENCH/matrix_${LABEL}_s${session}_$STAMP"',
     '    out="$BENCH/matrix_W_s${session}_$STAMP"',
     "tests.test_harness_invariants.ASecondInvocationMustNotPoolWithTheFirst"),
    ("the run label stops being validated, so a glob character reaches find",
     "bench/run_w_williams.sh",
     '    *[!A-Za-z0-9]*|"") echo "BENCH_RUN_LABEL must be alphanumeric" >&2; exit 1;;',
     "    zzzz_never_matches) : ;;",
     "tests.test_harness_invariants.ASecondInvocationMustNotPoolWithTheFirst"),
    # --- the fifth review's findings ----------------------------------------
    # Each fix below shipped with a test and none of them shipped with a
    # mutation, so nothing had shown the tests were not decorative. That is the
    # contract this file opens with, applied to the batch that answered the
    # review rather than only to the batches before it.
    ("the concurrent path stops passing the arm's hard-cap treatment",
     "bench/retest_runner.py",
     "pool.submit(chat, sysmsg, usermsg, hardcap=hardcap)",
     "pool.submit(chat, sysmsg, usermsg, hardcap=False)",
     "tests.test_harness_invariants."
     "TheConcurrentPathMustSendTheSameTreatmentAsTheSequentialOne"),
    ("`chat` takes a hard-cap default again, so a missed argument is silent",
     "bench/retest_runner.py",
     "def chat(system: str, user, *, hardcap: bool) -> dict:",
     "def chat(system: str, user, *, hardcap: bool = False) -> dict:",
     "tests.test_harness_invariants."
     "TheConcurrentPathMustSendTheSameTreatmentAsTheSequentialOne"),
    ("the census files a one- or two-value table as carrying none",
     "analysis/table_coverage.py",
     'elif t["value_cells"] == 0:',
     'elif t["value_cells"] < 3:',
     "tests.test_harness_invariants.TheCensusMustNotDropASmallTable"),
    ("the census asks whether a table is parsed before whether it has values",
     "analysis/table_coverage.py",
     '            if (rel, t["header"]) in EXCLUDED_TABLES:\n',
     '            if any(rel == doc and hn.startswith(norm(p)) for doc, p in known):\n'
     '                covered.append(t)\n'
     '            elif (rel, t["header"]) in EXCLUDED_TABLES:\n',
     "tests.test_harness_invariants.TheCensusMustNotDropASmallTable"),
    ("an extractor becomes unbounded again",
     "analysis/rederive_from_logs.py",
     "                           timeout=EXTRACTOR_TIMEOUT_S)",
     "                           )",
     "tests.test_harness_invariants.TheExtractorsMustBeBounded"),
    ("the host sampler picks its roots by searching every command line",
     "bench/host_guard.py",
     "                roots = {pid for pid, (_, _c, argv) in proc.items()\n"
     "                         if _benchmark_name(argv, _proc_cwd(pid))}",
     '                _own = ("retest_runner.py", "llama-server", "llama-bench")\n'
     "                roots = {pid for pid, (_, cmd, _a) in proc.items()\n"
     "                         if any(n in cmd for n in _own)}",
     "tests.test_harness_invariants.TheTelemetryGapA16NamesMustBeReal"),
    # The test below had no mutation of its own, and master went red on it when
    # the runner image changed: its stand-in was a copy of `/bin/sleep`, which
    # on Ubuntu 26.04 is a multi-call binary that dispatches on argv[0] and so
    # never ran under the name. A guard whose fixture can silently stop
    # producing the thing it guards needs a mutation to show it still bites.
    ("ownership walks from init, so a stranger's llama-server counts as ours",
     "bench/host_guard.py",
     "        own, stack = set(), [os.getpid()]",
     "        own, stack = set(), [1]",
     "tests.test_harness_invariants.AStrangersBenchmarkIsInterferenceNotOurs"
     ".test_a_process_that_is_not_a_descendant_is_reported"),
    ("a stranger's llama-server stops being recognised as a benchmark",
     "bench/host_guard.py",
     '_BENCH_EXE = ("llama-server", "llama-bench")',
     '_BENCH_EXE = ("llama-bench",)',
     "tests.test_harness_invariants.AStrangersBenchmarkIsInterferenceNotOurs"
     ".test_a_process_that_is_not_a_descendant_is_reported"),
    ("a probe stopped with SIGTERM leaks its worktree again",
     "analysis/table_coverage.py",
     "    _unwind_on_signal(stack)\n",
     "",
     "tests.test_harness_invariants.AKilledProbeMustNotLeaveItsWorktree"),
    ("the cell probe stops re-checking its control after the work",
     "analysis/table_coverage.py",
     "        _after_bad = (end_fails != base_fails or end_n != base_n\n"
     '                      or (end_rc != 0 and not _CTRL["allowed"]))\n'
     '        _CTRL["after"] = _after_bad\n'
     "        if _after_bad:",
     "        _after_bad = False\n"
     '        _CTRL["after"] = _after_bad\n'
     "        if _after_bad:",
     "tests.test_harness_invariants.AProbeMustCheckItsControlAtBothEnds"),
    ("the publisher calls a character count a byte count again",
     "tools/publish_pr_body.py",
     '        print(f"live body matches {SOURCE.name}: {len(want)} characters, "\n'
     "              f\"{len(want.encode('utf-8'))} bytes\")",
     '        print(f"live body matches {SOURCE.name}: {len(want)} bytes")',
     "tests.test_harness_invariants.ThePublishToolMustParseAndVerify"),
    # The anchor was three lines two tests share verbatim, so it matched twice
    # and `replace(..., 1)` mutated whichever came first. `edit_doc` already
    # refuses an ambiguous anchor for the same reason; this file did not check,
    # and now does. Extended with the one line that differs between them.
    ("a test replaces time.sleep for the whole process and never restores it",
     "tests/test_harness_invariants.py",
     "        rr.gpu_mem_used_mib = lambda: 16650\n"
     "        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,\n"
     "                                     wait=lambda timeout=None: 0)\n"
     '        self.patch(rr.os, "killpg", lambda *a, **k: None)\n'
     '        self.patch(rr.os, "getpgid", lambda p: 1)\n'
     '        self.patch(rr.time, "sleep", lambda *_a: None)',
     "        rr.gpu_mem_used_mib = lambda: 16650\n"
     "        proc = types.SimpleNamespace(pid=1, returncode=0, poll=lambda: 0,\n"
     "                                     wait=lambda timeout=None: 0)\n"
     '        self.patch(rr.os, "killpg", lambda *a, **k: None)\n'
     '        self.patch(rr.os, "getpgid", lambda p: 1)\n'
     "        rr.time.sleep = lambda *_a: None",
     "tests.test_harness_invariants.NoTestMayLeaveTheStandardLibraryPatched"),
    ("the stub server stops exiting when the process that started it dies",
     "tests/fake_llama_server.py",
     "threading.Thread(target=_exit_when_orphaned, daemon=True).start()",
     "pass  # watchdog removed",
     "tests.test_harness_invariants.TheStubServerMustNotOutliveItsParent"),
    # --- the fourth review's findings, each broken here ---------------------
    ("the perturbation suite stops refusing to run during a measurement",
     "tests/data_mutate.py",
     'host_guard.protect("the data perturbation suite")',
     'pass  # guard removed',
     "tests.test_harness_invariants.TheVerificationSuitesMustRefuseAMeasuringHost"),
    ("benchmark detection goes back to matching anywhere in the command line",
     "bench/host_guard.py",
     "    if exe in _BENCH_EXE:",
     "    if any(n in ' '.join(argv) for n in _BENCH_EXE):",
     "tests.test_harness_invariants.TheVerificationSuitesMustRefuseAMeasuringHost"),
    ("the rerun script goes back to a variable the runner never reads",
     "bench/run_v2_crossover.sh",
     'export LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-',
     'export BENCH_SERVER="${BENCH_SERVER:-',
     "tests.test_harness_invariants.TheRerunScriptsMustBeSelfContainedAndFailClosed"),
    ("the rerun script stops failing when a session fails",
     "bench/run_v3_within.sh",
     '[ -z "$FAILED" ] || { echo "FAIL: sessions failed:$FAILED" >&2; rc=1; }',
     'true',
     "tests.test_harness_invariants.TheRerunScriptsMustBeSelfContainedAndFailClosed"),
    ("re-derivation indexes with a dict comprehension again",
     "analysis/rederive_from_logs.py",
     '    A = index_unique(regenerated, key, f"{label}: regenerated")',
     "    A = {key(r): r for r in regenerated}",
     "tests.test_harness_invariants.RederivationMustNotCollapseOrMiscount"),
    ("re-derivation goes back to counting the gap instead of naming it",
     "analysis/rederive_from_logs.py",
     "if set(missing) != set(expected_missing):",
     "if len(missing) != len(expected_missing):",
     "tests.test_harness_invariants.RederivationMustNotCollapseOrMiscount"),
    ("a completed arm-run may again have no observed target identity",
     "bench/retest_runner.py",
     "    if healthy and not seen_identity:",
     "    if False and not seen_identity:",
     "tests.test_harness_invariants.AHealthyArmRunMustSayWhatItLoaded"),
    ("the workflows lose their named shell, and with it pipefail",
     ".github/workflows/audit.yml",
     "defaults:\n  run:\n    shell: bash\n",
     "",
     "tests.test_harness_invariants.TheWorkflowsMustNameTheirShell"),
    ("extractor double-counts the draft component",
     "analysis/extract_spec_accounting.py",
     "sum(float(a) for a, _ in created) / 1024, 2)",
     "sum(float(a) + (float(b) if b else 0.0) for a, b in created) / 1024, 2)",
     "tests.test_harness_invariants.CheckpointSizeMustNotDoubleCount"),
    ("wait_health accepts a 200 before checking liveness",
     "bench/retest_runner.py",
     """        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"llama-server exited with code {proc.returncode} after "
                f"{time.perf_counter() - t0:.1f}s without becoming healthy")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:""",
     """        try:
            with urllib.request.urlopen(url, timeout=3) as r:""",
     "tests.test_harness_invariants.PortMustBeFreeBeforeSpawn"),
    ("a treatment boolean maps unrecognised values to the default",
     "bench/retest_runner.py",
     '''    sys.exit(f"{name}={raw!r} is not a recognised boolean; use one of "
             f"{sorted(_TRUE)} or {sorted(_FALSE)}")''',
     "    return default",
     "tests.test_harness_invariants.ConfigMustFailClosed"),
    ("a treatment choice maps unrecognised values to the default",
     "bench/retest_runner.py",
     '        sys.exit(f"{name}={v!r} is not one of {sorted(allowed)}")',
     "        return default",
     "tests.test_harness_invariants.ConfigMustFailClosed"),
    ("an out-of-range integer is clamped instead of refused",
     "bench/retest_runner.py",
     '''        sys.exit(f"{name}={v} is out of range "
                 f"[{low}, {\'inf\' if high is None else high}]")''',
     "        v = low",
     "tests.test_harness_invariants.ConfigMustFailClosed"),
    ("a prefix is accepted as the expected library digest",
     "bench/retest_runner.py",
     'if EXPECT_LIB and not re.fullmatch(r"[0-9a-f]{64}", EXPECT_LIB):',
     "if False:",
     "tests.test_harness_invariants.ConfigMustFailClosed"),
    ("only the server impl library is compared between arms",
     "bench/retest_runner.py",
     "    elif libs != _LIB_BASELINE:",
     "    elif False:",
     "tests.test_harness_invariants.TheWholeLibraryMapIsPinned"),
    ("a card that stops answering mid-run counts as settled",
     "bench/retest_runner.py",
     "            unverified = baseline_mib is not None",
     "            unverified = False",
     "tests.test_harness_invariants.TeardownMustNotContaminateTheNextArm"),
    ("a host with no GPU at all is treated as an unverified teardown",
     "bench/retest_runner.py",
     "            unverified = baseline_mib is not None",
     "            unverified = True",
     "tests.test_harness_invariants.TeardownMustNotContaminateTheNextArm"),
    ("one low reading settles the teardown",
     "bench/retest_runner.py",
     "            if ok >= consecutive:",
     "            if True:",
     "tests.test_harness_invariants.TeardownMustNotContaminateTheNextArm"),
    ("the analysis goes back to its own definition of balanced",
     "analysis/paired_blocks.py",
     "    want = sorted(list(range(1, n + 1)) * int(per))",
     "    want = list(range(1, n + 1))",
     "tests.test_harness_invariants.PairedBlocksAgreesWithTheRunner"),
    ("the t critical value falls back to the normal one",
     "analysis/paired_blocks.py",
     "        tail = _betainc(df / 2.0, 0.5, df / (df + mid * mid))",
     "        tail = 0.05 if mid >= 1.959964 else 1.0",
     "tests.test_harness_invariants.PairedBlocksAgreesWithTheRunner"),
    ("only the --opt=value spelling is parsed",
     "analysis/paired_blocks.py",
     "            elif i + 1 < len(argv) and not argv[i + 1].startswith(\"--\"):",
     "            elif False:",
     "tests.test_harness_invariants.PairedBlocksAgreesWithTheRunner"),
    ("staging accepts more than one safetensors index",
     "bench/stage_mtp_source.py",
     "    if len(idx_files) > 1:",
     "    if False:",
     "tests.test_harness_invariants.StagingMustNotDestroyItsSource"),
    ("mirrored ordering stops rejecting odd repeats",
     "bench/retest_runner.py",
     '    if ORDER_MODE == "mirrored" and REPEATS % 2 == 1:',
     "    if False:",
     "tests.test_harness_invariants.OrderingMustBeBalanced"),
    ("completeness falls back to the largest row count seen",
     "analysis/matrix_report.py",
     '    n_prompts = man.get("n_prompts")',
     "    n_prompts = None",
     "tests.test_harness_invariants.StrictAggregationMustRefuseBadRuns"),
    ("staging drops its self-destruction guard",
     "bench/stage_mtp_source.py",
     "    if stage_r == src_r or src_r in stage_r.parents or stage_r in src_r.parents:",
     "    if False:",
     "tests.test_harness_invariants.StagingMustNotDestroyItsSource"),
    ('latin stops validating that its schedule is balanced',
     'bench/retest_runner.py',
     '        if not is_position_balanced(pos):',
     '        if False:',
     'tests.test_harness_invariants.LatinSquareMustBeBalancedOrNotCalledLatin'),
    ('timer extraction strips only rep0 from the arm name',
     'analysis/extract_checkpoint_timers.py',
     '"arm": re.sub(r"__rep\\d+\\.log$", "", os.path.basename(path)).replace(".log", ""),',
     '"arm": os.path.basename(path).replace("__rep0.log", "").replace(".log", ""),',
     'tests.test_harness_invariants.TimerExtractionMustBeRepeatIndependent'),
    ('integrity check falls back to counting arm-runs',
     'analysis/check_data_integrity.py',
     '        for a, r in sorted(expected_cells - set(cells)):',
     '        for a, r in sorted(()):',
     'tests.test_harness_invariants.RunMustCoverTheExactCell'),
    ("a file's name is no longer checked against its contents",
     'analysis/check_data_integrity.py',
     '            if r["arm"] != f_arm or str(r["repeat"]) != f_rep:',
     '            if False:',
     'tests.test_harness_invariants.RunMustCoverTheExactCell'),
    ('the completion marker is trusted rather than checked',
     'analysis/check_data_integrity.py',
     '            if set(rc.get("arms") or []) != declared:',
     '            if False:',
     'tests.test_harness_invariants.RunMustCoverTheExactCell'),
    ('RUN_COMPLETE is written whether or not the run validated',
     'bench/retest_runner.py',
     '    problems = validate_run(OUT, arms, REPEATS, results)',
     '    problems = []',
     'tests.test_harness_invariants.RunnerMustNotAttestAFailedRun'),
    ('identity assertions stop being applied',
     'bench/retest_runner.py',
     '        problems += check_identity(arm, rep, res.get("server_identity") or {},',
     '        problems += [] or ([] and check_identity(arm, rep, res.get("server_identity") or {},',
     'tests.test_harness_invariants.ProvenanceMustIdentifyWhatRan'),
    ('the prompt set is identified by its name rather than its contents',
     'bench/retest_runner.py',
     '    canon = json.dumps(PROMPTS, sort_keys=True, ensure_ascii=False,',
     '    canon = json.dumps(PROMPT_SET_NAME, sort_keys=True, ensure_ascii=False,',
     'tests.test_harness_invariants.ProvenanceMustIdentifyWhatRan'),
    ('an unsettled teardown is only printed, not recorded',
     'bench/retest_runner.py',
     '        if not td.get("settled"):',
     '        if False:',
     'tests.test_harness_invariants.TeardownMustNotContaminateTheNextArm'),
    ('ignore_eos is recorded but never sent',
     'bench/retest_runner.py',
     '        body["ignore_eos"] = True',
     '        body.pop("ignore_eos", None)',
     'tests.test_harness_invariants.ArmsMustGenerateTheSameAmountOfWork'),
    ('a short generation under a hard cap stops being a failure',
     'bench/retest_runner.py',
     '                  and row["predicted_n"] != MAX_TOKENS):',
     '                  and False):',
     'tests.test_harness_invariants.ArmsMustGenerateTheSameAmountOfWork'),
    ('balance goes back to requiring exactly one visit per position',
     'bench/retest_runner.py',
     '    want = sorted(list(range(1, n + 1)) * int(per))',
     '    want = list(range(1, n + 1))',
     'tests.test_harness_invariants.LatinSquareMustBeBalancedOrNotCalledLatin'),
    ('a repeated arm name stops being refused',
     'bench/retest_runner.py',
     '    if dupes:',
     '    if False:',
     'tests.test_harness_invariants.AnEmptyRunIsNotACompleteRun'),
    ('a request ending as the next begins counts as an overlap',
     'bench/retest_runner.py',
     '    events.sort(key=lambda e: (e[0], e[1]))',
     '    events.sort(key=lambda e: (e[0], -e[1]))',
     'tests.test_harness_invariants.InFlightCountMustBeASweepLine'),
    ('the teardown ceiling goes back to an absolute threshold',
     'bench/retest_runner.py',
     '    ceiling = headroom_mib if baseline_mib is None else baseline_mib + headroom_mib',
     '    ceiling = headroom_mib',
     'tests.test_harness_invariants.TeardownMustNotContaminateTheNextArm'),
    ('--strict stops checking which arm-runs are present',
     'analysis/matrix_report.py',
     '            for a, r in sorted(want - set(have)):',
     '            for a, r in sorted(()):',
     'tests.test_harness_invariants.StrictAggregationMustRefuseBadRuns'),
    ("the runner stops refusing a non-empty output directory",
     "bench/retest_runner.py",
     "    if stale:",
     "    if False:",
     "tests.test_harness_invariants.OutputDirectoryMustBeFresh"),
    ("the re-derivation tolerates records that changed",
     "analysis/rederive_from_logs.py",
     "    if differing:",
     "    if False:",
     "tests.test_harness_invariants.RederivationMustNotForgive"),
    ("the re-derivation tolerates records that vanished",
     "analysis/rederive_from_logs.py",
     "elif len(missing) != expected_gap:",
     "elif False:",
     "tests.test_harness_invariants.RederivationMustNotForgive"),

    ("the model the server loaded stops being compared",
     "bench/retest_runner.py",
     "        if got and TARGET and os.path.realpath(got) != os.path.realpath(TARGET):",
     "        if False:",
     "tests.test_harness_invariants.WhatAnsweredMustHaveLoadedTheRightModel"),
    ("the model path pattern goes back to one that never matched",
     "bench/retest_runner.py",
     'r"llama_model_loader: loaded meta data with .*? tensors "',
     'r"llama_model_loader: loaded meta data "',
     "tests.test_harness_invariants.WhatAnsweredMustHaveLoadedTheRightModel"),

    ("a hard-cap arm stops sending the cap",
     "bench/retest_runner.py",
     "    if IGNORE_EOS or hardcap:",
     "    if IGNORE_EOS:",
     "tests.test_harness_invariants.BothModesMustFitInOneInvocation"),
    ("the suffix stops being recognised at all",
     "bench/retest_runner.py",
     "    return arm[:-len(HARDCAP_SUFFIX)] in ARMS",
     "    return False",
     "tests.test_harness_invariants.BothModesMustFitInOneInvocation"),
    # The anchor moved on 2026-09-26 when `arm_base` gained a second suffix
    # dimension for core pinning: it strips the pin suffix first and then asks
    # about the hard cap. The mutation is the same defect -- the base arm's flags
    # are never resolved -- expressed against the line that now does it.
    ("a hard-cap arm gets its own flags rather than the base arm's",
     "bench/retest_runner.py",
     "    return a[:-len(HARDCAP_SUFFIX)] if arm_is_hardcap(a) else a",
     "    return a",
     "tests.test_harness_invariants.BothModesMustFitInOneInvocation"),
    ("a pinned arm's twin gets its own flags rather than the base arm's",
     "bench/retest_runner.py",
     "    a = arm[:-len(PIN_SUFFIX)] if arm_is_alt_pin(arm) else arm",
     "    a = arm",
     "tests.test_harness_invariants.ATreatmentMustBeVerifiedNotRequested"),
    ("the slow condition runs on the same processors as the fast one",
     "bench/retest_runner.py",
     "    return PIN_ALT_CPUS if arm_is_alt_pin(arm) else PIN_CPUS",
     "    return PIN_CPUS",
     "tests.test_harness_invariants.ATreatmentMustBeVerifiedNotRequested"),
    ("the mask the kernel applied is never read back",
     "bench/retest_runner.py",
     '            "cpus_allowed": _cpus_allowed(proc.pid),',
     '            "cpus_allowed": arm_cpus(arm) or None,',
     "tests.test_harness_invariants.ATreatmentMustBeVerifiedNotRequested"),
    ("the cap requirement goes back to being run-level",
     "bench/retest_runner.py",
     "            elif ((IGNORE_EOS or arm_is_hardcap(str(arm)))",
     "            elif ((IGNORE_EOS and arm_is_hardcap(str(arm)))",
     "tests.test_harness_invariants.BothModesMustFitInOneInvocation"),
    ("a real arm loses to the suffix rule",
     "bench/retest_runner.py",
     "    if not HARDCAP_SUFFIX or arm in ARMS or not arm.endswith(HARDCAP_SUFFIX):",
     "    if not HARDCAP_SUFFIX or not arm.endswith(HARDCAP_SUFFIX):",
     "tests.test_harness_invariants.BothModesMustFitInOneInvocation"),

    ("timer extraction goes back to matching fields by position",
     "analysis/extract_checkpoint_timers.py",
     'RE_AUDIT = re.compile(r"AUDIT_US ((?:\\w+=\\d+ ?)+)")',
     'RE_AUDIT = re.compile(r"AUDIT_US (update_tgt=\\d+|load_tgt=\\d+ load_dft=\\d+)")',
     "tests.test_harness_invariants.TimerExtractionMustNotDependOnFieldOrder"),

    ("a run script stops pinning the fit target run V used",
     "bench/run_v2_crossover.sh",
     "export BENCH_FIT_TARGET=3072",
     "export BENCH_FIT_TARGET_UNSET=1024",
     "tests.test_harness_invariants.ARunScriptMustSetEveryFieldItClaimsToReproduce"),
    ("the within-invocation script takes a run-level cap after all",
     "bench/run_v3_within.sh",
     'export BENCH_HARDCAP_SUFFIX="-cap"',
     'export BENCH_IGNORE_EOS=on',
     "tests.test_harness_invariants.ARunScriptMustSetEveryFieldItClaimsToReproduce"),

    ("the mode contrast stops dividing out its own baseline",
     "analysis/length_mode.py",
     '        cap_pct = 100.0 * (cap_rates[a] / cap_rates[base] - 1.0)',
     '        cap_pct = 100.0 * (cap_rates[a] / free_rates[a] - 1.0)',
     "tests.test_harness_invariants.TheLengthModeAnalysisMustReadBothDesigns"),
    ("the log form of the contrast drifts from the percentage form",
     "analysis/length_mode.py",
     """                  "log_delta": (math.log(cap_rates[a] / cap_rates[base])
                                - math.log(free_rates[a] / free_rates[base]))}""",
     """                  "log_delta": math.log(cap_rates[a] / free_rates[a])}""",
     "tests.test_harness_invariants.TheLengthModeAnalysisMustReadBothDesigns"),
    ("a session with one half missing is used anyway",
     "analysis/length_mode.py",
     "        if set(halves_) == {\"freerun\", \"hardcap\"} and all(",
     "        if True or set(halves_) == {\"freerun\", \"hardcap\"} and all(",
     "tests.test_harness_invariants.TheLengthModeAnalysisMustReadBothDesigns"),

    ("a run script starts the telemetry sampler with a path again",
     "bench/run_v2_crossover.sh",
     'BENCH_TELEMETRY_OUT="$TELE_CSV" bash "$TELE_SH" "$TELE_SCHEMA" '
     '"$TELE_INTERVAL" "V2" &',
     'BENCH_TELEMETRY_OUT="$TELE_CSV" bash "$TELE_SH" '
     '"$BENCH/gpu_telemetry_V2.csv" &',
     "tests.test_harness_invariants.ARunScriptMustSetEveryFieldItClaimsToReproduce"),

    # --- W2's pre-registered boundary sensitivity -------------------------
    # The plan promises a figure computed including row boundaries. Producing
    # it needed a flag through two functions that the primary estimand also
    # uses, which is the shape where a default slips and rewrites the answer.
    ("the boundary flag stops reaching the grouped contrast",
     "analysis/carryover.py",
     '        if (not d["usable"] or d["predecessor"] is None\n'
     '                or not (boundaries or d["same_repeat"])):\n'
     '            continue\n'
     '        key = "after_cap"',
     '        if (not d["usable"] or d["predecessor"] is None\n'
     '                or not d["same_repeat"]):\n'
     '            continue\n'
     '        key = "after_cap"',
     "tests.test_harness_invariants."
     "TheBoundarySensitivityMustBeADifferentPopulation"),
    ("the run with no predecessor is counted as having one",
     "analysis/carryover.py",
     '        if (not d["usable"] or d["predecessor"] is None\n'
     '                or not (boundaries or d["same_repeat"])):\n'
     '            continue\n'
     '        key = "after_cap"',
     '        if not d["usable"] or not (boundaries or d["same_repeat"]):\n'
     '            continue\n'
     '        key = "after_cap"',
     "tests.test_harness_invariants."
     "TheBoundarySensitivityMustBeADifferentPopulation"),
    ("the unbalanced split is refused, so the sensitivity cannot run",
     "analysis/carryover.py",
     "        if unbalanced and not boundaries:",
     "        if unbalanced:",
     "tests.test_harness_invariants."
     "TheBoundarySensitivityMustBeADifferentPopulation"),
    ("the sensitivity output stops declaring which population it used",
     "analysis/carryover.py",
     '    out: dict = {"runs": [], "refused": [],\n'
     '                 "row_boundaries_included": boundaries}',
     '    out: dict = {"runs": [], "refused": [],\n'
     '                 "row_boundaries_included": False}',
     "tests.test_harness_invariants."
     "TheBoundarySensitivityMustBeADifferentPopulation"),
    ("the mode-shift restates `shift_pp` instead of calling it",
     "analysis/carryover.py",
     '        out[k] = contrast(free, cap)',
     '        out[k] = {a: {"shift_pp": 0.0} for a in free if a in cap}',
     "tests.test_harness_invariants."
     "ThePredecessorMustBeTestedInThePublishedUnits"),
    ("the mode-shift difference stops being its own two halves",
     "analysis/carryover.py",
     '    return {a: {"after_cap_pp": out["cap"][a]["shift_pp"],\n'
     '                "after_free_pp": out["free"][a]["shift_pp"],\n'
     '                "delta_pp": out["cap"][a]["shift_pp"] - out["free"][a]["shift_pp"]}',
     '    return {a: {"after_cap_pp": out["cap"][a]["shift_pp"],\n'
     '                "after_free_pp": out["free"][a]["shift_pp"],\n'
     '                "delta_pp": out["cap"][a]["shift_pp"]}',
     "tests.test_harness_invariants."
     "ThePredecessorMustBeTestedInThePublishedUnits"),
    ("the mode-shift counts the run that has no predecessor",
     "analysis/carryover.py",
     '        if (not d["usable"] or d["predecessor"] is None\n'
     '                or not (boundaries or d["same_repeat"])):\n'
     '            continue\n'
     '        k = "cap" if d["predecessor"].endswith(suffix) else "free"\n'
     '        buckets[k].setdefault(d["arm"], []).append(d["tok_s"])',
     '        if not d["usable"] or not (boundaries or d["same_repeat"]):\n'
     '            continue\n'
     '        k = "cap" if d["predecessor"].endswith(suffix) else "free"\n'
     '        buckets[k].setdefault(d["arm"], []).append(d["tok_s"])',
     "tests.test_harness_invariants."
     "ThePredecessorMustBeTestedInThePublishedUnits"),
    # --- the F point A17 publishes ---------------------------------------
    ("the F critical value solves the lower tail instead of the upper",
     "analysis/paired_blocks.py",
     "        tail = _betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * mid))",
     "        tail = _betainc(d1 / 2.0, d2 / 2.0, d1 * mid / (d2 + d1 * mid))",
     "tests.test_harness_invariants.ACriticalValueMustBeComputedAndCorrect"),
    ("the F critical value stops depending on the second df",
     "analysis/paired_blocks.py",
     "def f_critical_95(d1: int, d2: int) -> float:",
     "def f_critical_95(d1: int, d2: int = 11) -> float:\n"
     "    d2 = 11",
     "tests.test_harness_invariants.ACriticalValueMustBeComputedAndCorrect"),
    # --- the retracted-claim scanner --------------------------------------
    ("the retraction window widens until any retraction clears every copy",
     "analysis/verify_claims.py",
     'def _unretracted(text, needle, marks=("inside", "retract"), window=200):',
     'def _unretracted(text, needle, marks=("inside", "retract"), window=20000):',
     "tests.test_harness_invariants."
     "ARetractedSentenceMustNotSurviveOutsideItsRetraction"),
    ("the scanner reports the first occurrence and stops",
     "analysis/verify_claims.py",
     "        i = text.find(needle, i + 1)\n"
     "    return out",
     "        i = -1\n"
     "    return out",
     "tests.test_harness_invariants."
     "ARetractedSentenceMustNotSurviveOutsideItsRetraction"),
    ("one of the four documents drops out of the scan entirely",
     "analysis/verify_claims.py",
     '                     ("RETEST_TODO.md",\n'
     '                      " ".join((pathlib.Path(__file__).resolve().parents[1]\n'
     '                                / "RETEST_TODO.md")\n'
     '                               .read_text(encoding="utf-8").split()))):',
     '                     ):',
     "tests.test_harness_invariants."
     "ARetractedSentenceMustNotSurviveOutsideItsRetraction"),
    # --- the table two documents carry ------------------------------------
    ("the cross-document table comparison goes back to a prefix",
     "analysis/verify_claims.py",
     "        [_iv_cell(_x) for _x in _row], [_iv_cell(_x) for _x in _WT[_a]])",
     "        [_iv_cell(_x) for _x in _row[:3]], [_iv_cell(_x) for _x in _WT[_a][:3]])",
     "tests.test_harness_invariants.ATableCarriedTwiceMustBeComparedWhole"),
    ("the body copy's W2 column stops being read",
     "analysis/verify_claims.py",
     '    chk(f"PR body W2 {_a} shift (pp)", round(_m2, 2), _iv_cell(_row[3])[0], 0.005)',
     '    chk(f"PR body W2 {_a} shift (pp)", round(_m2, 2), round(_m2, 2), 0.005)',
     "tests.test_harness_invariants.ATableCarriedTwiceMustBeComparedWhole"),
    # --- the attestation's own fields -------------------------------------
    ("the cell probe stops recording its opening control",
     "analysis/table_coverage.py",
     '        _CTRL["before"] = bool(_unexpected) or (base_rc != 0\n'
     '                                                and not _CTRL["allowed"])\n'
     '        if _CTRL["allowed"]:',
     '        if _CTRL["allowed"]:',
     "tests.test_harness_invariants.AnAttestationMustDescribeTheTreeThatMeasured"),
    ("the digest goes back to the tree the shard was launched from",
     "analysis/table_coverage.py",
     '        _CTRL["checker_sha"] = _sha_file(wt / "analysis" / "verify_claims.py")\n'
     '        _CTRL["head"] = _head_sha(wt)',
     '        _CTRL["checker_sha"] = _checker_sha()\n'
     '        _CTRL["head"] = _head_sha()',
     "tests.test_harness_invariants.AnAttestationMustDescribeTheTreeThatMeasured"),
    ("the attestation stops preferring what the shard recorded",
     "analysis/table_coverage.py",
     '                "head_sha": _CTRL["head"] or _head_sha(),',
     '                "head_sha": _head_sha(),',
     "tests.test_harness_invariants.AnAttestationMustDescribeTheTreeThatMeasured"),
    # The mirror both suites measure in. Anchored on the AST comparison and NOT
    # on the class, because the sibling test in it reads `git ls-files` and the
    # mirror has no `.git`: that test fails in there whatever the mutation did,
    # which would have made this entry report a pass it never earned.
    ("the mirror stops carrying the round run Y wrote",
     "tests/data_mutate.py",
     '    paths = [p for p in r.stdout.split("\\0") if p]',
     '    paths = [p for p in r.stdout.split("\\0") if p and not p.startswith("v5_")]',
     "tests.test_harness_invariants.AMutationMirrorMustBeTheCommittedTree"
     ".test_both_harnesses_build_it_the_same_way"),
    # The defect run Y published, as a mutation: the log ratio IS the quantity
    # the t interval is computed on, and the only thing that makes it a change is
    # exponentiating it back. Three columns of a result table went out without
    # that step and the fast and slow columns beside them were right.
    ("run Y's change stops being back-transformed from the log ratio",
     "analysis/rederive_run_y.py",
     "        change = (math.exp(m) - 1) * 100",
     "        change = m * 100",
     "tests.test_harness_invariants.RunYsTableMustBeDerivedFromItsData"),
    # The guard's two errors are not symmetric, and this flips it to the side that
    # costs a measurement: an argv whose working directory cannot be read is
    # treated as a copy under a mirror, so a real benchmark is not detected and
    # CPU work starts during it. Detected without depending on where the anchor
    # runs, which matters because the mirror the anchor runs in IS under the
    # temporary directory.
    ("an unreadable working directory makes a measurement invisible",
     "bench/host_guard.py",
     "            # an unresolvable relative path is NOT in scratch.\n"
     "            return False",
     "            # an unresolvable relative path is NOT in scratch.\n"
     "            return True",
     "tests.test_harness_invariants.TheVerificationSuitesMustRefuseAMeasuringHost"
     ".test_detection_is_positional_not_a_substring"),
    # --- the measurement lock, which nothing wrote for seventy eight runs ----
    # host_guard.lock_held() searched three paths. No driver and no runner ever
    # created any of them, and one of the three named the SIBLING repository,
    # which does not exist on the bench host, while this repository's own path
    # was absent.
    ("the guard stops searching this repository's own lock path",
     "bench/host_guard.py",
     '    "~/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock",\n',
     "",
     "tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_guard_searches_this_repository_not_the_sibling"),
    ("the guard searches the sibling repository again",
     "bench/host_guard.py",
     '    "~/dev/qwen3.6-speculative-decoding-rtx3090/.gpu-in-use.lock",',
     '    "~/dev/qwen3.8-speculative-decoding-rtx3090/.gpu-in-use.lock",',
     "tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_guard_searches_this_repository_not_the_sibling"),
    ("the driver stops asking whether a measurement is already running",
     "bench/run_s_siblings.sh",
     'lock = host_guard.lock_held()',
     "lock = None",
     "tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_driver_refuses_to_start_while_a_lock_is_held"),
    ("the trap stops releasing the lock, so a dead run leaves the host busy",
     "bench/run_s_siblings.sh",
     '    [ "$LOCK_OURS" = 1 ] && rm -f "$GPU_LOCK"\n    return 0\n}\n# A signal',
     '    return 0\n}\n# A signal',
     "tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_lock_is_released_on_every_exit_and_only_by_its_owner"),
    ("the refusal stops showing whose lock it is",
     "bench/run_s_siblings.sh",
     '            for line in lock.read_text(encoding="utf-8").splitlines()[:3]:',
     "            for line in []:",
     "tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_driver_refuses_to_start_while_a_lock_is_held"),
    # --- the masks have to be checked against the host, in CI ----------------
    # The driver's six refusals cannot run on a runner: no cpufreq, no siblings,
    # four processors. So the logic is a pure function and the driver supplies
    # the readings. The first version of the tier check thresholded instead of
    # enumerating and called nine performance-core threads efficiency cores.
    ("the favoured-core balance stops being checked, which was the confound",
     "bench/cpu_siblings.py",
     "        if n_d != n_p:",
     "        if False:",
     "tests.test_harness_invariants.PlanSsMasksMustBeCheckedAgainstTheHost.test_every_refusal_fires_on_its_own_condition"),
    ("an efficiency core in either set stops being refused",
     "bench/cpu_siblings.py",
     "        slow = sorted(c for c in sel if ceiling[c] == tiers[0])",
     "        slow = []",
     "tests.test_harness_invariants.PlanSsMasksMustBeCheckedAgainstTheHost.test_every_refusal_fires_on_its_own_condition"),
    ("the distinct set is allowed to share a physical core with itself",
     "bench/cpu_siblings.py",
     "    if distinct and len(d_cores) != len(distinct):",
     "    if False:",
     "tests.test_harness_invariants.PlanSsMasksMustBeCheckedAgainstTheHost.test_a_distinct_set_that_shares_a_core_is_refused"),
    ("the packed set is allowed to hold an unpaired processor",
     "bench/cpu_siblings.py",
     "        if not (partners & packed):",
     "        if False:",
     "tests.test_harness_invariants.PlanSsMasksMustBeCheckedAgainstTheHost.test_every_refusal_fires_on_its_own_condition"),
    ("the clock tiers come from the selection rather than from the host",
     "bench/cpu_siblings.py",
     "    tiers = sorted(set(ceiling.values()))",
     "    tiers = sorted(set(ceiling[c] for c in sel))",
     "tests.test_harness_invariants.PlanSsMasksMustBeCheckedAgainstTheHost.test_a_single_tier_host_has_no_balance_to_check"),
    ("the driver stops importing the shared mask check",
     "bench/run_s_siblings.sh",
     "from cpu_siblings import validate_masks",
     "validate_masks = None",
     "tests.test_harness_invariants.PlanSsMasksMustBeCheckedAgainstTheHost.test_the_driver_calls_it_rather_than_holding_a_second_copy"),
    # --- the arm order must not pin one arm to one position ------------------
    # Reversing an odd-length order leaves the middle element where it was.
    # Seen in the fifteen arm-runs of a stopped attempt, the middle arm at
    # position 2 in every block; over twelve blocks, {1: 6, 3: 6} and {2: 12}.
    ("the odd-arm guard goes and three arms may run mirrored again",
     "bench/retest_runner.py",
     "        if n % 2 == 1:",
     "        if False:",
     "tests.test_harness_invariants.TheArmOrderMustNotPinOneArmToOnePosition.test_mirrored_with_an_odd_number_of_arms_is_refused"),
    ("latin stops validating that it delivered position balance",
     "bench/retest_runner.py",
     '    if mode == "latin":\n        pos = position_counts(sched)',
     '    if False:\n        pos = position_counts(sched)',
     "tests.test_harness_invariants.TheArmOrderMustNotPinOneArmToOnePosition.test_latin_is_refused_when_it_cannot_balance"),
    ("the plan S driver asks for an order that is not position-balanced",
     "bench/run_s_siblings.sh",
     "export BENCH_ORDER=latin",
     "export BENCH_ORDER=cyclic",
     "tests.test_harness_invariants.TheArmOrderMustNotPinOneArmToOnePosition.test_the_driver_asks_for_latin"),
    ("the plan stops stating the residual the cyclic order leaves",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "always followed by",
     "adjacent to",
     "tests.test_harness_invariants.TheArmOrderMustNotPinOneArmToOnePosition.test_the_residual_latin_leaves_is_the_one_the_plan_states"),
    # --- plan S's three arms have to fit in one invocation -------------------
    # A16's step is between invocations, so an arm measured in its own invocation
    # is confounded with the variable the plan exists to isolate.
    ("the passive arm loses its variable, so the third condition is the second",
     "bench/retest_runner.py",
     '    "spec-dflash-n2-passive": {"OMP_WAIT_POLICY": "passive"},\n',
     "",
     "tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_third_arm_is_the_second_plus_one_variable"),
    ("the passive arm differs from its base by more than the one variable",
     "bench/retest_runner.py",
     '    "spec-dflash-n2-passive": _dflash(2),',
     '    "spec-dflash-n2-passive": _dflash(3),',
     "tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_third_arm_is_the_second_plus_one_variable"),
    ("arm_base stops stripping the pin suffix, so the suffixed twin loses its flags",
     "bench/retest_runner.py",
     "    a = arm[:-len(PIN_SUFFIX)] if arm_is_alt_pin(arm) else arm",
     "    a = arm",
     "tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_three_names_resolve_to_two_cpu_sets"),
    ("a global --poll alongside a per-arm one stops being refused",
     "bench/retest_runner.py",
     "    if POLL and _poll_arms:",
     "    if False:",
     "tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_a_global_poll_and_a_per_arm_poll_are_refused"),
    ("the arm-run records the invocation's poll rather than its server's",
     "bench/retest_runner.py",
     '            "poll": _argv_int(proc._cmd, "--poll"),',
     '            "poll": int(POLL) if POLL else None,',
     "tests.test_harness_invariants.ArgvIntReadsWhatTheServerKeeps.test_the_record_reads_each_flag_from_the_servers_argv"),
    ("the argv reader takes the first --poll, not the one the server keeps",
     "bench/retest_runner.py",
     "    i = len(cmd) - 1 - cmd[::-1].index(flag)",
     "    i = cmd.index(flag)",
     "tests.test_harness_invariants.ArgvIntReadsWhatTheServerKeeps"),
    # --- what the server loaded, not what sat beside it ---------------------
    # Seventy eight runs recorded a hash for every object in the binary's own
    # directory and nothing for the CUDA runtime underneath, which came from a
    # pip wheel in an unrelated virtual environment. A directory listing cannot
    # see that; /proc/<pid>/maps can.
    ("the arm-run record stops carrying what the server mapped",
     "bench/retest_runner.py",
     '            "server_mapped": _mapped_objects(proc.pid),',
     '            "server_mapped_disabled": None,',
     "tests.test_harness_invariants.WhatTheServerLoadedMustBeRecordedNotInferred.test_the_arm_run_record_carries_it"),
    ("the mapped-object cache is keyed on path, so a swap keeps its old hash",
     "bench/retest_runner.py",
     "        key = (path, st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)",
     "        key = (path,)",
     "tests.test_harness_invariants.WhatTheServerLoadedMustBeRecordedNotInferred.test_the_hash_cache_is_keyed_on_identity_not_on_path"),
    ("an unreadable map is recorded as an absence instead of an error",
     "bench/retest_runner.py",
     '        return {"error": f"/proc/{pid}/maps unreadable: {e}"}',
     "        return {}",
     "tests.test_harness_invariants.WhatTheServerLoadedMustBeRecordedNotInferred.test_an_unreadable_map_is_an_error_and_not_an_empty_dict"),
    ("the shared-object filter goes and the mmapped model comes with it",
     "bench/retest_runner.py",
     '        if ".so" not in Path(path).name:',
     "        if False:",
     "tests.test_harness_invariants.WhatTheServerLoadedMustBeRecordedNotInferred.test_it_reads_what_was_mapped_and_hashes_it"),
    # --- the topology figures, which nothing derived until they were wrong ---
    ("the script stops deriving the topology figures it publishes",
     "analysis/plan_siblings_power.py",
     "    bad = check_doc(inp, rows) + check_topology(\n"
     '        (ROOT / DOC).read_text(encoding="utf-8"))',
     "    bad = check_doc(inp, rows)",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_the_derivation_is_actually_called"),
    ("the derivation stops requiring the two core tiers to be separated",
     "analysis/plan_siblings_power.py",
     "        if min(fav) <= max(other_p):",
     "        if False:",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_the_two_performance_tiers_must_be_separated_in_the_run"),
    ("a quoted sibling band drifts from the run it cites",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "sibling pairs measuring 0.492 to 0.496 of their two",
     "sibling pairs measuring 0.491 to 0.496 of their two",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_the_topology_figures_are_derived_from_the_recorded_runs"),
    ("the recorded run stops reporting how many pairs agreed",
     "v4_audit_2026_08_25/topology/topology_3090_20261003.txt",
     "measurement agrees with /sys on all 15 pair(s)",
     "measurement looks consistent with /sys",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_both_recorded_runs_are_present_and_parse"),
    # --- the runner's threadpool knobs, and its validators ------------------
    # A validator with an over-escaped pattern refuses every valid value and looks
    # exactly like one that works. That happened to BENCH_THREADS while BENCH_POLL
    # was being added next to it, and four hundred and fifty five tests passed
    # over it because every one of them used a good value.
    ("the runner's thread-count pattern is over-escaped again",
     "bench/retest_runner.py",
     'if THREADS and not re.fullmatch(r"\\d+", THREADS):',
     'if THREADS and not re.fullmatch(r"\\\\d+", THREADS):',
     "tests.test_harness_invariants.TheRunnersEnvironmentValidatorsMustActuallyValidate.test_a_good_value_is_not_refused"),
    ("the polling level loses its range check",
     "bench/retest_runner.py",
     'if POLL and not (re.fullmatch(r"\\d+", POLL) and 0 <= int(POLL) <= 100):',
     'if POLL and not re.fullmatch(r"\\d+", POLL):',
     "tests.test_harness_invariants.TheRunnersEnvironmentValidatorsMustActuallyValidate.test_a_bad_value_is_refused_by_name"),
    ("strict placement stops being refused while no mask is passed",
     "bench/retest_runner.py",
     'if CPU_STRICT == "1":',
     'if CPU_STRICT == "9":',
     "tests.test_harness_invariants.TheRunnersEnvironmentValidatorsMustActuallyValidate.test_strict_placement_is_refused_while_no_mask_is_passed"),
    ("the runner stops putting --poll into argv",
     "bench/retest_runner.py",
     '        cmd += ["--poll", POLL, "--poll-batch", POLL]',
     '        pass',
     "tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given"),
    # --- scratch on tmpfs is memory, not space -------------------------------
    # Two gate runs were killed at the data-perturbation step: df called the
    # tmpfs free, the mirrors were RAM, there was no swap, and the exit status
    # came from a signal rather than from anything the script decided.
    ("the launcher stops asking what filesystem the scratch is on",
     "bench/run_data_mutations.sh",
     'findmnt -no FSTYPE --target "$TMP_DIR"',
     'stat -f -c %T "$TMP_DIR"',
     "tests.test_harness_invariants.ScratchOnTmpfsIsMemoryNotSpace.test_it_asks_what_filesystem_the_scratch_is_on"),
    ("the memory comparison stops being against what the mirrors need",
     "bench/run_data_mutations.sh",
     '[ "$((AVAIL_KB + SWAP_KB))" -lt "$NEED_KB" ]',
     '[ "$AVAIL_KB" -lt 1 ]',
     "tests.test_harness_invariants.ScratchOnTmpfsIsMemoryNotSpace.test_it_compares_against_memory_when_it_is_tmpfs"),
    ("mirrors a killed run left behind stop being reported",
     "bench/run_data_mutations.sh",
     '-mindepth 2 -maxdepth 2 -type d -name work',
     '-mindepth 9 -maxdepth 9 -type d -name zzz',
     "tests.test_harness_invariants.ScratchOnTmpfsIsMemoryNotSpace.test_it_reports_mirrors_a_killed_run_left"),
    ("the stale count loses its pipefail guard and can kill the launcher",
     "bench/run_data_mutations.sh",
     '|| true; } | wc -l)',
     '; } | wc -l)',
     "tests.test_harness_invariants.ScratchOnTmpfsIsMemoryNotSpace.test_the_stale_count_cannot_kill_the_script"),
    # --- the gate stops running a copy of itself -----------------------------
    # Found by running it: an edit to this file while the gate was executing it
    # made bash resume at its saved byte offset in the new text, so two steps
    # never ran and it exited 0.
    ("the gate executes itself again, so an edit mid-run can corrupt the run",
     "bench/ci_faithful.sh",
     '    bash "$_self" "$@"',
     '    bash "$0" "$@"',
     "tests.test_harness_invariants.TheLocalGateMustRunEveryStepTheWorkflowDoes.test_it_runs_a_copy_of_itself"),
    ("the copy is used unchecked, so a copy that raced an edit still runs",
     "bench/ci_faithful.sh",
     '    if ! bash -n "$_self"; then',
     '    if false; then',
     "tests.test_harness_invariants.TheLocalGateMustRunEveryStepTheWorkflowDoes.test_it_runs_a_copy_of_itself"),
    ("the gate drops the exit status of the copy it ran",
     "bench/ci_faithful.sh",
     '    exit "$_rc"',
     '    exit 0',
     "tests.test_harness_invariants.TheLocalGateMustRunEveryStepTheWorkflowDoes.test_it_runs_a_copy_of_itself"),
    # --- plan S, the three-arm siblings pre-registration ---------------------
    # A pre-registration is the one artefact whose errors cannot be corrected
    # later without voiding it, so its guards are mutated with the rest. Three
    # of these perturb the DOCUMENT rather than code, which is the point: the
    # document is the design.
    ("the packed arm stops packing, so two arms differ in nothing",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "| `packed` | `0,1,2,3,4,5,8,9` |",
     "| `packed` | `0,2,4,6,8,10,12,14` |",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach"
     ".test_the_masks_are_one_sibling_each_and_both_siblings_each"),
    ("the packed arm goes back to the mask with no favoured core in it",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "| `packed` | `0,1,2,3,4,5,8,9` |",
     "| `packed` | `0,1,2,3,4,5,6,7` |",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_the_arms_have_equal_exposure_to_the_favoured_cores"),
    ("the third arm loses the variable that makes it a one-thing contrast",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "and `OMP_WAIT_POLICY=passive` in the server's environment",
     "and a quieter threadpool in the server's environment",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach"
     ".test_the_third_arm_differs_from_the_second_by_the_variable_alone"),
    ("a design cell drifts from what run Y's spread gives",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "| 18 | 54 | 0.75 | 0.38 % | 10 | 1.04 % | 4 |",
     "| 18 | 54 | 0.75 | 0.39 % | 10 | 1.04 % | 4 |",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_the_design_table_matches_the_data"),
    ("the plan stops saying the build is an OpenMP one",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "applies to every OpenMP team",
     "applies to the target's team",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_it_states_what_the_third_arm_reaches_in_this_build"),
    ("a null second arm is allowed to read as excluding the spin",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "It does not say spinning is innocent in a build",
     "It shows spinning is not the mechanism in a build",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_it_states_what_the_third_arm_reaches_in_this_build"),
    ("the plan stops saying its mechanism was never measured",
     "v4_audit_2026_08_25/PROSPECTIVE_PLAN_SIBLINGS.md",
     "nothing here has measured it",
     "nothing here has quantified it",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_it_says_the_mechanism_has_not_been_measured"),
    ("the local gate stops deriving the design table",
     "bench/ci_faithful.sh",
     "run plan_siblings -- python3 analysis/plan_siblings_power.py\n",
     "",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach.test_the_local_gate_invokes_it_too"),
    # --- plan S's reading, which printed a verdict and verified nothing -------
    # Its first version read a packed arm three per cent FASTER as support, and
    # its second passed the "one server" checks on records that never carried
    # the field. Each mutation below restores one of those shapes, or removes
    # one condition the plan registers, and the test named has to fail.
    ('the reading drops the sign again, so a gain reads as support',
     'analysis/rederive_run_s.py',
     '    hits = [text for lo, hi, text in (table or bands()) if in_band(lo, hi, change_pct)]',
     '    hits = [text for lo, hi, text in (table or bands()) if in_band(lo, hi, -abs(change_pct))]',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_a_packed_arm_that_is_FASTER_does_not_read_as_support'),
    ('an edge stops going to the band nearer zero',
     'analysis/rederive_run_s.py',
     '    return lo <= x < hi if x < 0 else lo < x <= hi',
     '    return lo <= x < hi',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_bands_are_signed_and_an_edge_goes_to_the_band_nearer_zero'),
    ('a band with no direction is read again',
     'analysis/rederive_run_s.py',
     '        "faster": (r"\\*\\*Above \\+(\\d+) %, packed FASTER\\*\\*",',
     '        "faster": (r"\\*\\*Above \\+(\\d+) %[^*]*\\*\\*",',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_edges_are_read_from_the_plan_not_held_here'),
    ('overlapping bands are read rather than refused',
     'analysis/rederive_run_s.py',
     '    if not (big < pred_lo < pred_hi <= null_lo < 0 < null_hi <= fast):',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_edges_are_read_from_the_plan_not_held_here'),
    ('an absent field passes the one-server check, as {None} has one member',
     'analysis/rederive_run_s.py',
     '        if missing:\n            bad.append(f"{len(missing)} arm-run(s) carry no usable {field}',
     '        if False:\n            bad.append(f"{len(missing)} arm-run(s) carry no usable {field}',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ("the mask an arm asked for is not compared with the plan's",
     'analysis/rederive_run_s.py',
     '        elif req != d["masks"][arm]:',
     '        elif False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('the mask the kernel applied is not compared with the request',
     'analysis/rederive_run_s.py',
     '        elif got != req:',
     '        elif False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('the thread count is not checked',
     'analysis/rederive_run_s.py',
     '        if r.get("threads") != d["threads"]:',
     '        if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('what the server actually mapped is not compared',
     'analysis/rederive_run_s.py',
     '    one("server_mapped",\n',
     '    (lambda *a: None)("server_mapped",\n',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('one server process may answer two arm-runs',
     'analysis/rederive_run_s.py',
     '    if None in pids or len(set(pids)) != len(pids):',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('two command lines that differ in a model are accepted',
     'analysis/rederive_run_s.py',
     '    if len(shapes) > 1:',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('threadpool flags outside the third arm are not looked for',
     'analysis/rederive_run_s.py',
     '    left = [a for a in argv if _pool_flag(a)]',
     '    left = []',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('the recorded poll is not compared with the design',
     'analysis/rederive_run_s.py',
     '            elif r[field] is not None:',
     '            elif False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ('a request that stopped short of the cap is accepted',
     'analysis/rederive_run_s.py',
     '                      for x in rows if x.get("predicted_n") != cap]',
     '                      for x in rows if False]',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('a run the runner did not attest is read',
     'analysis/rederive_run_s.py',
     '    if not (run / "RUN_COMPLETE.json").is_file():',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('an unbalanced order is read',
     'analysis/rederive_run_s.py',
     '    if not is_position_balanced(sched):',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_each_registered_condition_is_refused_when_broken'),
    ('the second and third masks may differ in the plan',
     'analysis/rederive_run_s.py',
     '    if masks[packed] != masks[passive]:',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_design_is_read_from_the_plan_not_held_here'),
    ('the assumed spread is a literal again',
     'analysis/rederive_run_s.py',
     '    return load_run_power.measured()["adjacent_diff_sd"]',
     '    return 0.760',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_assumed_spread_is_derived_and_not_a_literal'),
    ('the JSON carries Infinity for the open bands',
     'analysis/rederive_run_s.py',
     '            "bands": [{"lo": lo if math.isfinite(lo) else None,',
     '            "bands": [{"lo": lo,',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_clean_run_meets_every_condition_and_derives'),
    ('the claims job stops running the plan S reading',
     '.github/workflows/audit.yml',
     '        run: python analysis/rederive_run_s.py\n',
     '',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the local gate stops running the plan S reading',
     'bench/ci_faithful.sh',
     'run rederive_run_s -- python3 analysis/rederive_run_s.py\n',
     '',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the schedule is rebuilt around a crashed arm-run again',
     'analysis/paired_blocks.py',
     '        if r.get("crashed"):\n            sys.exit(f"{name}: crashed,',
     '        if False:\n            sys.exit(f"{name}: crashed,',
     'tests.test_harness_invariants.TheScheduleIsNotRebuiltAroundACrash'),
    ("the analysis's balanced drifts from the runner's",
     'analysis/paired_blocks.py',
     '    if per != int(per) or per < 1:',
     '    if per != int(per) or per < 2:',
     'tests.test_harness_invariants.OneDefinitionOfAPositionBalancedSchedule'),
    ("plan S's precision under an effect is computed on the null spread",
     "analysis/plan_siblings_power.py",
     '        half_e = t_critical_975(df) * inp["sd_effect_pct"] / math.sqrt(n)',
     "        half_e = half",
     "tests.test_harness_invariants.PlanSsArmsMustDifferInOneThingEach."
     "test_the_design_table_matches_the_data"),
    ("plan S's reading quotes the effect spread as a literal",
     "analysis/rederive_run_s.py",
     '    return plan_z_power.design()[1]["sd_effect_pct"]',
     "    return 2.089",
     "tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads."
     "test_the_assumed_spread_is_derived_and_not_a_literal"),
    ("the PR body's second quote of the suite sizes goes unchecked again",
     "PULL_REQUEST.md",
     "data and document perturbations",
     "data and doc perturbations",
     "tests.test_harness_invariants.BothQuotesOfTheSuiteSizesAreTheSuites"),
    ("run Y's outputs are compared by their sums again",
     "analysis/rederive_run_y.py",
     "        res[fast] = (sum(1 for k in a if a[k] == b.get(k)), len(a), len(b))",
     "        res[fast] = (len(a), len(a), len(b))",
     "tests.test_harness_invariants.RunYsOutputIsIdenticalToTheTokenAndThatIsChecked."
     "test_one_changed_token_is_refused"),
    ("a run Y output that differs between conditions is accepted",
     "analysis/rederive_run_y.py",
     "        if not n_fast or n_same != n_fast or n_fast != n_slow:",
     "        if False:",
     "tests.test_harness_invariants.RunYsOutputIsIdenticalToTheTokenAndThatIsChecked."
     "test_one_changed_token_is_refused"),
    ("run Y's derivation stops comparing outputs token by token",
     "analysis/rederive_run_y.py",
     "    bad_out = check_outputs(same)",
     "    bad_out = []",
     "tests.test_harness_invariants.RunYsOutputIsIdenticalToTheTokenAndThatIsChecked."
     "test_main_runs_the_check"),
    # --- the figure registry, and the derivations it asks -------------------
    # A sweep changed one prose decimal at a time outside the census and the
    # claims job caught eight of twenty-six. The registry's first run found
    # plan X quoting run Y's log-ratio defect. Each mutation below breaks one
    # thing the registry relies on, or one derivation's promise that what it
    # reports is what it checks.
    ('an edited figure is no longer reported bare',
     'analysis/figure_registry.py',
     '                row["bare"].add(v)\n',
     '                pass\n',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_an_edited_figure_is_a_value_nothing_accounts_for'),
    ('a cross-document quote stops being held to its derivation',
     'analysis/figure_registry.py',
     '                elif v not in anywhere[why]:',
     '                elif False:',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_a_cross_document_quote_follows_the_derivation'),
    ('a quote is accepted without its source carrying it',
     'analysis/figure_registry.py',
     '                elif v not in DEC.findall(src.read_text(encoding="utf-8")):',
     '                elif False:',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_a_quote_must_still_be_in_its_source'),
    ('an entry for a figure the document dropped is kept silently',
     'analysis/figure_registry.py',
     '            if v not in decs:\n',
     '            if False:\n',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_a_stale_or_redundant_entry_is_a_problem'),
    ('an entry for a figure a derivation reports is kept silently',
     'analysis/figure_registry.py',
     '            elif v in here:\n',
     '            elif False:\n',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_a_stale_or_redundant_entry_is_a_problem'),
    ('strict exits zero whatever it found',
     'analysis/figure_registry.py',
     '    return 1 if (strict and failed) else 0',
     '    return 0',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_strict_fails_on_what_it_reports'),
    ('the registry covers part of the excluded documents',
     'analysis/figure_registry.py',
     '    return sorted(table_coverage.EXCLUDED)',
     '    return sorted(table_coverage.EXCLUDED)[:4]',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_the_tree_is_clean_and_the_scope_is_the_census_exclusions'),
    # --- the front page -------------------------------------------------------
    ('the front page check stops comparing its blocks',
     'analysis/readme_frontpage.py',
     '        if len(hits) != 1 or hits[0][2] != body + "\\n":\n',
     '        if False:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_changed_figure_on_the_page_fails_the_check'),
    ('a front page picture drawn from other data is accepted',
     'analysis/readme_frontpage.py',
     '        elif digest not in path.read_text(encoding="utf-8"):\n',
     '        elif False:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_figure_drawn_from_other_data_fails'),
    ('the claims job stops checking the front page',
     '.github/workflows/audit.yml',
     '        run: python analysis/readme_frontpage.py --check\n',
     '        # run: python analysis/readme_frontpage.py --check\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the gate stops checking the front page',
     'bench/ci_faithful.sh',
     'run readme_frontpage -- python3 analysis/readme_frontpage.py --check\n',
     '# run readme_frontpage -- python3 analysis/readme_frontpage.py --check\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('a memory record that drops an arm is accepted',
     'analysis/placement_from_logs.py',
     '        require(sorted(arms) == sorted(expected), f"{RECORD}: {run} arms differ from the records")\n',
     '',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_memory_record_that_drops_an_arm_is_refused'),
    ("the fitter's trial loads count as the target's buffer",
     'analysis/placement_from_logs.py',
     '                if size and float(size[1]) > 0:\n',
     '                if size:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_the_parser_reads_the_target_and_not_the_trials_or_the_drafter'),
    ('a server log the manifest does not hold is read',
     'analysis/placement_from_logs.py',
     '    require(held.get(name) == hashlib.sha256(data).hexdigest(),\n',
     '    require(True,\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_log_that_is_not_the_attested_one_is_refused'),
    ('a rollback buffer printed before the weights load is read',
     'analysis/placement_from_logs.py',
     '            for later in lines[i:]:\n',
     '            for later in lines:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_the_rollback_buffer_and_the_estimate_are_the_targets'),
    ("the drafter's estimate is taken as the target's",
     'analysis/placement_from_logs.py',
     '        if found and int(found[2]) > 10000:\n',
     '        if found:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_the_rollback_buffer_and_the_estimate_are_the_targets'),
    ("the drafter totals keep the warm-up's share",
     'analysis/measured_requests.py',
     '    return kind(end.group(group)) - (kind(start.group(group)) if start else 0)\n',
     '    return kind(end.group(group))\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_rows_count_the_measured_requests_only'),
    ('the checkpoint events are counted over the whole log',
     'analysis/measured_requests.py',
     '            "checkpoints_created": part.count("created speculative checkpoint"),\n',
     '            "checkpoints_created": text.count("created speculative checkpoint"),\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_rows_count_the_measured_requests_only'),
    ('the checkpoint timers are read from the whole log',
     'analysis/measured_requests.py',
     '        path.write_text(part, encoding="utf-8")\n',
     '        path.write_text(text, encoding="utf-8")\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_rows_count_the_measured_requests_only'),
    ("the accounting counts the warm-up's checkpoints",
     'analysis/measured_requests.py',
     '    created = accounting.RE_CREATE.findall(part)\n',
     '    created = accounting.RE_CREATE.findall(text)\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_rows_count_the_measured_requests_only'),
    ('a run without a record keeps its warm-up',
     'analysis/measured_requests.py',
     '    return 1, len({found[2] for found in placement_from_logs.PROMPT.finditer(text)}) - 1\n',
     '    return 0, len({found[2] for found in placement_from_logs.PROMPT.finditer(text)})\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_warm_up_comes_from_the_arm_run_record'),
    ('a measured record drafting unlike the server passes',
     'analysis/measured_requests.py',
     '        require(new["drafter_drafted"] == old["server_drafted"],\n',
     '        require(True or new["drafter_drafted"] == old["server_drafted"],\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_a_record_that_does_not_follow_the_committed_rows_is_refused'),
    ('counters that differ with no checkpoint taken pass',
     'analysis/measured_requests.py',
     '            require(new["drafter_accepted"] == old["server_accepted"],\n',
     '            require(True or new["drafter_accepted"] == old["server_accepted"],\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_a_record_that_does_not_follow_the_committed_rows_is_refused'),
    ('a changed cell in the A21 tables is accepted',
     'analysis/measured_requests.py',
     '    if block(read(TABLES)) != tables(root) + "\\n":\n',
     '    if False:\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_a_changed_table_cell_is_found'),
    ('a changed or removed dated A21 note is accepted',
     'analysis/measured_requests.py',
     '            if text.count(note) != times:\n',
     '            if False:\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_every_paragraph_and_note_is_held'),
    ('a changed A21 paragraph is not named',
     'analysis/measured_requests.py',
     '    absent = [p for p in paragraphs(wanted_entry) if flat(p) not in flat(body)]\n',
     '    absent = []\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_every_paragraph_and_note_is_held'),
    ('text added to A21 passes',
     'analysis/measured_requests.py',
     '    if not absent and flat(body) != flat(wanted_entry):\n',
     '    if False:\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_a_sentence_added_to_the_entry_is_found'),
    ('a dated note is satisfied by A21 saying the same',
     'analysis/measured_requests.py',
     '        text = flat(rest if rel == "ERRATA.md" else read(rel))\n',
     '        text = flat(read(rel))\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_a_note_is_not_satisfied_by_the_entry'),
    ('a renamed run is read under its log name',
     'analysis/measured_requests.py',
     '        if archived == run:\n',
     '        if False:\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_logs_are_read_from_the_first_measured_request'),
    ('a log the manifest does not hold is read',
     'analysis/measured_requests.py',
     '        text = placement_from_logs.check_log(name, data, held)\n',
     '        text = data.decode("utf-8", errors="replace")\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_logs_are_read_from_the_first_measured_request'),
    ('a missing log goes unreported',
     'analysis/measured_requests.py',
     '    require(not missing, f"{len(missing)} logs not found, the first {missing[:3]}")\n',
     '    require(True, "")\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_logs_are_read_from_the_first_measured_request'),
    ('timer rows unlike the committed ones pass',
     'analysis/measured_requests.py',
     '        require([r["log"] for r in record["timers"][name]]\n',
     '        require(True or [r["log"] for r in record["timers"][name]]\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_a_record_that_does_not_follow_the_committed_rows_is_refused'),
    ('the claims job stops checking ERRATA A21',
     '.github/workflows/audit.yml',
     '        run: python analysis/measured_requests.py --check\n',
     '        # run: python analysis/measured_requests.py --check\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the gate stops checking ERRATA A21',
     'bench/ci_faithful.sh',
     'run measured_requests -- python3 analysis/measured_requests.py --check\n',
     '# run measured_requests -- python3 analysis/measured_requests.py --check\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the evidence job stops rebuilding the measured record',
     '.github/workflows/evidence.yml',
     '          python analysis/measured_requests.py --logs evidence/raw_logs*.tar.zst --check\n',
     '          python analysis/measured_requests.py --logs evidence/raw_logs*.tar.zst --write\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_evidence_job_rebuilds_the_record_from_the_archives'),
    ('runs C, D, E and H drop out of the scorecard again',
     'analysis/scorecard_runs.py',
     '    every = tally(m.scored(root, old, m.run_dir))\n',
     '    every = tally(m.scored(root, old))\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_four_runs_are_scored_under_their_committed_names'),
    ('the published scorecard is scored over every run',
     'analysis/scorecard_runs.py',
     '    published = tally(m.scored(root, old))\n',
     '    published = tally(m.scored(root, old, m.run_dir))\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_published_scorecard_is_the_one_without_the_four_runs'),
    ('a changed figure in ERRATA A22 is accepted',
     'analysis/scorecard_runs.py',
     '    return m.held_to(read, "A22", HEADING, entry(f), notes(f))\n',
     '    return []\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_check_reads_the_documents_it_is_given'),
    ('the claims job stops checking ERRATA A22',
     '.github/workflows/audit.yml',
     '        run: python analysis/scorecard_runs.py --check\n',
     '        # run: python analysis/scorecard_runs.py --check\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the gate stops checking ERRATA A22',
     'bench/ci_faithful.sh',
     'run scorecard_runs -- python3 analysis/scorecard_runs.py --check\n',
     '# run scorecard_runs -- python3 analysis/scorecard_runs.py --check\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('runs C, D, E and H are counted outside the counter record',
     'analysis/scorecard_runs.py',
     '        if not directory.is_dir() or m.ARCHIVED_AS.get(directory.name, directory.name) in recorded:\n',
     '        if not directory.is_dir() or directory.name in recorded:\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_committed_documents_match_the_records'),
    ('the measured misses are sorted from the published ones',
     'analysis/scorecard_runs.py',
     '    m_n1, m_high, m_near = partition(measured["misses"])\n',
     '    m_n1, m_high, m_near = partition(every["misses"])\n',
     'tests.test_harness_invariants.ErrataA22SaysWhatTheRecordsSay.'
     'test_the_committed_documents_match_the_records'),
    ('a reply forced on in words counts as forced on in symbols',
     'analysis/readme_frontpage.py',
     'ONLY = 0.99   # share of symbols from which appended text counts as symbols only\n',
     'ONLY = 0.0   # share of symbols from which appended text counts as symbols only\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_six_prompts_were_forced_on_in_symbols_and_code_small_in_words'),
    ('run W2\'s forced gains are taken against the natural baseline',
     'analysis/forced_length.py',
     '                                         front.only(s[mode]["baseline"], tags)))\n',
     '                                         front.only(s[0]["baseline"], tags)))\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_forced_gains_reproduce_the_published_ones'),
    ('the front page takes the symbol prompts\' gains over all ten',
     'analysis/readme_frontpage.py',
     '        subsets = {"all": None, "padded": padded, "rest": tags - padded}\n',
     '        subsets = {"all": None, "padded": None, "rest": tags - padded}\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_forced_gains_reproduce_the_published_ones'),
    ('a changed A23 page is accepted',
     'analysis/forced_length.py',
     '    missing = [] if read(PAGE) == page(f) else [f"{PAGE}: the page is not the records\'"]\n',
     '    missing = []\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_page_is_compared_byte_for_byte'),
    ('forcing one group alone takes no forced reply',
     'analysis/forced_length.py',
     '                                 + [r for r in cap[arm][k]["rows"] if r["tag"] in tags]}\n',
     '                                 + [r for r in free[arm][k]["rows"] if r["tag"] in tags]}\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_forcing_one_group_leaves_the_others_to_stop'),
    ('a run that did not force is taken as forced',
     'analysis/forced_length.py',
     '                  == ((True, None) if cap_dir != free_dir else (False, "-cap")),\n',
     '                  == ((True, None) if cap_dir != free_dir else (False, "-cap")) or True,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_a_run_that_did_not_force_is_not_taken_as_forced'),
    ('most of the shift need not come from the six',
     'analysis/forced_length.py',
     '                      < f["alone"][run, arm, "padded"] - free,\n',
     '                      < f["alone"][run, arm, "padded"] - free or True,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ("the baseline's first repeat need not start cool",
     'analysis/forced_length.py',
     'min(r["temp"] for r in others) - cool[0] >= 20,\n',
     'min(r["temp"] for r in others) - cool[0] >= -1000,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ("the draft model's acceptance need not move two ways",
     'analysis/forced_length.py',
     'min(moves) < 0 < max(moves),\n',
     'min(moves) <= max(moves),\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('most of the shift need not be a rise',
     'analysis/forced_length.py',
     '            m.require(full > free and f["alone"]',
     '            m.require(f["alone"]',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('forcing the other four need not change code_small alone',
     'analysis/forced_length.py',
     'for p in done for a in ("baseline", n4)),\n',
     'for p in done[:0] for a in ("baseline", n4)),\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('most replies behind the shares need not stop early',
     'analysis/forced_length.py',
     'for share in r["early"]) > 0.5,\n',
     'for share in r["early"]) > -1,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ("run L's thinking-off replies need not mostly stop early",
     'analysis/forced_length.py',
     'm.require(s["l_early"] > 0.5 and',
     'm.require(s["l_early"] > -1 and',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ("DFlash's acceptance on run L's full prompts need not move two ways",
     'analysis/forced_length.py',
     'min(l_moves) < 0 < max(l_moves),\n',
     'min(l_moves) <= max(l_moves),\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('ngram-mod need not cost more with thinking on',
     'analysis/forced_length.py',
     'all(v["on"] < v["off"] for v in s["ngram"].values())',
     'all(True for v in s["ngram"].values())',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('run R need not match on four full-length prompts',
     'analysis/forced_length.py',
     'len(s["r_six"]) == 6 and len(r_short) == 2,\n',
     'len(s["r_six"]) == 6,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('runs M3 and V need not match runs D and L',
     'analysis/forced_length.py',
     'matched[M3_OFF] == of_five and matched[V_OFF] == of_five,\n',
     'matched[M3_OFF] == of_five,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_other_thinking_off_runs_have_to_match_runs_d_and_l'),
    ("the front page's code_small sentence need not hold",
     'analysis/readme_frontpage.py',
     'require(all(st.mean(v) < 0 for v in word.values()),\n',
     'require(True,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_front_page_refuses_its_code_small_sentence_when_the_gain_rises'),
    ('a drafter is compared only on prompts every arm matched',
     'analysis/forced_length.py',
     'return [t for t in counts[on] if',
     'return [t for t in two if',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_each_drafter_is_compared_on_its_own_full_length_prompts'),
    ("the audit README's two figures need not round alike",
     'analysis/forced_length.py',
     '              == whole(s["cd"]["spec-draft-n8", "all", "on"]["accepted"]),\n',
     '              == whole(s["cd"]["spec-draft-n8", "all", "on"]["accepted"]) or True,\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_sentences_are_refused_when_the_figures_stop_saying_them'),
    ('a changed figure in ERRATA A23 or its notes is accepted',
     'analysis/forced_length.py',
     '    return missing + m.held_to(read, "A23", HEADING, entry(f), notes(f))\n',
     '    return missing\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_check_reads_the_documents_it_is_given'),
    ('the claims job stops checking ERRATA A23',
     '.github/workflows/audit.yml',
     '        run: python analysis/forced_length.py --check\n',
     '        # run: python analysis/forced_length.py --check\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the gate stops checking ERRATA A23',
     'bench/ci_faithful.sh',
     'run forced_length -- python3 analysis/forced_length.py --check\n',
     '# run forced_length -- python3 analysis/forced_length.py --check\n',
     'tests.test_harness_invariants.ErrataA23SaysWhatTheRecordsSay.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('run_matrix.sh passes its server arguments unquoted again',
     'run_matrix.sh',
     "    --server-args '--spec-type ngram-cache'\n",
     '    --server-args --spec-type ngram-cache\n',
     'tests.test_harness_invariants.RunMatrixPassesItsServerArgsAsOneString.'
     'test_the_runner_takes_every_call'),
    ("A13's counts take the concurrency arm-runs",
     'analysis/measured_requests.py',
     '    single = [r for r in old if "_conc4" not in r["run"] and "_conc8" not in r["run"]]\n',
     '    single = list(old)\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_committed_documents_match_the_records'),
    ('every external arm-run counts as sent together',
     'analysis/measured_requests.py',
     '                and ("conc4" in o["run"] or "conc8" in o["run"])]\n',
     '                and o["run"]]\n',
     'tests.test_harness_invariants.ErrataA21SaysWhatTheRecordsSay.'
     'test_the_committed_documents_match_the_records'),
    ('a changed figure in ERRATA A20 is accepted',
     'analysis/placement_effects.py',
     '    return [s for s in statements(root) if not said(s, body)]\n',
     '    return []\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_a_changed_figure_in_the_entry_is_found'),
    ('an arm placed like its baseline passes as moved',
     'analysis/placement_effects.py',
     '                require(size < base, f"{run} {arm}: did not keep more in host memory")\n',
     '                pass\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_an_arm_placed_like_its_baseline_is_refused'),
    ('runs at one margin that differ are merged',
     'analysis/placement_effects.py',
     '    require(all(len(v) == 1 for v in out.values()),\n',
     '    require(True,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_runs_at_one_margin_that_differ_are_refused'),
    ('an estimate without the double count passes',
     'analysis/placement_effects.py',
     '            require(abs((free - f) - grown) <= 3 and abs((c - context) - grown) <= 3,\n',
     '            require(True,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_an_estimate_that_does_not_count_the_rollback_twice_is_refused'),
    ('arms other than the four named copy weights unnoticed',
     'analysis/placement_effects.py',
     '    require(keys == {("O", "ngram-mod-n24"), ("O2", "ngram-mod-n24"), ("O3", "ngram-mod-n24"),\n',
     '    require(True or keys == {("O", "ngram-mod-n24"), ("O2", "ngram-mod-n24"), ("O3", "ngram-mod-n24"),\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_an_ngram_mod_arm_whose_steps_never_copied_is_refused'),
    ("a sequence's last tokens are split across micro-batches",
     'analysis/placement_from_logs.py',
     '        if keep:\n',
     '        if False:\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_micro_batches_split_as_llama_cpp_does'),
    ('a split that is not unified takes any sequence',
     'analysis/placement_from_logs.py',
     '            if not used[i] and seq not in cur and not (sequential and cur and seq != cur[-1] + 1):\n',
     '            if not used[i] and seq not in cur:\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_micro_batches_split_as_llama_cpp_does'),
    ('a short tail is not left for the next micro-batch',
     'analysis/placement_from_logs.py',
     '                    while left(0) < keep:\n',
     '                    while left(0) < 0:\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_micro_batches_split_as_llama_cpp_does'),
    ('a micro-batch of prompt tokens counts for the draft',
     'analysis/placement_from_logs.py',
     '        largest = max(len(u) for u in ubatches if min(u) < generated)\n',
     '        largest = max(len(u) for u in ubatches)\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ('a micro-batch holding a generated token counts as prompt only',
     'analysis/placement_from_logs.py',
     '        prompt_only = max([prompt_only] + [len(u) for u in ubatches if min(u) >= generated])\n',
     '        prompt_only = max([prompt_only] + [len(u) for u in ubatches])\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ('the trace of run Y is not compared with its README',
     'analysis/rederive_run_y.py',
     '    bad += check_trace(DOCS[0])\n',
     '',
     'tests.test_harness_invariants.RunYsTableMustBeDerivedFromItsData.'
     'test_utilisation_falls_in_both_arms_over_the_trace'),
    ("run Y's trace sentence is accepted whatever it says",
     'analysis/rederive_run_y.py',
     '    return [f"{doc}: does not say {want!r}" for want in wants if want not in text]\n',
     '    return []\n',
     'tests.test_harness_invariants.RunYsTableMustBeDerivedFromItsData.'
     'test_utilisation_falls_in_both_arms_over_the_trace'),
    ('a run that held the placement fixed goes unnoticed',
     'analysis/readme_frontpage.py',
     '    require(all(size < arms_["baseline"] for arms_ in held.values() for a, size in arms_.items()\n',
     '    require(True or all(size < arms_["baseline"] for arms_ in held.values() for a, size in arms_.items()\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_run_that_held_the_placement_fixed_is_refused'),
    ('a figure edited by hand passes',
     'analysis/readme_frontpage.py',
     '        elif recorded.get(rel) != hashlib.sha256(path.read_bytes()).hexdigest():\n',
     '        elif False:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_figure_edited_or_drawn_by_another_script_fails'),
    ('figures drawn by an older script pass',
     'analysis/readme_frontpage.py',
     '    if recorded.get(DRAWER) != hashlib.sha256((root / DRAWER).read_bytes()).hexdigest():\n',
     '    if False:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_figure_edited_or_drawn_by_another_script_fails'),
    ('a prompt goes into its first call whole',
     'analysis/placement_from_logs.py',
     '            end = later.get(task, sizes[task])\n',
     '            end = sizes[task]\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ("a prompt's decoded tokens are counted again",
     'analysis/placement_from_logs.py',
     '            prompts[slot], later[task] = end - done, done\n',
     '            prompts[slot], later[task] = end, done\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ('a long step without a draft goes unnoticed',
     'analysis/placement_from_logs.py',
     '            long_plain += largest >= COPIED\n',
     '            long_plain += 0\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ('the record is built from a log the manifest does not hold',
     'analysis/placement_from_logs.py',
     '        text = check_log(name, data, held)\n',
     '        text = data.decode("utf-8", errors="replace")\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_a_log_the_manifest_does_not_hold_stops_the_record'),
    ('an n-gram arm may lack its steps',
     'analysis/placement_effects.py',
     '        require(sorted(drafted) == sorted(a for a in held[run] if kind(a) != "baseline"),\n',
     '        require(all(a in drafted for a in held[run] if a.startswith("spec-")),\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_an_n_gram_arm_without_its_steps_is_refused'),
    ('a deeper draft may move no more of the target',
     'analysis/placement_effects.py',
     '            require(all(a > b for a, b in zip(on_gpu, on_gpu[1:])),\n',
     '            require(True,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_a_deeper_draft_that_moves_no_more_is_refused'),
    ('a prompt differing between two repeats is not counted',
     'analysis/readme_frontpage.py',
     '    return sum(len(v) > 1 for v in out.values())\n',
     '    return sum(len(v) > 3 for v in out.values())\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_runs_in_flight_do_not_repeat_their_text'),
    ('the evidence job stops checking the placement record',
     '.github/workflows/evidence.yml',
     '          python analysis/placement_from_logs.py --logs evidence/raw_logs*.tar.zst --check\n',
     '          python analysis/placement_from_logs.py --logs evidence/raw_logs*.tar.zst --write\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_the_evidence_job_rebuilds_the_record_from_the_archives'),
    ("the evidence job's placement check is commented out",
     '.github/workflows/evidence.yml',
     '          python analysis/placement_from_logs.py --logs evidence/raw_logs*.tar.zst --check\n',
     '          # python analysis/placement_from_logs.py --logs evidence/raw_logs*.tar.zst --check\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_the_evidence_job_rebuilds_the_record_from_the_archives'),
    ('the claims job stops checking ERRATA A20',
     '.github/workflows/audit.yml',
     '        run: python analysis/placement_effects.py --check\n',
     '        # run: python analysis/placement_effects.py --check\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('the gate stops checking ERRATA A20',
     'bench/ci_faithful.sh',
     'run placement_effects -- python3 analysis/placement_effects.py --check\n',
     '# run placement_effects -- python3 analysis/placement_effects.py --check\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_the_claims_job_and_the_gate_run_it'),
    ('a request that ran alone counts as full load',
     'analysis/readme_frontpage.py',
     '               if sum(r["t_start"] <= (a + b) / 2 < r["t_end"] for r in rows) >= level)\n',
     '               if sum(r["t_start"] <= (a + b) / 2 < r["t_end"] for r in rows) >= 1)\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_request_that_ran_alone_is_not_counted_as_full'),
    ('the claims job stops running the registry',
     '.github/workflows/audit.yml',
     '        run: python analysis/figure_registry.py --strict\n',
     '',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_the_claims_job_and_the_gate_run_it_strict'),
    ('the gate stops running the registry',
     'bench/ci_faithful.sh',
     'run figure_registry -- python3 analysis/figure_registry.py --strict\n',
     '',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_the_claims_job_and_the_gate_run_it_strict'),
    ("plan Z's check stops comparing what it reports",
     'analysis/plan_z_power.py',
     '    figures = prose_figures()',
     '    figures = {}',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_plan_z'),
    ("plan Z stops checking its quote of layer A's spread",
     'analysis/plan_z_power.py',
     '        "layer A\'s calibration spread": f"{_layer_a()[\'spread\']:.3f} %",\n',
     '',
     'tests.test_harness_invariants.EveryProseFigureOutsideTheCensusIsAccountedFor.'
     'test_the_tree_is_clean_and_the_scope_is_the_census_exclusions'),
    ("plan S's check stops comparing what it reports",
     'analysis/plan_siblings_power.py',
     '    for what, v in prose_figures(inp).items():',
     '    for what, v in {}.items():',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_plan_siblings'),
    ("run Y's check stops comparing the telemetry it reports",
     'analysis/rederive_run_y.py',
     '    for what, v in tel_figures(tel).items():',
     '    for what, v in {}.items():',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_run_y'),
    ("plan X's prose check stops comparing what it reports",
     'analysis/load_run_power.py',
     '    figures = figures or prose_figures()',
     '    figures = figures or {}',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_plan_x'),
    ("plan X's --check stops running the prose check",
     'analysis/load_run_power.py',
     '                   + check_prose(txt))',
     '                   )',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_plan_x'),
    ("plan X's prose check matches inside a longer number",
     'analysis/load_run_power.py',
     '        if not re.search(r"(?<![\\w.])" + re.escape(v) + r"(?![\\w])", flat):',
     '        if v not in flat:',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_plan_x_reads_a_number_whole'),
    ("plan Y's hours column is compared for the chosen row only",
     'analysis/rederive_run_y.py',
     '        if got_h != want_h:',
     '        if False:',
     'tests.test_harness_invariants.EachDerivationChecksWhatItReports.'
     'test_plan_y_hours_column'),
    ("layer A's README prose stops being compared",
     'analysis/layer_a_slope.py',
     '        for what, want in want_prose.items():',
     '        for what, want in {}.items():',
     'tests.test_harness_invariants.LayerAsReadingHasTestsOfItsOwn.'
     'test_a_changed_prose_figure_fails'),
    ("layer A's README rows stop being compared",
     'analysis/layer_a_slope.py',
     '            ok = got == v',
     '            ok = True',
     'tests.test_harness_invariants.LayerAsReadingHasTestsOfItsOwn.'
     'test_a_changed_row_fails'),
    ("A16's step is a literal in its derivation",
     'analysis/plan_z_power.py',
     '    return {"step_pct": round(s["gap_pct"], 2),',
     '    return {"step_pct": 3.93,',
     'tests.test_harness_invariants.A16HasOneSource.'
     'test_the_derivation_follows_the_data'),
    ("plan S's A16 step is a literal again",
     'analysis/plan_siblings_power.py',
     '    return plan_z_power.a16_quoted()["step_pct"]',
     '    return 3.93',
     'tests.test_harness_invariants.A16HasOneSource.'
     'test_every_consumer_follows_it'),
    ("run Y's A16 step is a literal again",
     'analysis/rederive_run_y.py',
     '    return plan_z_power.a16_quoted()["step_pct"]',
     '    return 3.93',
     'tests.test_harness_invariants.A16HasOneSource.'
     'test_every_consumer_follows_it'),
    ("layer A's A16 figures are literals again",
     'analysis/layer_a_slope.py',
     '    return q["step_pct"], q["divergence_c"]',
     '    return 3.93, 1.67',
     'tests.test_harness_invariants.A16HasOneSource.'
     'test_every_consumer_follows_it'),
    ("the arm's environment never reaches the server",
     'bench/retest_runner.py',
     '    env.update(arm_env or {})\n',
     '',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ("run_arm stops passing the arm's environment",
     'bench/retest_runner.py',
     '                        arm_env=ARM_ENV.get(arm_base(arm)))',
     '                        arm_env=None)',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ('an inherited OpenMP variable is let through',
     'bench/retest_runner.py',
     'if _inherited_runtime_env:',
     'if False:',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_an_inherited_openmp_variable_is_refused'),
    ('OMP_NUM_THREADS stops being let through',
     'bench/retest_runner.py',
     '                                and k != "OMP_NUM_THREADS")',
     '                                and True)',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_an_inherited_openmp_variable_is_refused'),
    ('--poll goes in without --poll-batch beside -tb',
     'bench/retest_runner.py',
     '        cmd += ["--poll", POLL, "--poll-batch", POLL]',
     '        cmd += ["--poll", POLL]',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ('a per-arm --poll-batch escapes the double-poll refusal',
     'bench/retest_runner.py',
     '                        if {"--poll", "--poll-batch"} & set(ARMS.get(arm_base(a), [])))',
     '                        if {"--poll"} & set(ARMS.get(arm_base(a), [])))',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_a_global_poll_and_a_per_arm_poll_are_refused'),
    ("the record's environment is read as empty",
     'bench/retest_runner.py',
     '        if sep and k.startswith(RUNTIME_ENV_PREFIXES):',
     '        if False:',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ('the main thread is not the one whose tid is the pid',
     'bench/retest_runner.py',
     '"main": tid == pid,',
     '"main": tid != pid,',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ("a thread's processor time is not the difference across the requests",
     'bench/retest_runner.py',
     '"ticks": ticks - before.get(tid, (name, 0, cpu))[1],',
     '"ticks": -1,',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ('a TERM ends the runner without its finally',
     'bench/retest_runner.py',
     '    signal.signal(signal.SIGTERM, _term_is_an_interrupt)\n',
     '',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_a_term_unwinds_the_runner_through_its_finally'),
    ('a mapping marked deleted is hashed from its path',
     'bench/retest_runner.py',
     '        deleted = path.endswith(" (deleted)")',
     '        deleted = False',
     'tests.test_harness_invariants.WhatTheServerLoadedMustBeRecordedNotInferred.test_a_library_replaced_while_mapped_is_an_error_not_a_hash'),
    ('a mapped path with a space is cut in two',
     'bench/retest_runner.py',
     '        parts = line.split(maxsplit=5)',
     '        parts = line.split()',
     'tests.test_harness_invariants.WhatTheServerLoadedMustBeRecordedNotInferred.test_a_path_with_a_space_is_read_whole'),
    ("the memory instrument's reason is dropped again",
     'bench/retest_runner.py',
     '        why = " ".join((e.output or "").split())[:300]',
     '        why = ""',
     'tests.test_harness_invariants.AnArmRunMustBeJoinableToATrace.test_the_memory_instrument_records_the_reason_it_could_not_read'),
    ("plan S's driver stops checking for libgomp",
     'bench/run_s_siblings.sh',
     'if ! printf \'%s\\n\' "$LIBS" | grep \'libgomp\\.so\' > /dev/null; then',
     'if false; then',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_plan_s_driver_refuses_a_build_without_openmp'),
    ("plan S's driver stops checking its run with the reading",
     'bench/run_s_siblings.sh',
     'python3 "$HERE/../analysis/rederive_run_s.py" --conditions "$out" || rc=1\n',
     '',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_plan_s_driver_checks_its_run_with_the_reading'),
    ("plan S's driver takes its lock with a plain redirect",
     'bench/run_s_siblings.sh',
     "( set -C; printf 'plan S siblings",
     "( printf 'plan S siblings",
     'tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_every_driver_writes_a_lock_the_guard_searches'),
    ("plan S's driver sets no EXIT trap",
     'bench/run_s_siblings.sh',
     'trap cleanup EXIT\n',
     '',
     'tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_lock_is_released_on_every_exit_and_only_by_its_owner'),
    ("layer A's driver takes its lock with a plain redirect",
     'bench/run_z_layer_a.sh',
     "( set -C; printf 'plan Z layer A",
     "( printf 'plan Z layer A",
     'tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_every_driver_writes_a_lock_the_guard_searches'),
    ("layer A's driver removes a lock it did not take",
     'bench/run_z_layer_a.sh',
     '    [ "$LOCK_OURS" = 1 ] && rm -f "$GPU_LOCK"\n',
     '    rm -f "$GPU_LOCK"\n',
     'tests.test_harness_invariants.AMeasurementMustAnnounceItselfWithTheLock.test_the_lock_is_released_on_every_exit_and_only_by_its_owner'),
    ("layer A's driver waits out the load before a signal",
     'bench/run_z_layer_a.sh',
     '    "$LOAD" "$@" > "$out" 2> "$err" &\n    LOAD_PID=$!\n    wait "$LOAD_PID" || rc=$?\n',
     '    "$LOAD" "$@" > "$out" 2> "$err" || rc=$?\n',
     'tests.test_harness_invariants.TheLayerADriverCleansUpOnEveryExit.test_a_term_stops_the_load_and_the_driver_at_once'),
    ("layer A's driver reads a locked card as restored",
     'bench/run_z_layer_a.sh',
     '        elif [ "$sm" -le "$IDLE_SM_MAX" ]; then',
     '        elif true; then',
     'tests.test_harness_invariants.TheLayerADriverCleansUpOnEveryExit.test_a_restore_that_did_not_take_fails_the_run'),
    ("layer A's driver swallows a refused reset",
     'bench/run_z_layer_a.sh',
     '        || { rc=1; echo "reset of the core clock failed: $said" >&2; }',
     '        || true',
     'tests.test_harness_invariants.TheLayerADriverCleansUpOnEveryExit.test_a_reset_that_was_refused_fails_the_run'),
    ("layer A's driver exits zero after a failed restore",
     'bench/run_z_layer_a.sh',
     '    [ "$RESTORE_FAILED" = 1 ] && exit 3\n',
     '',
     'tests.test_harness_invariants.TheLayerADriverCleansUpOnEveryExit.test_a_restore_that_did_not_take_fails_the_run'),
    ("layer A's driver signals its whole process group again",
     'bench/run_z_layer_a.sh',
     "trap 'exit 143' TERM",
     'trap \'restore; kill "${TELE_PID:-0}" 2>/dev/null || true\' TERM',
     'tests.test_harness_invariants.TheLayerADriverCleansUpOnEveryExit.test_a_term_stops_the_load_and_the_driver_at_once'),
    ("the sampler writes NVML's errors into the trace again",
     'bench/gpu_telemetry.sh',
     '        printf \'%s %s\\n\' "$wall" "$row" >> "$OUT.err"',
     '        printf \'%s\\n\' "$row" >> "$OUT"',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_a_failed_query_is_not_a_sample'),
    ("the reading stops comparing each arm's environment",
     'analysis/rederive_run_s.py',
     '        elif env != d["env"][arm]:',
     '        elif False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ('the reading stops requiring libgomp',
     'analysis/rederive_run_s.py',
     '                pathlib.PurePath(q).name.startswith("libgomp") for q in mapped):',
     '                True for q in mapped):',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ('the reading stops requiring the per-thread time',
     'analysis/rederive_run_s.py',
     '            thr_bad.append(f"{name}: server_threads is {thr!r}"[:160])',
     '            pass',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ("the reading stops comparing the order with the plan's",
     'analysis/rederive_run_s.py',
     '    if man.get("order_mode") != d["order"]:',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ("the reading stops comparing the token cap with the plan's",
     'analysis/rederive_run_s.py',
     '    if man.get("max_tokens") != d["cap"]:',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ("the reading stops comparing the build with the plan's",
     'analysis/rederive_run_s.py',
     '    if any(len(c) < 7 or not d["commit"].startswith(c) for c in commits):',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ('a request row without its fields is read rather than refused',
     'analysis/rederive_run_s.py',
     '            miss = [k for k in ("tag", "predicted_n", "predicted_ms", "t_start")',
     '            miss = [k for k in ()',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ("the plan's arm environments are not checked for shape",
     'analysis/rederive_run_s.py',
     '    if envs[0] or envs[1] or not envs[2]:',
     '    if False:',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_the_design_is_read_from_the_plan_not_held_here'),
    ('the order is held here instead of read from the plan',
     'analysis/rederive_run_s.py',
     '    order = one_of(r"blocks of three in `(\\w+)` order", "the order")',
     '    order = "latin"',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_the_design_is_read_from_the_plan_not_held_here'),
    ("the other threads' time counts the main thread too",
     'analysis/rederive_run_s.py',
     '            sum(t["ticks"] for t in thr["threads"] if not t["main"])',
     '            sum(t["ticks"] for t in thr["threads"])',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_the_clean_run_meets_every_condition_and_derives'),
    ("the reading's command-line check always passes",
     'analysis/rederive_run_s.py',
     '        if bad:\n            return 1\n',
     '',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_reading_checks_a_directory_from_the_command_line'),
    ("plan S's design table may carry a row nothing derives",
     'analysis/plan_siblings_power.py',
     '    if extra:\n',
     '    if False:\n',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_a_design_row_nothing_derives_is_refused_in_plan_s'),
    ("plan S's two spreads are compared by presence only",
     'analysis/plan_siblings_power.py',
     '                f"within-block log ratios spread {effect_sd}"):',
     '                effect_sd):',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_plan_s_spreads_swapped_are_refused'),
    ("plan Z's tables may carry a row nothing derives",
     'analysis/plan_z_power.py',
     '            bad.append(f"{doc}: the {what} table has a row {cells[0]!r} that nothing "\n                       f"derives")\n',
     '            pass\n',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_a_row_nothing_derives_or_a_row_twice_is_refused_in_plan_z'),
    ("plan Z's tables may carry a row twice",
     'analysis/plan_z_power.py',
     '        if cells[0] in seen:',
     '        if False:',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_a_row_nothing_derives_or_a_row_twice_is_refused_in_plan_z'),
    ("plan Z stops comparing layer A's sample count",
     'analysis/plan_z_power.py',
     '        "layer A\'s samples": f"all {len(_layer_a()[\'tel\'])} telemetry samples",\n',
     '',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_plan_z_whole_numbers_are_compared'),
    ("layer A's README may carry a label twice",
     'analysis/layer_a_slope.py',
     '                if cells[0] in rows:\n                    twice.append(cells[0])',
     '                if False:\n                    twice.append(cells[0])',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_a_label_on_two_rows_is_refused_in_layer_a'),
    ("layer A's slope is fitted through the offset between phases",
     'analysis/layer_a_slope.py',
     '        mx, my = st.fmean(r["temp"] for r in w), st.fmean(r["bw"] for r in w)',
     '        mx, my = 0.0, 0.0',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_slope_is_fitted_within_each_phase'),
    ("layer A's bound is not widened for correlated residuals",
     'analysis/layer_a_slope.py',
     '        k = math.sqrt((1 + rho) / (1 - rho))',
     '        k = 1.0',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_bound_widens_for_correlated_residuals'),
    ('layer A stops comparing the noise floors',
     'analysis/layer_a_slope.py',
     '             "the step in noise floors": f"{v[\'step\'] / v[\'floor\']:.0f} noise floors",\n',
     '',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_layer_a_whole_numbers_are_compared'),
    ('layer A compares prose figures line by line again',
     'analysis/layer_a_slope.py',
     '            ok = want in " ".join(text.split())',
     '            ok = want in text',
     'tests.test_harness_invariants.LayerAsReadingHasTestsOfItsOwn.test_the_committed_pilot_holds_every_premise'),
    ("plan X's quote of run Y is compared by presence only",
     'analysis/rederive_run_y.py',
     '            for what, want in plan_x_quotes(rows).items() if want not in flat]',
     '            for what, want in plan_x_quotes(rows).items() if False]',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_plan_x_run_y_arms_swapped_are_refused'),
    ("run Y's check stops comparing plan X's quote",
     'analysis/rederive_run_y.py',
     '    bad_out = check_outputs(same) + check_plan_x(rows)',
     '    bad_out = check_outputs(same)',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_plan_x_run_y_arms_swapped_are_refused'),
    ("plan X's D levels are compared by presence only",
     'analysis/load_run_power.py',
     '        if want not in flat:\n            bad.append(f"D\'s two levels',
     '        if False:\n            bad.append(f"D\'s two levels',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_plan_x_d_levels_swapped_are_refused'),
    ("plan X's hazard sentence names the ends the other way round",
     'analysis/load_run_power.py',
     '    f, s_ = ends["fast"], ends["slow"]',
     '    s_, f = ends["fast"], ends["slow"]',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_hazard_ends_are_compared_as_their_sentence'),
    ('the sixth mask refusal goes',
     'bench/cpu_siblings.py',
     '    if distinct and packed and len(p_cores) >= len(d_cores):',
     '    if False:',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_two_sets_spanning_as_many_cores_are_refused'),
    ('the mirror guard skips method anchors again',
     'tests/test_harness_invariants.py',
     '            elif len(rest) == 2:\n                hits = [rest[1]] if rest[1] in git_tests.get(rest[0], []) else []',
     '            elif len(rest) == 2:\n                hits = []',
     'tests.test_harness_invariants.EveryPerturbationAnchorMustResolve.test_no_anchor_names_a_class_that_cannot_pass_in_the_mirror'),
    ('the wall-clock offset is zero',
     'bench/retest_runner.py',
     '    return time.time() - time.perf_counter()',
     '    return 0.0',
     'tests.test_harness_invariants.AnArmRunMustBeJoinableToATrace.test_the_offset_converts_a_monotonic_time'),
    ('the sampler samples into a file it cannot create',
     'bench/gpu_telemetry.sh',
     'if ! : > "$OUT" 2>/dev/null; then',
     'if false; then',
     'tests.test_harness_invariants.ASamplerMustNotBeAbleToWriteNothing.test_the_sampler_refuses_rather_than_sampling_into_nothing'),
    ("the sampler's header miscounts the full traces",
     'bench/gpu_telemetry.sh',
     '#            One trace:',
     '#            Two traces:',
     'tests.test_harness_invariants.ASamplerMustNotBeAbleToWriteNothing.test_its_header_counts_the_traces_this_tree_holds'),
    ("layer A's driver stops looking at the sampler after starting it",
     'bench/run_z_layer_a.sh',
     'kill -0 "$TELE_PID" 2>/dev/null || die "telemetry died at startup"',
     ':',
     'tests.test_harness_invariants.ASamplerMustNotBeAbleToWriteNothing.test_every_driver_checks_the_sampler_survived_startup'),
    ('the snapshot stops naming the card',
     'bench/retest_runner.py',
     '    "uuid"\n)',
     '    "pci.bus_id"\n)',
     'tests.test_harness_invariants.EveryMeasurementMustNameItsCard.test_the_runner_records_which_card'),
    ("the port range reaches into the kernel's ephemeral range again",
     'tests/test_harness_invariants.py',
     '_PORT_LO, _PORT_SPAN = 20000, 12000',
     '_PORT_LO, _PORT_SPAN = 20000, 40000',
     'tests.test_harness_invariants.ThePortAllocatorMustNotRaceTheKernel.test_the_whole_declared_range_is_below_it'),
    ("layer A's driver locks without clearing what it inherited",
     'bench/run_z_layer_a.sh',
     'unlock || die "could not reset the clocks before starting"\n',
     '',
     'tests.test_harness_invariants.TheClockLockGuardsMustNotBeDead.test_it_clears_an_inherited_lock_before_it_locks'),
    ('the spin rule always says the workers spun',
     'analysis/rederive_run_s.py',
     '    return packed > 0 and passive <= 0.5 * packed',
     '    return True',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_candidate_stands_only_if_the_workers_were_seen_to_spin'),
    ('a malformed thread entry is read rather than refused',
     'analysis/rederive_run_s.py',
     '                or not all(isinstance(t, dict) and isinstance(t.get("ticks"), int)',
     '                or not all(isinstance(t, dict)',
     'tests.test_harness_invariants.PlanSsReadingMustVerifyTheDesignBeforeItReads.test_each_registered_condition_is_refused_when_broken'),
    ("the thread record is the total, not the requests' window",
     'bench/retest_runner.py',
     '"ticks": ticks - before.get(tid, (name, 0, cpu))[1],',
     '"ticks": ticks,',
     'tests.test_harness_invariants.PlanSsThreeArmsMustFitInOneInvocation.test_the_record_names_what_the_server_was_given'),
    ('the teardown can be interrupted again',
     'bench/retest_runner.py',
     '        _held = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})\n',
     '        _held = signal.pthread_sigmask(signal.SIG_BLOCK, set())\n',
     'tests.test_harness_invariants.AReviewOfPR7FoundTheseAndEachHasAGuard.test_the_teardown_runs_with_both_signals_blocked'),
    ('the mutation runner writes bytecode again',
     'tests/mutate.py',
     '    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")\n',
     '    env = dict(os.environ)\n',
     'tests.test_harness_invariants.TheMutationRunnerNeverTouchesTheRealTree.test_no_perturbation_can_leave_stale_bytecode_for_the_next'),
    ("CITATION.cff lists two licences again, which Zenodo rejects",
     "CITATION.cff",
     "license: MIT\n",
     "license:\n  - CC0-1.0\n  - MIT\n",
     "tests.test_harness_invariants.AVersionThatIsNotATagMustSayItIsNotOne"),
    # --- the memory reader's card, and a test's temporary directory ---------
    ("the reader ignores --pci, so the default card is read whatever was asked",
     "bench/vram_temp.py",
     "        pci, argv = argv[1], argv[2:]",
     "        argv = argv[2:]",
     "tests.test_harness_invariants.TheMemoryTemperatureIsReadOffTheCardThatWasMeasured.test_the_argument_wins_over_the_variable"),
    ("the reader keeps nvidia-smi's spelling, which sysfs has no device under",
     "bench/vram_temp.py",
     '    return f"{int(parts[0], 16):04x}:{parts[1]}:{dev}.{fn}"',
     "    return s",
     "tests.test_harness_invariants.TheMemoryTemperatureIsReadOffTheCardThatWasMeasured.test_both_spellings_of_an_address_name_one_device"),
    ("an address with a path in it reaches sysfs",
     "bench/vram_temp.py",
     '            or fn not in tuple("01234567")):',
     "            or False):",
     "tests.test_harness_invariants.TheMemoryTemperatureIsReadOffTheCardThatWasMeasured.test_both_spellings_of_an_address_name_one_device"),
    ("the runner stops telling the reader which card",
     "bench/retest_runner.py",
     '            ["sudo", "-n", sys.executable, _vram_temp_tool(), "--pci", pci],',
     '            ["sudo", "-n", sys.executable, _vram_temp_tool()],',
     "tests.test_harness_invariants.TheMemoryTemperatureIsReadOffTheCardThatWasMeasured.test_the_runner_passes_the_cards_address"),
    ("a CUDA index among several cards is taken as nvidia-smi's index",
     "bench/retest_runner.py",
     "        if (GPU.isdigit()\n",
     "        if (False and GPU.isdigit()\n",
     "tests.test_harness_invariants.TheMemoryTemperatureIsReadOffTheCardThatWasMeasured.test_a_cuda_index_among_several_cards_is_refused"),
    ("the TERM test makes its output directory with mkdtemp and leaves it",
     "tests/test_harness_invariants.py",
     '                                              "BENCH_OUT": out.name}), \\\n',
     '                                              "BENCH_OUT": tempfile.mkdtemp()}), \\\n',
     "tests.test_harness_invariants.NoTestLeavesATemporaryDirectoryBehind"),
    ('warm-up requests are counted with the measured ones',
     'analysis/placement_from_logs.py',
     '    for gen, prompts, drafting in decode_calls(measured_part(text, warmup, measured)):\n',
     '    for gen, prompts, drafting in decode_calls(text):\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ('a log with another number of requests is accepted',
     'analysis/placement_from_logs.py',
     '    require(len(starts) == warmup + measured,\n',
     '    require(True,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_drafted_steps_read_the_largest_micro_batch_holding_a_drafted_token'),
    ('every arm is taken to send one warm-up request',
     'analysis/placement_from_logs.py',
     '    return record["concurrency"], len(record["rows"])\n',
     '    return 1, len(record["rows"])\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_the_warm_up_is_the_number_of_requests_run_at_once'),
    ('the front page accepts an arm that read no long prompt',
     'analysis/readme_frontpage.py',
     '    require(all(prompts[run][a] >= placement_from_logs.COPIED\n',
     '    require(True or all(prompts[run][a] >= placement_from_logs.COPIED\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_an_arm_that_read_no_long_prompt_is_refused'),
    ('A20 accepts an arm that read no long prompt',
     'analysis/placement_effects.py',
     '            require(size == whole or record["prompts"][run][arm] >= placement_from_logs.COPIED,\n',
     '            require(True,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_a_host_arm_that_read_no_long_prompt_is_refused'),
    ('A20 accepts another margin',
     'analysis/placement_effects.py',
     '    require(at.get("1024") == {"J2"} and at.get("2048") == {"K1", "K", "L"}\n',
     '    require(True or at.get("1024") == {"J2"} and at.get("2048") == {"K1", "K", "L"}\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_a_margin_other_than_the_stated_ones_is_refused'),
    ('a changed figure in a dated note is accepted',
     'analysis/placement_effects.py',
     '        missing += [f"{rel}: {p}" for p in phrases if not said(p, text)]\n',
     '        missing += []\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_a_changed_figure_in_a_dated_note_is_found'),
    ('the check leaves the dated notes out',
     'analysis/placement_effects.py',
     '        missing = check((ROOT / "ERRATA.md").read_text(encoding="utf-8")) + check_notes()\n',
     '        missing = check((ROOT / "ERRATA.md").read_text(encoding="utf-8"))\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_the_check_reads_the_dated_notes_too'),
    ('a figure description keeps an old number',
     'analysis/readme_frontpage.py',
     '            if not re.search(rf\'<img src="\\.\\./{FIGURES}/{name}\\.svg"[^>]* alt="{re.escape(alt)}"\', text)]\n',
     '            if False]\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_a_figure_description_with_another_number_fails'),
    ('a description on another image passes',
     'analysis/readme_frontpage.py',
     '            if not re.search(rf\'<img src="\\.\\./{FIGURES}/{name}\\.svg"[^>]* alt="{re.escape(alt)}"\', text)]\n',
     '            if f\'alt="{alt}"\' not in text]\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_a_description_on_another_image_fails'),
    ('the methods description may call a loss level',
     'analysis/readme_frontpage.py',
     '            and -1 < max(v for a, v in o2_change.items() if a.startswith("ngram")) <= 0\n',
     '            and -100 < max(v for a, v in o2_change.items() if a.startswith("ngram")) <= 0\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords'
     '.test_a_methods_description_the_data_no_longer_bears_out_is_refused'),
    ('the methods figure may describe other data',
     'analysis/readme_frontpage.py',
     '    require(min(o2_change[a] for a in ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2")) > 0\n',
     '    require(True or min(o2_change[a] for a in ("spec-dflash-n2", "spec-dflash-n4", "spec-mtp-n2")) > 0\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_methods_description_the_data_no_longer_bears_out_is_refused'),
    ('eight requests need no copying DFlash step',
     'analysis/readme_frontpage.py',
     '    require(dflash8[0] > 0, "no DFlash step at eight requests copies weights")\n',
     '    require(True or dflash8[0] > 0, "no DFlash step at eight requests copies weights")\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_eight_requests_without_a_copying_dflash_step_are_refused'),
    ('a drafter count need not be the records',
     'analysis/readme_frontpage.py',
     '    require(counted[0] == drafted, f"{run} {name}: the drafter\'s drafted count is not the records\'")\n',
     '    require(True, f"{run} {name}: the drafter\'s drafted count is not the records\'")\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_a_drafter_count_that_is_not_the_records_is_refused'),
    ('the drafter counts the warm-up',
     'analysis/placement_from_logs.py',
     '    out = [end - start for end, start in zip(total(text), total(before))]\n',
     '    out = [end for end, start in zip(total(text), total(before))]\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_the_drafter_counts_leave_out_the_warm_up'),
    ('the drafter may count other tokens than the record',
     'analysis/placement_from_logs.py',
     '    require(out[0] == drafted,\n',
     '    require(True or out[0] == drafted,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_the_drafter_counts_leave_out_the_warm_up'),
    ('A20 accepts run L halves that differ',
     'analysis/placement_effects.py',
     '    require(thinking[0] == thinking[1] and thinking[0][0] == 0,\n',
     '    require(True or thinking[0] == thinking[1] and thinking[0][0] == 0,\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_run_l_halves_that_differ_are_refused'),
    ('A20 accepts an MTP arm that kept no more than DFlash',
     'analysis/placement_effects.py',
     '    require(all(held[r][f"spec-mtp-n{d}"] < held[r][f"spec-dflash-n{d}"] for r, d in both),\n',
     '    require(True or all(held[r][f"spec-mtp-n{d}"] < held[r][f"spec-dflash-n{d}"] for r, d in both),\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.'
     'test_an_mtp_arm_that_kept_no_more_than_dflash_is_refused'),
    ('A20 accepts two Q4_K_M leads',
     'analysis/placement_effects.py',
     '    require(len(q4) == 1, f"the Q4_K_M head\'s lead on the GPU is {sorted(q4)}")\n',
     '    require(True, f"the Q4_K_M head\'s lead on the GPU is {sorted(q4)}")\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_a_q4_lead_that_is_not_one_figure_is_refused'),
    ('a digit glued to a figure still matches',
     'analysis/placement_effects.py',
     '    return re.search(r"(?<!\\d)(?<!\\d[,.])" + re.escape(" ".join(phrase.split())) + r"(?![,.]?\\d)",\n                     text) is not None\n',
     '    return " ".join(phrase.split()) in text\n',
     'tests.test_harness_invariants.ErrataA20SaysWhatTheRecordSays.test_a_figure_with_a_digit_glued_on_is_not_that_figure'),
    ('the external model at the baseline placement goes unnoticed',
     'analysis/readme_frontpage.py',
     '    require(all(o2_run[a] < o2_run["baseline"] for a in o2_run if a.startswith("spec-draft")),\n',
     '    require(True or all(o2_run[a] < o2_run["baseline"] for a in o2_run if a.startswith("spec-draft")),\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.'
     'test_an_external_model_at_the_baseline_placement_is_refused'),
    ("run Y's trace stretches are not counted against the run",
     'analysis/rederive_run_y.py',
     '             f"the {runs} stretches with a model in memory, over {LOADED_MIB:,} MiB in use"]\n',
     '             ]\n',
     'tests.test_harness_invariants.RunYsTableMustBeDerivedFromItsData.'
     'test_the_trace_stretches_a_document_states_are_the_ones_counted'),
    ('a picture may be other than the one written',
     'analysis/readme_frontpage.py',
     '        if text.count(block) != 1:\n',
     '        if False:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_a_picture_that_is_not_as_written_is_refused'),
    ('a figure may be pointed at outside its picture',
     'analysis/readme_frontpage.py',
     '    if f"{FIGURES}/" in text or "<picture" in text:\n',
     '    if False:\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_a_picture_that_is_not_as_written_is_refused'),
    ('the pictures are not looked at',
     'analysis/readme_frontpage.py',
     '    bad += bad_pictures(text, alt_texts(data))\n',
     '',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_a_picture_that_is_not_as_written_is_refused'),
    ('the DFlash converter writes logs into a directory nothing made',
     'bench/convert_dflash.sh',
     'mkdir -p "$LOG_DIR" || die "cannot make the log directory $LOG_DIR"\n',
     '',
     'tests.test_harness_invariants.EveryPublishedFixIsStillHere.test_each_one'),
    ('the drawing script takes its labels from the page module',
     'docs/readme/generate_figures.py',
     'NAMES = DATA["names"]\n',
     'from readme_frontpage import NAMES  # noqa: E402\n',
     'tests.test_harness_invariants.TheFrontPageIsRebuiltFromTheRecords.test_the_drawing_script_reads_only_the_data_file'),
]


def _tracked() -> list:
    """Every path git tracks: what a reader clones and what CI checks out.

    This was `COPY`, a hand-written tuple of top-level paths, and three comments
    in these two files recorded it going stale: four scripts at the repository
    root, then `CITATION.cff`, then `.github`, each noticed only when the checker
    crashed or failed on the UNPERTURBED mirror. It went stale a fourth time with
    `v5_pinning_2026_09_26`, whose README the coverage census reaches by WALKING
    the tree rather than by naming it, so neither of the two guards that read
    path literals out of the checker could see it and both stayed green. A list
    is not kept in step with a tree by hand; git already holds the answer.

    Tracked, and not present-on-disk. `copytree` copies the working tree, which
    is neither: on 2026-09-01 it carried 119 MB of untracked ignored duplicates
    that an assertion reading `git ls-files` could not see, and an untracked file
    that is not ignored at all would be carried too. A mirror holding files the
    tree does not is a control measuring something other than the subject.
    """
    r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                       capture_output=True, text=True, timeout=300)
    # Fail closed. Its predecessor returned an empty skip-set when git failed,
    # which degraded in silence into mirroring every ignored file as well.
    if r.returncode != 0:
        raise SystemExit(f"git ls-files failed in {ROOT}: {r.stderr.strip()}")
    paths = [p for p in r.stdout.split("\0") if p]
    if not paths:
        raise SystemExit(f"git ls-files listed nothing in {ROOT}")
    return paths


def mirror(into: Path) -> Path:
    into.mkdir(parents=True, exist_ok=True)
    made = set()
    for rel in _tracked():
        src = ROOT / rel
        # tracked and deleted in the working tree: let the checker report that
        # rather than quietly restoring it here
        if not src.is_file():
            continue
        dst = into / rel
        if dst.parent not in made:
            dst.parent.mkdir(parents=True, exist_ok=True)
            made.add(dst.parent)
        shutil.copy2(src, dst)
    return into


def _shard_arg() -> tuple[int, int, bool]:
    """`--shard=i/n`, or (0, 1, False) for the whole list.

    Byte-identical in `tests/mutate.py` and `tests/data_mutate.py`. The claim
    that they agreed was a sentence in this docstring while this very function
    differed between them: only one copy diagnosed a malformed argument, so
    `--shard=0` raised an unpacking traceback out of the other one, in the CI
    matrix, where a traceback and a failed suite look the same. A test compares
    every name the two files define at module level now, rather than a
    hand-written pair of them.

    The stride decomposition `k % n == i` partitions the list exactly, so a set
    of shards 0..n-1 covers every item once, and a missing shard leaves a hole
    rather than a duplicate.

    Sharding exists for CI. One `unittest` subprocess per mutation is six
    minutes on a runner; eighty-four perturbations at one claim checker each is
    fifty-six minutes on a thirty-two processor host, using one of them. The
    shards are independent because each gets a mirror of its own, which is a
    stronger separation than one shared mirror and a restore loop, not a weaker
    one, and each checks its own mirror clean at the end.
    """
    for a in sys.argv[1:]:
        if a.startswith("--shard="):
            try:
                i, n = (int(x) for x in a.split("=", 1)[1].split("/", 1))
            except ValueError:
                sys.exit(f"{a} is not --shard=i/n")
            if not (n >= 1 and 0 <= i < n):
                sys.exit(f"--shard={i}/{n} is not a shard of a set of {n}")
            return i, n, True
        sys.exit(f"unknown argument {a!r}; the only one is --shard=i/n")
    return 0, 1, False


def main() -> None:
    # One `unittest` subprocess per mutation, for minutes. Same reason as
    # tests/data_mutate.py: a burst on a measuring host costs an arm-pass.
    shard, shards, sharded = _shard_arg()
    sys.path.insert(0, str(ROOT / "bench"))
    import host_guard
    host_guard.protect("the code mutation suite")
    if not sharded:
        # The whole-host lock is taken by whoever owns the host. A fan-out
        # cannot take it once per shard, and a CI matrix gives each shard a
        # runner of its own where there is nothing to serialise against.
        host_guard.serialise("verify")

    picked = [m for k, m in enumerate(MUTATIONS) if k % shards == shard]
    tag = "" if not sharded else f"shard {shard}/{shards}: "
    if not picked:
        sys.exit(f"{tag}no mutation in this slice, so it proves nothing")

    print(f"  {tag}{len(picked)} of {len(MUTATIONS)} mutations")
    print(f"  {'mutation':52s} guarding test")
    escaped = []
    # No bytecode. Every perturbation runs in ONE mirror, applied and then
    # restored, and Python accepts a cached .pyc whose recorded source size and
    # whole-second mtime match: a same-size edit whose test finishes inside the
    # second it was written leaves the MUTATED bytecode valid for the restored
    # file, and every later test in the run imports it. The port-range
    # perturbation is exactly that shape, and on 2026-11-13 a full run reported
    # one perturbation survived that a fresh mirror catches.
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory() as tmp:
        work = mirror(Path(tmp) / "work")
        for name, path, correct, defect, test in picked:
            p = work / path
            original = p.read_text(encoding="utf-8")
            if correct not in original:
                print(f"  {name:52s} ANCHOR MOVED - mutation not applied")
                escaped.append(f"{name} (anchor moved)")
                continue
            try:
                p.write_text(original.replace(correct, defect, 1), encoding="utf-8")
                r = subprocess.run([sys.executable, "-m", "unittest", test],
                                   cwd=work, capture_output=True, text=True,
                                   timeout=600, env=env)
                caught = r.returncode != 0
                print(f"  {name:52s} {'caught' if caught else '*** SURVIVED ***'}")
                if not caught:
                    escaped.append(name)
            finally:
                p.write_text(original, encoding="utf-8")

    print()
    if escaped:
        sys.exit(f"  {tag}{len(escaped)} mutation(s) survived: " + "; ".join(escaped))
    print(f"  {tag}all {len(picked)} of {len(MUTATIONS)} mutations detected")


if __name__ == "__main__":
    main()
