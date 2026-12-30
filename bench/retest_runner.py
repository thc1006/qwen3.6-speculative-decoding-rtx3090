"""Controlled speculative-decoding retest runner (2026-08-25 audit).

Fixes every protocol defect the audit found in the v1/v2/v3 harnesses:

  * one pinned binary for every arm, hashed into the manifest
    (v3 compared bcb5eeb64 against 67cb0d507 - ERRATA D4)
  * ABBA / interleaved arm ordering, not baseline-then-treatments
  * N repeats per arm, so a spread is run-to-run uncertainty (ERRATA B2)
  * full per-request capture: generated text, the reasoning channel, token IDs,
    stop reason, and the whole `timings` block (v1 kept only a 120-char head of
    `content` and discarded `reasoning_content`; Exp 2 kept nothing - ERRATA D3,
    A5). Token IDs come from `logprobs`, not from `return_tokens`: the OAI chat
    serialiser `to_json_oaicompat_chat()` emits only finish_reason / index /
    message / logprobs, so `return_tokens` is silently dropped on that endpoint.
    `probs_vector_to_json` emits `{"id": p.tok, ...}`, which is the id we keep.
    That list is near-complete rather than exact: `probs_output` drops the
    trailing stop-word tokens (`server-context.cpp:2036-2039`), so it can run a
    few short of `predicted_n`. Measured on this build: exact for some requests,
    2-5 short for others. `predicted_n` remains the authority for token counts;
    `tokens` is for inspecting what was actually generated.
  * the server's own `-v` log per arm, so the drafter's honest
    `statistics draft:` counters survive (ERRATA A1)
  * a manifest recording argv, binary sha256, model sha256s, and GPU telemetry
    before and after each arm (ERRATA D5: the committed v2 script does not
    correspond to the committed v2 data)
  * every host-specific path is an environment variable

Everything is configured through the environment:

    LLAMA_SERVER_BIN   path to llama-server                    (required)
    MODEL_TARGET       target .gguf                            (required)
    MODEL_DRAFT        draft .gguf                             (optional)
    MODEL_DFLASH       DFlash drafter .gguf                    (optional)
    BENCH_GPU          CUDA_VISIBLE_DEVICES value              (default 0)
    BENCH_PORT         server port                             (default 18131)
    BENCH_OUT          output directory                        (default ./retest_out)
    BENCH_REPEATS      repeats of the full prompt set per arm  (default 3)
    BENCH_MAX_TOKENS   max_tokens per completion               (default 300)
    BENCH_ARMS         comma-separated arm names to run        (default: all)
    BENCH_FLAVOR       legacy | master  - speculative flag spelling (default legacy)
    BENCH_PROMPTS      v1 | extended - which prompt set. Default v1, the ten
                       prompts every archived and v4 number rests on. `extended`
                       is twenty deliberately different ones, including two real
                       multi-turn exchanges, and exists to test whether a result
                       is a property of the v1 mix.
    BENCH_CTX          N  - context passed as -c, applied to every arm in the
                       run (default 16384). Lower it to buy headroom, but note
                       that with BENCH_FIT=on the fitter will reclaim what you
                       free unless BENCH_FIT_TARGET is raised too.
    BENCH_FIT_TARGET   MiB - passed as --fit-target when BENCH_FIT=on. The
                       margin the fitter leaves free per device; upstream default
                       is 1024, which is not enough room for a BF16 draft model
                       and its compute buffer.
    BENCH_FIT          on | off - drop the -ngl 999 pin so llama.cpp's memory
                       fitter can adjust unset parameters. Applied to every arm
                       in the run so placement policy stays constant.
    BENCH_CONCURRENCY  N  - keep N prompts in flight at once and add
                       --parallel N -cb to the server (default 1). BOTH halves
                       are needed: --parallel only ALLOCATES N slots, so a
                       client that waits for each reply before sending the next
                       leaves N-1 of them idle and measures nothing about
                       batching. Above 1 the honest metric changes: per-request
                       predicted_per_second is no longer system throughput, so
                       the runner records wall_s and aggregate_tok_s over the
                       whole prompt set - at every level, c=1 included, so the
                       two are comparable on one denominator. Upstream names
                       batching, not draft length, as the lever that could make
                       speculative decoding pay on a MoE target (ERRATA A9), and
                       this repository never tested it - the original README
                       listed it as an untested caveat.
    BENCH_THINK        on | off  - request-level thinking control (default on)
                       `off` sends chat_template_kwargs {"enable_thinking": false}.
                       Whether it took effect is VERIFIED per request and recorded
                       as `thinking_suppressed`; never assume it worked - /no_think
                       in the prompt text never did (ERRATA D2).

Run: python bench/retest_runner.py
"""
from __future__ import annotations

import hashlib
import concurrent.futures as cf
import json
import re
import socket
import os
import signal
import subprocess
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# --------------------------------------------------------------- config ----

SERVER = os.environ.get("LLAMA_SERVER_BIN", "")
TARGET = os.environ.get("MODEL_TARGET", "")
DRAFT = os.environ.get("MODEL_DRAFT", "")
DFLASH = os.environ.get("MODEL_DFLASH", "")
# Qwen3.5/3.6 ship a multi-token-prediction head. `--mtp` on master's converter
# exports it as a standalone draft GGUF; nothing about that needed patching,
# it had simply never been run here. See RETEST_TODO.
MTP = os.environ.get("MODEL_MTP", "")
GPU = os.environ.get("BENCH_GPU", "0")
OUT = Path(os.environ.get("BENCH_OUT", "retest_out"))
# Every environment variable that changes what is measured is parsed here, and
# every one of them fails CLOSED. BENCH_THINK was given this treatment first,
# because a silent mismatch there is what made v2, v3 and Exp 2 unauditable
# (ERRATA D2). The rest kept `in ("on", "1", ...)`, which is the same defect
# with a different name: `BENCH_IGNORE_EOS=oen` selected off, an unknown
# BENCH_FLAVOR selected master, and BENCH_CONCURRENCY=0 was clamped to 1. A
# typo must stop the run before any GPU work, not produce a plausible matrix
# of the wrong treatment.
_TRUE = {"on", "1", "true", "yes", "enabled", "think_on"}
_FALSE = {"off", "0", "false", "no", "disabled", "none", "think_off"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    sys.exit(f"{name}={raw!r} is not a recognised boolean; use one of "
             f"{sorted(_TRUE)} or {sorted(_FALSE)}")


def _env_int(name: str, default: int, low: int, high: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        v = default
    else:
        try:
            v = int(raw.strip())
        except ValueError:
            sys.exit(f"{name}={raw!r} is not an integer")
    if v < low or (high is not None and v > high):
        sys.exit(f"{name}={v} is out of range "
                 f"[{low}, {'inf' if high is None else high}]")
    return v


def _env_choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    v = os.environ.get(name, default).strip().lower()
    if v not in allowed:
        sys.exit(f"{name}={v!r} is not one of {sorted(allowed)}")
    return v


PORT = _env_int("BENCH_PORT", 18131, 1, 65535)
REPEATS = _env_int("BENCH_REPEATS", 3, 1)
MAX_TOKENS = _env_int("BENCH_MAX_TOKENS", 300, 1)
IGNORE_EOS = _env_bool("BENCH_IGNORE_EOS", False)
# `BENCH_IGNORE_EOS` is a RUN-level treatment: it applies to every arm. That is
# what run V used, and it is why run V cannot separate the treatment from the
# invocation - the freerun matrix ran first and the hard-cap matrix afterwards,
# sixteen minutes later, and A16 finds a DFlash-specific invocation effect of
# the same size as the shift it reported (ERRATA A17).
#
# An arm whose name ends with BENCH_HARDCAP_SUFFIX takes its SERVER FLAGS from
# the base name and sends `ignore_eos` on its own requests. Both modes then sit
# in one balanced square, in one invocation, adjacent in time, so the contrast
# is within-invocation and whatever state the drafter is in applies to both.
HARDCAP_SUFFIX = os.environ.get("BENCH_HARDCAP_SUFFIX", "").strip()

# Pinning, the same shape one dimension over. An arm whose name ends with
# BENCH_PIN_SUFFIX takes its SERVER FLAGS from the base name and is launched on
# BENCH_PIN_ALT_CPUS; every other arm is launched on BENCH_PIN_CPUS. Both sides
# are pinned, because "pinned against unpinned" compares two things at once.
#
# It exists because nothing here could pin anything, and on a hybrid processor
# that made core placement an uncontrolled variable of the right size to explain
# ERRATA A16: the bench host's slow cores run about a quarter below its fast
# ones, and no run in this repository records which kind anything ran on.
#
# `taskset` execs in place, so the pid the driver waits on is still the server's.
PIN_SUFFIX = os.environ.get("BENCH_PIN_SUFFIX", "").strip()
PIN_CPUS = os.environ.get("BENCH_PIN_CPUS", "").strip()
PIN_ALT_CPUS = os.environ.get("BENCH_PIN_ALT_CPUS", "").strip()
# An explicit thread count, because a cpuset changes how many threads llama.cpp
# picks for itself: pinning to eight of thirty-two would change placement AND
# thread count together, and the contrast would name neither.
THREADS = os.environ.get("BENCH_THREADS", "").strip()
if PIN_SUFFIX and not re.fullmatch(r"[A-Za-z0-9_.-]+", PIN_SUFFIX):
    sys.exit(f"BENCH_PIN_SUFFIX={PIN_SUFFIX!r} is not a name an arm may have; it "
             f"becomes part of a treatment identity and of a filename")
for _n, _v in (("BENCH_PIN_CPUS", PIN_CPUS), ("BENCH_PIN_ALT_CPUS", PIN_ALT_CPUS)):
    # it goes on a command line, so it is held to what a cpu list may contain
    if _v and not re.fullmatch(r"\d+(?:[-,]\d+)*", _v):
        sys.exit(f"{_n}={_v!r} is not a taskset cpu list")
if THREADS and not re.fullmatch(r"\d+", THREADS):
    sys.exit(f"BENCH_THREADS={THREADS!r} is not a thread count")
# The threadpool's other two parameters, which this runner could not express until
# 2026-10-03 and which have defaults that are not neutral. `llama-server --help`
# from the build the runs record, 3737e413, prints `--poll <0...100>` with
# default 50 and `--cpu-strict <0|1>` with default 0, and `ggml_threadpool_params_init`
# is where those come from. 50 is 1024 * 128 * 50 `PAUSE` iterations per worker per
# wait before it sleeps, so "unset" is a loud condition rather than a quiet one.
# They are recorded whether or not they are passed: an absent named field is what
# makes the absence visible, and argv alone never prompted anyone to look.
POLL = os.environ.get("BENCH_POLL", "").strip()
CPU_STRICT = os.environ.get("BENCH_CPU_STRICT", "").strip()
if POLL and not (re.fullmatch(r"\d+", POLL) and 0 <= int(POLL) <= 100):
    sys.exit(f"BENCH_POLL={POLL!r} is not a polling level in 0..100")
if CPU_STRICT and CPU_STRICT not in ("0", "1"):
    sys.exit(f"BENCH_CPU_STRICT={CPU_STRICT!r} is not 0 or 1")
if CPU_STRICT == "1":
    # Refused, and not because of taskset. Strict placement walks
    # `params.cpuparams.cpumask`, which only `--cpu-mask` fills; `taskset` sets the
    # PROCESS affinity and leaves that mask all zero. In ggml,
    # `ggml_thread_cpumask_is_valid` (ggml-cpu.c:2682) is true only if some bit is
    # set, and affinity is applied only when it is (3211), so with no `--cpu-mask`
    # the strict branch has nothing to walk and the flag is a complete no-op. This
    # runner passes no `--cpu-mask`, so accepting 1 would record a treatment that
    # did not happen, which is the defect this file exists to remove. The knob is
    # here so the VALUE is recorded; raising it needs `--cpu-mask` first.
    sys.exit("BENCH_CPU_STRICT=1 does nothing without --cpu-mask, which this "
             "runner does not pass: it would be recorded as on and have no effect")
if (PIN_CPUS or PIN_ALT_CPUS) and not THREADS:
    sys.exit("pinning without BENCH_THREADS would change the cpu set and the "
             "thread count in one step, so the contrast would name neither")
if PIN_ALT_CPUS and not PIN_SUFFIX:
    sys.exit("BENCH_PIN_ALT_CPUS needs BENCH_PIN_SUFFIX to say which arms get it")
if PIN_SUFFIX and PIN_CPUS and not PIN_ALT_CPUS:
    # The hole this closes: with a suffix and one cpu set, the suffixed arms fell
    # through to an empty set and ran UNPINNED while the manifest said pinning
    # was on. That is pinned against unpinned, which changes the cpu set and
    # whether there is one at all, and it is the confound the other checks here
    # exist to prevent. Both sides of a pinning contrast are pinned or neither is.
    sys.exit(f"BENCH_PIN_SUFFIX={PIN_SUFFIX!r} and BENCH_PIN_CPUS are set and "
             f"BENCH_PIN_ALT_CPUS is not, so '<arm>{PIN_SUFFIX}' would run "
             f"unpinned against a pinned twin: two changes, one contrast")
# The suffix becomes part of a treatment identity and of a filename. Left
# unconstrained it could carry a path separator, `..`, or a name that collides
# with a real arm, and the first two would place an arm-run outside the run
# directory. Restrict it to what an arm name may contain.
if HARDCAP_SUFFIX:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", HARDCAP_SUFFIX):
        sys.exit(f"BENCH_HARDCAP_SUFFIX={HARDCAP_SUFFIX!r} must match "
                 r"[A-Za-z0-9_.-]+; it names files and treatments")
    if HARDCAP_SUFFIX in (".", ".."):
        sys.exit(f"BENCH_HARDCAP_SUFFIX={HARDCAP_SUFFIX!r} is a path component")
# the raw string is kept for the manifest: "what was asked for" and "what was
# run" are different records, and D2 was a mismatch between them
_THINK_RAW = os.environ.get("BENCH_THINK", "on")
THINK = "on" if _env_bool("BENCH_THINK", True) else "off"
CONCURRENCY = _env_int("BENCH_CONCURRENCY", 1, 1)
ORDER_MODE = _env_choice("BENCH_ORDER", "latin",
                         ("latin", "cyclic", "mirrored", "williams"))
# `williams` randomises its row order; the seed is recorded so the schedule is
# reproducible from the manifest alone.
SCHEDULE_SEED = _env_int("BENCH_SCHEDULE_SEED", 0, low=0, high=2**31 - 1)
# Pinning -ngl 999 makes llama.cpp's memory fitter abort ("n_gpu_layers already
# set by user to 999, abort") instead of adjusting the parameters the caller
# left unset. That is why the BF16 DFlash drafter appeared not to fit: with -ngl
# unset the same drafter loads at the full 16384 context. BENCH_FIT=on drops the
# pin for EVERY arm in a run, so the placement policy stays constant across the
# comparison instead of differing between the arm that needed it and the rest.
# The policy is constant; the placement is not. An arm that needs more memory
# moves more of the target to the host, which changes its speed and its output
# (ERRATA A20).
FIT = _env_bool("BENCH_FIT", False)

# v1's fixed server flags, kept verbatim so the retest stays comparable.
# Context is a run-level control, not a constant. With the BF16 DFlash drafter
# resident at -c 16384 the card peaks at 23946 MiB of 24576 - 630 MiB spare, and
# allocations of 120 MiB have still failed there. Lowering the context for EVERY
# arm in a run, baseline included, buys headroom without making the arms
# incomparable; it does make absolute rates incomparable ACROSS runs, so a run
# that changes it needs its own baseline, which is why every matrix here carries
# one.
CTX = os.environ.get("BENCH_CTX", "16384").strip()
# --fit-target is the margin the fitter leaves free per device, default 1024 MiB.
# That default is why DFlash arms die at the edge: the fitter sizes the TARGET to
# leave 1024 MiB, and then the drafter has to live inside that margin - a BF16
# DFlash drafter plus its compute buffer does not fit in 1 GiB, so the run peaks
# at 23.9 GiB of 24 GiB and whether an arm survives is decided by whether the
# previous arm's memory came back in time. Lowering -c does not help, because the
# fitter simply takes the freed memory back; raising the margin does.
FIT_TARGET = os.environ.get("BENCH_FIT_TARGET", "").strip()
COMMON_ARGS_PINNED = [
    "-ngl", "999", "-c", CTX, "--jinja",
    "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
    "--no-webui", "-v",
]
COMMON_ARGS = ([a for i, a in enumerate(COMMON_ARGS_PINNED)
                if not (a == "-ngl" or (i > 0 and COMMON_ARGS_PINNED[i - 1] == "-ngl"))]
               if FIT else COMMON_ARGS_PINNED)

# The BOS key the draft GGUF never received: Qwen/Qwen3.5-0.8B has no
# generation_config.json upstream (HTTP 404), so convert_hf_to_gguf wrote no
# tokenizer.ggml.bos_token_id and llama.cpp substitutes the hard-coded GPT-2
# legacy default 11. common_speculative_are_compatible then compares 248044
# against 11 and disables matched-vocabulary speculation - over a field that
# neither model uses, since both set add_bos_token = false. See ERRATA A2.
BOS_OVERRIDE = ["--override-kv", "tokenizer.ggml.bos_token_id=int:248044"]

# v1's ten prompts. `zh_cn` is renamed to its correct script (ERRATA C2);
# the multi_turn tags are kept but are two independent single-turn requests,
# which is exactly what the historical harness measured (ERRATA C3).
PROMPTS: list[tuple[str, str, str]] = [
    ("short_greet",  "You are a friendly desk robot.", "Hey there!"),
    ("short_q",      "You are a friendly desk robot.", "How's your day going?"),
    ("medium_chat",  "You are a friendly desk robot.",
     "What do you think about humans writing code for you?"),
    ("medium_rec",   "You are a friendly desk robot.",
     "Earlier the user said their name is Hctsai. What did they tell you?"),
    ("reasoning",    "You solve problems step by step.",
     "If a train leaves Paris at 2pm going 120km/h and another leaves Berlin at 3pm "
     "going 80km/h on a 1000km track towards each other, where do they meet? "
     "Think briefly step by step."),
    ("long_explain", "You teach patiently.",
     "Explain to a curious 10-year-old what makes a rainbow form, in 4 to 6 sentences."),
    ("code_small",   "You write Python.",
     "Write a short Python function that takes a list of ints and returns only the "
     "primes, with a quick comment."),
    ("multi_turn_1", "You are a friendly desk robot.",
     "Let's play a game. Pick a random number between 1 and 100 and tell me."),
    ("multi_turn_2", "You are a friendly desk robot.",
     "What is your favorite kind of music and why? Give two concrete examples."),
    ("zh_hant",      "你是桌面機器人。", "請用一到兩句話介紹你自己。"),
]

# P0-1: the decisive A/B. Identical binary, identical draft file, identical
# flags - the only difference is whether the compatibility gate sees a matching
# BOS id, i.e. whether speculation runs on the token-translation fallback.
#
# llama.cpp renamed the speculative arguments after bcb5eeb64:
#   --draft-max -> --spec-draft-n-max ,  --draft-min -> --spec-draft-n-min
# BENCH_FLAVOR selects the spelling. `-md` and `-ngld` are accepted by both.
FLAVOR = _env_choice("BENCH_FLAVOR", "legacy", ("legacy", "master"))
_NMAX, _NMIN = (("--draft-max", "--draft-min") if FLAVOR == "legacy"
                else ("--spec-draft-n-max", "--spec-draft-n-min"))
# On post-merge master `--spec-type` defaults to `none`: passing `-md` alone
# loads the draft model and then never speculates (verified 2026-08-25 -
# zero `generate_draft` calls, draft_n = 0 on every request). At bcb5eeb64
# `-md` was sufficient. The explicit type is required on master.
_SPEC_TYPE = [] if FLAVOR == "legacy" else ["--spec-type", "draft-simple"]
_DRAFT_ARGS = ["-md", "{DRAFT}", "-ngld", "99", _NMAX, "8", _NMIN, "4"] + _SPEC_TYPE

# An arm may carry the sentinel "--kv-fp16", which is not a llama.cpp flag: the
# runner strips it and drops `-ctk q8_0 -ctv q8_0` from COMMON_ARGS for that arm.
# It exists because the v1 matrix has an `ngcache-kv-fp16` row with no matched
# no-speculation fp16-KV control, so that row cannot separate a speculation
# effect from a KV-precision effect (ERRATA B7).
# Every number in the v4 tier rests on the ten prompts above - 226 arm-runs of
# them. A result that is an artefact of that particular mix would be invisible
# across all of them, because they all share it. PROMPTS_EXTENDED is a second,
# deliberately different set: longer inputs, structured output, four languages,
# arithmetic, and two genuinely multi-turn exchanges rather than the v1 set's
# two independent single-turn requests. Select with BENCH_PROMPTS=extended;
# the default is unchanged so every historical comparison still joins.
PROMPTS_EXTENDED: list[tuple[str, str, object]] = [
    # --- long input, short output: the shape a summariser has ---------------
    ("summarise_long", "You summarise accurately and briefly.",
     "Summarise the following in exactly three sentences.\n\n"
     "The Gated DeltaNet layer replaces softmax attention with a linear "
     "recurrence whose state is updated by a delta rule, so the cost of "
     "generating a token does not grow with the length of the context. The "
     "trade-off is that the state is a fixed-size summary, so information that "
     "is not written into it is unrecoverable. Hybrid models interleave a small "
     "number of full-attention layers among the recurrent ones to recover exact "
     "recall where it matters. In practice the interleaving ratio is chosen "
     "empirically, and the resulting model behaves like a recurrent network for "
     "throughput purposes and like a transformer for recall on the layers that "
     "keep full attention. Serving such a model complicates any technique that "
     "needs to roll a sequence back, because the recurrent state cannot be "
     "truncated in place the way a key-value cache can."),
    # --- structured, low-entropy output -------------------------------------
    ("json_schema", "You output JSON and nothing else.",
     "Emit a JSON object describing a job queue: keys name, version, and "
     "queues (array). Each queue has name, max_retries, visibility_timeout_s, "
     "and dead_letter (string or null). Include queues named ingest, transcode "
     "and notify."),
    ("sql_report", "You write PostgreSQL.",
     "Write a query returning, per month of 2026, the number of distinct users "
     "who placed at least two orders that month. Tables: orders(id, user_id, "
     "placed_at, total_cents). Comment each clause."),
    ("regex_explain", "You explain precisely.",
     "What does the regular expression ^(?!.*--)[a-z0-9](?:[a-z0-9-]{0,61}"
     "[a-z0-9])?$ match, and what does the negative lookahead add? Answer in "
     "four or five sentences."),
    # --- code, three languages ----------------------------------------------
    ("code_rust", "You write idiomatic Rust.",
     "Write a function that takes &[u8] and returns Result<String, Utf8Error> "
     "containing the input hex-encoded, without allocating per byte. Include a "
     "doc comment."),
    ("code_python", "You write Python with type hints.",
     "Write a context manager `timed(label)` that logs the wall-clock duration "
     "of the block at DEBUG level, and re-raises any exception unchanged after "
     "logging the duration."),
    ("code_bash", "You write portable shell.",
     "Write a POSIX sh function that retries a command up to N times with "
     "exponential backoff, printing each attempt to stderr, and returns the "
     "command's final exit status."),
    # --- arithmetic and multi-step reasoning --------------------------------
    ("arithmetic", "You compute carefully and show your work.",
     "A server writes 82.079 MiB of state 772 times and reads back 82.08 MiB "
     "709 times during a 123.9-second run. How many GiB moved in total, and "
     "what fraction of a 936 GB/s memory bandwidth does that represent if it "
     "were spread evenly? Show the steps."),
    ("logic_puzzle", "You reason step by step.",
     "Five benchmark runs A-E finished in some order. C did not finish first or "
     "last. A finished immediately before E. B finished after D but before C. "
     "What was the order? Explain each deduction."),
    # --- four languages ------------------------------------------------------
    ("zh_hant_long", "你是一位技術寫作者,使用臺灣繁體中文。",
     "請用四到六句話說明:為什麼在混合式遞迴模型上,推測解碼的回滾成本會比在純"
     "注意力模型上高?請避免使用簡體字詞彙。"),
    ("ja_explain", "あなたは簡潔な技術ライターです。",
     "投機的デコーディングにおける「受理率」と「実効速度」が必ずしも一致しない"
     "理由を、三文から四文で説明してください。"),
    ("de_explain", "Du schreibst präzise technische Erklärungen.",
     "Erkläre in vier Sätzen, warum ein separates Entwurfsmodell auf einem "
     "Mixture-of-Experts-Ziel teurer sein kann, als die Intuition nahelegt."),
    ("fr_explain", "Tu écris des explications techniques concises.",
     "Explique en quatre phrases la différence entre l'auto-spéculation et la "
     "spéculation avec un modèle de brouillon distinct."),
    # --- genuinely multi-turn, which the v1 set never was --------------------
    ("multiturn_real_1", "You are a careful assistant with a long memory.",
     [{"role": "user", "content": "I'm benchmarking a 35B MoE model on a single 24 GB card."},
      {"role": "assistant", "content": "Understood. What are you measuring?"},
      {"role": "user", "content": "Decode throughput with and without speculative decoding."},
      {"role": "assistant", "content": "Noted. Anything else I should keep in mind?"},
      {"role": "user", "content": "Yes - the draft model has to fit in what's left. "
                                  "Given all that, what should I watch out for first?"}]),
    ("multiturn_real_2", "You are a careful assistant with a long memory.",
     [{"role": "user", "content": "My name is Hctsai and my card is an RTX 3090."},
      {"role": "assistant", "content": "Got it, Hctsai."},
      {"role": "user", "content": "The target model is 21 GB on disk."},
      {"role": "assistant", "content": "That is most of the card."},
      {"role": "user", "content": "Remind me what I told you about myself and the hardware, "
                                  "then say what headroom is left."}]),
    # --- open-ended prose, high entropy -------------------------------------
    ("creative", "You write vividly and briefly.",
     "Write a six-line poem about a benchmark that disproves its own author. "
     "Do not use the word 'irony'."),
    ("opinion", "You give balanced, concrete answers.",
     "Is it reasonable to publish a benchmark that retracts its own headline? "
     "Give the strongest argument on each side, in about six sentences."),
    # --- instruction-following edge cases -----------------------------------
    ("constrained", "You follow formatting instructions exactly.",
     "List exactly seven differences between a recurrent state and a key-value "
     "cache. Number them 1 to 7. Each item must be one sentence and must not "
     "contain a comma."),
    ("refusal_adjacent", "You are helpful and precise.",
     "Explain how speculative decoding could be used to fingerprint which model "
     "a server is running, and what a server operator could do about it."),
    ("terse", "You answer in as few words as possible.",
     "What is the break-even draft acceptance rate for a drafter that costs one "
     "quarter of a target forward pass and drafts two tokens per round? Show the "
     "expression, then the number."),
]

PROMPT_SETS = {"v1": PROMPTS, "extended": PROMPTS_EXTENDED}
_PS = os.environ.get("BENCH_PROMPTS", "v1").strip().lower()
if _PS not in PROMPT_SETS:
    sys.exit(f"BENCH_PROMPTS must be one of {', '.join(PROMPT_SETS)}")
PROMPT_SET_NAME = _PS
PROMPTS = PROMPT_SETS[_PS]

KV_FP16 = "--kv-fp16"


def _draft(nmax, nmin=1, extra=(), p_min=None):
    args = (["-md", "{DRAFT}", "-ngld", "99", _NMAX, str(nmax), _NMIN, str(nmin)]
            + _SPEC_TYPE + BOS_OVERRIDE + list(extra))
    if p_min is not None:
        args += ["--spec-draft-p-min", str(p_min)]
    return args


def _ngram(kind, extra=()):
    if FLAVOR == "legacy":
        return ["--spec-type", kind] + list(extra)
    return ["--spec-type", kind] + list(extra)


def _mtp(nmax: int, nmin: int = 1) -> list[str]:
    """An MTP arm at draft length nmax, using the target's own MTP head."""
    return ["-md", "{MTP}", "-ngld", "99", _NMAX, str(nmax), _NMIN, str(nmin),
            "--spec-type", "draft-mtp"]


def _dflash(nmax: int, nmin: int = 1) -> list[str]:
    """A DFlash arm at draft length nmax.

    No BOS override: that fix is specific to the Qwen3.5-0.8B matched-vocabulary
    drafter, which shipped without tokenizer.ggml.bos_token_id (ERRATA A2).
    DFlash reuses the target's own vocabulary, so the special-token gate in
    common_speculative_are_compatible() is not in play.
    """
    return ["-md", "{DFLASH}", "-ngld", "99", _NMAX, str(nmax), _NMIN, str(nmin),
            "--spec-type", "draft-dflash"]


ARMS: dict[str, list[str]] = {
    # --- P0-1: the decisive vocabulary A/B, kept for continuity ---------------
    "baseline":             [],
    "draft-max8-translate": list(_DRAFT_ARGS),
    "draft-max8-matched":   list(_DRAFT_ARGS) + BOS_OVERRIDE,

    # --- P3-1: draft-length sweep, matched vocabulary, n_min pinned to 1 so the
    #           only thing varying is how many tokens the drafter may propose ---
    "spec-draft-n1":  _draft(1),
    "spec-draft-n2":  _draft(2),
    "spec-draft-n4":  _draft(4),
    "spec-draft-n8":  _draft(8),
    "spec-draft-n16": _draft(16),
    "spec-draft-n32": _draft(32),
    # Past MoESD's ~95-token expected-coverage threshold. A sweep that stops at
    # 32 cannot test that argument at all, so these three exist to reach the
    # regime it actually describes: if the amortisation MoESD predicts is real,
    # throughput should stop falling somewhere around here.
    "spec-draft-n64": _draft(64),
    "spec-draft-n96": _draft(96),
    "spec-draft-n128": _draft(128),

    # P2-2: DFlash against the SAME binary, which the archived v3 comparison
    # never had - it read a bcb5eeb64-vs-67cb0d507 difference as a DFlash
    # effect (ERRATA D4). Needs a drafter re-converted by post-merge master:
    # the archived GGUF lacks `target_layers` and the merged loader rejects it.
    # No BOS override here - that fix is specific to the Qwen3.5-0.8B drafter.
    # MTP: the target's own multi-token-prediction head, exported as a drafter.
    # This is the method the vLLM sibling result on this same hardware uses, so
    # until it runs here "llama.cpp loses where vLLM wins" confounds engine with
    # method. The drafter reuses the target's vocabulary, so no BOS override.
    "spec-mtp-n1":  _mtp(1),
    "spec-mtp-n2":  _mtp(2),
    "spec-mtp-n3":  _mtp(3),
    "spec-mtp-n4":  _mtp(4),
    "spec-mtp-n6":  _mtp(6),
    "spec-mtp-n8":  _mtp(8),

    # Run J found n4 at +18.7 % aggregate and n8 already negative, so the
    # optimum is at or below 4 and the sweep has to reach down to 1 to bracket
    # it. A three-point sweep that happens to straddle the peak cannot say
    # where the peak is.
    "spec-dflash-n1":  _dflash(1),
    "spec-dflash-n2":  _dflash(2),
    "spec-dflash-n3":  _dflash(3),
    "spec-dflash-n4":  _dflash(4),
    "spec-dflash-n6":  _dflash(6),
    "spec-dflash-n8":  _dflash(8),
    "spec-dflash-n16": _dflash(16),

    # Plan S's third arm. Its server flags are its base's; what differs is the
    # server's ENVIRONMENT, which `ARM_ENV` below carries. It was first an entry
    # here with `--poll 0`, and that flag does nothing to the binary these runs
    # use: it is an OpenMP build (run Y's server log prints `OPENMP = 1`), and
    # in ggml-cpu.c at 3737e4137 the poll level is read only inside
    # `#ifndef GGML_USE_OPENMP`. OpenMP's own workers wait as libgomp says,
    # which `OMP_WAIT_POLICY` sets.
    "spec-dflash-n2-passive": _dflash(2),

    # p_min truncates a draft once the drafter's confidence drops below it. The
    # default CHANGED between the binaries this repository has used:
    #   9789512 / bcb5eeb64 -> 0.75   (every archived v1/v2/v3 number)
    #   master  3737e4137   -> 0.00   (the whole audit matrix, by default)
    # So the matrix ran with draft truncation OFF while every historical figure
    # ran with it on. These arms measure that difference instead of assuming it
    # away.
    "spec-draft-n8-pmin50":  _draft(8, p_min=0.50),
    "spec-draft-n8-pmin75":  _draft(8, p_min=0.75),
    "spec-draft-n8-pmin90":  _draft(8, p_min=0.90),
    "spec-draft-n32-pmin75": _draft(32, p_min=0.75),
    "spec-draft-n128-pmin75": _draft(128, p_min=0.75),
    # v1's actual classic-draft configuration, for comparability
    "spec-draft-v1cfg": _draft(8, 4),

    # --- the ngram family, which v1 could run and v2/v3 could not (ERRATA D6) --
    "ngram-cache":  _ngram("ngram-cache"),
    "ngram-simple": _ngram("ngram-simple"),
    # Successor mapping for v1's `--spec-type ngram-mod --spec-ngram-size-n 24
    # --draft-min 48 --draft-max 64`, checked against both trees:
    #   bcb5eeb64  ngram-mod read the GENERIC speculative.n_min / n_max and the
    #              shared speculative.ngram_size_n (whose help text mentioned
    #              only ngram-simple/ngram-map, but the ngram-mod draft loop
    #              used it as the lookup length)
    #   master     those knobs are split per implementation:
    #              ngram_mod.n_min / n_max / n_match
    # so 48/64/24 map to --spec-ngram-mod-n-{min,max,match} respectively.
    "ngram-mod-n24": _ngram("ngram-mod", ["--spec-ngram-mod-n-max", "64",
                                          "--spec-ngram-mod-n-min", "48",
                                          "--spec-ngram-mod-n-match", "24"]),

    # --- P1-2: the fp16-KV control the v1 matrix never had --------------------
    "baseline-kvfp16":    [KV_FP16],
    "ngram-cache-kvfp16": _ngram("ngram-cache") + [KV_FP16],

    # The two ngram-map variants master exposes and this repository had never
    # run. They need no draft model at all, so they are the cheapest available
    # test of whether "short drafts win" is a property of DFlash or a property
    # of draft volume. Their defaults are size_n 12 / size_m 48 / min_hits 1 -
    # a 48-token draft, which every other family here has been punished for.
    "ngram-map-k":        _ngram("ngram-map-k"),
    "ngram-map-k-m8":     _ngram("ngram-map-k", ["--spec-ngram-map-k-size-n", "12",
                                                 "--spec-ngram-map-k-size-m", "8"]),
    "ngram-map-k-m4":     _ngram("ngram-map-k", ["--spec-ngram-map-k-size-n", "12",
                                                 "--spec-ngram-map-k-size-m", "4"]),
    "ngram-map-k4v":      _ngram("ngram-map-k4v"),
    "ngram-map-k4v-m8":   _ngram("ngram-map-k4v", ["--spec-ngram-map-k4v-size-n", "12",
                                                   "--spec-ngram-map-k4v-size-m", "8"]),
    "ngram-map-k4v-m4":   _ngram("ngram-map-k4v", ["--spec-ngram-map-k4v-size-n", "12",
                                                   "--spec-ngram-map-k4v-size-m", "4"]),
}


# Per-arm server ENVIRONMENT, for the settings llama.cpp's runtime reads from
# the environment rather than from argv. One entry: plan S's third arm, where
# `OMP_WAIT_POLICY=passive` makes libgomp's idle workers sleep at once instead
# of spinning first (`GOMP_SPINCOUNT`, 300000 rounds when the policy is unset).
# It is per arm rather than per invocation for the reason the flags table is:
# the three arms of plan S have to share one invocation, because A16's step is
# between invocations. Keyed by BASE arm, like the flags, so the pin and
# hard-cap suffixes carry it.
ARM_ENV: dict[str, dict[str, str]] = {
    "spec-dflash-n2-passive": {"OMP_WAIT_POLICY": "passive"},
}
# The runtime's variables, by prefix: libgomp's `OMP_` and `GOMP_`, and the
# `KMP_` spelling LLVM's and Intel's runtimes read, which ggml itself sets when
# it is absent. One of these in the INVOCATION's environment would reach every
# arm and be recorded nowhere, so it is refused below; an arm that needs one
# says so in `ARM_ENV`, and every arm-run records what its server was given.
# `OMP_NUM_THREADS` alone is let through: `bench/host_guard.py` sets it in every
# verification process and its children, ggml passes `num_threads` explicitly so
# it does not size the team, and the arm-run records it like the rest.
RUNTIME_ENV_PREFIXES = ("OMP_", "GOMP_", "KMP_")
_inherited_runtime_env = sorted(k for k in os.environ
                                if k.startswith(RUNTIME_ENV_PREFIXES)
                                and k != "OMP_NUM_THREADS")
if _inherited_runtime_env:
    sys.exit(f"{', '.join(_inherited_runtime_env)} set in the environment this "
             f"runner was started with. Every arm's server would inherit "
             f"{'them' if len(_inherited_runtime_env) > 1 else 'it'} and no record "
             f"would say so; unset {'them' if len(_inherited_runtime_env) > 1 else 'it'}, "
             f"and put a per-arm setting in ARM_ENV.")
for _a, _e in ARM_ENV.items():
    if _a not in ARMS:
        sys.exit(f"ARM_ENV names {_a!r}, which is not an arm")
    if any(not k.startswith(RUNTIME_ENV_PREFIXES) for k in _e):
        sys.exit(f"ARM_ENV[{_a!r}] sets {sorted(_e)}, and only the OpenMP "
                 f"runtime's variables belong there")


def arm_is_hardcap(arm: str) -> bool:
    """True for `<base><suffix>` where `<base>` is a real arm and this is not.

    A real arm always wins: if the suffix happened to match the tail of a
    genuine entry, that entry is served as itself.
    """
    if not HARDCAP_SUFFIX or arm in ARMS or not arm.endswith(HARDCAP_SUFFIX):
        return False
    return arm[:-len(HARDCAP_SUFFIX)] in ARMS


def arm_is_alt_pin(arm: str) -> bool:
    """True for `<base><PIN_SUFFIX>` where `<base>` is a real arm and this is not.

    Same resolution as `arm_is_hardcap`, and for the same reason: a real arm
    always wins, so a table entry that happens to end with the suffix is served
    as itself.
    """
    if not PIN_SUFFIX or arm in ARMS or not arm.endswith(PIN_SUFFIX):
        return False
    return arm[:-len(PIN_SUFFIX)] in ARMS


def arm_cpus(arm: str) -> str:
    """The cpu list this arm's server is launched on, or "" for no pinning."""
    if not (PIN_CPUS or PIN_ALT_CPUS):
        return ""
    return PIN_ALT_CPUS if arm_is_alt_pin(arm) else PIN_CPUS


def arm_base(arm: str) -> str:
    """The arm whose server flags this one runs with.

    Both suffixes are stripped, pinning first: the two are independent
    dimensions and an arm may carry either, so resolving one must not hide the
    other. `arm_is_hardcap` is asked about the already-unpinned name.
    """
    a = arm[:-len(PIN_SUFFIX)] if arm_is_alt_pin(arm) else arm
    return a[:-len(HARDCAP_SUFFIX)] if arm_is_hardcap(a) else a



# ---------------------------------------------------------------- utils ----

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def runner_sha256() -> str:
    """This file's own hash. The manifest records which binary answered and
    which model it loaded; without this it does not record which harness asked.
    Run O2's identity fields were empty because of a regex in this file, and
    nothing in its output said which version of the file that was."""
    try:
        return sha256(__file__)
    except Exception:  # noqa: BLE001
        return ""


def prompt_set_sha256() -> str:
    """Hash of the prompt set as sent, not of its name.

    `prompt_set: v1` in a manifest is a label; two runs can carry the same label
    and different prompts if the list is edited between them, and every
    cross-run comparison in this repository assumes they cannot.
    """
    canon = json.dumps(PROMPTS, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canon)


def harness_tree_sha() -> dict:
    """Where the harness came from, when it is run from a checkout.

    The benchmark host has no clone of this repository - the runner is copied
    to it - so this is best-effort and `BENCH_HARNESS_SHA` is how the caller
    states it explicitly. Recorded as `declared` in that case, so a reader can
    tell an assertion from an observation.
    """
    declared = os.environ.get("BENCH_HARNESS_SHA", "").strip()
    if declared:
        return {"sha": declared, "source": "declared via BENCH_HARNESS_SHA"}
    try:
        out = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent),
                              "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            dirty = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent),
                                    "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=10).stdout
            return {"sha": out.stdout.strip(),
                    "dirty": bool(dirty.strip()),
                    "source": "git rev-parse in the harness directory"}
    except Exception:  # noqa: BLE001
        pass
    return {"sha": None, "source": "not a checkout and BENCH_HARNESS_SHA unset"}


# If set, every arm-run must report this commit / these library hashes, and the
# run aborts on the first that does not. Without it a binary swapped between
# arms is invisible: `server_lib_sha256` is taken once, at run start.
EXPECT_COMMIT = os.environ.get("BENCH_EXPECT_COMMIT", "").strip()
EXPECT_LIB = os.environ.get("BENCH_EXPECT_LIB_SHA256", "").strip().lower()
if EXPECT_LIB and not re.fullmatch(r"[0-9a-f]{64}", EXPECT_LIB):
    sys.exit(f"BENCH_EXPECT_LIB_SHA256={EXPECT_LIB!r} must be a full 64-character "
             f"sha256; a prefix would accept a library it was never checked against")

# The map every arm-run is compared against, taken from the first one.
_LIB_BASELINE: dict | None = None


def check_identity(arm: str, rep: int, ident: dict, libs: dict,
                   healthy: bool = True) -> list[str]:
    """Compare what answered against what the caller said should answer."""
    bad: list[str] = []
    if EXPECT_COMMIT:
        got = ident.get("commit") or ""
        if not got.startswith(EXPECT_COMMIT) and not EXPECT_COMMIT.startswith(got or "\0"):
            bad.append(f"{arm} rep{rep}: server reports commit {got!r}, "
                       f"BENCH_EXPECT_COMMIT={EXPECT_COMMIT!r}")
    if EXPECT_LIB:
        impl = libs.get("libllama-server-impl.so", "")
        if impl != EXPECT_LIB:
            bad.append(f"{arm} rep{rep}: libllama-server-impl.so is {impl[:16]!r}, "
                       f"BENCH_EXPECT_LIB_SHA256={EXPECT_LIB[:16]!r}")
    # What answered must have loaded the model the manifest names. The log line
    # and /props are two independent reads of the same fact; both are compared
    # when present, and neither is required, because a server that never
    # reached the loader has neither and the crash is the finding.
    seen_identity = []
    for src, got in (("startup log", ident.get("model_path")),
                     ("/props", (ident.get("props") or {}).get("model_path"))):
        if got:
            seen_identity.append(src)
        if got and TARGET and os.path.realpath(got) != os.path.realpath(TARGET):
            bad.append(f"{arm} rep{rep}: {src} says the target is {got!r}, "
                       f"MODEL_TARGET={TARGET!r}")
    # A crashed arm-run has neither source and the crash is the finding. An
    # arm-run that produced rows and yet yielded no observed target identity is
    # a different thing: nothing then ties the numbers to the model the
    # manifest names, and comparing nothing used to pass.
    if healthy and not seen_identity:
        bad.append(f"{arm} rep{rep}: the run produced results but neither the "
                   f"startup log nor /props yielded a target path, so nothing "
                   f"observed ties it to MODEL_TARGET")
    # `libllama-server-impl.so` is the server's own code, but it is not the only
    # thing that decides what a decode does: `libllama.so`, `libggml-cuda.so`
    # and `libggml-base.so` are all loaded, and swapping any of them between
    # arms changes the measurement while leaving the impl hash alone. The whole
    # map is pinned to the first arm-run of the run, so a mid-run rebuild fails
    # the arm that sees it rather than being averaged into the result.
    global _LIB_BASELINE
    if not libs:
        # a crashed arm-run never got far enough to hash anything; it is
        # already a failure and must not become the baseline for the rest
        return bad
    if _LIB_BASELINE is None:
        _LIB_BASELINE = dict(libs)
    elif libs != _LIB_BASELINE:
        added = sorted(set(libs) - set(_LIB_BASELINE))
        gone = sorted(set(_LIB_BASELINE) - set(libs))
        moved = sorted(k for k in set(libs) & set(_LIB_BASELINE)
                       if libs[k] != _LIB_BASELINE[k])
        bad.append(f"{arm} rep{rep}: the loaded shared libraries changed since "
                   f"the first arm-run of this run - "
                   f"different: {moved}, added: {added}, removed: {gone}")
    return bad


def _server_lib_hashes() -> dict:
    """Hash every shared object beside the server binary, de-duplicated by the
    file the symlink resolves to. Both `libfoo.so` and `libfoo.so.0` are present
    for most of them and they are the same file."""
    if not SERVER:
        return {}
    seen: dict[str, str] = {}
    by_target: dict[str, str] = {}
    for p in sorted(Path(SERVER).parent.glob("*.so*")):
        try:
            real = str(p.resolve())
        except OSError:
            continue
        if real in by_target:
            continue
        by_target[real] = p.name
        seen[p.name] = sha256(real)
    return seen


# Keyed on IDENTITY, not on path. There is no run-level moment at which to hash
# the mapped set: the server starts per arm-run and nothing is mapped before it.
# So the first arm-run pays for the whole set and the rest pay nothing, while a
# library swapped between two arms gets a new key and is hashed again. Keying on
# path alone would have kept the first hash and reported a swap as no change,
# which is the defect this exists to catch.
_MAPPED_SHA: dict[tuple, str] = {}


def _mapped_objects(pid: int) -> dict:
    """Every shared object the process has actually mapped, with its identity.

    `server_lib_sha256` hashes the directory beside the binary, which answers what
    is THERE and not what was LOADED. On this bench host the two differ in a way
    that matters: the server needs `libcudart.so.12` and `libcublas.so.12`, no
    CUDA toolkit is installed, its `RUNPATH` names only its own build directory,
    and the only copies of those two on the machine are pip wheels inside
    unrelated Python virtual environments. The CUDA runtime under every published
    run here therefore came from a library path nothing recorded, and no listing
    of a directory could have shown it.

    Shared objects only. llama.cpp mmaps the model by default, so a 21 GiB gguf is
    a file-backed mapping as well; its hash is already `target_sha256` and hashing
    it here would add twenty one gigabytes per arm-run to a measurement.

    On failure this returns a dict with an `error` key rather than an empty one. An
    empty dict reads as "nothing was mapped", which is false for any dynamically
    linked process and is exactly the invisible absence that let the CUDA runtime
    go unrecorded for seventy eight runs.
    """
    try:
        raw = Path(f"/proc/{pid}/maps").read_text(encoding="utf-8")
    except OSError as e:
        return {"error": f"/proc/{pid}/maps unreadable: {e}"}
    out: dict = {}
    for line in raw.splitlines():
        # Five fields and then the path, which may itself contain spaces: split
        # once at most five times. `line.split()` cut a path with a space in two
        # and dropped it, and cut " (deleted)" into a field of its own, so the
        # test for it below could never be true.
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        path = parts[5]
        deleted = path.endswith(" (deleted)")
        if deleted:
            path = path[:-len(" (deleted)")]
        # a sixth field that is not an absolute path is a pseudo-mapping like [heap]
        if not path.startswith("/"):
            continue
        if ".so" not in Path(path).name:
            continue
        if path in out:
            continue
        # The kernel appends " (deleted)" when the mapped file is gone from its
        # path, which is also what replacing it looks like. Hashing the path then
        # describes a file the process never loaded, so it is an error.
        if deleted:
            out[path] = {"error": "mapped, then deleted or replaced on disk, so "
                                  "the path no longer holds what was loaded"}
            continue
        try:
            st = os.stat(path)
        except OSError as e:
            out[path] = {"error": f"stat failed: {e}"}
            continue
        key = (path, st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev)
        if key not in _MAPPED_SHA:
            _MAPPED_SHA[key] = sha256(path)
        out[path] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
                     "inode": st.st_ino, "sha256": _MAPPED_SHA[key]}
    if not out:
        return {"error": f"no shared object mapped by pid {pid}, which cannot be "
                         f"true of a dynamically linked process"}
    return out


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# A multi-hour matrix can be biased by the GPU downclocking as it heats, and by
# whether the card is overclocked or power-capped at all. Two snapshots per arm
# plus the always-on trace from bench/gpu_telemetry.sh make that testable rather
# than assumed. `clocks_event_reasons.active` is a bitmask: 0x1 GpuIdle,
# 0x2 ApplicationsClocks, 0x4 SwPowerCap, 0x8 HwSlowdown, 0x20 SwThermal,
# 0x40 HwThermal, 0x80 HwPowerBrake. Comparing power.limit against
# power.default_limit is the OC fingerprint.
GPU_FIELDS = (
    "index,name,memory.used,utilization.gpu,"
    "clocks.current.graphics,clocks.max.graphics,"
    "clocks.current.sm,clocks.current.memory,clocks.max.memory,"
    "power.draw,power.limit,power.default_limit,power.max_limit,"
    "temperature.gpu,pstate,clocks_throttle_reasons.active,"
    # WHICH CARD. Appended on 2026-10-02, and not cosmetic: this repository holds
    # measurements from at least three physically distinct RTX 3090s -- the v1 host
    # had two of them and the bench host is a third -- and the only card identifier
    # any committed run recorded was `name`, which is "NVIDIA GeForce RTX 3090" on
    # every one. Nothing in the tree could say which card produced any figure, and
    # a bandwidth or a temperature is a property of one card and its cooling.
    #
    # Appended rather than inserted: both consumers read this snapshot through the
    # manifest's own `gpu_fields` by NAME, so position does not matter to them, and
    # appending cannot move a field for anything that reads by index.
    "uuid"
)


def nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader"],
            text=True, timeout=20).strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


# `bench/vram_temp.py`, which reads the GDDR6X temperature NVML does not expose.
# Beside this file so a run cannot be measured with a copy the repository does not
# hold: that is the shape ERRATA A16's addendum was in for a day.
def _vram_temp_tool() -> str:
    """Beside this file, resolved when needed rather than at import.

    `Path(__file__)` at module level broke a test that execs this module's prelude
    to read a constant out of it, because that context has no `__file__`. A harness
    whose prelude cannot be read without being a file on disk is a harness its own
    tests cannot inspect.
    """
    return str(Path(__file__).resolve().parent / "vram_temp.py")


def _gpu_pci() -> str:
    """The PCI address of the card this run measures, or why it has none.

    `vram_temp.py` reads the card at the address it is given and at
    `0000:01:00.0` when given none, and it used to be given none: `GPU_PCI` in
    this process's environment never reached it, because `sudo` resets the
    environment. On a host with two cards and `BENCH_GPU=1`, the record would
    have carried the other card's memory temperature under this card's name.

    A device that is not a UUID or a PCI address is a CUDA index, and CUDA
    numbers devices fastest first unless `CUDA_DEVICE_ORDER=PCI_BUS_ID`, while
    `nvidia-smi -i` numbers them in bus order. Only with one card, or with the
    bus order set, do the two agree; otherwise this refuses rather than guesses.
    """
    try:
        listed = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"],
            text=True, timeout=20).split()
        if not listed:
            return "unavailable: nvidia-smi lists no card"
        if len(listed) == 1:
            return listed[0]
        if (GPU.isdigit()
                and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"):
            return (f"unavailable: {len(listed)} cards and BENCH_GPU={GPU} is a "
                    f"CUDA index, which need not be nvidia-smi's index unless "
                    f"CUDA_DEVICE_ORDER=PCI_BUS_ID")
        got = subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-gpu=pci.bus_id",
             "--format=csv,noheader"], text=True, timeout=20).split()
        if len(got) != 1:
            return f"unavailable: BENCH_GPU={GPU} names {len(got)} cards"
        return got[0]
    except Exception as e:                                        # noqa: BLE001
        return f"unavailable: {e}"


def vram_temp() -> float | str:
    """The GDDR6X temperature, or the reason there is none.

    Through `sudo -n`, because mapping a PCI BAR needs `CAP_SYS_RAWIO` and this
    process does not have it. `-n` so a host without passwordless sudo fails at
    once instead of waiting on a prompt no one will answer, and a timeout as well,
    because a measurement must not be able to stall on an instrument.

    Same shape as `nvidia_smi()`: an instrument the run could not reach is recorded
    as the REASON it could not. A missing field and a field that says why are not
    the same evidence, and ERRATA A16 is an entry about a quantity nothing
    recorded.
    """
    pci = _gpu_pci()
    if pci.startswith("unavailable: "):
        return pci
    try:
        out = subprocess.check_output(
            ["sudo", "-n", sys.executable, _vram_temp_tool(), "--pci", pci],
            text=True, timeout=20, stderr=subprocess.STDOUT)
        return float(out.strip())
    except subprocess.CalledProcessError as e:
        # The tool writes WHY it could not read the sensor -- the permission,
        # the kernel's strict devmem policy, the remedy -- and the exit status
        # alone says none of it.
        why = " ".join((e.output or "").split())[:300]
        return f"unavailable: exit {e.returncode}: {why or 'no output'}"
    except Exception as e:                                        # noqa: BLE001
        return f"unavailable: {e}"


def _wall_offset() -> float:
    """Seconds to add to a `time.perf_counter()` value to get a Unix timestamp.

    `perf_counter`'s origin is arbitrary, so a row's `t_start` means nothing to
    anything outside this process. The sampler writes nvidia-smi's wall clock, and
    run T4's complete five-second trace therefore cannot be attributed to any
    arm-run: the thermal profile across ERRATA A16's step is not recoverable from
    what that run recorded, which is the first prerequisite
    `PROSPECTIVE_PLAN_Z_MEMORY_STATE.md` lists.
    """
    return time.time() - time.perf_counter()


def _iso(unix: float) -> str:
    """A Unix timestamp as ISO-8601 with an offset, to milliseconds.

    NOT nvidia-smi's spelling. The eighteen traces this repository holds carry
    THREE: `2026-08-25T20:57:07+08:00` from the full schema's wall prefix,
    `2026/08/26 20:32:51.659` from nvidia-smi, and `2026/08/2601:47:50.693` from an
    older compact schema that stripped every space in the row. Emitting one of them
    here would suggest a join is a string comparison, and it would be a string
    comparison that silently matches nothing for two thirds of the traces.

    So the arm-run side is unambiguous -- an epoch float beside this, and
    `bench/check_telemetry_cover.py` holds the one parser that reads all three on
    the trace side. This spelling is the manifest's own, which `fromisoformat`
    reads.
    """
    whole, ms = divmod(int(round(unix * 1000)), 1000)
    return (time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(whole))
            + f".{ms:03d}" + time.strftime("%z", time.localtime(whole)))


def _wall_window(rows: list, off_before: float, off_after: float) -> dict:
    """What a trace needs to be joined to this arm-run.

    Both offsets, because the wall clock can be slewed under a run and a reader is
    entitled to see whether it was; `offset_drift_s` is their difference and is the
    size of that correction. The window is the REQUEST window, from the first
    request to start to the last to finish, because that is the interval a sample
    either falls in or does not.
    """
    out = {"monotonic_offset_before": off_before,
           "monotonic_offset_after": off_after,
           "offset_drift_s": off_after - off_before}
    timed = [r for r in rows
             if isinstance(r.get("t_start"), (int, float))
             and isinstance(r.get("t_end"), (int, float))]
    if timed:
        t0 = min(r["t_start"] for r in timed) + off_before
        t1 = max(r["t_end"] for r in timed) + off_after
        # the epoch floats are what a join uses; the strings are for a reader
        out["requests_started_unix"] = t0
        out["requests_ended_unix"] = t1
        out["requests_started"] = _iso(t0)
        out["requests_ended"] = _iso(t1)
    return out


def port_is_free(port: int) -> bool:
    """True if nothing is listening on the port.

    Checked before every spawn. Without it a stale server left on the configured
    port answers /health, `wait_health` returns before it ever looks at the
    process it just started, and the whole arm-run is measured against the wrong
    binary and the wrong model while the manifest records the intended ones.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.settimeout(1.0)
        return sk.connect_ex(("127.0.0.1", port)) != 0


def server_identity(log_path: Path) -> dict:
    """Read back who actually answered, from the server's own startup log."""
    out: dict = {}
    try:
        text = log_path.read_text(errors="replace")[:400_000]
    except Exception:  # noqa: BLE001
        return out
    # `common_params_print_info: build 10622 (3737e4137) with GNU ...` - no colon
    # after `build`. The first version of this required one and silently matched
    # nothing, so all 81 arm-runs of run O2 recorded an empty identity.
    if m := re.search(r"\bbuild\s+(\d+)\s+\(([0-9a-f]{7,40})\)", text):
        out["build"] = m.group(1)
        out["commit"] = m.group(2)
    # `llama_model_loader: loaded meta data with 45 key-value pairs and 579
    # tensors from /path/to.gguf (version GGUF V3 (latest))`. The first version
    # of this looked for "loaded meta data from", which is not what llama.cpp
    # has ever printed, so `model_path` was silently absent from every arm-run
    # identity ever recorded and nothing noticed - the field was only ever read
    # when it was present.
    for key, pat in (("model_path",
                      r"llama_model_loader: loaded meta data with .*? tensors "
                      r"from (.+?) \(version"),
                     ("arch", r"general\.architecture\s*(?:str|=)\s*=?\s*(\w+)")):
        if m := re.search(pat, text):
            out[key] = m.group(1).strip()
    return out


def server_props(port: int) -> dict:
    """Ask the server what it loaded, rather than trusting the command line.

    argv says what was requested. `/props` says what answered, and the two can
    differ - a stale server on the port, a symlink that moved, a path the
    fitter rewrote. `model_path` is in the props payload
    (`server-context.cpp:4489`), so there is no reason to infer it.
    """
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as r:
            d = json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    out = {}
    for k in ("model_path", "n_ctx", "chat_template"):
        if k in d:
            out[k] = d[k] if k != "chat_template" else hashlib.sha256(
                str(d[k]).encode()).hexdigest()
    dm = d.get("default_generation_settings") or {}
    if isinstance(dm, dict) and "model" in dm:
        out.setdefault("model_path", dm["model"])
    return out


def wait_health(port: int, timeout: float = 300.0,
                proc: subprocess.Popen | None = None) -> float:
    """Block until /health answers, the server exits, or the timeout expires.

    Watching `proc` is the whole point of the second argument. Without it a
    server that aborts during startup - a compute-buffer OOM, a rejected GGUF -
    burns the full timeout doing nothing, and a matrix with a systematically
    failing arm spends `arms x repeats x timeout` seconds discovering the same
    failure over and over. Run K lost three minutes per dead arm to exactly
    this before the check was added.
    """
    t0 = time.perf_counter()
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() - t0 < timeout:
        # Liveness BEFORE readiness. The other order accepts a 200 from whatever
        # happens to own the port, including a server this run did not start.
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"llama-server exited with code {proc.returncode} after "
                f"{time.perf_counter() - t0:.1f}s without becoming healthy")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return time.perf_counter() - t0
        except Exception:  # noqa: BLE001
            pass
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"llama-server exited with code {proc.returncode} after "
                f"{time.perf_counter() - t0:.1f}s without becoming healthy")
        time.sleep(0.5)
    raise RuntimeError(f"llama-server not ready after {timeout}s")


def start_server(extra: list[str], log_path: Path,
                 args_of_arm: list[str] | None = None,
                 cpus: str = "",
                 arm_env: dict[str, str] | None = None) -> subprocess.Popen:
    args_of_arm = args_of_arm if args_of_arm is not None else extra
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = GPU
    env.update(arm_env or {})
    common = list(COMMON_ARGS)
    extra = [a for a in extra if a != KV_FP16]
    if KV_FP16 in list(args_of_arm):
        # fp16 KV: drop the q8_0 cache-type flags entirely
        for f in ("-ctk", "-ctv"):
            i = common.index(f)
            del common[i:i + 2]
    # `taskset` execs the server in place, so `proc.pid` is the server's and the
    # driver's health wait, teardown and telemetry all still name the right
    # process. The thread count is explicit whenever the cpu set is, because
    # llama.cpp otherwise sizes its pool from the affinity mask and the two would
    # move together.
    cmd = (["taskset", "-c", cpus] if cpus else []) + [
        SERVER, "-m", TARGET, "--host", "127.0.0.1", "--port", str(PORT)]
    if THREADS:
        cmd += ["-t", THREADS, "-tb", THREADS]
    # After `-t`, because these are the same threadpool's parameters and argv
    # should show them together. Passed only when asked for: a run that does not
    # set them is recorded as not setting them, and the null in the record is what
    # says the library default applied.
    #
    # `--poll-batch` goes with `--poll`, always. `-tb` above gives the batch
    # parameters a thread count of their own, and `postprocess_cpu_params`
    # (common/common.cpp at 3737e4137) copies `--poll` into them only when that
    # count is unset; so `--poll` alone would leave the batch pool at 50, the two
    # parameter sets would no longer match, a second pool would be built, and
    # every speculative verification -- a batch of the sampled token and the
    # draft -- would run on the pool the flag did not reach. Neither reaches an
    # OpenMP build at all, which is what the binary here is: see `ARM_ENV`.
    if POLL:
        cmd += ["--poll", POLL, "--poll-batch", POLL]
    if CPU_STRICT:
        cmd += ["--cpu-strict", CPU_STRICT]
    if FIT and FIT_TARGET:
        cmd += ["--fit-target", FIT_TARGET]
    if CONCURRENCY > 1:
        # Total -c is held at 16384 rather than scaled by N, so VRAM and model
        # placement stay identical across concurrency levels; llama.cpp splits
        # it into N slots, and 16384/8 = 2048 per slot is still far more than
        # this workload uses (longest prompt + 300 generated tokens). Holding
        # the memory footprint constant is the control that matters here.
        cmd += ["--parallel", str(CONCURRENCY), "-cb"]
    cmd += common + [a.replace("{DRAFT}", DRAFT).replace("{DFLASH}", DFLASH)
                     .replace("{MTP}", MTP)
                     for a in extra]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not port_is_free(PORT):
        raise RuntimeError(
            f"port {PORT} already has a listener. Refusing to start: a stale "
            f"server there would answer /health and this arm-run would measure "
            f"it while the manifest recorded the binary and models below.")
    proc = subprocess.Popen(cmd, env=env, stdout=log_path.open("w"),
                            stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    proc._cmd = cmd  # type: ignore[attr-defined]
    return proc


def _argv_int(cmd: list, flag: str) -> int | None:
    """The integer `flag` takes in `cmd`, or None when `flag` is absent.

    The LAST occurrence, because that is the one llama.cpp's parser keeps. The
    runner refuses an invocation that would put `--poll` in argv twice, so in
    practice there is one; reading the last anyway means this reports what the
    server used even if that refusal is ever removed.
    """
    if flag not in cmd:
        return None
    i = len(cmd) - 1 - cmd[::-1].index(flag)
    if i + 1 >= len(cmd):
        raise ValueError(f"{flag} is the last element of argv and has no value")
    return int(cmd[i + 1])


def _runtime_env(pid: int) -> dict:
    """The OpenMP runtime's variables in the server's environment, as the kernel has it.

    Read from `/proc/<pid>/environ`, the environment the process was started
    with, rather than from the dict this runner passed: the record should say
    what the server was GIVEN, which is the same question `cpus_allowed` answers
    for the mask. `taskset` execs in place, so the pid is the server's. Only the
    runtime's prefixes are kept; the rest of an environment is noise and some of
    it is private. An unreadable environment is an `error`, never an empty
    dict, because empty is the value that means "none was set".
    """
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError as e:
        return {"error": f"/proc/{pid}/environ unreadable: {e}"}
    out = {}
    for item in raw.split(b"\0"):
        k, sep, v = item.decode("utf-8", "replace").partition("=")
        if sep and k.startswith(RUNTIME_ENV_PREFIXES):
            out[k] = v
    return out


def _thread_times(pid: int) -> dict:
    """{tid: (name, cpu ticks so far, processor last run on)} for every thread.

    From `/proc/<pid>/task/<tid>/stat`: utime plus stime, fields 14 and 15, and
    the processor, field 39. The name is between the first `(` and the LAST `)`,
    because a thread name may itself contain either, so the fields are counted
    from after that. A thread that exits between the listing and the read is
    skipped; one whose line cannot be parsed is an error rather than a guess.
    """
    out = {}
    try:
        tids = sorted(int(t) for t in os.listdir(f"/proc/{pid}/task"))
    except OSError as e:
        raise RuntimeError(f"/proc/{pid}/task unreadable: {e}") from e
    for tid in tids:
        try:
            line = Path(f"/proc/{pid}/task/{tid}/stat").read_text(encoding="utf-8")
        except OSError:
            continue
        lp, rp = line.find("("), line.rfind(")")
        rest = line[rp + 2:].split()
        if lp < 0 or rp < lp or len(rest) < 37:
            raise RuntimeError(f"cannot parse /proc/{pid}/task/{tid}/stat")
        out[tid] = (line[lp + 1:rp], int(rest[11]) + int(rest[12]), int(rest[36]))
    return out


def _thread_cpu(before: dict, after: dict, pid: int) -> list:
    """What each server thread spent on a processor while the requests ran.

    This is the observation plan S's mechanism has never had: a worker that
    spins accrues processor time between graphs and one that sleeps does not,
    and the main thread is the one whose tid is the pid. Ticks are
    `SC_CLK_TCK` per second, recorded beside them.
    """
    rows = []
    for tid, (name, ticks, cpu) in sorted(after.items()):
        rows.append({"tid": tid, "name": name, "main": tid == pid,
                     "ticks": ticks - before.get(tid, (name, 0, cpu))[1],
                     "processor_last": cpu})
    return rows


def _cpus_allowed(pid: int) -> str | None:
    """`Cpus_allowed_list` from the kernel, so the mask is verified not assumed."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def gpu_mem_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
             "-i", GPU],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return int(out[0].strip())
    except Exception:  # noqa: BLE001
        return None


def stop_server(proc: subprocess.Popen, baseline_mib: int | None = None,
                headroom_mib: int = 128, settle_timeout: float = 60.0,
                consecutive: int = 3) -> dict:
    """Kill the server AND wait for the driver to hand the memory back.

    Reaping the process is not the same as the CUDA context being torn down.
    The next arm's `-fit on` probe reads free device memory to choose its
    parameters, so starting it against a stale reading picks parameters that do
    not fit and the arm dies on its first decode. Run J's telemetry peaks at
    23946 MiB of 24576 with the DFlash drafter resident - 630 MiB of headroom,
    2.6 % of the card - and a 120 MiB allocation still failed in run K, so the
    true transient peak is higher than 5-second sampling can see. At that margin
    a late teardown is the difference between an arm running and an arm
    crashing.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=15)
        except Exception:  # noqa: BLE001
            pass
    # Settled means THIS run gave its memory back, not that the card is idle.
    # The first version compared against an absolute 2048 MiB, so anything else
    # using the GPU - another project's server on a shared box - made every
    # arm-run report an unsettled teardown and fail the run. The comparison is
    # against what was in use before this server started.
    # The headroom was 2048 MiB, which is not a tolerance - it is most of the
    # margin the fitter works in. The docstring above says a 120 MiB allocation
    # was enough to kill the next arm, so the tolerance is now 128 MiB, and it
    # has to hold for `consecutive` readings in a row: one sample can catch the
    # driver mid-release and read low.
    ceiling = headroom_mib if baseline_mib is None else baseline_mib + headroom_mib
    t0 = time.perf_counter()
    ok = 0
    used = None
    readings = 0
    while time.perf_counter() - t0 < settle_timeout:
        used = gpu_mem_used_mib()
        readings += 1
        if used is None:
            # An unreadable card used to count as settled, which made the one
            # instrument this check depends on optional: a run with no telemetry
            # passed the same gate as a clean one. But "unreadable" has two
            # causes, and only one of them is a problem. If there was no reading
            # BEFORE the run either, this host has no nvidia-smi - CI, and the
            # harness's own end-to-end tests - and a guard about memory coming
            # back cannot apply where memory was never observable. If there WAS
            # a reading before and there is none now, the instrument died
            # mid-run and the teardown really is unverified.
            unverified = baseline_mib is not None
            return {"settled": not unverified, "mib_after": None,
                    "mib_before": baseline_mib, "ceiling_mib": ceiling,
                    "wait_s": round(time.perf_counter() - t0, 2),
                    "readable": False, "readings": readings,
                    "why": ("nvidia-smi answered before this arm-run and not "
                            "after, so the teardown is unverified") if unverified
                           else ("no GPU reading is available on this host at "
                                 "all, so there is no teardown to verify")}
        if used <= ceiling:
            ok += 1
            if ok >= consecutive:
                return {"settled": True, "mib_after": used, "mib_before": baseline_mib,
                        "ceiling_mib": ceiling, "consecutive": consecutive,
                        "readings": readings,
                        "wait_s": round(time.perf_counter() - t0, 2),
                        "readable": True}
        else:
            ok = 0
        time.sleep(1.0)
    print(f"    ! GPU still reports {used} MiB in use {settle_timeout:.0f}s after "
          f"the server was killed, against {baseline_mib} MiB before it started",
          flush=True)
    # Printing this and carrying on is what the first version did. The next arm
    # then sizes itself with `-fit on` against a stale free-memory reading, so
    # the failure lands on the *following* arm and looks like that arm's fault.
    # Recorded per arm-run and treated as a run-level failure below.
    return {"settled": False, "mib_after": used, "mib_before": baseline_mib,
            "ceiling_mib": ceiling, "readings": readings,
            "wait_s": round(time.perf_counter() - t0, 2), "readable": True}


def chat(system: str, user, *, hardcap: bool) -> dict:
    """`user` is a string for a single turn, or a list of message dicts for a
    real multi-turn exchange. The v1 set only ever used the first form, which is
    why its `multi_turn_1` / `multi_turn_2` tags are two independent single-turn
    requests (ERRATA C3). The extended set uses the second."""
    turns = user if isinstance(user, list) else [{"role": "user", "content": user}]
    body = {
        "model": "retest",
        "messages": [{"role": "system", "content": system}] + turns,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
        # token ids arrive through logprobs on this endpoint - see module docstring
        "logprobs": True,
    }
    if THINK == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if IGNORE_EOS or hardcap:
        # Force this request to generate exactly MAX_TOKENS.
        #
        # `IGNORE_EOS` does it for the whole run; `hardcap` does it for one arm,
        # so a freerun arm and a hard-cap arm can be measured side by side.
        #
        # With thinking on, every request hits the cap anyway and the arms are
        # length-matched for free. With thinking off they are not: speculation
        # is not output-preserving on this build (ERRATA A11), so the arms stop
        # at different points, and 34 of 60 arm/prompt pairs in run R differ in
        # length - one prompt by 38 %, another by 48 % in the other direction.
        # Pooled throughput then compares arms that did different amounts of
        # work. This is RETEST_TODO P1-3's "force ignore_eos + a hard cap".
        body["ignore_eos"] = True
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    wall_ms = (time.perf_counter() - t0) * 1000
    t = data.get("timings", {}) or {}
    ch = data["choices"][0]
    msg = ch.get("message", {}) or {}
    lp = (ch.get("logprobs") or {}).get("content") or []
    reasoning = msg.get("reasoning_content", "") or ""
    content = msg.get("content", "") or ""
    return {
        "wall_ms": wall_ms,
        # the request's own window on the process clock. Two requests overlap
        # iff their windows do, which is how max_in_flight below is derived
        # instead of trusted.
        "t_start": t0,
        "t_end": t0 + wall_ms / 1000.0,
        "finish_reason": ch.get("finish_reason"),
        "usage": data.get("usage", {}),
        "timings": t,
        "predicted_ms": t.get("predicted_ms", 0),
        "predicted_n": t.get("predicted_n", 0),
        # llama.cpp's own field divides n-1 tokens by the time for n. It is
        # kept under its own name because every published figure is a mean of
        # it, and the canonical rate is recorded beside it so future analysis
        # does not have to choose between an upstream quirk and a silent
        # re-baselining. On this data the gap is 0.33 % at a 300-token cap and
        # 0.90 to 1.57 % on the thinking-off freerun arms, and it is nearly the
        # same for every arm within a run, so arm-vs-baseline ratios barely
        # move while absolute rates do.
        "upstream_reported_predicted_per_second": t.get("predicted_per_second", 0),
        "predicted_per_second": t.get("predicted_per_second", 0),
        "request_tok_s": (1000.0 * t["predicted_n"] / t["predicted_ms"]
                          if t.get("predicted_ms") and t.get("predicted_n") else 0),
        "draft_n": t.get("draft_n", 0),
        "draft_n_accepted": t.get("draft_n_accepted", 0),
        # full text, both channels - the audit found Exp 2 unauditable
        # precisely because these were discarded (ERRATA D3)
        "content": content,
        "reasoning_content": reasoning,
        # measured, not assumed: v1/v2/v3 all believed thinking was off when it
        # was not (ERRATA A5, D2). An empty reasoning channel is the evidence.
        "thinking_suppressed": len(reasoning) == 0,
        "n_reasoning_chars": len(reasoning),
        "n_content_chars": len(content),
        "tokens": [x.get("id") for x in lp],
    }


# ----------------------------------------------------------------- main ----

def _report(arm: str, rep: int, r: dict) -> None:
    acc = (f"  counted-draft {r['draft_n_accepted']}/{r['draft_n']}"
           if r["draft_n"] else "")
    think = "" if r["thinking_suppressed"] else "  THINKING"
    print(f"    [{arm} rep{rep} {r['tag']:13s}] {r['predicted_n']:>4d}tok "
          f"@ {r['predicted_per_second']:6.1f} tok/s{acc}{think}", flush=True)


def run_prompt_set(arm: str, rep: int,
                   proc: subprocess.Popen) -> tuple[list[dict], dict | None, float]:
    """Issue the prompt set and return (rows, crashed, wall_s).

    CONCURRENCY is the number of requests in flight, and that is the entire
    point of the concurrency arm. An earlier revision of this file documented
    concurrent dispatch in its env block but issued the prompts one at a time,
    so `--parallel 4` allocated four slots and three of them sat idle. The
    signature was unmistakable once measured: the c=4 arm-runs took 44 s and
    118 s against c=1's 44 s and 116 s. Identical wall-clock at four times the
    nominal batch width is what a batch size of one looks like.

    wall_s is measured at every level, c=1 included, so a batched arm and a
    sequential one can be compared on the same denominator instead of the
    analysis having to reconstruct one from sum(wall_ms).
    """
    rows: list[dict] = []
    crashed: dict | None = None
    t0 = time.perf_counter()
    hardcap = arm_is_hardcap(arm)

    if CONCURRENCY == 1:
        for tag, sysmsg, usermsg in PROMPTS:
            try:
                r = chat(sysmsg, usermsg, hardcap=hardcap)
            except Exception as e:  # noqa: BLE001
                # A server death is a finding, not a harness failure: record
                # where it happened and move on to the next arm.
                crashed = {"tag": tag, "error": f"{type(e).__name__}: {e}",
                           "returncode": proc.poll()}
                print(f"    [{arm} rep{rep} {tag:13s}] SERVER DIED: "
                      f"{type(e).__name__}", flush=True)
                break
            r["tag"] = tag
            rows.append(r)
            _report(arm, rep, r)
        return rows, crashed, time.perf_counter() - t0

    # Every prompt is submitted up front; the pool holds CONCURRENCY of them in
    # flight. Results are re-ordered to the prompt list afterwards so row order
    # matches the sequential path and repeats stay comparable.
    got: dict[str, dict] = {}
    with cf.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        # `hardcap` HAS to be passed here. It was not, and `chat()` defaulted it
        # to False, so at CONCURRENCY > 1 every `*-cap` arm sent no
        # `ignore_eos` and ran freerun while the manifest recorded it as a
        # hard-cap arm - silent treatment corruption, not a metadata slip. The
        # parallel warm-up below passed it correctly, so warm-up and
        # measurement were not even the same treatment. `chat()` now takes it
        # keyword-only with no default, so the next omission is a TypeError.
        fut = {pool.submit(chat, sysmsg, usermsg, hardcap=hardcap): tag
               for tag, sysmsg, usermsg in PROMPTS}
        for f in cf.as_completed(fut):
            tag = fut[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                # Keep the FIRST failure: once the server is gone the rest of
                # the batch fails for the same reason and would bury it.
                if crashed is None:
                    crashed = {"tag": tag, "error": f"{type(e).__name__}: {e}",
                               "returncode": proc.poll()}
                print(f"    [{arm} rep{rep} {tag:13s}] REQUEST FAILED: "
                      f"{type(e).__name__}", flush=True)
                continue
            r["tag"] = tag
            got[tag] = r
            _report(arm, rep, r)
    wall_s = time.perf_counter() - t0
    rows = [got[tag] for tag, _, _ in PROMPTS if tag in got]
    return rows, crashed, wall_s


def max_client_requests_in_flight(rows: list[dict]) -> int:
    """Largest number of CLIENT requests outstanding at any instant.

    This is not the server's decode batch width and must never be reported as
    one. It is computed from when the client sent each request and when it
    received the complete response, so a server that processes every request
    strictly serially still shows all of their HTTP windows overlapping while
    the later ones sit in its queue. An earlier version of this file called it
    `max_in_flight` and described it as reading the batch width "back out of
    the timestamps", which it cannot do.

    What it does establish is the negative case: if this is 1 while N were
    requested, the client never had more than one request outstanding and the
    run measures nothing about concurrency. That is the failure it was written
    to catch, and it remains valid for that.

    Measuring the achieved batch width needs server-side instrumentation of
    active sequences and batch/ubatch token counts per decode.
    """
    events = []
    for r in rows:
        if "t_start" in r and "t_end" in r:
            events.append((r["t_start"], 1))
            events.append((r["t_end"], -1))
    if not events:
        return 0
    # ends before starts at an identical timestamp, so a handover is not
    # miscounted as an overlap
    events.sort(key=lambda e: (e[0], e[1]))
    cur = peak = 0
    for _, d in events:
        cur += d
        peak = max(peak, cur)
    return peak


SCHEDULE: list[list[str]] = []
TEARDOWN: dict = {}


def position_counts(schedule: list[list[str]]) -> dict[str, list[int]]:
    pos: dict[str, list[int]] = {a: [] for a in schedule[0]}
    for order in schedule:
        for i, a in enumerate(order):
            pos[a].append(i + 1)
    return pos


def is_position_balanced(pos: dict[str, list[int]]) -> bool:
    """Every arm visits every position the same number of times.

    Not "exactly once": that is the special case `repeats == len(arms)`, and
    requiring it rejected designs that are balanced. Two arms over four repeats
    puts each arm in each position twice, which is balanced; the first version
    of this refused it and would have pushed the caller to an unbalanced
    `cyclic` run instead.
    """
    if not pos:
        return False
    n = len(pos)
    per = len(next(iter(pos.values()))) / n
    if per != int(per) or per < 1:
        return False
    want = sorted(list(range(1, n + 1)) * int(per))
    return all(sorted(v) == want for v in pos.values())


def carryover_counts(sched: list[list[str]]) -> dict:
    """How often each arm immediately follows each other arm, within a repeat.

    A cyclic rotation balances POSITION and leaves this alone: in run V3 every
    capped arm followed its own uncapped twin in 18 of 20 arm-runs, so the mode
    and the predecessor were aliased and no analysis of that run could separate
    them. Counting is the only way to say whether a schedule fixed that.
    """
    out: dict = {}
    for row in sched:
        for a, b in zip(row, row[1:]):
            out.setdefault(b, {}).setdefault(a, 0)
            out[b][a] += 1
    return out


def is_carryover_balanced(sched: list[list[str]], arms: list[str]) -> bool:
    """Every ordered pair of distinct arms adjacent exactly once, within rows."""
    c = carryover_counts(sched)
    want = {a for a in arms}
    for b in want:
        preds = c.get(b, {})
        if set(preds) != want - {b} or set(preds.values()) != {1}:
            return False
    return True


def williams_square(arms: list[str], seed: int) -> list[list[str]]:
    """A Latin square balanced for first-order carryover.

    First row `1, n, 2, n-1, 3, ...`, then each row is the previous one shifted
    by one. For even `n` the adjacent differences in that first row are all
    distinct, so every ordered pair of arms is adjacent exactly once across the
    square. Odd `n` needs two squares and is refused here rather than silently
    producing an unbalanced schedule.

    The ROW order is then shuffled with `seed`. Rows run back to back, so the
    n-1 transitions between them are extra adjacencies that no n x n square can
    balance; shuffling makes them differ between sessions instead of repeating
    the same n-1 pairs every time.
    """
    n = len(arms)
    if n % 2:
        sys.exit(f"BENCH_ORDER=williams needs an even number of arms; got {n}. "
                 f"An odd-sized Williams design is two squares, which this "
                 f"runner does not build.")
    first, lo, hi = [], 0, n - 1
    while lo <= hi:
        first.append(lo)
        lo += 1
        if lo <= hi:
            first.append(hi)
            hi -= 1
    rows = [[arms[(x + i) % n] for x in first] for i in range(n)]
    random.Random(seed).shuffle(rows)
    return rows


def build_schedule(arms: list[str], repeats: int, mode: str) -> list[list[str]]:
    """Build the arm order for every block, and refuse to call it balanced
    unless it is.

    `latin` is reserved for a schedule where every arm visits every position
    exactly once, which a cyclic rotation gives only when `repeats == len(arms)`.
    An earlier version generated the rotation for any pair and labelled the
    result `latin` regardless: three arms over four repeats produces rotations
    0, 1, 2, 0, so one arm sits in the same position twice while the manifest
    claimed balance. `cyclic` is that same rotation, named for what it is.
    """
    n = len(arms)
    if mode == "williams":
        if repeats != n:
            sys.exit(f"BENCH_ORDER=williams is one row per arm: BENCH_REPEATS "
                     f"must be {n}, not {repeats}. The balance is a property of "
                     f"the whole square and a truncated one does not have it.")
        sched = williams_square(arms, SCHEDULE_SEED)
        if not is_carryover_balanced(sched, arms):
            sys.exit("BENCH_ORDER=williams produced a schedule that is not "
                     "carryover-balanced; refusing to run under a false label")
        return sched
    if mode == "mirrored":
        # Reversing an odd-length order leaves the middle element where it was, so
        # with an odd number of arms one of them holds the same position in every
        # block while the others alternate between the ends. Seen in the fifteen
        # arm-runs of a plan S attempt that was stopped for it, the middle arm at
        # position 2 in every block; over twelve blocks the schedule gives the
        # outer two {1: 6, 3: 6} and the middle one {2: 12}.
        #
        # Mean position is still balanced -- (1 + 3) / 2 is 2 -- so a LINEAR drift
        # within a block cancels for every arm. A first-position effect does not:
        # the outer arms take it half the time each and the middle one never, and
        # the arms are then not exchangeable. `is_position_balanced` says this
        # schedule is unbalanced and was only ever asked under `latin`, which is
        # the gap this closes.
        #
        # Not generalised to "refuse any mirrored schedule that is not
        # position-balanced": an EVEN arm count is also not balanced by that
        # definition, because the first arm never reaches the middle positions,
        # and that is the design run Y published. Mirroring balances mean position
        # and carryover direction, not occupancy. What is wrong here is the
        # asymmetry BETWEEN arms, which only an odd count produces.
        if n % 2 == 1:
            sys.exit(
                f"BENCH_ORDER=mirrored with {n} arms pins the middle one: "
                f"{arms[n // 2]!r} would hold position {n // 2 + 1} in every one "
                f"of the {repeats} blocks while the others alternate between the "
                f"ends. Mean position is still balanced, so a linear drift within "
                f"a block cancels, but a first-position effect does not, and the "
                f"arms are then not exchangeable. Use BENCH_ORDER=latin: for "
                f"{n} arms over a multiple of {n} repeats it puts every arm in "
                f"every position the same number of times.")
        sched = [arms if r % 2 == 0 else list(reversed(arms)) for r in range(repeats)]
    else:
        step = max(1, n // max(1, repeats))
        sched = [arms[(r * step) % n:] + arms[:(r * step) % n] for r in range(repeats)]
    if mode == "latin":
        pos = position_counts(sched)
        if not is_position_balanced(pos):
            sys.exit(
                f"BENCH_ORDER=latin asks for a position-balanced schedule and "
                f"{n} arms over {repeats} repeats does not give one: "
                + "; ".join(f"{a} at {v}" for a, v in list(pos.items())[:3])
                + f". Use a repeat count that is a multiple of {n} - "
                f"{n}, {2 * n}, {3 * n} - or BENCH_ORDER=cyclic to run the "
                f"rotation without claiming balance.")
    return sched


def run_arm(arm: str, rep: int) -> dict:
    extra = ARMS[arm_base(arm)]
    log_path = OUT / "server_logs" / f"{arm}__rep{rep}.log"
    # Caveat on this snapshot: the previous arm's server has been waited on, but
    # the driver can still report the outgoing process's utilisation and clocks
    # for a moment, so `gpu_before` occasionally shows ~0 MiB used alongside
    # 100 % utilisation. The continuous trace from bench/gpu_telemetry.sh is the
    # authority for GPU state; these two snapshots are a convenience.
    gpu_before = nvidia_smi()
    vram_before = vram_temp()
    mem_before = gpu_mem_used_mib()
    proc = start_server(extra, log_path, args_of_arm=extra, cpus=arm_cpus(arm),
                        arm_env=ARM_ENV.get(arm_base(arm)))
    try:
        try:
            ready_s = wait_health(PORT, proc=proc)
            props = server_props(PORT)
        except Exception as e:  # noqa: BLE001 - bad flags / OOM / model rejected
            return {"arm": arm, "repeat": rep, "ready_s": None,
                    "argv": proc._cmd,  # type: ignore[attr-defined]
                    "gpu_before": gpu_before, "gpu_after": nvidia_smi(),
                    "vram_temp_before": vram_before,
                    "vram_temp_after": vram_temp(),
                    "server_log": str(log_path.relative_to(OUT)),
                    "crashed": {"tag": "__startup__", "error": f"{type(e).__name__}: {e}",
                                "returncode": proc.poll()},
                    "rows": []}
        crashed = None
        # full-shape warm-up: same length as the measured requests, so the
        # first measured prompt is not paying graph/alloc costs (v1 warmed up
        # with a single 8-token completion)
        try:
            # Warm up at the SAME batch width as the measurement: the first
            # batched decode otherwise pays graph and allocation costs that a
            # single warm-up request never triggers, and that cost would land
            # inside the measured window.
            _wu = ("You are concise.", "Warm up with a few sentences about the weather.")
            if CONCURRENCY == 1:
                chat(*_wu, hardcap=arm_is_hardcap(arm))
            else:
                with cf.ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
                    for f in [pool.submit(chat, *_wu, hardcap=arm_is_hardcap(arm))
                              for _ in range(CONCURRENCY)]:
                        f.result()
        except Exception as e:  # noqa: BLE001
            return {"arm": arm, "repeat": rep, "ready_s": ready_s,
                    "argv": proc._cmd,  # type: ignore[attr-defined]
                    "gpu_before": gpu_before, "gpu_after": nvidia_smi(),
                    "vram_temp_before": vram_before,
                    "vram_temp_after": vram_temp(),
                    "server_log": str(log_path.relative_to(OUT)),
                    "crashed": {"tag": "__warmup__", "error": f"{type(e).__name__}: {e}",
                                "returncode": proc.poll()},
                    "rows": []}
        off_before = _wall_offset()
        try:
            threads_before, threads_err = _thread_times(proc.pid), None
        except RuntimeError as e:
            threads_before, threads_err = {}, str(e)
        rows, crashed, wall_s = run_prompt_set(arm, rep, proc)
        try:
            threads_after = _thread_times(proc.pid)
        except RuntimeError as e:
            threads_after, threads_err = {}, threads_err or str(e)
        off_after = _wall_offset()
        n_tok = sum(r["predicted_n"] for r in rows)
        agg = n_tok / wall_s if wall_s > 0 else float("nan")
        peak = max_client_requests_in_flight(rows)
        print(f"    [{arm} rep{rep} {'AGGREGATE':13s}] {n_tok:>4d}tok in "
              f"{wall_s:6.1f}s = {agg:6.1f} tok/s aggregate  "
              f"(c={CONCURRENCY}, peak client requests in flight {peak})", flush=True)
        if peak < CONCURRENCY:
            print(f"    [{arm} rep{rep}] WARNING: asked for {CONCURRENCY} client "
                  f"requests in flight, only ever observed {peak}. This arm-run "
                  f"does NOT measure concurrency.", flush=True)
        return {
            "arm": arm, "repeat": rep, "ready_s": ready_s,
            # who actually answered, read back from the server's own startup log
            "server_pid": proc.pid,
            # What the kernel says the mask IS, not what the driver asked for.
            # A treatment recorded as requested rather than as applied is a
            # treatment nobody checked; `taskset` could be missing, the mask
            # could be narrowed by a cgroup, and the run would look pinned.
            "cpus_requested": arm_cpus(arm) or None,
            "cpus_allowed": _cpus_allowed(proc.pid),
            "threads": int(THREADS) if THREADS else None,
            # The same threadpool's other two parameters. A null means the
            # flag was absent and the library default applied, 50 for poll
            # and 0 for cpu_strict on the build these runs use; an absent
            # FIELD meant nobody had considered it, which is what the first
            # seventy eight runs in this repository look like.
            # Read out of the argv this server was started with, not out of
            # BENCH_POLL. Plan S's third arm carries `--poll 0` in its OWN
            # flags, because BENCH_POLL is per invocation and cannot express
            # it, and the first version recorded the invocation's value: null
            # for that arm, which by the definition above says the default of
            # 50 applied to a server that ran at 0.
            "poll": _argv_int(proc._cmd, "--poll"),  # type: ignore[attr-defined]
            "poll_batch": _argv_int(proc._cmd, "--poll-batch"),  # type: ignore[attr-defined]
            "cpu_strict": _argv_int(proc._cmd, "--cpu-strict"),  # type: ignore[attr-defined]
            # What the OpenMP runtime was told, read back from the kernel. The
            # build these runs use is an OpenMP one, so this, and not `poll`,
            # is how its idle workers wait: `{}` is libgomp's default, which
            # spins before it sleeps.
            "server_env": _runtime_env(proc.pid),
            # And whether they did: each thread's processor time across the
            # measured requests, which is what spinning costs and sleeping does
            # not. Taken before the first measured request and after the last.
            "server_threads": ({"error": threads_err} if threads_err else
                               {"clk_tck": os.sysconf("SC_CLK_TCK"),
                                "threads": _thread_cpu(threads_before,
                                                       threads_after, proc.pid)}),
            "server_identity": dict(server_identity(log_path), props=props),
            # Taken per arm-run, not once per run: the run-level hash cannot
            # see a binary replaced between two arms.
            "server_lib_sha256": _server_lib_hashes(),
            # And what it ACTUALLY mapped, which is a different question.
            # The line above hashes the directory beside the binary; this
            # one reads /proc/<pid>/maps, so it sees the CUDA runtime that
            # came from somewhere else entirely and that no manifest in
            # this repository has ever recorded.
            "server_mapped": _mapped_objects(proc.pid),
            "server_loaded_commit": server_identity(log_path).get("commit"),
            # `server_log_sha256` is filled in by the driver after the server is
            # stopped: hashing it here would hash a file still being written.
            # system-level metric, valid at every concurrency level
            "concurrency": CONCURRENCY,
            "wall_s": wall_s,
            "aggregate_tok_s": agg,
            "max_client_requests_in_flight": peak,
            "max_in_flight": peak,  # deprecated alias, runs A-R used this name
            "argv": proc._cmd,  # type: ignore[attr-defined]
            "gpu_before": gpu_before, "gpu_after": nvidia_smi(),
            "vram_temp_before": vram_before,
            "vram_temp_after": vram_temp(),
            # What a sampler trace needs to be joined to this arm-run. Rows
            # carry `t_start` and `t_end` from `time.perf_counter()`, whose
            # origin is arbitrary; add an offset to get a Unix timestamp.
            "wall_clock": _wall_window(rows, off_before, off_after),
            "server_log": str(log_path.relative_to(OUT)),
            "crashed": crashed,
            "rows": rows,
        }
    finally:
        # Blocked, not ignored: a TERM or an INT that arrives now is delivered
        # once the server is down, instead of unwinding out of `stop_server`
        # before it has killed anything.
        _held = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM})
        try:
            TEARDOWN[(arm, rep)] = stop_server(proc, baseline_mib=mem_before)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, _held)


def validate_run(out: Path, arms: list[str], repeats: int,
                 results: list[dict]) -> list[str]:
    """Return every reason this directory is not a complete, self-consistent run.

    Checks the exact (arm, repeat) Cartesian product, not a count: N*R files can
    be reached with one arm run twice and another not at all.
    """
    problems: list[str] = []
    expected = {(a, r) for a in arms for r in range(repeats)}

    seen: dict[tuple[str, int], int] = {}
    for res in results:
        key = (res.get("arm"), res.get("repeat"))
        seen[key] = seen.get(key, 0) + 1
    for key, n in sorted(seen.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
        if n > 1:
            problems.append(f"arm-run {key[0]} rep{key[1]} recorded {n} times")
    for a, r in sorted(expected - set(seen)):
        problems.append(f"arm-run {a} rep{r} missing from the results")
    for key in sorted(set(seen) - expected, key=lambda k: (str(k[0]), str(k[1]))):
        problems.append(f"arm-run {key[0]} rep{key[1]} was not scheduled")

    for res in results:
        arm, rep = res.get("arm"), res.get("repeat")
        problems += check_identity(arm, rep, res.get("server_identity") or {},
                                   res.get("server_lib_sha256") or {},
                                   healthy=bool(res.get("rows"))
                                   and not res.get("crashed"))
        td = res.get("teardown") or {}
        if not td.get("settled"):
            problems.append(f"arm-run {arm} rep{rep}: the GPU held "
                            f"{td.get('mib_after')} MiB {td.get('wait_s')}s after "
                            f"teardown against {td.get('mib_before')} before the "
                            f"server started, so the next arm sized itself "
                            f"against a stale reading")
        if res.get("crashed"):
            c = res["crashed"]
            problems.append(f"arm-run {arm} rep{rep} crashed at "
                            f"{c.get('tag')}: {c.get('error')}")
            continue
        rows = res.get("rows") or []
        if len(rows) != len(PROMPTS):
            problems.append(f"arm-run {arm} rep{rep} has {len(rows)} prompt rows, "
                            f"expected {len(PROMPTS)}")
        got = {row.get("tag") for row in rows}
        want = {t for t, _, _ in PROMPTS}
        if got != want:
            problems.append(f"arm-run {arm} rep{rep} prompt tags differ: "
                            f"missing {sorted(want - got)}, extra {sorted(got - want)}")
        for row in rows:
            if not row.get("predicted_n"):
                problems.append(f"arm-run {arm} rep{rep} prompt {row.get('tag')} "
                                f"produced no tokens")
            elif ((IGNORE_EOS or arm_is_hardcap(str(arm)))
                  and row["predicted_n"] != MAX_TOKENS):
                problems.append(f"arm-run {arm} rep{rep} prompt {row.get('tag')} "
                                f"generated {row['predicted_n']} tokens under a "
                                f"hard cap; the point of the cap is that the arm "
                                f"generates exactly {MAX_TOKENS}")

    # A file whose name disagrees with its contents makes every per-arm glob a
    # lie, and no count-based check can see it.
    for f in sorted(out.glob("*__rep*.json")):
        stem = f.name[:-len(".json")]
        f_arm, _, f_rep = stem.rpartition("__rep")
        try:
            body = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:                       # noqa: BLE001 - report, not raise
            problems.append(f"{f.name} is not readable JSON: {e}")
            continue
        if body.get("arm") != f_arm or str(body.get("repeat")) != f_rep:
            problems.append(f"{f.name} contains arm={body.get('arm')!r} "
                            f"repeat={body.get('repeat')!r}")
    on_disk = {f.name for f in out.glob("*__rep*.json")}
    for a, r in sorted(expected):
        if f"{a}__rep{r}.json" not in on_disk:
            problems.append(f"{a}__rep{r}.json was not written")
    return problems


def _term_is_an_interrupt(signum, _frame) -> None:
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> None:
    # A TERM ends this process at once by default, and the server it started is
    # in a session of its own (`os.setsid`), so it would be left answering on the
    # port with the card busy and no record saying so. As an interrupt it unwinds
    # through `run_arm`'s `finally`, which stops the server with both signals
    # blocked, so a second one cannot interrupt the teardown. SIGINT is left as
    # it was given: a driver starts this in the background, where the shell has
    # it ignored, and stops it with TERM alone.
    signal.signal(signal.SIGTERM, _term_is_an_interrupt)
    missing = [n for n, v in (("LLAMA_SERVER_BIN", SERVER), ("MODEL_TARGET", TARGET)) if not v]
    if missing:
        sys.exit(f"set {', '.join(missing)}")
    if ORDER_MODE == "mirrored" and REPEATS % 2 == 1:
        sys.exit(f"BENCH_ORDER=mirrored with BENCH_REPEATS={REPEATS} is not balanced: "
                 f"the arm order runs forward/reverse/forward and the first arm never "
                 f"leaves position 1 on the odd repeats. Use an even repeat count, or "
                 f"BENCH_ORDER=latin.")
    # A directory that already holds results will be globbed by the analysis as
    # if it belonged to this run. Refuse rather than mix two runs together.
    stale = sorted(OUT.glob("*__rep*.json")) if OUT.exists() else []
    if stale:
        sys.exit(f"BENCH_OUT={OUT} already contains {len(stale)} arm-run files "
                 f"(e.g. {stale[0].name}). Refusing to write into it: the analysis "
                 f"cannot tell the two runs apart. Use a fresh directory.")
    wanted = os.environ.get("BENCH_ARMS")
    arms = [a.strip() for a in wanted.split(",")] if wanted else list(ARMS)
    for a in arms:
        if a not in ARMS and not arm_is_hardcap(a) and not arm_is_alt_pin(a):
            hint = "".join(
                "" if not suf else
                f" (BENCH_{env}={suf!r}, so '<arm>{suf}' is accepted for any "
                f"known arm)"
                for env, suf in (("HARDCAP_SUFFIX", HARDCAP_SUFFIX),
                                 ("PIN_SUFFIX", PIN_SUFFIX)))
            sys.exit(f"unknown arm {a!r}{hint}; known: {', '.join(ARMS)}")
    # A real arm named `<other><suffix>` reads two ways: as itself, or as the
    # capped twin of `<other>`. `arm_is_hardcap` resolves it deterministically -
    # the real arm wins - and that resolution is deliberate and tested. What was
    # missing is that the run's own record never said a choice had been made, so
    # a reader of the manifest could not tell which arm answered. Refusing the
    # configuration outright would break `BENCH_HARDCAP_SUFFIX=-kvfp16`, which
    # is a real arm suffix in this table and nothing to do with capping.
    AMBIGUOUS_ARMS = sorted(a for a in arms
                            if HARDCAP_SUFFIX and a in ARMS
                            and a.endswith(HARDCAP_SUFFIX)
                            and a[:-len(HARDCAP_SUFFIX)] in ARMS)
    if AMBIGUOUS_ARMS:
        print(f"  note: {', '.join(AMBIGUOUS_ARMS)} are real arms whose names "
              f"also read as '<arm>{HARDCAP_SUFFIX}'; each runs as ITSELF, and "
              f"the manifest records that under `ambiguous_arms`.", flush=True)
    # A global BENCH_POLL and an arm whose own flags carry `--poll` would both
    # reach argv. llama.cpp takes the last one, and the record would name the
    # other: a manifest that says poll 50 for a server that ran at 0. Refused
    # rather than resolved, because the resolution would be invisible.
    _poll_arms = sorted(a for a in arms
                        if {"--poll", "--poll-batch"} & set(ARMS.get(arm_base(a), [])))
    if POLL and _poll_arms:
        sys.exit(f"BENCH_POLL={POLL} is set and these arms carry --poll in their "
                 f"own flags: {', '.join(_poll_arms)}. argv would hold it twice and the "
                 f"recorded value would be whichever this runner wrote rather than "
                 f"the one the server used. Set one or the other.")
    dupes = sorted({a for a in arms if arms.count(a) > 1})
    if dupes:
        # Two entries write the same `<arm>__rep<n>.json`, so the second
        # silently overwrites the first and half the GPU time is discarded.
        # validate_run catches it after the fact; this catches it before.
        sys.exit(f"BENCH_ARMS repeats {', '.join(dupes)}; each arm may appear once")
    if any("{DRAFT}" in x for a in arms for x in ARMS[arm_base(a)]) and not DRAFT:
        sys.exit("set MODEL_DRAFT for the draft arms")
    if any("{MTP}" in x for a in arms for x in ARMS[arm_base(a)]) and not MTP:
        sys.exit("set MODEL_MTP for the MTP arms")
    if any("{DFLASH}" in x for a in arms for x in ARMS[arm_base(a)]) and not DFLASH:
        sys.exit("set MODEL_DFLASH for the DFlash arms")

    # Build and validate the block schedule before the first server starts, so a
    # schedule that cannot deliver what BENCH_ORDER promises costs zero GPU time.
    global SCHEDULE
    SCHEDULE = build_schedule(arms, REPEATS, ORDER_MODE)

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": os.uname().nodename,
        "gpu_env": GPU,
        "server_bin": SERVER,
        "server_sha256": sha256(SERVER),
        # `llama-server` is a ~18 kB launcher; the server logic lives in the
        # shared objects beside it, and the launcher is byte-identical between a
        # stock build and one with instrumentation compiled in. Hashing only the
        # launcher records nothing about the code that answered the requests, so
        # every shared object in the same directory is hashed too.
        "server_lib_sha256": _server_lib_hashes(),
        # The INVOCATION's setting, BENCH_POLL and BENCH_CPU_STRICT. An arm that
        # carries its own `--poll` shows it under `arms` below, and each arm-run
        # records the value its server's argv actually held.
        "poll": int(POLL) if POLL else None,
        "cpu_strict": int(CPU_STRICT) if CPU_STRICT else None,
        # Per-arm server environment, `ARM_ENV`, for the arms in this run.
        "arm_env": {a: ARM_ENV[arm_base(a)] for a in arms if arm_base(a) in ARM_ENV},
        "target": TARGET, "target_sha256": sha256(TARGET),
        "draft": DRAFT or None,
        "draft_sha256": sha256(DRAFT) if DRAFT else None,
        "dflash": DFLASH or None,
        "mtp": MTP or None,
        "dflash_sha256": sha256(DFLASH) if DFLASH else None,
        "mtp_sha256": sha256(MTP) if MTP else None,
        "common_args": COMMON_ARGS,
        "flavor": FLAVOR,
        "arms": {a: ARMS[arm_base(a)] for a in arms},
        "hardcap_suffix": HARDCAP_SUFFIX or None,
        "pin_suffix": PIN_SUFFIX or None,
        "pin_cpus": PIN_CPUS or None,
        "pin_alt_cpus": PIN_ALT_CPUS or None,
        "pin_arms": ({a: arm_cpus(a) for a in arms}
                     if (PIN_CPUS or PIN_ALT_CPUS) else {}),
        "threads": int(THREADS) if THREADS else None,
        "hardcap_arms": sorted(a for a in arms if arm_is_hardcap(a)),
        # arms that read both ways under the suffix; each ran as itself
        "ambiguous_arms": AMBIGUOUS_ARMS,
        "repeats": REPEATS, "max_tokens": MAX_TOKENS,
        "temperature": 0.0, "seed": 42, "think": THINK, "think_env": _THINK_RAW, "ignore_eos": IGNORE_EOS,
        "concurrency": CONCURRENCY, "fit": FIT, "ctx": CTX,
        "runner_sha256": runner_sha256(),
        "harness_tree_sha": harness_tree_sha(),
        "prompt_set_sha256": prompt_set_sha256(),
        "expect_commit": EXPECT_COMMIT or None,
        "expect_lib_sha256": EXPECT_LIB or None,
        "order_mode": ORDER_MODE,
        "schedule": SCHEDULE,
        "schedule_position_counts": position_counts(SCHEDULE) if SCHEDULE else {},
        "schedule_is_position_balanced": bool(SCHEDULE) and is_position_balanced(
            position_counts(SCHEDULE)),
        # Three separate facts, because a schedule can have the first and not
        # the second, and run V3 did: every arm visited every position exactly
        # once while every capped arm followed its own uncapped twin.
        "schedule_first_order_carryover_balanced":
            bool(SCHEDULE) and is_carryover_balanced(SCHEDULE, arms),
        "schedule_randomized": ORDER_MODE == "williams",
        "schedule_seed": SCHEDULE_SEED if ORDER_MODE == "williams" else None,
        "schedule_carryover_counts": carryover_counts(SCHEDULE) if SCHEDULE else {},
        "prompt_set": PROMPT_SET_NAME, "n_prompts": len(PROMPTS),
        "prompt_tags": [t for t, _, _ in PROMPTS],
        "fit_target": FIT_TARGET or None,
        "ordering": {
            "latin": "cyclic rotation, validated position-balanced before the run",
            "cyclic": "cyclic rotation; NOT position-balanced and not claimed to be",
            "mirrored": "arm order reversed on odd repeats; balanced only for even repeats",
            "williams": "Williams square, randomised row order: every arm in "
                        "every position exactly once AND every arm preceded by "
                        "every other exactly once within a repeat",
        }[ORDER_MODE],
        "gpu_fields": GPU_FIELDS,
        "nvidia_smi": nvidia_smi(),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "arms"}, indent=2))

    results = []
    for rep in range(REPEATS):
        # Arm position is confounded with time unless it is balanced. Reversing
        # the list on odd repeats - what this called "ABBA" - only balances when
        # the repeat count is even, and with three repeats it runs
        # forward/reverse/forward, leaving the first arm at positions 1, N, 1.
        #
        #   latin     rotate by the repeat index. Each arm occupies `repeats`
        #             distinct positions, advancing uniformly; with repeats == N
        #             it is a full cyclic Latin square. This is the default.
        #   cyclic    the same rotation when repeats != N, where it cannot be
        #             position-balanced. Named separately so the manifest never
        #             claims a balance the schedule does not have.
        #   mirrored  the old forward/reverse alternation, kept for continuity
        #             with runs A-R. Rejected for odd repeats, where it is not
        #             balanced at all.
        order = SCHEDULE[rep]
        print(f"\n=== repeat {rep}  order: {' -> '.join(order)} ===", flush=True)
        for arm in order:
            res = run_arm(arm, rep)
            res["teardown"] = TEARDOWN.get((arm, rep))
            # after stop_server, so the file is complete and closed
            _lp = OUT / str(res.get("server_log") or "")
            res["server_log_sha256"] = sha256(str(_lp)) if _lp.is_file() else None
            results.append(res)
            (OUT / f"{arm}__rep{rep}.json").write_text(
                json.dumps(res, indent=2, ensure_ascii=False) + "\n")

    (OUT / "all_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(f"\n=== wrote {OUT}/ ({len(results)} arm-runs) ===")
    # RUN_COMPLETE.json is the marker every downstream consumer trusts to mean
    # "this directory holds a whole run". It used to be written unconditionally
    # once the arm loop returned, so a run in which an arm crashed - run_arm
    # records the failure and continues - still produced the marker, and the
    # integrity checker read it as an attestation of completeness. Validate
    # first; on failure write RUN_FAILED.json instead, so a partial directory
    # announces itself rather than passing silently.
    # A matrix runs for hours and the model hashes were taken once, at the
    # start. A file swapped in the middle would leave every later arm measuring
    # something else while the manifest still named the original. Hash again at
    # the end and require the same answer.
    after = {"target_sha256": sha256(TARGET),
             "draft_sha256": sha256(DRAFT) if DRAFT else None,
             "dflash_sha256": sha256(DFLASH) if DFLASH else None,
             "mtp_sha256": sha256(MTP) if MTP else None}
    model_moved = [k for k, v in after.items() if manifest.get(k) != v]
    problems = validate_run(OUT, arms, REPEATS, results)
    if model_moved:
        problems.append(
            "a model file changed while the matrix ran: "
            + "; ".join(f"{k} {str(manifest.get(k))[:12]} -> {str(after[k])[:12]}"
                        for k in model_moved))
    stamp = {
        "model_sha256_after": after,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "arms": arms, "repeats": REPEATS, "prompt_set": PROMPT_SET_NAME,
        "n_prompts": len(PROMPTS),
        "expected_arm_runs": len(arms) * REPEATS,
        "observed_arm_runs": len(results),
        "order_mode": ORDER_MODE,
        "schedule_is_position_balanced": manifest["schedule_is_position_balanced"],
    }
    if problems:
        stamp["problems"] = problems
        (OUT / "RUN_FAILED.json").write_text(
            json.dumps(stamp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n=== RUN FAILED: {len(problems)} problem(s) ===", flush=True)
        for x in problems:
            print(f"    - {x}", flush=True)
        sys.exit(1)
    (OUT / "RUN_COMPLETE.json").write_text(
        json.dumps(stamp, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
