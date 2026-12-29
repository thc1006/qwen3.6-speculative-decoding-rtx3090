# Speculative decoding for Qwen3.6-35B-A3B on one RTX 3090

[![DOI](https://zenodo.org/badge/1216484498.svg)](https://doi.org/10.5281/zenodo.19776558)

Measurements of how much speculative decoding changes the decode speed of
`Qwen3.6-35B-A3B-UD-Q4_K_XL` in llama.cpp on a single 24 GB RTX 3090. The
repository holds the record of every request, the analysis code and a list of
the claims that were corrected.

The figures come from llama.cpp `3737e41370da1830a44c663f9929a0f27591ffa6`,
measured on 2026-08-26 unless a section says otherwise. llama.cpp has changed
since then, so measure your own build before relying on them.

## Results

<!-- BEGIN:headline -->
With one request at a time and thinking on, a drafter made for this model made
decoding faster, and a small general model used as the drafter made it much slower:

- **DFlash, draft depth 2: +26.3 %** tokens per second over no speculation.
  Run twelve times on one day, the same setting ranged from +17.3 % to +26.7 %.
- **MTP, draft depth 2: +22.7 %.**
- **Qwen3.5-0.8B as the draft model, depth 1: −74.8 %.**

With several requests at once the gains shrink or turn into losses: at eight
requests DFlash at depth 4 was −74.1 % and MTP at depth 2 was −7.6 %.
<!-- END:headline -->

## One request at a time

Run O2 used ten prompts with thinking on, and every request ran to 300 tokens.
Each setting ran in nine blocks, and each block also had a run without
speculation under the same memory settings (`--fit on`, context 8192,
`--fit-target 3072`). The change is the geometric mean of the nine within-block
ratios, with a 95 % t interval over those blocks.

<a href="../docs/readme/figures/methods.svg">
<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="../docs/readme/figures/methods_narrow_dark.svg">
  <source media="(max-width: 600px)" srcset="../docs/readme/figures/methods_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../docs/readme/figures/methods_dark.svg">
  <img src="../docs/readme/figures/methods.svg" width="838" alt="Change in decode speed in run O2. DFlash and MTP at short draft depth are faster than no speculation, the n-gram methods are level or slower, and the external draft model is about three quarters slower.">
</picture>
</a>

<!-- BEGIN:o2-table -->
| Setting | tok/s | Change | 95 % interval | Draft tokens per output token | Accepted |
|---|---:|---:|---:|---:|---:|
| DFlash, depth 2 | 146.2 | +26.3 % | +25.51 to +27.10 % | 0.814 | 72.3 % |
| MTP, depth 2 | 141.9 | +22.7 % | +22.05 to +23.28 % | 0.775 | 78.4 % |
| DFlash, depth 4 | 137.9 | +19.2 % | +18.50 to +19.86 % | 1.240 | 55.2 % |
| No speculation | 115.7 | reference | n/a | 0.000 | n/a |
| n-gram map | 115.4 | −0.3 % | −0.62 to +0.04 % | 0.008 | 50.0 % |
| n-gram mod | 103.1 | −10.9 % | −11.38 to −10.51 % | 0.192 | 5.0 % |
| n-gram cache | 93.7 | −19.0 % | −19.45 to −18.55 % | 0.174 | 5.2 % |
| External draft, depth 8 | 30.9 | −73.3 % | −73.47 to −73.21 % | 1.856 | 29.5 % |
| External draft, depth 1 | 29.2 | −74.8 % | −74.92 to −74.69 % | 0.497 | 69.7 % |
<!-- END:o2-table -->

Decode speed is output tokens over decode time, without prompt processing.
DFlash is a drafter trained for this model that reads its hidden states. MTP is
the model's own multi-token-prediction head, exported as a drafter. The external
draft is Qwen3.5-0.8B. Depth is `--spec-draft-n-max`. The request records are in
[run O2](../v4_audit_2026_08_25/data/matrix_O2_latin_20260826_153711/).

<!-- BEGIN:activity -->
A high acceptance rate does not mean a gain. The external model at depth 1 had
69.7 % of its draft tokens accepted and was still −74.8 %. The n-gram map's
50.0 % comes from 216 draft tokens for 27,000 output tokens, too few to matter.
<!-- END:activity -->

## Twelve runs of the same setting

<a href="../docs/readme/figures/invocations.svg">
<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="../docs/readme/figures/invocations_narrow_dark.svg">
  <source media="(max-width: 600px)" srcset="../docs/readme/figures/invocations_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../docs/readme/figures/invocations_dark.svg">
  <img src="../docs/readme/figures/invocations.svg" width="838" alt="DFlash at depth 2 in twelve runs on the same day, each against its own run without speculation. The gains spread from about 17 to about 27 per cent.">
</picture>
</a>

<!-- BEGIN:spread -->
The twelve runs hold 43 blocks. Every block produced the same text with DFlash,
and the same text without it, and DFlash had the same number of tokens drafted and
accepted each time. The no-speculation rate varied by 0.42 % across runs
(coefficient of variation); the DFlash gain moved by 9.4 percentage points.
<!-- END:spread -->

The runs used two builds, one with timers added to the source, and between two
and nine settings each, so read the range as what was observed rather than as a
confidence interval. No cause for the spread was found
([ERRATA A16](../ERRATA.md#a16-two-runs-identical-in-every-recorded-respect-and-byte-identical-in-output-differ-by-34--on-one-arm)),
and an interval from one run, like those in the table above, does not cover it.

## Several requests at once

<!-- BEGIN:concurrency -->
| Requests in flight | External draft, depth 8 | DFlash, depth 4 | MTP, depth 2 |
|---:|---:|---:|---:|
| 1 | −72.1 % | +17.3 % | +18.6 % |
| 4 | −82.5 % | +0.4 % | +3.4 % |
| 8 | −84.4 % | −74.1 % | −7.6 % |
<!-- END:concurrency -->

Change in total throughput (output tokens over wall-clock time) against the run
without speculation in the same run, three repeats each. The columns come from
runs with different memory settings, so compare down a column rather than across.
With ten prompts, the eight-request row rests on one full round of eight and a
short round of two. DFlash at depth 2 was not measured with concurrent requests.

For DFlash, [run K](../v4_audit_2026_08_25/README.md#batching-destroys-it) found
acceptance almost unchanged at four and eight requests. It reads the loss as
draft work that is not shared between requests, so its cost grows with their
number while the target model's cost per token falls.

## Thinking off

With thinking off, settings that stop on their own write replies of different
lengths, and decode speed depends on length, so their rates are not comparable
([ERRATA A17](../ERRATA.md#a17-the-thinking-off-comparisons-are-not-comparisons-of-the-same-amount-of-work)).
Run W2 made every request produce 300 tokens by ignoring the end-of-sequence
token. Its schedule balanced where each setting ran and which one ran before it,
over twelve sessions.

<!-- BEGIN:thinking-off -->
| Setting | Thinking on, run O2 | Thinking off, run W2 |
|---|---:|---:|
| DFlash, depth 2 | +26.3 % | +18.4 % |
| MTP, depth 2 | +22.7 % | +20.9 % |
| DFlash, depth 4 | +19.2 % | +10.4 % |
| External draft, depth 8 | −73.3 % | −70.4 % |
<!-- END:thinking-off -->

Each column is against its own run without speculation. In W2, MTP came out ahead
of DFlash at depth 2; in O2 the order was the other way round.

## CPU placement

<!-- BEGIN:placement -->
On the i9-13900K host, moving `llama-server` from the performance cores to the
efficiency cores slowed decoding by 14.42 % with DFlash and 14.73 % without
(run Y, 12 blocks, same output in both placements).
<!-- END:placement -->

<a href="../docs/readme/figures/placement.svg">
<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="../docs/readme/figures/placement_narrow_dark.svg">
  <source media="(max-width: 600px)" srcset="../docs/readme/figures/placement_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../docs/readme/figures/placement_dark.svg">
  <img src="../docs/readme/figures/placement.svg" width="838" alt="Decode speed with the server on performance cores and on efficiency cores. Both DFlash and no speculation are about 15 per cent slower on efficiency cores.">
</picture>
</a>

The GPU waited for the difference: the
[run Y report](../v5_pinning_2026_09_26/README.md) puts about half of each
token's time on the host processor. Placement does not explain the spread across
the twelve runs.

## What the audit corrected

The first releases, in April and May 2026, reported 100 % draft acceptance with
slower decoding and blamed expert loading in the mixture-of-experts model. The
100 % came from how llama.cpp counted accepted tokens, and that explanation has
been withdrawn. The other corrections, among them a draft model whose vocabulary
did not match and requests that ended inside the reasoning text, are in
[ERRATA.md](../ERRATA.md). The front page as audited is the
[root README](../README.md).

## Limits

- One build, one set of model files, one GPU, ten prompts.
- Speculative runs can produce different text from runs without speculation
  ([ERRATA A11](../ERRATA.md#a11-speculative-decoding-is-not-output-preserving-on-this-build-and-the-engine-is-deterministic-enough-to-prove-it)).
  Equal token counts do not mean equal answers.
- Decode speed leaves out prompt processing and queueing. Only the concurrency
  table uses wall-clock time.
- Some runs have no GPU telemetry or server log, and the CUDA runtime library
  each run loaded was not recorded ([environment](../BENCHMARK_ENV.md)).

## Recompute

No GPU is needed to check the figures.

```sh
git clone https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090
cd qwen3.6-speculative-decoding-rtx3090
python3 analysis/readme_frontpage.py --check   # this page, from the request records
python3 analysis/verify_claims.py               # the audit documents; needs the full history
```

To run the measurements again, start from the
[reproduction steps](../README.md#reproducing-the-2026-08-26-runs), the
[environment record](../BENCHMARK_ENV.md) and
[the harness](../bench/retest_runner.py).

## Where things are

| Topic | File |
|---|---|
| Audit report and every run | [v4_audit_2026_08_25](../v4_audit_2026_08_25/README.md) |
| Every corrected claim | [ERRATA.md](../ERRATA.md) |
| CPU placement, September | [v5_pinning_2026_09_26](../v5_pinning_2026_09_26/README.md) |
| VRAM bandwidth against temperature on a second RTX 3090, October | [v6_pilot_layer_a_2026_10_02](../v6_pilot_layer_a_2026_10_02/README.md) |
| Builds, model hashes, memory settings | [BENCHMARK_ENV.md](../BENCHMARK_ENV.md) |
| Open questions | [RETEST_TODO.md](../RETEST_TODO.md) |

## Upstream, checked 2026-12-30

MTP ([#22673](https://github.com/ggml-org/llama.cpp/pull/22673)) and DFlash
([#22105](https://github.com/ggml-org/llama.cpp/pull/22105)) were merged before
the build measured here. Still open and touching the same paths: recurrent-state
rollback with several requests
([#25004](https://github.com/ggml-org/llama.cpp/pull/25004)), output row ordering
([#27705](https://github.com/ggml-org/llama.cpp/pull/27705)), context checkpoints
on hybrid models ([#24055](https://github.com/ggml-org/llama.cpp/issues/24055))
and draft context batch size
([#27569](https://github.com/ggml-org/llama.cpp/pull/27569)). A report of MTP
acceptance falling to zero with several slots
([#27572](https://github.com/ggml-org/llama.cpp/issues/27572)) was closed as
stale on 2026-10-19. In runs M2 here, MTP's drafts were still accepted with four
and eight requests.

## A later measurement

The [Qwen4 study](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/512e6de4b589471fc1001ee162503b816ccc59da/docs/phases/n.md)
also ran a Qwen3.6 file on an RTX 3090 in December: unsloth's UD-IQ4_XS with the
MTP layer inside, llama.cpp `4897f0762`, 100 prompts, thinking on, a 420 W power
limit. MTP at depth 2 decoded 1.54 times as fast as no speculation, averaged per
prompt (1.51 pooled over tokens). The file, build, prompts and host settings all
differ, so do not set these beside the figures above.

## Citation and licence

Cite the [concept DOI](https://doi.org/10.5281/zenodo.19776558) or
[CITATION.cff](../CITATION.cff) and name the version. The latest archive,
[v4.2-zenodo](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090/releases/tag/v4.2-zenodo),
holds the work up to August; the September and October follow-ups are not in it.
Releases up to v3.0 state claims that [ERRATA.md](../ERRATA.md) withdraws.

Code, text and charts are [MIT](../LICENSE). The measurement data listed in
[DATA_LICENSE](../DATA_LICENSE) is CC0.

Hsiu-Chi Tsai ([thc1006](https://github.com/thc1006)). Questions and reports of
replications are welcome in the
[issues](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090/issues).
