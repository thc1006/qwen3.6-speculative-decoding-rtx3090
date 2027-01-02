# Speculative decoding for Qwen3.6-35B-A3B on one RTX 3090

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19776558.svg)](https://doi.org/10.5281/zenodo.19776558)

Measurements of how much speculative decoding changes the decode speed of
`Qwen3.6-35B-A3B-UD-Q4_K_XL` in llama.cpp on a single 24 GB RTX 3090. The
repository holds the request records, the analysis code and a list of the claims
that were corrected.

The figures come from llama.cpp `3737e41370da1830a44c663f9929a0f27591ffa6`,
measured on 2026-08-26 unless a section says otherwise. llama.cpp has changed
since then, so measure your own build before relying on them.

## Results

<a href="../docs/readme/figures/methods.svg">
<picture>
  <source media="(prefers-color-scheme: dark) and (max-width: 600px)" srcset="../docs/readme/figures/methods_narrow_dark.svg">
  <source media="(max-width: 600px)" srcset="../docs/readme/figures/methods_narrow.svg">
  <source media="(prefers-color-scheme: dark)" srcset="../docs/readme/figures/methods_dark.svg">
  <img src="../docs/readme/figures/methods.svg" width="838" alt="Only DFlash and MTP, with short drafts, made Qwen3.6 faster. Decode speed against no speculation in run O2, ten prompts of 25 to 76 tokens, one request at a time with thinking on: DFlash at depths 2 and 4, and MTP at depth 2, were 19 to 26 per cent faster, the n-gram methods level to 19 per cent slower, and a small general model as the drafter about three quarters slower.">
</picture>
</a>

<!-- BEGIN:headline -->
The figure shows run O2: ten prompts of 25 to 76 tokens, thinking on,
one request at a time.
Beyond that setting:

- **Twenty other prompts,** thinking on: DFlash and MTP at depth 2 gave +20.4 % and +21.0 %.
- **Thinking off,** on the ten prompts of the figure: DFlash and MTP at depth 2 gave
  +9.9 % and +11.3 % when replies ended on their own, and DFlash at depth 4
  −1.8 %. Forced to 300 tokens the first two gave +18.4 % and +20.9 %, but
  on six of the ten prompts what forcing added is only emoji and other
  symbols, which are easy to draft ([thinking off](#thinking-off), run W2).
- **Twelve runs of one setting:** DFlash at depth 2 on one day, the figure's run
  among them, gave +17.3 % to +26.7 %, median +24.2 %.
- **Several requests at once:** the gains shrank or turned into losses; at eight
  requests, DFlash at depth 4 cut total throughput by 74.1 %.
- **Deeper drafts:** DFlash at depths 6 and 8, and MTP at depth 8, were slower
  than no speculation ([draft depth](#draft-depth)).

The drafters take GPU memory, and llama.cpp moved more of the target model to
system memory for them, so these figures include that cost
([GPU memory](#gpu-memory)).
<!-- END:headline -->

## GPU memory

<!-- BEGIN:memory -->
With every layer on the GPU, the target model takes 20,799 MiB there.
When llama.cpp's `--fit`, on by default, cannot keep its free-memory margin,
it moves some of the target's expert weights to system memory. The CPU
computes with them, except in a micro-batch of 32 tokens or more, for which
the experts that micro-batch uses are first copied to the GPU. With one
request in flight a generation step is one micro-batch. Every arm here with a
server log and weights in system memory also read part of a prompt in a
micro-batch that long, so each copied experts at least once. With one request
at a time, tokens per second are timed over generation only; the total
throughput of concurrent runs includes the prompts. Every log still reads
`offloaded 41/41 layers to GPU`; the size of the CUDA buffer shows the move.
A drafter takes more memory, so more of the target moved, and some had moved
even without one:

| Setting, run O2 | Target on the GPU | Target in system memory |
|---|---:|---:|
| No speculation, and the n-gram methods | 19,798 MiB | 1,001 MiB |
| DFlash, depth 2 | 18,698 MiB | 2,101 MiB |
| DFlash, depth 4 | 17,736 MiB | 3,063 MiB |
| External draft model | 19,015 MiB | 1,784 MiB |
| MTP, depth 2 | 17,272 MiB | 3,527 MiB |

For DFlash, llama.cpp could not estimate the drafter (its logs say so). The
extra move comes from the target's rollback buffer, which grows with draft
depth and which the estimate counts twice; the drafter loaded into the margin.
n-gram mod drafts up to 64 tokens at once. In 81 of its 162
drafted steps in run O2, the system-memory experts that step used were copied
to the GPU, which no generation step without speculation did: part of its
generation ran on the GPU where the arm without speculation used the CPU.

Where the weights sit changes the text as well as the speed. With one
request at a time each run repeated its own text exactly, but without
speculation run K, with the whole target on the GPU, and run O2 produced
different text on 6 of the 10 prompts. Run K (a 2,048 MiB margin instead of 3,072) also decoded faster
without speculation: 123.3 tokens per second, against 115.7 to
117.3 in the twelve runs at 3,072 MiB below.
<!-- END:memory -->

<!-- BEGIN:placement-caveat -->
So every August DFlash, MTP and external draft figure on this page compares
two different placements, except the external model's concurrency column. No
run here holds the placement fixed for DFlash or MTP. The external model's
loss does not depend on the move: in that column the whole target was on the
GPU in every arm.
[ERRATA A20](../ERRATA.md#a20---fit-kept-a-different-amount-of-the-target-model-in-host-memory-for-different-arms) says which other results this touches.
<!-- END:placement-caveat -->

## One request at a time

Run O2 used ten prompts with thinking on, and every request ran to 300 tokens.
Each setting ran in nine blocks, and each block also had a run without
speculation under the same flags (`--fit on`, context 8192, `--fit-target 3072`).
The change is the geometric mean of the nine within-block ratios, with a 95 % t
interval over those blocks.

<!-- BEGIN:o2-table -->
| Setting | tok/s | Change | 95 % interval | Accepted, server count | Accepted, drafter count |
|---|---:|---:|---:|---:|---:|
| DFlash, depth 2 | 146.2 | +26.3 % | +25.51 to +27.10 % | 72.3 % | 72.3 % |
| MTP, depth 2 | 141.9 | +22.7 % | +22.05 to +23.28 % | 78.4 % | 78.4 % |
| DFlash, depth 4 | 137.9 | +19.2 % | +18.50 to +19.86 % | 55.2 % | 55.2 % |
| No speculation | 115.7 | reference | n/a | n/a | n/a |
| n-gram map | 115.4 | −0.3 % | −0.62 to +0.04 % | 50.0 % | 58.3 % |
| n-gram mod | 103.1 | −10.9 % | −11.38 to −10.51 % | 5.0 % | 6.6 % |
| n-gram cache | 93.7 | −19.0 % | −19.45 to −18.55 % | 5.2 % | 22.2 % |
| External draft, depth 8 | 30.9 | −73.3 % | −73.47 to −73.21 % | 29.5 % | 41.0 % |
| External draft, depth 1 | 29.2 | −74.8 % | −74.92 to −74.69 % | 69.7 % | 100.0 % |
<!-- END:o2-table -->

Decode speed is output tokens over decode time, without prompt processing.
DFlash is [z-lab's drafter](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)
for this model and reads its hidden states. MTP is the model's own
multi-token-prediction head, exported as a drafter. The external draft model is
Qwen3.5-0.8B. Depth is `--spec-draft-n-max`. The request records are in
[run O2](../v4_audit_2026_08_25/data/matrix_O2_latin_20260826_153711/).

<!-- BEGIN:activity -->
A high acceptance rate does not mean a gain. For the external model at depth 1,
the drafter's counter reports every draft token accepted and the server's 69.7 %;
[ERRATA A13](../ERRATA.md#a13-there-are-two-acceptance-counters-they-disagree-and-the-disagreement-is-exactly-the-checkpoint-path)
calls the server count an under-count for this kind of drafter. Either way it cut
decode speed by 74.8 %. The n-gram map drafted 216 tokens for
27,000 output tokens, too few to matter.

The prompts were 25 to 76 tokens long, and every DFlash and MTP reply was
still reasoning when it reached 300 tokens, as were 81 of the 90 replies
without speculation. These are rates on reasoning text.
<!-- END:activity -->

## Draft depth

<!-- BEGIN:depth -->
| Draft depth | DFlash | Target on the GPU | MTP | Target on the GPU |
|---:|---:|---:|---:|---:|
| none | reference | 20,799 MiB | reference | 19,798 MiB |
| 1 | +9.6 % | 20,296 MiB | +16.8 % | 17,736 MiB |
| 2 | +20.8 % | 19,798 MiB | +22.1 % | 17,272 MiB |
| 3 | +21.5 % | 19,334 MiB | not run |  |
| 4 | +21.5 % | 18,698 MiB | left out | 16,344 MiB |
| 6 | −7.2 % | 17,736 MiB | not run |  |
| 8 | −15.1 % | 16,808 MiB | −31.8 % | 14,341 MiB |
<!-- END:depth -->

Change in decode speed against no speculation in the same run, one request at a
time, three repeats: run K for DFlash, run M1 for MTP. The two used different
`--fit-target` margins (2048 and 3072), so compare within a drafter rather than
between them. Past a short depth, longer drafts did worse, and each deeper draft
also left less of the target model on the GPU, so these runs do not show how much
of the loss comes from the longer draft. M1's depth-4 MTP result did not replicate
([ERRATA A14](../ERRATA.md#a14-within-run-repeats-are-not-an-error-bar)), so it is
left out.

## Twelve runs of the same setting

<!-- BEGIN:spread -->
DFlash at depth 2, run twelve times on one day, gave +17.3 % to +26.7 %
over no speculation in the same run
([run by run](../v4_audit_2026_08_25/README.md#what-supports-that-result-and-what-limits-it)).
The twelve runs hold 43 blocks. With DFlash every block produced the same text,
and so did every block without it; DFlash drafted, and had accepted, the same
number of tokens each time, and in all twelve the target had 18,698 MiB
on the GPU (19,798 without DFlash). The rate without speculation stayed
within 1.3 % across runs, while the DFlash gain moved by
9.4 percentage points.
<!-- END:spread -->

The runs used two builds, one with timers added to the source (runs T and T3), and between two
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

Measured as decode speed, DFlash and MTP were already slower than no
speculation at four requests: −9.9 % and −4.7 % over all ten requests, and
−14.7 % and −11.5 % over the first eight, which ran with four in flight
for nearly their whole time. The batch of ten ends with only two running.

At eight requests DFlash and MTP had less of the target model on the GPU than at
four: 16,344 MiB against 18,698 for DFlash, and 15,880 against 17,272
for MTP. Without speculation the target also lost room there, but less:
503 MiB in the DFlash run and 464 in the MTP run. Of DFlash's 624 drafted
steps there, 254 had a micro-batch of 32 tokens or more, and the system-memory
experts that micro-batch used were copied to the GPU; in MTP's steps no
micro-batch with drafted or generated tokens held more than 24. The external
draft model ran with `-ngl 999` and `-c 16384`, which kept all 20,799 MiB on
the GPU at every level.

With several requests in flight no arm wrote the same text in all three
repeats, the arm without speculation included.
<!-- END:concurrency -->

Change in total throughput (output tokens over wall-clock time) against no
speculation in the same run, three repeats each. The columns come from runs with
different memory settings, so compare down a column rather than across. With ten
prompts, the eight-request row rests on one full round of eight and a short round
of two. DFlash at depth 2 was not measured with concurrent requests.

[Run K](../v4_audit_2026_08_25/README.md#batching-destroys-it) reads the DFlash
loss as draft work that is not shared between requests. Its eight-request figure
also carries the memory move above, which that run did not separate
([ERRATA A20](../ERRATA.md#a20---fit-kept-a-different-amount-of-the-target-model-in-host-memory-for-different-arms)).

## Thinking off

With thinking off, replies end on their own at different lengths, and decode
speed depends on length
([ERRATA A17](../ERRATA.md#a17-the-thinking-off-comparisons-are-not-comparisons-of-the-same-amount-of-work)).
So run W2, on 30 and 31 August, ran each setting in two forms: left to stop, and
with the end-of-sequence token ignored so that every reply was 300 tokens. Forcing
a reply past its end is not how the model is used; it makes the settings produce
the same number of tokens. W2's schedule balanced where in a session each setting
ran and which one ran before it, over twelve sessions.

<!-- BEGIN:thinking-off -->
| Setting | Thinking on, run O2 | Off, 300 tokens forced, run W2 | Off, natural stop, run W2 |
|---|---:|---:|---:|
| DFlash, depth 2 | +26.3 % | +18.4 % | +9.9 % |
| MTP, depth 2 | +22.7 % | +20.9 % | +11.3 % |
| DFlash, depth 4 | +19.2 % | +10.4 % | −1.8 % |
| External draft, depth 8 | −73.3 % | −70.4 % | −76.7 % |

Each column is compared with no speculation from its own run. Which of DFlash
and MTP comes first changes between the columns, and MTP kept more of the
target in system memory, 1,426 MiB more than DFlash at depth 2, so these runs
do not rank the two.

The forced column is not the gain on a longer reply. On six of the ten
prompts, what forcing added to the DFlash and MTP replies, and to those
without speculation, is only emoji and other symbols, which are easy to
draft. Over those six, DFlash and MTP at depth 2 gave
+23.3 % and +26.9 % forced, against +6.4 % and +10.9 % left to stop;
over the other four, +11.8 % and +12.8 % against +11.3 % and +11.4 %; three of those four
already ran to 300 tokens without speculation. On the fourth, `code_small`,
forcing added words, and every setting did worse forced than left to stop. DFlash at
depth 4 was behind no speculation over the six left to stop (−10.6 %) and ahead
forced (+14.0 %); over the other four it was ahead both ways
([ERRATA A23](../ERRATA.md#a23-forced-replies-mostly-added-symbols-and-other-errors-found-with-it)).

Run R, on the twenty other prompts with replies left to stop, gave
+8.6 % for DFlash and +13.2 % for MTP.
<!-- END:thinking-off -->

## CPU placement

<!-- BEGIN:placement -->
In September, on the same host (an i9-13900K), moving `llama-server` from the
performance cores to the efficiency cores slowed decoding by 14.42 %
with DFlash at depth 2 (140.3 to 120.1 tok/s) and 14.73 % without (114.7 to 97.8)
(run Y, 12 blocks, same output on both sets of cores).

Run Y used the same 3,072 MiB margin as run O2. Its memory use shows that
neither arm, with DFlash or without, held more of the target on the GPU than in
O2, so the CPU had part of the model to compute. Its server logs are not
published.
<!-- END:placement -->

The [run Y report](../v5_pinning_2026_09_26/README.md) attributes the slowdown to
host work on the processor, and took every layer to be on the card. With part of
the target on the CPU, that work includes the model's own arithmetic
([ERRATA A20](../ERRATA.md#a20---fit-kept-a-different-amount-of-the-target-model-in-host-memory-for-different-arms)). From the ratio of the two core clocks, it is
[between about a half and three fifths](../v4_audit_2026_08_25/PROSPECTIVE_PLAN_Y_CORE_PINNING.md)
of each token's time, which is an inference rather than a measurement. Whether
processor placement explains the spread across the twelve runs is not
established.

## What the audit corrected

The first releases, in April and May 2026, reported 100 % draft acceptance with
slower decoding and blamed the loading of expert weights in this
mixture-of-experts model. The 100 % came from how llama.cpp counted accepted
tokens, and the expert-loading explanation has been withdrawn.
[ERRATA.md](../ERRATA.md) lists this and the other corrections. The audit's own
front page is the [root README](../README.md).

## Limits

- One build, one set of model files and one GPU, and most figures come from ten
  short prompts.
- Speculative runs can produce different text from runs without speculation
  ([ERRATA A11](../ERRATA.md#a11-speculative-decoding-is-not-output-preserving-on-this-build-and-the-engine-is-deterministic-enough-to-prove-it)).
  Where the target's weights sit changes the text too ([ERRATA A20](../ERRATA.md#a20---fit-kept-a-different-amount-of-the-target-model-in-host-memory-for-different-arms)),
  and with several requests at once the text differs between repeats of one setting.
  Equal token counts do not mean equal answers.
- Decode speed leaves out prompt processing and queueing. Only the concurrency
  table uses wall-clock time.
- Several runs, O2 among them, record a hash of the small server launcher but not
  of the library that does the work
  ([ERRATA A15](../ERRATA.md#a15-the-recorded-server_sha256-was-a-launcher-not-the-code-that-ran)),
  and no run records the CUDA runtime library it loaded.
- Server logs are release assets rather than files in this tree, and some runs
  have no server log or GPU trace ([environment](../BENCHMARK_ENV.md)).

## Recompute

No GPU is needed to check the figures.

```sh
git clone https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090
cd qwen3.6-speculative-decoding-rtx3090
python3 analysis/readme_frontpage.py --check   # the tables and figures here
python3 analysis/verify_claims.py               # the audit documents; needs the full history
```

The GPU memory figures and the drafter's counts come from the server logs.
Download the four `raw_logs*.tar.zst` archives from
[release v4.2](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090/releases/tag/v4.2)
and run `python3 analysis/placement_from_logs.py --logs raw_logs*.tar.zst --check`,
which needs `zstd`.

To run the measurements again, start with the
[reproduction steps in the root README](../README.md#reproducing-the-2026-08-26-runs),
which give the commands for building llama.cpp and converting the two drafters.
In every August run that measured them and has a server log, DFlash and MTP had
less of the target on the GPU than the baseline, so compare the target's
`CUDA0 model buffer size` in the two server logs before comparing speeds. Each
run's `manifest.json` records its server flags and model hashes,
[retest_runner.py](../bench/retest_runner.py) is the harness, and
[BENCHMARK_ENV.md](../BENCHMARK_ENV.md) lists the builds.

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
stale on 2026-10-19. In the M2 runs here, MTP's drafts were still accepted with
four and eight requests.

## A later measurement

The [Qwen4 study](https://github.com/thc1006/qwen4-speculative-decoding-rtx3090/blob/512e6de4b589471fc1001ee162503b816ccc59da/docs/phases/n.md)
also ran a Qwen3.6 file on an RTX 3090 in December: unsloth's UD-IQ4_XS with the
MTP layer inside, llama.cpp `4897f0762`, 100 prompts, thinking on, a 420 W power
limit. MTP at depth 2 decoded 1.54 times as fast as no speculation, averaged per
prompt (1.51 pooled over tokens). The file, build, prompts and host settings all
differ from the runs above, so the two sets of numbers are not comparable.

## Citation and licence

Cite the [concept DOI](https://doi.org/10.5281/zenodo.19776558) or
[CITATION.cff](../CITATION.cff) and name the version. The latest archive,
[v4.2-zenodo](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090/releases/tag/v4.2-zenodo),
holds the work up to August; the September and October follow-ups are not in it,
nor are ERRATA A20 to A23, written after it.
Releases up to v3.0 state claims that [ERRATA.md](../ERRATA.md) withdraws.

Code, text and charts are [MIT](../LICENSE). The measurement data listed in
[DATA_LICENSE](../DATA_LICENSE) is CC0.

Hsiu-Chi Tsai ([thc1006](https://github.com/thc1006)). Questions and reports of
replications are welcome in the
[issues](https://github.com/thc1006/qwen3.6-speculative-decoding-rtx3090/issues).
