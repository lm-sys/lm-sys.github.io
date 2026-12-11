---
title: "Qwen3.8-Flash-Next on AMD Instinct™ MI355X: Fast Serving and Optimization with SGLang"
author: "Nikolai Protasov, Christian Gilli, Chang Liu, Amanzhol Salykov, Chun Fang, and Andy Luo — AMD"
date: "December 8, 2026"
previewImg: /images/blog/qwen38-flash-next-mi355x/inferencex_qwen3.8_flash_next.png
type: blog
---

Qwen3.8-Flash-Next is an efficient, open-weight MoE model, previewing the next-generation Qwen4 architecture. It has gained significant attention in the open-source community due to its strong coding and agentic capabilities, ultra-sparse architecture, and innovations such as Gated DeltaNet (GDN) and Qwen Sparse Attention (QSA) for efficient long-context inference. Given these strengths, enabling and optimizing Qwen3.8-Flash-Next inference on AMD Instinct™ GPUs is important. In this blog post, we demonstrate how to optimize its inference performance in SGLang on AMD GPUs. We benchmark inference performance using InferenceX AgentX, which replays realistic multi-turn agentic coding workloads and measures throughput and interactivity across different concurrency levels. Our optimized implementation delivers strong inference performance on AMD Instinct MI355X GPUs across all tested concurrency levels.

This post explores how we serve and optimize Qwen3.8-Flash-Next on AMD Instinct MI355X GPUs using SGLang. We begin with our latest InferenceX AgentX benchmark results, followed by a brief introduction of the model architecture, key kernel optimizations for MI355X, including grid sizing for 256 CUs, kernel fusion, and MFMA-native layouts, and the monokernel for low concurrency. All results can be reproduced using the commands provided in the [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next#hw=mi355x&variant=default&quant=mxfp4&strategy=balanced&nodes=single&pleOffload=auto).

## Performance

We use InferenceX AgentX to evaluate inference performance, as InferenceX is a public benchmarking platform that enables fair comparisons across different hardware architectures using standardized workloads and configurations. AgentX provides realistic multi-turn agentic coding workloads that capture long-context requests, prefix caching, and subagent interactions. Its total throughput per GPU and interactivity metrics allow us to assess serving performance across different concurrency levels, reflecting real-world agentic workloads.

As shown in Figure 1, we ran Qwen3.8-Flash-Next on one MI355X at concurrency 1, 2, 12, 24, 48 and 80 on the SGLang ROCm image lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261202. Each point replays recorded coding-agent sessions from the InferenceX AgentX trace set for 3,600 s. Speculative decoding uses native MTP with 3 draft steps (4 draft tokens), and, as InferenceX AgentX requires, verification uses a synthetic acceptance length of **2.32 tokens per verify step**: the [golden value](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/golden_al_distribution/qwen3.8-flash-next-fp8__mtp__native__default-default.yaml) InferenceX measured for 3 MTP tokens on SPEED-Bench coding prompts. The interactivity numbers, especially at low concurrency, therefore reflect this acceptance length rather than one measured on the AgentX traces. The NVIDIA B200 and B300 points use the same setting, with the golden value for their own draft length. Total throughput per GPU rises from 16.4k to 232.6k tok/s as concurrency grows, while per-user interactivity ranges from ~391 to ~27 tok/s/user. At low concurrency the monokernel drives interactivity; at high concurrency kernel fusion and HiCache keep throughput scaling.

![InferenceX AgentX: token throughput per chip vs. P90 interactivity](/images/blog/qwen38-flash-next-mi355x/inferencex_qwen3.8_flash_next.png)

<p style="text-align: center;"><em>Figure 1: Screenshot of InferenceX AgentX Qwen3.8-Flash-Next performance: total throughput per GPU against interactivity across concurrency 1–80, comparing NVIDIA B200, NVIDIA B300, and AMD MI355X. Screenshot captured on December 7, 2026.</em></p>

At high concurrency (24–80), the workload is dominated by long, largely shared prompts, so prefill speed and cache capacity matter as much as decode speed. Our MI355X run reaches about 125k tokens/s per chip at conc=24 and about 232k at conc=80, matching or exceeding B300 at the same P90 interactivity and staying well above B200. At low concurrency (1–2), decoding is bound by kernel launches, not arithmetic: one decode step took about 14 ms across more than 1,600 small kernels. Our monokernel, a persistent FlyDSL kernel that runs a full MTP verify step in 13 launches, cuts that to about 4 ms. At one agent, MI355X reaches about 391 tokens/s/user of P90 interactivity at about 16.4k tokens/s per chip on a single GPU (TP1). At a similar interactivity (about 370 tokens/s/user), B300 delivers only about 5k tokens/s per chip. The B300 point at this interactivity is served by 4 GPUs (TP4), so its per-chip throughput is divided across four chips, while MI355X serves the same single agent with one. We will give more details about the optimizations in the following sections.

## Qwen3.8-Flash-Next Model Architecture

<img src="/images/blog/qwen38-flash-next-mi355x/architecture.png" alt="Qwen3.8-Flash-Next Model Architecture" style="display:block; margin-left: auto; margin-right: auto; width: 80%;"></img>

<p style="text-align: center;"><em>Figure 2: Qwen3.8-Flash-Next model architecture</em></p>

Figure 2 shows the main building blocks of the model:

- **Gated DeltaNet.** 36 of the 48 layers use Gated DeltaNet, a linear-attention layer with a fixed-size recurrent state per request, so its decode cost does not grow with context.
- **Qwen Sparse Attention.** The other 12 use Qwen Sparse Attention: each query attends to a learned selection of past positions, with 24 query heads sharing 2 KV heads of dimension 256.
- **Hyper-connections.** Instead of one residual stream, the model keeps 4 streams of width 2,560. Before every block a gated mix collapses them into one input. It is small but runs in every layer at every step.
- **Native MTP.** A built-in draft layer proposes tokens for speculative decoding, verified by the target in one forward pass.

### The Checkpoint: MXFP4 Experts with AMD Quark

For AMD Instinct GPUs, we quantized the Qwen3.8-Flash-Next model weights using [AMD Quark](https://github.com/amd/quark), a model optimization toolkit that supports post-training quantization for efficient inference on AMD hardware. The resulting quantized model reduces GPU memory consumption and improves inference efficiency. In our experiments, we serve [amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8).

The quantized checkpoint occupies approximately 116 GB, fitting comfortably on a single AMD Instinct MI355X GPU (288 GB HBM3E) while leaving enough memory for a large KV cache, enabling higher concurrency and more efficient inference serving. The MTP draft model is quantized using the same approach as the target model, allowing its MoE layers to benefit from the same optimized MXFP4 kernels.

## Kernel Optimization

To find where decode and prefill time went on MI355X, we captured Perfetto traces with `rocprofv3`, ranked the kernels by GPU time, and profiled the hottest ones with `rocprof-compute`. The math in these kernels was correct; what made them slow fell into three categories: a kernel shape that left most CUs idle, matrix-core (MFMA) work issued several times over, and a fused kernel that was silently skipped on ROCm. The following sections walk through one representative case of each, showing the problem, the fix, and how both look in rocprof.

### 1. Kernel Shape: QSA Sparse Decode Did Not Fit the GPU

First, we noticed that SGLang used `_sparse_gqa_chunk_prefill`, a Triton
*prefill* kernel, for QSA decode, and that GPU utilization during decode was
low. Looking at the kernel's shape, we found that it filled only a small
fraction of the CUs.

MI355X has **256 CUs**, each with room for 32 waves. The kernel launches one
workgroup of 8 waves per query row and KV head, so each row gets only
2 workgroups. A row is one query token: in plain decode each request
contributes one row, and in an MTP verify step (3 draft steps, 4 draft tokens,
as in the InferenceX runs) each request contributes 4, so concurrency c gives
4c rows. In this section, *batch* means the number of query rows. Table 1
shows what this means at 8 and 16 rows:

| Rows (batch) | Workgroups | CUs with work | Waves launched (of 8,192 slots) | CU Utilization | Kernel time |
|---|---:|---:|---:|---:|---:|
| 8 | 16 | **16 of 256** (6%) | 128 | **5.4%** | 69.5 µs |
| 16 | 32 | **32 of 256** (13%) | 256 | **10.8%** | 69.7 µs |

<p style="text-align: center;"><em>Table 1: Workgroups, busy CUs and CU Utilization of <code>_sparse_gqa_chunk_prefill</code> at 8 and 16 query rows (for example, MTP verify at concurrency 2 and 4)</em></p>

At 8 rows, 240 of the 256 CUs sit idle for the entire 70 µs; at 16 rows,
224 do. Each CU that does have work holds a single workgroup, filling 8 of its
32 wave slots. Doubling the rows doubles the number of busy CUs but leaves the
kernel time unchanged, because each workgroup still walks through all of its
positions alone.

#### A Prefill Kernel on a Decode-Sized Problem

At decode, each row is a single query token: 24 query heads (12 per KV head,
GQA) attend to the 2,051 selected positions of their KV head. The kernel
therefore has three dimensions: **rows** (1–128), **KV heads** (2) and
**positions** (2,051). `_sparse_gqa_chunk_prefill` runs here with a query
length of 1 and puts only the first two dimensions in the grid, which gives the
launch configuration in Table 2:

| Level | Before (Triton) |
|---|---|
| Grid | rows × KV heads = **16 workgroups** |
| Workgroup | **8 waves** |
| Tile | **16 rows × 32 tokens** (12 GQA heads padded to 16) |
| Loop | **65 steps** of 32 positions per workgroup |

<p style="text-align: center;"><em>Table 2: Launch configuration of the Triton kernel at batch 8</em></p>

This leads to three problems:

1. **The grid follows the problem, not the GPU.** With only 2 KV heads,
   batch 1 launches just 2 workgroups, and the kernel fills all 256 CUs only
   at batch 128.
2. **The largest dimension is a loop.** Each workgroup walks through all
   2,051 positions.
3. **The same calculations run many times.** A 16-row tile is a single MFMA
   tile, so the 8 waves of a workgroup cannot split it: **all 8 compute the
   same scores**. For every 32 positions, the workgroup issues 144 MFMAs where
   32 are needed — 4.5× too many (the same mistake we will see in the HC
   kernel).

#### Splitting the Positions Across the GPU

The FlyDSL kernel ([ROCm/aiter#6670](https://github.com/ROCm/aiter/pull/6670), used for QSA decode on gfx950 since
[sgl-project/sglang#45196](https://github.com/sgl-project/sglang/pull/45196)) splits each row's positions into `num_splits` pieces
(computed from the number of CUs) and assigns one workgroup to each piece.
Every workgroup writes a partial result (`O`, max `m`, sum `l`), and a small
reduce kernel merges the partials the same way online softmax does. Table 3
shows the new launch configuration at batch 8, and Figure 3 compares how the
positions of one row and KV head are distributed before and after.

| Level | After (FlyDSL), batch 8 |
|---|---|
| Grid | rows × KV heads × `num_splits` = 8 × 2 × 11 = **176 workgroups** |
| Workgroup | **4 waves** |
| Tile | per wave **16 tokens × 16 heads**, one 16 × 16 × 32 MFMA tile |
| Loop | 192 positions per split = **3 rounds** of 4 waves × 16 tokens |

<p style="text-align: center;"><em>Table 3: Launch configuration of the FlyDSL split-KV kernel at batch 8</em></p>

![QSA decode work split at batch 8, before and after split-KV](/images/blog/qwen38-flash-next-mi355x/shape_qsa_split_kv.svg)

<p style="text-align: center;"><em>Figure 3: Work split of one row and KV head, and the resulting CU occupancy at batch 8, before (Triton) and after (FlyDSL split-KV)</em></p>

![QSA attention kernel CU utilization vs batch](/images/blog/qwen38-flash-next-mi355x/shape_qsa_batch.png)

<p style="text-align: center;"><em>Figure 4: CU Utilization of the QSA attention kernel across batch sizes, before and after split-KV (rocprof-compute)</em></p>

As Figure 4 shows, with split-KV CU utilization no longer tracks the batch
size alone. Before
the change, it follows the workgroup count and reaches the full GPU only at
batch 128; after it, utilization is 46% at batch 8 and above 70% from batch 32
onward. At batch 1 it stays at 8%, because the 128-position minimum per split
caps the grid at 34 workgroups.

![QSA decode kernel trace at batch 16, before and after](/images/blog/qwen38-flash-next-mi355x/shape_qsa_trace.png)

<p style="text-align: center;"><em>Figure 5: Kernel trace of one QSA decode call at batch 16, before and after (rocprofv3)</em></p>

The kernel trace at batch 16 (Figure 5) shows the cost of the extra reduce
kernel: only
3.5 µs. The attention kernel itself drops from 69.1 µs in this trace (69.7 µs in Table 1,
measured separately) to 22.3 µs, so attention
plus reduce (25.9 µs) is still **2.7× faster than the old attention kernel on
its own**. The whole call goes from 4 kernels and 103 µs to 2 kernels and
26 µs (**4.0×**).

The other three old kernels disappear because the new kernel does their work
itself. `_sparse_gqa_chunk_prefill` is a varlen prefill kernel: it expects the
keys and values of each row to be packed back to back in a single buffer, with
one offset per row. Three kernels built that buffer:

- **Metadata helpers** (`_fa2_valid_counts`, `_fa2_prefix_sum`, 9 µs) count
  the valid selected positions in each row (0 ≤ position < sequence length)
  and turn the counts into row offsets in the packed buffer.
- **KV gather** (`_compact_kv`, 24.8 µs) looks up the KV cache slot of each
  selected position in `req_to_token` and copies those K/V rows into the
  packed buffer. At batch 16, that means writing 67 MB to HBM just so the
  attention kernel can read it back.

The FlyDSL kernel instead reads the top-k positions of its row directly, skips
the invalid ones, looks up each slot in `req_to_token`, and loads K/V straight
from the cache pool. It needs no counts, no offsets and no copy.

In a decode profile with MTP (8 requests at 32k context, 40 decode steps), QSA
attention fell from 9.4% to 2.8% of decode GPU time. End to end (InferenceX
AgentX, MI355X TP1, concurrency 16, 1 hour, MTP with a simulated acceptance
length of 2.32 in both arms, one run per arm against `main` at `e5739babc1`),
interactivity p50 improved by **12.6%** (127.4 → 143.5 tok/s/user), ITL p50
fell by **11.2%** (7.85 → 6.97 ms), and throughput rose by 3.3%
(78,957 → 81,530 tok/s/GPU).
The broader lesson is to compute the grid from the CU count rather than from
the problem, move part of the long loop into the grid, and check Grid Size and
CU Utilization at the batch sizes you actually serve, not just the largest
one.

### 2. HC Mix: Reducing MFMA Instruction Count by 4.4×

The HC site was the next hotspot at decode. At batch 1,
`_hc_mix_persistent_kernel` alone accounted for 32 of the site's 43.5 µs, and
its instruction counts in rocprof-compute gave the problem away:
**57,600 MFMAs where the math needs only 12,800**.

#### Where the Extra MFMAs Come From

The HC site mixes four residual streams (10,240 values per row) with two
GEMVs: a **down** projection to 320 values and an **up** projection back to
10,240. At batch 1, the single row is padded to a 16-row MFMA tile. The Triton
kernel runs both GEMVs with the same **8 waves** per workgroup.

Triton splits the output of a `tl.dot` between waves in whole 16 × 16 tiles
and does not split k between them. That works for the up GEMV, but not for the
down GEMV:

```
up GEMV    16 rows × 128 outputs per step = 8 MFMA tiles → 8 waves, one tile each     ✓
down GEMV  16 rows × 32 outputs per tile  = 2 MFMA tiles → all 8 waves compute both   8 copies ✗
```

One MFMA instruction computes a 16 × 16 output tile over 32 values of k, so
the number of MFMAs each GEMV needs is (output tiles) × (k / 32):

```
down GEMV  320 outputs    = 20 tiles  × 10,240 / 32 = 320 k-steps → 6,400 MFMAs needed
up GEMV    10,240 outputs = 640 tiles ×    320 / 32 =  10 k-steps → 6,400 MFMAs needed
                                                                   12,800 in total
```

The up GEMV issues exactly the 6,400 it needs, one tile per wave. The down
GEMV issues its 6,400 once per wave, 8 times over: 51,200. Together, that is
**57,600 MFMAs instead of 12,800 — 4.5× too many**, the same mistake as in the
QSA kernel. The matrix cores have time to spare, since a batch-1 GEMV is
memory-bound, but a wave that is busy computing a copy is not loading the next
weights: the kernel reads its weights at only 0.43 TB/s on a GPU with 8 TB/s
of bandwidth.

#### One Wave per Tile

The FlyDSL path gives the down GEMV its own kernel and moves k into the grid.
AITER's `hc_mix` ([ROCm/aiter#5993](https://github.com/ROCm/aiter/pull/5993), wired into SGLang by
[sgl-project/sglang#41880](https://github.com/sgl-project/sglang/pull/41880)) introduced this split; the fused HC kernels of
[sgl-project/sglang#48648](https://github.com/sgl-project/sglang/pull/48648), profiled here, build on it and also fold
the per-branch RMSNorm and the combine's inject GEMV into the mix. At batch 1,
the down kernel launches **704 single-wave workgroups**: 21 output tiles
(20 for the down GEMV, 1 for the inject GEMV's 4 outputs padded to 16) plus
one column that computes the per-branch sums of squares for the RMSNorm,
each × 32 splits of k. When the previous combine has already produced those
sums, that column is skipped and the grid is 21 × 32 = 672. Each wave
computes its own tile over its own slice of k, and a small reduce kernel sums
the 32 partial results. The up GEMV also gets its own kernel: 640 waves, each
owning one 16-column tile. Figure 6 contrasts the two ways of assigning the
down-GEMV work to waves.

![HC down GEMV, before and after](/images/blog/qwen38-flash-next-mi355x/mma_hc_waves.svg)

<p style="text-align: center;"><em>Figure 6: Assignment of down-GEMV tiles to waves, before (8 waves share one tile) and after (one wave per tile and k slice)</em></p>

![HC MFMA count before and after (rocprof-compute)](/images/blog/qwen38-flash-next-mi355x/mma_hc_mfma.png)

<p style="text-align: center;"><em>Figure 7: Total wavefronts and MFMA instructions of the HC mix kernels at batch 1, before and after (rocprof-compute)</em></p>

rocprof-compute confirms that the copies are gone (Figure 7). The down GEMV
now issues
6,720 MFMAs: the 6,400 it needs plus 320 for the inject GEMV, which moved into
this kernel as one extra output tile; the sums-of-squares workgroups issue
none. The up GEMV issues 6,400. In total, that is
**13,120 instead of 57,600**. The weights now arrive at 1.6–1.8 TB/s, and the
site drops from 43.5 to **16.0 µs** at batch 1 (2.7×), even with the extra
reduce kernel.

A useful rule of thumb follows from this case: a matrix product can keep only
as many waves busy as it has 16 × 16 output tiles, so size the waves for each
product and split k across workgroups when there is only one tile. In rocprof,
an MFMA count that is a multiple of the expected one means the waves are
computing copies. End to end ([sgl-project/sglang#48648](https://github.com/sgl-project/sglang/pull/48648) with `SGLANG_ROCM_OPT_QWEN4_FUSED_HC=1`,
InferenceX AgentX, MI355X TP1, concurrency 24, 1 hour, simulated acceptance
length 2.32, one run compared with the average of two runs on `main` at
`3fa242f27c`), P90 interactivity
improved by **15.0%** (53.9 → 62.0 tok/s/user), throughput by **5.6%**
(108,512 → 114,575 tok/s/GPU), and ITL p90 fell by 13.0% (18.56 → 16.14 ms).

### 3. Dispatch: A dtype Check Switched Off the Fused QSA Indexer

The last case is not a slow kernel but a missing one. In the decode trace,
every QSA layer launched dozens of tiny PyTorch kernels before the indexer's
top-k: elementwise ops, gathers, RoPE, concatenations and index stores. SGLang
has two fused kernels for this step, and on CUDA they run; on ROCm, they never
did. At batch 8, the indexer prep of a single QSA layer ran **44 kernels and
took 125 µs** of GPU time, and 38 of those kernels ran on only 1 or
2 workgroups.

#### Why the Fused Path Was Skipped

Before the indexer scores the compressed keys, it prepares its inputs for every
decode row:

- **q prep:** RMSNorm and MRoPE on the index query, plus a store of the
  token's key and RoPE positions into a ring of 4 pending tokens.
- **k compress:** once the ring holds 4 tokens, their mean goes through
  RMSNorm and MRoPE and is stored in the compressed key cache.

The fused kernels read the RoPE cos/sin table as `const float*`, so
`_use_fused_prep()` enables them only when `cos_sin_cache` is fp32. On CUDA it
is. On HIP, however, three code paths in the rotary embedding converted it to
bf16:

1. **The init guard** kept fp32 only on CUDA and XPU, so on HIP the cache was
   created in bf16.
2. **`_match_cos_sin_cache_dtype`** (in `base.py` and `mrope.py`) converted it
   to the query dtype on the first forward pass.
3. **`fallback_rotary_embedding`** converted it to the query dtype as well.

As a result, the check returned False and the indexer fell back to its eager
PyTorch path. Because the results stayed correct, nothing failed and nothing
was logged; only the kernel trace revealed it.

#### Keeping the Cache in fp32

The fix ([sgl-project/sglang#41282](https://github.com/sgl-project/sglang/pull/41282)) makes HIP behave the way CUDA already did: the init guard keeps fp32,
and the two later conversions only move the cache to the right device without
changing its dtype. The cache is a read-only table of 256K positions ×
64 values, so in fp32 it takes 64 MB, only 32 MB more than in bf16. Figure 8 summarizes
how the cache dtype decides between the two paths before and after the fix.

![QSA indexer prep, before and after the fix](/images/blog/qwen38-flash-next-mi355x/dispatch_qsa_indexer.svg)

<p style="text-align: center;"><em>Figure 8: How the dtype of <code>cos_sin_cache</code> selects the eager or the fused indexer path, before and after the fix</em></p>

![QSA indexer prep kernel trace at batch 8, before and after](/images/blog/qwen38-flash-next-mi355x/dispatch_qsa_indexer_trace.png)

<p style="text-align: center;"><em>Figure 9: Kernel trace of the QSA indexer prep for one layer at batch 8, before and after the fix (rocprofv3)</em></p>

With the fused path back, the kernel trace (Figure 9) shows the indexer prep
of one layer dropping from 45 kernels
and 131 µs to 3 kernels and 16.6 µs (**7.9×**). The q/k projection GEMM
(5.8 µs) is identical in both cases; the 44 eager kernels (125 µs) collapse
into 2 fused ones (10.7 µs):

- **q prep** (`qsa_index_q_prep_kernel`, 5.8 µs) replaces the eager q path:
  RMSNorm, the cos/sin lookup, RoPE, a concatenation of the rotated and
  unrotated halves, and the index stores into the ring.
- **k compress** (`qsa_index_k_compress_kernel`, 4.9 µs) replaces the eager
  compress path: a gather of each group's 4 keys, their mean, RMSNorm, the
  same RoPE chain, and the store into the compressed cache.

None of the eager kernels does much work: most take 2–5 µs on 1 or
2 workgroups, which is mostly launch and ramp-up overhead. Across 12 QSA
layers, that adds up to about 1.4 ms of GPU time per decode step at batch 8
(12 × 115 µs); measured in the server, the fallback cost about 2.3 ms per
decode step, roughly 20% of the step.

For such a small change, the end-to-end effect was large. On InferenceX
AgentX (MI355X TP1, concurrency 8, 1 hour), p50 interactivity improved by
**28%** (91.2 → 117.1 tok/s) and p90 by **75%** (45.3 → 79.4 tok/s), ITL p50
fell by **23%** (11.0 → 8.5 ms), TTFT p50 fell by 28% (1,020 → 739 ms), and
throughput rose by 8.5% (31,611 → 34,291 tok/s/GPU). The lesson here is less
about kernel design than about verification: a fast path behind a runtime
check can switch itself off without an error, leaving the output correct but
slow. If a layer launches far more kernels on one platform than on another,
look for a fallback — in the kernel trace, count the kernels per layer and
watch for runs of tiny kernels on one or two workgroups.

## Improving Interactivity at Low Concurrency with Monokernels

When we first benchmarked this model we quickly realized that optimizing the low concurrency region (i.e., ≤ 8) was going to be a challenge.
To understand why let's take a look at some traces:

![Traces before monokernel](/images/blog/qwen38-flash-next-mi355x/before_mono.png)

<p style="text-align: center;"><em>Figure 10: Kernel trace of a full decode step at concurrency 1 without the monokernel</em></p>

Figure 10 shows the full trace of a single decode step at concurrency 1. As you can see, it takes roughly 14 ms and over **1,600 individual kernel launches**.
Now, launching a lot of kernels is not necessarily a problem as HIP graphs can get rid of kernel launch overheads but in this case it actually is. The issue is that these kernels are all very small so the GPU is not doing useful work but rather spending most of the time moving data from and to HBM memory.

In this scenario, the most practical optimization strategy is simply trying to reduce the HBM traffic as much as possible, which means fusing multiple operations together.

In order to achieve the best possible performance at low concurrency, we decided to fuse as many kernels as possible into a single (mono) kernel.
As we saw in Figure 2, the basic building block for Qwen3.8-Flash-Next is 3× GDN layers followed by a QSA layer, repeated 12 times for a total of 48 hidden layers. We implemented a specialized FlyDSL kernel that replaces this basic building block with a **single kernel launch**.

![Traces with monokernel](/images/blog/qwen38-flash-next-mi355x/after_mono.png)

<p style="text-align: center;"><em>Figure 11: Kernel trace of a full decode step at concurrency 1 with the new FlyDSL monokernel</em></p>

Figure 11 shows a full decode step with the monokernel on. With this, we got rid of over 1,600 kernel launches and replaced them with just **13** and went from almost **14 ms to 4 ms**, that's over **3× improvement** in decode speed.

For more details, the monokernel source code is available on [GitHub](https://github.com/sgl-project/sgl-amd-mono/tree/main/sgl_amd_mono/qwen38_flash_next).

## Conclusion

In this blog post, we present the inference performance of Qwen3.8-Flash-Next on a single AMD Instinct MI355X GPU, achieving approximately 232K tokens/s per GPU at concurrency 80 and a P90 interactivity of 391 tokens/s per user at concurrency 1, measured using InferenceX AgentX.

We then introduce the model architecture and highlight key SGLang kernel optimizations: QSA and hyper-connection kernels for high concurrency, and a persistent FlyDSL monokernel for low concurrency. Together, these hardware-aware optimizations deliver strong inference performance across the tested concurrency range.

## Acknowledgements

We thank the Qwen team, the SGLang community, and the AMD SGLang, AITER, FlyDSL, Quark, ROCm and InferenceX contributors whose work this post builds on. In particular, we thank Fan Wu, Giovanni Guasti, Chun-Hung Yeh, Thomas Wang, Kanglin Wang, Bingxu Chen, Yi-Chih Cheng, Emmanuel Hung, Wun-guo Huang, Lingpeng Jin, Soga Lin, and Hai Xiao from AMD. Special thanks to BBuf (Xiaoyu Zhang), Kevin Mi, and Zijie Xia from the SGLang team.

## Test Configuration and Disclaimer

**Software stack:** `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261202`, a dated nightly built from SGLang `main` at `00112d6981` (AITER `581579ab`, sgl-amd-mono `48b650ef`), used as-is without extra patches. This is the image used by the SGLang cookbook recipe linked above. **Numbers in Performance** were measured on one GPU of an 8x AMD Instinct MI355X node in December 2026 with this image, through the InferenceX AgentX agentic-coding harness (AIPerf replay of recorded coding-agent traces, 3,600 s per point, InferenceX run [47581187386](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47581187386)). Per-PR numbers quoted in the optimization sections come from each pull request's own benchmarks, on the base and image given there. Speculative-decoding throughput uses InferenceX's committed synthetic acceptance length; accuracy uses lm-eval with real verification. Results on other hardware, software versions, settings or workloads will differ; these figures are for illustration and are not a performance guarantee.

#### Article by

Authors: Nikolai Protasov, Christian Gilli, Chang Liu, Amanzhol Salykov, Chun Fang, and Andy Luo — AMD.
