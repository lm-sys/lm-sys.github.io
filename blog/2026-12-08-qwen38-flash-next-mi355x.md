---
title: "Qwen3.8-Flash-Next on AMD Instinct™ MI355X: Fast Serving and Optimization with SGLang"
author: "Nikolai Protasov, Christian Gilli, Chang Liu, Amanzhol Salykov, Chun Fang, and Andy Luo — AMD"
date: "December 8, 2026"
previewImg: /images/blog/qwen38-flash-next-mi355x/inferencex_qwen3.8_flash_next.png
type: blog
---

On a single AMD Instinct™ MI355X GPU, we served Qwen3.8-Flash-Next with SGLang at a total throughput of **232,600 tokens/s** across 80 concurrent coding agents. With one agent, P90 interactivity reached **391 tokens/s per user**. We measured both on InferenceX AgentX, which replays multi-turn coding sessions.

Qwen3.8-Flash-Next is an open-weight mixture-of-experts (MoE) model that previews the Qwen4 architecture. It combines strong coding and agentic capabilities with an ultra-sparse architecture. Gated DeltaNet (GDN) and Qwen Sparse Attention (QSA) help keep inference efficient as the context grows over many turns.

At AMD, we worked with the SGLang community to optimize Qwen3.8-Flash-Next for both interactive coding and high-throughput serving. We tuned kernel grids for the MI355X's 256 compute units, mapped matrix operations to its MFMA instructions, and fused multiple layers into a FlyDSL monokernel for low concurrency. You can reproduce our AgentX results with the commands in the [SGLang cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next#hw=mi355x&variant=default&quant=mxfp4&strategy=balanced&nodes=single&pleOffload=auto).

## Throughput and interactivity on InferenceX AgentX

The AgentX traces include long prompts with shared prefixes and calls to subagents. We replayed them for an hour at each of six concurrency levels (1, 2, 12, 24, 48 and 80 agents). Total throughput counts both input and output tokens per GPU.

AgentX [calculates P90 interactivity](https://github.com/SemiAnalysisAI/InferenceX/blob/5f14ee3db67556db26abd0117f6a1ab750ca17d2/inferencex-e2e/infx/results/agentic/request_metrics.py) as the reciprocal of the 90th-percentile inter-token latency in seconds. It measures how fast a user receives output tokens.

We used native multi-token prediction (MTP) with 3 draft steps (4 draft tokens). For this configuration, AgentX uses a synthetic acceptance length of [2.32 tokens per verification step](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/infx/golden_al_distribution/qwen3.8-flash-next-fp8__mtp__native__default-default.yaml). InferenceX measured that average on SPEED-Bench coding prompts. Interactivity depends on that assumption, especially with one or two agents. The NVIDIA B200 and B300 runs use the corresponding average for each draft length.

![Total throughput per GPU versus P90 interactivity on MI355X, B300 and B200](/images/blog/qwen38-flash-next-mi355x/inferencex_qwen3.8_flash_next.png)

<p style="text-align: center;"><em>Figure 1. InferenceX AgentX results for Qwen3.8-Flash-Next in SGLang, captured December 7, 2026.</em></p>

At the one-agent point on the right of Figure 1, total throughput on the MI355X (TP1) was 16,400 tokens/s. The closest B300 point was about 370 tokens/s per user and 5,000 tokens/s per GPU. The [B300 benchmark](https://github.com/SemiAnalysisAI/InferenceX/pull/4683) used both one- and four-GPU configurations at low concurrency. The chart doesn't show which one produced that point.

As we increased concurrency from 24 to 80 agents, MI355X throughput rose from about 125,000 to 232,600 tokens/s. At 80 agents, P90 interactivity was about 27 tokens/s per user. Across that range, the MI355X matched or exceeded B300 throughput at comparable interactivity and stayed above the B200 curve.

At high concurrency, long prompts with shared prefixes accounted for most of the work. Prefill speed and cache capacity mattered as much as decode speed. We used HiCache to offload KV data to host memory at 48 and 80 agents. For one or two agents, we fused multiple layers into a single kernel to shorten each verification step.

## Model architecture and checkpoint

Qwen3.8-Flash-Next has 48 layers in 12 blocks. In each block, three Gated DeltaNet layers feed into one Qwen Sparse Attention layer.

<img src="/images/blog/qwen38-flash-next-mi355x/architecture.png" alt="Three Gated DeltaNet layers and one Qwen Sparse Attention layer form a block. Four residual streams run through the block." style="display:block; margin-left: auto; margin-right: auto; width: 80%;" />

<p style="text-align: center;"><em>Figure 2. One of the 12 blocks in Qwen3.8-Flash-Next.</em></p>

Each of the 36 GDN layers keeps a fixed-size recurrent state per request, so its decode cost stays constant as the context grows. In the 12 QSA layers, a learned indexer selects past positions for each query. The 24 query heads share two KV heads of dimension 256.

The model carries four residual streams of width 2,560 through all 48 layers. A gated hyper-connection (HC) mixes the four streams into one input before attention and again before the MoE. The mix is small, but we pay for it twice per layer on every step.

For speculative decoding, a built-in MTP layer drafts tokens that the target model verifies in one forward pass. We used [AMD Quark](https://github.com/amd/quark) to quantize the MoE experts in both the draft and target models to MXFP4 so they can use the same kernels. The [checkpoint](https://huggingface.co/amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8) takes about 116 GB of the MI355X's 288 GB of HBM3E, leaving room for a large KV cache.

## Profiling decode on the MI355X

We captured Perfetto traces with `rocprofv3`, ranked the kernels by GPU time, and profiled the most expensive ones with `rocprof-compute`. Each of the three changes below has its own AgentX benchmark with a separate baseline and concurrency level.

### 1. QSA decode left 240 of 256 compute units idle at batch 8

SGLang used `_sparse_gqa_chunk_prefill`, a Triton prefill kernel, for QSA decode.
At a batch of 8, it ran for 69.5 µs. Doubling the batch barely changed the
time (69.7 µs).

Here, *batch* counts query rows, one per query token. In ordinary decode,
each request contributes one row. With our MTP settings, each request
contributes four rows per verification step, so two requests give us 8 rows.

The MI355X has 256 compute units (CUs), each with room for 32 waves.
The kernel launches one workgroup of 8 waves per query row and KV head.
With two KV heads, that's just 16 workgroups for 8 rows.

| Triton kernel | 8 query rows | 16 query rows |
|---|---:|---:|
| Workgroups | 16 | 32 |
| CUs with work | 16 of 256 (6%) | 32 of 256 (13%) |
| Waves launched (8,192 slots) | 128 | 256 |
| CU utilization | 5.4% | 10.8% |
| Kernel time | 69.5 µs | 69.7 µs |

<p style="text-align: center;"><em>Table 1. The Triton kernel at 8 and 16 query rows, corresponding to MTP verification at concurrency 2 and 4.</em></p>

At 8 rows, 240 of the 256 CUs sit idle for the entire 70 µs. At 16 rows,
224 do. Doubling the batch keeps twice as many CUs busy, but each workgroup
still has to walk through all 2,051 selected positions on its own. It takes
128 rows to give every CU a workgroup.

Each busy CU runs just one workgroup, filling 8 of its 32 wave slots.
The kernel pads the 12 query heads that share a KV head to 16. All 16
fit in one matrix fused multiply-add (MFMA) tile, so all 8 waves compute
the same attention scores. For every 32 positions, the workgroup issues
144 MFMAs where it needs 32.

#### Splitting the KV positions across workgroups

We split the loop over 2,051 positions across multiple workgroups. At
batch 8, we use 11 splits per row and KV head, so the grid grows from
16 to 176 workgroups. Each workgroup has 4 waves, and each wave handles
a different set of 16 positions. Three rounds cover up to 192 positions
per split.

[AITER's FlyDSL kernel](https://github.com/ROCm/aiter/pull/6670) chooses
`num_splits` based on the CU count and batch size. Each workgroup writes
a partial output `O`, a maximum `m` and a sum `l`. A reduction kernel
merges the partials using the online softmax formula.
[SGLang uses this split-KV kernel for QSA decode on gfx950](https://github.com/sgl-project/sglang/pull/45196).

| Launch configuration | Triton | FlyDSL split-KV |
|---|---|---|
| Grid | 8 rows × 2 KV heads | 8 rows × 2 KV heads × 11 splits |
| Workgroups | 16 | 176 |
| Waves per workgroup | 8 | 4 |
| Tile | 16 heads × 32 positions | 16 heads × 16 positions per wave (one 16 × 16 × 32 MFMA tile) |
| Loop per workgroup | 65 steps of 32 positions | 3 rounds of 64 positions |

<p style="text-align: center;"><em>Table 2. QSA decode at batch 8 before and after splitting the KV positions.</em></p>

![QSA decode work split at batch 8, before and after split-KV](/images/blog/qwen38-flash-next-mi355x/shape_qsa_split_kv.svg)

<p style="text-align: center;"><em>Figure 3. How the two kernels divide the work for one query row and one KV head at batch 8.</em></p>

![CU utilization for Triton and FlyDSL at batch sizes 1 through 128](/images/blog/qwen38-flash-next-mi355x/shape_qsa_batch.png)

<p style="text-align: center;"><em>Figure 4. QSA decode at a 32K context length. Labels give the number of workgroups at each batch size (<code>rocprof-compute</code>).</em></p>

At batch 8, CU utilization rose from 5.4% to about 46%. It exceeded 70%
at batch 32 and above. At batch 1, even split-KV reached only 8% because
the minimum split size of 128 positions limits the grid to 34 workgroups.

If we'd profiled only at batch 128, we'd have missed the problem. Both
kernels launch 256 workgroups there. Check `Grid Size` and `CU Utilization`
at the batch sizes you serve.

#### Reading directly from the KV cache

![Four Triton kernels take 103 µs. The FlyDSL attention and reduction kernels take 25.9 µs together.](/images/blog/qwen38-flash-next-mi355x/shape_qsa_trace.png)

<p style="text-align: center;"><em>Figure 5. One QSA decode call at batch 16 and a 32K context length (<code>rocprofv3</code>).</em></p>

In this trace, the original attention kernel took 69.1 µs (69.7 µs in
the separate run in Table 1). The FlyDSL attention kernel took 22.3 µs
and the reduction took another 3.5 µs. Even with the reduction, attention
was 2.7× faster.

The whole call went from 103 to 25.9 µs (4.0×) because we also eliminated
three kernels that prepared the input. The Triton prefill kernel expected
each row's keys and values packed back to back in a buffer, with an offset
for each row.

- `_fa2_valid_counts` and `_fa2_prefix_sum` counted the valid positions in
  each row (`0 ≤ position < sequence length`) and computed the offsets
  (about 9 µs).
- `_compact_kv` looked up each selected position in `req_to_token` and copied
  the keys and values into the buffer (24.8 µs). At batch 16, that meant
  writing 67 MB to HBM just so the attention kernel could read it back.

The FlyDSL kernel reads each row's top-k positions, skips invalid ones and
uses `req_to_token` to load the keys and values directly from the cache.
At 25.9 µs, the entire call took barely longer than the 67 MB copy used to take.

With MTP enabled, we profiled 40 decode steps for 8 requests at a 32K
context length. QSA attention's share of GPU time fell from 9.4% to 2.8%.

At concurrency 16 on AgentX, median interactivity rose 12.6%, from 127.4
to 143.5 tokens/s per user. Median inter-token latency fell 11.2%, from
7.85 to 6.97 ms, and throughput rose 3.3%, from 78,957 to 81,530 tokens/s
per GPU. We ran the new kernel and the baseline (`main` at `e5739babc1`)
once each for an hour on one MI355X, with a simulated acceptance length
of 2.32 for both runs.

### 2. Eight waves computed the same HC down projection

At batch 1, `_hc_mix_persistent_kernel` took 32 of the 43.5 µs we spent
on each hyper-connection. The instruction count in `rocprof-compute` gave
the problem away. We expected 12,800 MFMAs and saw 57,600.

The HC mix uses two matrix-vector products (GEMVs). The down projection
reduces the four residual streams from 10,240 values to 320. The up
projection expands them back to 10,240. At batch 1, Triton pads the single
input row to 16 rows.

Each MFMA computes a 16 × 16 output tile over 32 elements of the reduction
dimension `k`. Multiplying the number of output tiles by `k / 32` gives
the same instruction count for both projections.

```
down    320 outputs      20 tiles × (10,240 / 32) = 6,400 MFMAs
up   10,240 outputs     640 tiles × (   320 / 32) = 6,400 MFMAs
```

The Triton kernel uses 8 waves per workgroup for both products. For
`tl.dot`, Triton divides the output among waves in whole 16 × 16 tiles
and doesn't split `k` between them.

The up projection produces 128 outputs per step. That's 8 tiles, one per
wave, so it issues exactly the 6,400 MFMAs we expected. The down projection
produces only 32 outputs at a time. All 8 waves compute both tiles, so
the down projection alone issues 8 × 6,400 = 51,200 MFMAs. Together the
projections issue 4.5× as many instructions as the math requires.

At batch 1, a GEMV is memory-bound. The matrix cores have time to spare,
but a wave busy computing a copy isn't loading the next weights. We read
weights at just 0.43 TB/s on a GPU with 8 TB/s of bandwidth.

#### Giving each wave its own slice of k

We gave the down and up projections separate kernels so we could size
each workgroup for the product it computes. [AITER's FlyDSL implementation](https://github.com/ROCm/aiter/pull/5993)
of `hc_mix` introduced this split, which we [integrated into SGLang](https://github.com/sgl-project/sglang/pull/41880).
We profiled the [fused version](https://github.com/sgl-project/sglang/pull/48648).
It also folds RMSNorm for each residual stream and the inject projection
from the combine step into the mix.

At batch 1, the down projection has 20 output tiles. The inject projection
adds one more tile for its 4 outputs padded to 16. We split `k` into 32
slices and give each tile and slice its own wave. That's 21 × 32 = 672
single-wave workgroups.

In the trace we launched 704 workgroups. The extra 32 compute the sums
of squares for RMSNorm, one sum per residual stream. When the previous
combine step has already computed those sums, we skip that column of the grid.

A reduction kernel adds the 32 partial results for each tile. The up
projection runs in 640 waves, one per 16-column tile.

![HC down GEMV, before and after](/images/blog/qwen38-flash-next-mi355x/mma_hc_waves.svg)

<p style="text-align: center;"><em>Figure 6. In Triton, all 8 waves compute both output tiles. In FlyDSL, each wave computes one tile for its own slice of k.</em></p>

![MFMA counts of 57,600 for the original mix and 6,720 and 6,400 for the two new kernels](/images/blog/qwen38-flash-next-mi355x/mma_hc_mfma.png)

<p style="text-align: center;"><em>Figure 7. Wavefront and MFMA counts for the HC mix at batch 1 (<code>rocprof-compute</code>).</em></p>

The down kernel now issues 6,720 MFMAs, including 320 for the inject
projection. The workgroups that compute the sums of squares issue none.
The up projection still uses 6,400 MFMAs. In total, the count fell from
57,600 to 13,120, a 4.4× reduction.

Weight bandwidth rose to 1.6–1.8 TB/s. Even with the extra reduction kernel,
time per hyper-connection fell from 43.5 to 16.0 µs at batch 1 (2.7×).

For the AgentX comparison at concurrency 24, we ran once with
`SGLANG_ROCM_OPT_QWEN4_FUSED_HC=1` and compared against the average of two
runs on `main` at `3fa242f27c`. All three ran for an hour on one MI355X
with a simulated acceptance length of 2.32.

P90 interactivity rose 15.0%, from 53.9 to 62.0 tokens/s per user, and
P90 inter-token latency fell 13.0%, from 18.56 to 16.14 ms. Throughput
rose 5.6%, from 108,512 to 114,575 tokens/s per GPU.

### 3. A dtype check disabled the fused QSA indexer on ROCm

On CUDA, SGLang used two fused kernels to prepare the queries and keys for
the QSA indexer. At the same point in the ROCm trace we counted 44 PyTorch
kernels. Of those, 38 ran on just one or two workgroups. Together the
44 kernels took 125 µs per layer at batch 8.

Both fused kernels read the RoPE sine and cosine table as `const float*`,
so `_use_fused_prep()` checks that `cos_sin_cache` is fp32. On HIP we
found three places where the rotary embedding could convert it to bf16.

- At initialization, the rotary embedding kept the cache in fp32 only on
  CUDA and XPU.
- On the first forward pass, `_match_cos_sin_cache_dtype` in `base.py` and
  `mrope.py` cast the cache to the query dtype.
- `fallback_rotary_embedding` also cast the cache to the query dtype.

Any one of these casts was enough to trigger the fallback to eager PyTorch.
The output was correct and nothing showed up in the logs. We caught the
fallback by counting kernels per layer in the two traces.

We [kept the cache in fp32 on HIP](https://github.com/sgl-project/sglang/pull/41282)
at initialization and let the two later paths move it between devices
without changing its dtype. The read-only table has 64 values for each of
256K positions. In fp32 it takes 64 MB, 32 MB more than in bf16.

![QSA indexer prep, before and after the fix](/images/blog/qwen38-flash-next-mi355x/dispatch_qsa_indexer.svg)

<p style="text-align: center;"><em>Figure 8. The dtype of <code>cos_sin_cache</code> determines which kernels SGLang runs.</em></p>

![The QSA indexer uses 44 eager kernels with a bf16 cache and two fused kernels with an fp32 cache](/images/blog/qwen38-flash-next-mi355x/dispatch_qsa_indexer_trace.png)

<p style="text-align: center;"><em>Figure 9. QSA indexer preparation for one layer at batch 8, including the query and key projection in purple (<code>rocprofv3</code>).</em></p>

The two fused kernels took 10.7 µs in total.

- `qsa_index_q_prep_kernel` (5.8 µs) applies RMSNorm and MRoPE to the
  index query, joins the rotated and unrotated halves, and stores the
  token's key and RoPE positions in a four-token ring buffer.
- When the buffer fills, `qsa_index_k_compress_kernel` (4.9 µs) averages
  the four keys, applies RMSNorm and MRoPE, and writes the result to the
  compressed key cache.

Both paths also run the same query and key projection. Including that GEMM,
the count fell from 45 kernels to 3 and the time fell from 131.3 to
16.6 µs per layer (7.9×).

Most of the eager kernels ran for 2–5 µs, much of it launch and ramp-up
time. The extra 115 µs per layer added up to about 1.4 ms of GPU time
across the 12 QSA layers in this trace. In a separate server measurement,
the fallback cost about 2.3 ms per decode step, roughly 20% of the step.

At concurrency 8, the change improved P90 interactivity by 75% in an
hour-long AgentX run on one MI355X.

| Metric | bf16 cache | fp32 cache | Change |
|---|---:|---:|---:|
| Median interactivity (tokens/s per user) | 91.2 | 117.1 | +28% |
| P90 interactivity (tokens/s per user) | 45.3 | 79.4 | +75% |
| Median inter-token latency (ms) | 11.0 | 8.5 | −23% |
| Median time to first token (ms) | 1,020 | 739 | −28% |
| Throughput (tokens/s per GPU) | 31,611 | 34,291 | +8.5% |

<p style="text-align: center;"><em>Table 3. AgentX results at concurrency 8 before and after keeping the RoPE cache in fp32.</em></p>

## The FlyDSL monokernel at low concurrency

With one agent, a single MTP verification step took almost 14 ms. We
counted more than 1,600 kernel launches in that step.

![A single verification step spans almost 14 ms across more than 1,600 kernels](/images/blog/qwen38-flash-next-mi355x/before_mono.png)

<p style="text-align: center;"><em>Figure 10. MTP verification at concurrency 1 without the monokernel.</em></p>

HIP graphs already handled most of the launch overhead. The GPU still had
to write intermediate results to HBM for the next kernel to read. With
so little work per kernel, those reads and writes took up most of the step.

We wrote a [persistent FlyDSL kernel](https://github.com/sgl-project/sgl-amd-mono/tree/main/sgl_amd_mono/qwen38_flash_next)
that runs an entire four-layer block in one launch. The first block is
the exception. We run the token embedding, n-gram history update and
first GDN layer together, then run the remaining three layers in a second
launch. Each of the other 11 blocks takes one launch.

![The trace with the FlyDSL monokernel shows the same verification step taking about 4 ms](/images/blog/qwen38-flash-next-mi355x/after_mono.png)

<p style="text-align: center;"><em>Figure 11. MTP verification at concurrency 1 with the FlyDSL monokernel.</em></p>

That brought us down to [13 launches for all 48 layers](https://github.com/sgl-project/sgl-amd-mono/blob/48b650ef3c794c4872a83048d5158932e9ac0356/sgl_amd_mono/qwen38_flash_next/gfx950/runner.py).
The verification step took about 4 ms, more than 3× faster than before.
For the runs in Figure 1, we set `--enable-amd-monokernel` only at
concurrency 1 and 2.

## Acknowledgements

We thank the Qwen team, the SGLang community, and the AMD SGLang, AITER, FlyDSL, Quark, ROCm and InferenceX contributors whose work this post builds on. In particular, we thank Fan Wu, Giovanni Guasti, Chun-Hung Yeh, Thomas Wang, Kanglin Wang, Bingxu Chen, Yi-Chih Cheng, Emmanuel Hung, Wun-guo Huang, Lingpeng Jin, Soga Lin, and Hai Xiao from AMD. Special thanks to BBuf (Xiaoyu Zhang), Kevin Mi, and Zijie Xia from the SGLang team.

## Test configuration and disclaimer

We collected the MI355X results in Figure 1 in December 2026 on one GPU
of an eight-GPU AMD Instinct MI355X node. [InferenceX run 47581187386](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/47581187386)
used AIPerf to replay the AgentX traces for 3,600 seconds per point with
synthetic MTP acceptance.

We used the cookbook image `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261202`
without patches. It includes SGLang `main` at `00112d6981`, AITER at
`581579ab` and `sgl-amd-mono` at `48b650ef`.

Results vary with hardware, software versions, settings and workloads.
These figures are for illustration and carry no performance guarantee.
