---
title: "Optimizing DeepSeek-V4.1-Flash on H200 with SGLang PD Disaggregation — Part II"
author: "Bofeng Jiang, Bingjia Wang, Siyuan Chen,  Jincong Chen, Yongxu Ai and Kaixin Shen — Ant International AI Infra Team"
date: "December 14, 2026"
previewImg: /images/blog/deepseek-v41-flash-h200-1p1d/cover.png
description: "With a 61,440-token shared prefix, MegaMoE reduced request latency by 8.10–11.08% on eight H200 GPUs. We examine how Prefill, Decode and expert routing affect time to first token and generation speed."
type: blog
---

**SGLang base commit** [`fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6`](https://github.com/sgl-project/sglang/commit/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6) · **Checkpoint** DeepSeek-V4.1-Flash-1017 · **Hardware** 8 × NVIDIA H200

## TL;DR

We continued our [H200 serving study](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/) with DeepSeek-V4.1-Flash on one eight-GPU host. One four-GPU worker processes prompts and a second generates tokens. Each request has 65,536 input tokens and targets 512 output tokens. At 32 concurrent requests with a 61,440-token shared prefix, adding MegaMoE and MegaMHC to the FP8 Indexer configuration cut mean end-to-end latency from **3,465 to 2,982 ms (13.94%)**.

- **Tail CUDA graphs.** Replaying the Prefill tail cuts CPU kernel launches. Across eight workloads, the graph deployment reduced mean end-to-end latency (E2E) by **8.60–21.56%** versus the baseline. We also fixed the server seed and KV cache capacity in this deployment. [SGLang #51749](https://github.com/sgl-project/sglang/pull/51749)
- **FP8 Decode Indexer.** Verification queries reuse BF16 key tiles and use FP8 scoring. With the 61,440-token prefix, the new configuration lowered time per output token (TPOT) at all four concurrency levels. E2E fell **1.42–1.95%** at concurrency 16, 24 and 32, but rose **0.96%** at 8 as requests waited longer for the first token. [SGLang #55269](https://github.com/sgl-project/sglang/pull/55269)
- **MegaMoE.** Fusing dispatch, expert computation and combination reduced mean E2E by **8.10–11.08%** over the Indexer configuration at four concurrency levels with the 61,440-token prefix. [SGLang #54934](https://github.com/sgl-project/sglang/pull/54934) · [DeepGEMM #176](https://github.com/sgl-project/DeepGEMM/pull/176)
- **MegaMHC.** Fusing residual mixing and normalization at sublayer boundaries reduced E2E by **3.11–4.35%** over MegaMoE. All 12 paired runs improved. [SGLang #55218](https://github.com/sgl-project/sglang/pull/55218) · [DeepGEMM #172](https://github.com/sgl-project/DeepGEMM/pull/172)
- **MegaGate.** Fusing expert routing with preparation for dispatch on Decode reduced mean E2E in **all eight cases**, by **0.04–3.98%**. With a 61,440-token shared prefix, E2E fell **2.19%** at concurrency 16 and **2.01%** at concurrency 24. [DeepGEMM #201](https://github.com/sgl-project/DeepGEMM/pull/201)
- **Decode KV prefetch.** Decode can restore cached prefixes from Mooncake while Linker prepares the next read during the current transfer. The 1P1D measurements are pending. [SGLang #47919](https://github.com/sgl-project/sglang/pull/47919) · [SGLang #57007](https://github.com/sgl-project/sglang/pull/57007)
- **Expert parallel load balancing (EPLB).** Transferring E8M0 scales as bytes allows experts to move across ranks. The merged PR’s independent Prefill benchmark reported up to **9.3% lower TTFT** with balancing enabled. [SGLang #50710](https://github.com/sgl-project/sglang/pull/50710)

GSM8K scores ranged from **96.51% to 96.97%** across the 1P1D configurations. Each score comes from one evaluation.

## Background

### Revisiting Our Previous H200 Optimizations

In our first study, requests queued on the Prefill worker while Decode still had cache capacity. We aligned BF16 Indexer score widths, scored only eligible candidates and fused the score epilogue. Larger Prefill chunks and reduce-scatter for MoE outputs reduced overhead elsewhere. Bounded replay let late decoder layers reuse compressed history and reconstruct sliding-window state over a short tail. [Part I](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/)

With fewer tokens left to process in the tail, we looked at the cost of launching its kernels. Meanwhile, Decode still scores a long history during speculative verification, and both workers route tokens through experts. We wanted to know which of these costs mattered most to a client waiting for a complete response.

### Serving Architecture and Measurement Setup

![Prefill and Decode placement across eight H200 GPUs](/images/blog/deepseek-v41-flash-h200-1p1d/topology.svg)

*Figure 1. One Prefill worker and one Decode worker share eight H200s. The dashed arrows show where each change runs in the measured configurations.*

| Setting | Value |
|---|---|
| Model | DeepSeek-V4.1-Flash-1017 |
| Hardware | 8 × NVIDIA H200 on one host |
| SGLang base | [`fba287ba36`](https://github.com/sgl-project/sglang/commit/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6) |
| Prefill | GPUs 0–3 · TP4 / CP4 / EP4 |
| Decode | GPUs 4–7 · TP4 / attention DP4 / EP4 |
| Speculative decoding | DSpark |
| KV transfer | Mooncake |
| Prefill chunk size | 16,384 tokens |
| Input / target output | 65,536 / 512 tokens |

Tensor parallelism (TP) partitions tensor operations and expert parallelism (EP) distributes experts across each worker’s four GPUs. Prefill uses interleaved context parallelism (CP) to split the prompt. Decode uses four attention data-parallel (DP) replicas.

The hit-rate labels describe the workload settings. We measure actual reuse by dividing the number of reused Prefill tokens by the total input tokens.

<div style="overflow-x: auto;">
<div style="min-width: 710px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Shared prefix | Request suffix | Requests per run | Concurrency |
| --- | --- | --- | --- | --- |
| 0.50 | 32,768 | 32,768 | 256 | 4, 8 |
| 0.70 | 46,080 | 19,456 | 512 | 8, 16 |
| 0.93 | 61,440 | 4,096 | 512 | 8, 16, 24, 32 |

</div>
</div>

### Where the New Optimizations Apply

Prefill processes prompt chunks and reconstructs the bounded tail. Decode repeatedly verifies proposed tokens. Inside a routed block, attention reads the positions selected by the Indexer, the gate selects experts, and the experts process their assigned tokens. Hyper-connections mix residual streams around both sublayers.

![Model execution from Prefill through KV handoff and Decode, with a routed transformer block expanded below](/images/blog/deepseek-v41-flash-h200-1p1d/execution.svg)

*Figure 2. The top row follows a request. The lower panel expands a routed block with its own Indexer. Section 7 covers the handoff. Section 8 covers expert placement across ranks.*

## 1. Baseline Performance and Accuracy

We started with 16K Prefill chunks, bounded replay and DSpark enabled. We measured time to first token (TTFT), TPOT and E2E at the client. For a 512-token response, 511 inter-token intervals follow the first token. A 0.2 ms change in TPOT can therefore move E2E by about 102 ms.

**Server setup.** Both workers use `--tp 4 --ep 4 --speculative-algorithm DSPARK --disaggregation-transfer-backend mooncake`, with `--moe-runner-backend humming --moe-a2a-backend none`. Set `--disaggregation-mode prefill` on GPUs 0–3 and `--disaggregation-mode decode` on GPUs 4–7. The router uses round robin for both roles.

- **Prefill** uses `--enable-prefill-cp --cp-strategy interleave --enable-decoder-swa-bounded-replay`, `--chunked-prefill-size 16384 --max-prefill-tokens 16384` and `--cuda-graph-backend-prefill disabled`.
- **Decode** uses `--attn-dp-size 4 --enable-dp-lm-head --cuda-graph-max-bs-decode 256`.

We reran the baseline on the verified 1017 checkpoint. Eight cases completed three runs each, totaling 10,752 successful requests. At 0.93 and concurrency 32, the baseline averaged **1,392.72 ms TTFT, 4.873 ms/token TPOT and 3,882.58 ms E2E**.

**Reading the tables.** TTFT and E2E are in milliseconds, and TPOT is in milliseconds per output token. “Before” identifies the control named in each section. Positive E2E reductions mean faster requests. A dash marks missing measurements or comparisons with incompatible cache conditions. Accuracy changes are in percentage points (pp).

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 550px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | TTFT | TPOT | E2E |
| --- | --- | --- | --- | --- |
| 0.50 | 4 | 1663.80 | 2.922 | 3156.70 |
| 0.50 | 8 | 3264.92 | 2.817 | 4704.57 |
| 0.70 | 8 | 1553.26 | 3.225 | 3201.38 |
| 0.70 | 16 | 3950.59 | 3.312 | 5642.88 |
| 0.93 | 8 | 843.50 | 3.565 | 2665.46 |
| 0.93 | 16 | 1047.32 | 4.054 | 3118.77 |
| 0.93 | 24 | 1199.39 | 4.629 | 3564.93 |
| 0.93 | 32 | 1392.72 | 4.873 | 3882.58 |

</div>
</div>

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 530px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Configuration | Correct / total | Accuracy |
| --- | --- | --- | --- |
| GSM8K | Baseline | 1,277/1,319 | 96.82% |

</div>
</div>


## 2. Accelerating Prefill with Tail Breakable CUDA Graphs

Bounded replay reduces the number of token rows processed in late layers. The remaining rows still require a sequence of GPU operations. Replaying a captured sequence reduces the CPU work of launching those operations one at a time.

SGLang keeps the prefix layers in a breakable CUDA graph and captures separate graphs for supported tail row counts. At startup, the worker prepares those graphs. At request time it selects a matching bucket, refreshes its valid-row metadata and replays the graph. Request-dependent attention and KV metadata updates run in eager breaks. Interleaved CP makes the mapping from local rows to global token positions important, including for the hidden states consumed by DSpark. [SGLang PR #51749](https://github.com/sgl-project/sglang/pull/51749)

![Prefill selects a captured tail graph or falls back to eager execution](/images/blog/deepseek-v41-flash-h200-1p1d/tail-graph.svg)

*Figure 3. Prefill captures supported tail sizes at startup. Each request supplies the valid rows and their global positions.*

The PR includes before-and-after timelines for tail graph replay. The timings below cover the entire request. [Before capture](https://github.com/user-attachments/assets/95b785aa-67b8-4b01-bb3c-e7a908df5e3b) · [After capture](https://github.com/user-attachments/assets/89188070-2a1f-416d-8560-5f313e305158)

**Server setup.** On Prefill, replace the disabled backend with `--cuda-graph-backend-prefill breakable --enable-decoder-tail-cuda-graph`. Set `--cuda-graph-max-bs-prefill 16384 --cuda-graph-prefill-max-context 1024000`. Keep Humming on both workers. For the rerun, set `--random-seed 42 --speculative-num-draft-tokens 6` on both workers and `--max-total-tokens` to `13147136` on Prefill and `9927680` on Decode.

**Baseline.** Section 1 uses bounded replay with Prefill graph capture disabled. Both deployments used the same checkpoint. The baseline let the server choose the seed and KV cache capacities automatically. Because we fixed both in this rerun, the percentages below compare the two deployments as a whole.

We deployed the tail graph configuration three times and ran all eight workloads on each deployment. The 24 runs covered 10,752 measured requests. All 96 direct cache flushes on the two workers succeeded.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT | TTFT | Before TPOT | TPOT | Before E2E | E2E | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 4 | 1663.80 | 1213.51 | 2.922 | 3.177 | 3156.70 | 2836.90 | +10.13% |
| 0.50 | 8 | 3264.92 | 2148.10 | 2.817 | 3.018 | 4704.57 | 3690.45 | +21.56% |
| 0.70 | 8 | 1553.26 | 1094.76 | 3.225 | 3.517 | 3201.38 | 2891.80 | +9.67% |
| 0.70 | 16 | 3950.59 | 2653.34 | 3.312 | 3.535 | 5642.88 | 4459.50 | +20.97% |
| 0.93 | 8 | 843.50 | 503.30 | 3.565 | 3.691 | 2665.46 | 2389.46 | +10.35% |
| 0.93 | 16 | 1047.32 | 645.61 | 4.054 | 4.284 | 3118.77 | 2834.79 | +9.11% |
| 0.93 | 24 | 1199.39 | 755.59 | 4.629 | 4.897 | 3564.93 | 3258.19 | +8.60% |
| 0.93 | 32 | 1392.72 | 904.55 | 4.873 | 5.146 | 3882.58 | 3534.18 | +8.97% |

</div>
</div>

Across all eight workloads, TTFT fell while TPOT rose. The shorter wait for the first token outweighed the extra generation time, reducing E2E by **8.60–21.56%**. At 0.93 and concurrency 32, the first token arrived **488.17 ms** sooner. Generating the remaining tokens took about **140 ms** longer, leaving a net saving of **348.40 ms** per request.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | Baseline | 96.82% | Tail graph | 1,279/1,319 | 96.97% | +0.15 |

</div>
</div>

All 1,319 GSM8K requests completed successfully. One response reached the 4,096-token limit and remained in the denominator.

## 3. Accelerating the Decode Indexer with FP8 and Key Reuse

### 3.1 FP8 Indexer Scoring

The Indexer ranks compressed history positions before sparse attention reads them. For each query head, the SM90 path uses scales from the existing query quantization step to produce an E4M3 query and its scale. The paged scorer can then use FP8 operands while DSpark keeps its packed FP4 key cache. [SGLang #55269](https://github.com/sgl-project/sglang/pull/55269)

### 3.2 Key Reuse Across Verification Queries

During DSpark verification, several rows from the same request score the same history. The grouped scorer loads a key tile once and computes independent scores for those rows. Candidate masks can give each query a different set of valid positions, so masked calls use the balanced scorer.

![Eligible DSpark verification rows share a key tile for FP8 scoring](/images/blog/deepseek-v41-flash-h200-1p1d/indexer.svg)

*Figure 4. Eligible verification rows reuse a key tile while retaining independent scores and selections.*

**Independent GPU profile.** The PR profiled three verification steps across four L20X ranks at concurrency 64, with 64K input and 2K output tokens. Paged scoring time fell **19.55%** when FP8 and grouping were enabled together. The times below sum GPU events per rank per verification step and exclude query preparation. [Profiling results](https://github.com/sgl-project/sglang/pull/55269)

| Scoring path | Balanced (ms) | Grouped (ms) | Total (ms) |
|---|---:|---:|---:|
| BF16, grouping off | 19.957 | 0.000 | 19.957 |
| FP8, grouping on | 12.844 | 3.211 | 16.055 |

**Server setup.** Keep the tail graph enabled. Set `SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1` on Prefill. On Decode, set `SGLANG_OPT_DSV41_SM90_FP8_INDEX_DECODE=1` and `SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1`. The second switch enables same-request key reuse during verification.

**Baseline.** We compared the FP8 Indexer configuration with the Section 2 tail graph rerun. The new deployment also enabled the SM90 DeepGEMM Prefill path, so the serving results include changes on both workers.

At 0.93, we measured the two configurations in separate batches on the same host, with identical server seeds, KV cache capacities and cache flushes before and after warm-up. At 0.50 and 0.70, only the Indexer runs retained the warm-up cache. We show both means for those four cases and omit the percentage comparison.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT | TTFT | Before TPOT | TPOT | Before E2E | E2E | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 4 | 1213.51 | 1179.26 | 3.177 | 3.180 | 2836.90 | 2803.87 | — |
| 0.50 | 8 | 2148.10 | 2105.44 | 3.018 | 2.990 | 3690.45 | 3634.31 | — |
| 0.70 | 8 | 1094.76 | 1088.96 | 3.517 | 3.430 | 2891.80 | 2843.57 | — |
| 0.70 | 16 | 2653.34 | 2589.29 | 3.535 | 3.530 | 4459.50 | 4392.95 | — |
| 0.93 | 8 | 503.30 | 551.72 | 3.691 | 3.641 | 2389.46 | 2412.35 | -0.96% |
| 0.93 | 16 | 645.61 | 632.39 | 4.284 | 4.231 | 2834.79 | 2794.64 | +1.42% |
| 0.93 | 24 | 755.59 | 783.43 | 4.897 | 4.745 | 3258.19 | 3208.13 | +1.54% |
| 0.93 | 32 | 904.55 | 896.26 | 5.146 | 5.028 | 3534.18 | 3465.39 | +1.95% |

</div>
</div>

At 0.93, TPOT fell at all four concurrency levels. At concurrency 32, it dropped from **5.146 to 5.028 ms/token**. TTFT also fell by 8.29 ms, bringing E2E down from **3,534.18 to 3,465.39 ms**. E2E fell by **1.42%**, **1.54%** and **1.95%** at concurrency 16, 24 and 32, respectively.

**Why E2E rose at concurrency 8.** In the first Indexer run, the first eight requests waited an average of **10.43 seconds** for their first token. We included them in the mean. Across the three runs, the first batch of each run accounted for **42.71 ms** of the **48.43 ms** increase in mean TTFT, or about **88%**. The 0.050 ms/token saving during generation recovered only about 26 ms, leaving E2E **0.96%** higher.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | Tail graph | 96.97% | FP8 Indexer | 1,277/1,319 | 96.82% | -0.15 |

</div>
</div>

## 4. Fusing Expert Computation and Communication with MegaMoE

Tokens assigned to remote experts must reach the owning ranks, pass through the expert projections and return for a weighted combination. Materializing and copying intermediate tensors between these stages adds work to both Prefill and Decode.

The routed experts use MXFP4 weights. To run them through MegaMoE on Hopper, SGLang repacks the checkpoint weights into DeepGEMM's SM90 layout at load time. During inference it quantizes activations to FP8 in the symmetric communication buffer and invokes the fused MoE kernel. The kernel combines token dispatch, expert computation and the return of expert outputs. Writing quantized inputs directly into the communication buffer avoids a separate staging copy. [SGLang PR #54934](https://github.com/sgl-project/sglang/pull/54934) · [DeepGEMM PR #176](https://github.com/sgl-project/DeepGEMM/pull/176)

![SM90 MegaMoE weight layout and activation dispatch](/images/blog/deepseek-v41-flash-h200-1p1d/megamoe.svg)

*Figure 5. Expert weights are repacked once. Each batch supplies fresh quantized activations to the fused MoE path.*

**Server setup.** On both workers, select `--moe-runner-backend deep_gemm --moe-a2a-backend megamoe`. Use a DeepGEMM build with the SM90 FP8-activation/MXFP4-weight kernel.

**Baseline.** Section 3 uses the Humming runner and the `none` all-to-all backend. We kept its Indexer settings and switched both workers to MegaMoE.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT | TTFT | Before TPOT | TPOT | Before E2E | E2E | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 4 | 1179.26 | 1085.45 | 3.180 | 2.980 | 2803.87 | 2610.59 | +6.89% |
| 0.50 | 8 | 2105.44 | 1828.37 | 2.990 | 2.840 | 3634.31 | 3281.08 | +9.72% |
| 0.70 | 8 | 1088.96 | 992.88 | 3.430 | 3.210 | 2843.57 | 2634.35 | +7.36% |
| 0.70 | 16 | 2589.29 | 2307.49 | 3.530 | 3.230 | 4392.95 | 3957.93 | +9.90% |
| 0.93 | 8 | 551.72 | 474.70 | 3.641 | 3.410 | 2412.35 | 2217.03 | +8.10% |
| 0.93 | 16 | 632.39 | 597.96 | 4.231 | 3.768 | 2794.64 | 2523.34 | +9.71% |
| 0.93 | 24 | 783.43 | 755.42 | 4.745 | 4.104 | 3208.13 | 2852.64 | +11.08% |
| 0.93 | 32 | 896.26 | 905.23 | 5.028 | 4.294 | 3465.39 | 3099.52 | +10.56% |

</div>
</div>

At 0.93, mean E2E fell by **8.10–11.08%** across four concurrency levels. Each of the 12 paired runs improved. At concurrency 32, TTFT rose from 896.26 to 905.23 ms, while TPOT fell from 5.028 to 4.294 ms/token. For 511 token intervals, that difference accounts for about 375 ms of generation time. After the additional first-token wait, mean E2E fell from **3,465.39 to 3,099.52 ms**.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | FP8 Indexer | 96.82% | MegaMoE | 1,277/1,319 | 96.82% | +0.00 |

</div>
</div>

## 5. Fusing Hyper-Connection Operations with MegaMHC

DeepSeek-V4.1-Flash carries several residual streams through a transformer block. Manifold-constrained hyper-connections (mHC) mix them into the input of an attention or feed-forward sublayer, then combine the sublayer output with the residual streams. At a boundary between sublayers, the output mix of one stage feeds the input mix of the next.

The SM90 kernel computes the updated residual streams, the next mixing coefficients and the RMS-normalized input at this boundary. SGLang invokes it after communication has restored the rows owned by each rank. It selects the Prefill or Decode switch according to the operation being served, so DSpark verification follows the Decode setting.

![MegaMHC fuses post-mixing and pre-mixing at a sublayer boundary](/images/blog/deepseek-v41-flash-h200-1p1d/megamhc.svg)

*Figure 6. A fused boundary combines the residual update after attention with preparation of the feed-forward input.*

**Single-H200 operator benchmark.** DeepGEMM measured one mHC boundary using synthetic activations and the layer-0 feed-forward mHC and RMSNorm weights. Hidden size was 5,120, with four residual streams and 20 Sinkhorn iterations. Each entry is the median of four process medians. [DeepGEMM #172](https://github.com/sgl-project/DeepGEMM/pull/172)

| Tokens per rank | SGLang boundary (µs) | MegaMHC boundary (µs) | Speedup |
|---:|---:|---:|---:|
| 32 | 17.298 | 12.079 | 1.432× |
| 4,096 | 207.206 | 148.262 | 1.398× |

**Server setup.** Set `SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL=1` on Prefill and `SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE=1` on Decode. Set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=0` on both workers.

**Baseline.** Section 4 has MegaMoE enabled on both workers. For this step we added the SM90 MegaMHC port and kept MegaGate off. [DeepGEMM kernel PR #172](https://github.com/sgl-project/DeepGEMM/pull/172) · [SGLang integration PR #55218](https://github.com/sgl-project/sglang/pull/55218)

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT | TTFT | Before TPOT | TPOT | Before E2E | E2E | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 4 | 1085.45 | 1069.31 | 2.980 | 2.870 | 2610.59 | 2537.04 | +2.82% |
| 0.50 | 8 | 1828.37 | 1789.03 | 2.840 | 2.820 | 3281.08 | 3230.08 | +1.55% |
| 0.70 | 8 | 992.88 | 976.72 | 3.210 | 3.060 | 2634.35 | 2539.49 | +3.60% |
| 0.70 | 16 | 2307.49 | 2314.85 | 3.230 | 3.110 | 3957.93 | 3903.25 | +1.38% |
| 0.93 | 8 | 474.70 | 466.49 | 3.410 | 3.263 | 2217.03 | 2134.11 | +3.74% |
| 0.93 | 16 | 597.96 | 591.82 | 3.768 | 3.565 | 2523.34 | 2413.51 | +4.35% |
| 0.93 | 24 | 755.42 | 735.77 | 4.104 | 3.969 | 2852.64 | 2763.94 | +3.11% |
| 0.93 | 32 | 905.23 | 858.06 | 4.294 | 4.157 | 3099.52 | 2982.46 | +3.78% |

</div>
</div>

In the eight-H200 serving runs at 0.93, TPOT and E2E each fell in **12 of 12 pairs**. E2E improved by **3.11–4.35%** over MegaMoE.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | MegaMoE | 96.82% | MegaMHC | 1,273/1,319 | 96.51% | -0.30 |

</div>
</div>

## 6. Accelerating Expert Routing with MegaGate

A router matrix multiplication produces expert scores for each token. Top-k selection then produces the expert IDs and routing weights needed for dispatch. On eligible SM90 shapes, MegaGate writes routing outputs directly into MegaMoE buffers. The fused pre-dispatch path writes FP8 activations and their scales into the same buffer, avoiding a second quantization step. MegaGate also extends the persistent execution path to smaller aligned projections used by the draft model and allows eligible draft-extension calls to use the same routing path.

| Component | Pull request |
| --- | --- |
| DeepGEMM kernel | [#201](https://github.com/sgl-project/DeepGEMM/pull/201) |
| SGLang integration |  |

![MegaGate prepares routing metadata and quantized inputs for dispatch](/images/blog/deepseek-v41-flash-h200-1p1d/megagate.svg)

*Figure 7. On supported shapes the gate can populate both routing metadata and quantized inputs for dispatch.*

**Server setup.** Keep the MegaMoE backend and enable MegaMHC on both workers. Set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=0` on Prefill throughout. On Decode, start a separate deployment with the same variable set to `0` for 6A and `1` for 6B. Alternate the order across three pairs, A→B, B→A, A→B.

**Baseline.** Both configurations use the same updated DSpark draft implementation and enable MegaMHC on both workers. **6A** disables MegaGate everywhere. **6B** enables it on Decode only. We use 6A as the control because Section 5 used a different draft implementation. [DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205)

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 1040px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT | TTFT | Before TPOT | TPOT | Before E2E | E2E | E2E reduction | Pairs faster |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 4 | 1058.15 | 1093.19 | 2.885 | 2.778 | 2532.54 | 2512.59 | +0.79% | 2/3 |
| 0.50 | 8 | 1836.19 | 1870.84 | 2.786 | 2.700 | 3259.66 | 3250.77 | +0.27% | 3/3 |
| 0.70 | 8 | 982.98 | 974.29 | 3.031 | 3.026 | 2531.89 | 2520.52 | +0.45% | 2/3 |
| 0.70 | 16 | 2358.88 | 2389.12 | 3.097 | 3.035 | 3941.65 | 3940.12 | +0.04% | 1/3 |
| 0.93 | 8 | 519.90 | 469.24 | 3.272 | 3.200 | 2191.64 | 2104.33 | +3.98% | 2/3 |
| 0.93 | 16 | 600.62 | 597.07 | 3.563 | 3.466 | 2421.43 | 2368.35 | +2.19% | 3/3 |
| 0.93 | 24 | 730.24 | 723.72 | 3.973 | 3.877 | 2760.52 | 2705.05 | +2.01% | 3/3 |
| 0.93 | 32 | 871.73 | 894.99 | 4.143 | 4.072 | 2988.80 | 2976.02 | +0.43% | 2/3 |

</div>
</div>

Decode-only MegaGate reduced mean E2E in **all eight cases**. Individual runs were faster in **18 of 24 pairs**. At 0.93, concurrency 16 and 24 improved in every pair. At concurrency 8 the mean gain was larger, but only two pairs improved.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 6A · Gate off | 96.74% | 6B · Decode only | 1,278/1,319 | 96.89% | +0.15 |

</div>
</div>

## 7. Prefetching Decode KV Cache from Mooncake

### 7.1 Asynchronous Decode KV Cache Restoration

A request arriving at Decode can find part of its prefix in the local radix cache and more of it in Mooncake. The Decode worker limits the lookup to the reusable prefix, reserves device slots and asks Linker to restore the matching blocks asynchronously. Once all ranks confirm the restore, Prefill can transfer only the remaining suffix. A failed restore leaves the missing span for the ordinary transfer path. [SGLang PR #47919](https://github.com/sgl-project/sglang/pull/47919)

### 7.2 Pipelining Linker GET Operations

Each component needs keys, destination pointers and byte counts before Mooncake can read it. Linker submits one GET to an I/O worker and prepares the next component while the current transfer runs. It checks completion before advancing, so a short read can stop the operation before the destination pages are released. This change applies automatically to the Mooncake prefetch path. [SGLang PR #57007](https://github.com/sgl-project/sglang/pull/57007)

![Decode overlaps preparation of the next Mooncake GET with the current read](/images/blog/deepseek-v41-flash-h200-1p1d/decode-prefetch.svg)

*Figure 8. Successful restore with two components. Preparation of the second GET overlaps the first read.*

**Server setup.** Enable `--enable-unified-cache-external-linker` on both workers with the same Mooncake store. Start Decode with `--disaggregation-mode decode --disaggregation-decode-enable-radix-cache`. In `--unified-cache-external-linker-config`, keep the storage settings and set `"load_mode":"prefetch"` and `"decode_prefetch":true`. The PR test uses `"prefetch_policy":"wait_complete"`. Use `"decode_prefetch":false` for the proposed control. The GET pipeline ships in the implementation and requires no additional switch.

**Planned baseline.** Use the same 1P1D build, external store, prefix workload and Decode radix cache in both arms. Disable Decode-side Linker prefetch in the control. The MegaGate setting is still pending.

### Results

## 8. Enabling Expert Parallel Load Balancing for MXFP4 Models

When routing concentrates tokens on one rank, the other ranks can finish early and wait for it. Expert parallel load balancing (EPLB) can move an expert to another rank as routing demand changes. With the Humming backend, an expert's weights can carry E8M0 scale tensors. NCCL's point-to-point interface lacked a mapping for that dtype, so a cross-rank migration could fail. The merged fix sends and receives a byte view of each scale tensor. The view shares its storage with the original tensor and preserves every encoded scale. A two-rank regression verified byte equality across local reordering, cross-rank transfers and repeated migrations. [SGLang PR #50710](https://github.com/sgl-project/sglang/pull/50710)

![EPLB transfers E8M0 scales as bytes between ranks](/images/blog/deepseek-v41-flash-h200-1p1d/eplb.svg)

*Figure 9. The transfer changes how NCCL views the scale buffer. The expert on the destination rank reads the original E8M0 values.*

**Server setup.** The PR’s Humming example enables balancing on Prefill with `--enable-eplb --eplb-algorithm auto --eplb-rebalance-num-iterations 10`. It collects routing statistics with `--expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 10`. The byte-view fix applies automatically during migration.

**Baseline.** The following comparisons come from the merged EPLB PR. Each row uses the PR’s own Prefill deployment with expert parallel load balancing disabled as its control. Each comparison then enables balancing on that deployment. These measurements are independent of the 1017 runs above.

We calculated E2E reductions from the rounded latencies published in the PR. The timing table measures the effect of enabling load balancing. The byte-equality regression checks that the scales survive migration.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 1060px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Prefill backend | Target hit rate | Concurrency | Before TTFT | TTFT | Before TPOT | TPOT | Before E2E | E2E | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP4/TP4 | 0.70 | 8 | 2085 | 2018 | 2.27 | 2.26 | 3243 | 3171 | +2.22% |
| EP4/TP4 | 0.70 | 16 | 5300 | 5180 | 2.30 | 2.25 | 6474 | 6330 | +2.22% |
| EP4/TP4 | 0.93 | 8 | 855 | 867 | 2.92 | 2.92 | 2348 | 2361 | -0.55% |
| EP4/TP4 | 0.93 | 16 | 1125 | 1125 | 3.48 | 3.52 | 2898 | 2926 | -0.97% |
| EP4/TP4 | 0.93 | 24 | 1312 | 1297 | 3.63 | 3.61 | 3169 | 3140 | +0.92% |
| EP4/TP4 | 0.93 | 32 | 1517 | 1492 | 3.90 | 3.89 | 3508 | 3480 | +0.80% |
| DeepEP | 0.70 | 8 | 2299 | 2085 | 2.20 | 2.26 | 3424 | 3237 | +5.46% |
| DeepEP | 0.70 | 16 | 5706 | 5322 | 2.14 | 2.24 | 6798 | 6467 | +4.87% |
| DeepEP | 0.93 | 8 | 854 | 856 | 2.91 | 2.92 | 2343 | 2346 | -0.13% |
| DeepEP | 0.93 | 16 | 1124 | 1089 | 3.52 | 3.56 | 2925 | 2907 | +0.62% |
| DeepEP | 0.93 | 24 | 1353 | 1306 | 3.61 | 3.62 | 3199 | 3158 | +1.28% |
| DeepEP | 0.93 | 32 | 1609 | 1507 | 3.89 | 3.93 | 3595 | 3513 | +2.28% |

</div>
</div>

The largest TTFT reduction was **9.3%** with DeepEP at concurrency 8 and the 0.70 prefix label. In the EP4/TP4 case with the longer prefix at the same concurrency, TTFT rose by 12 ms. [Original timing table](https://github.com/user-attachments/assets/efc966d0-421e-4956-ad06-a44a625f1f5c)

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 700px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Examples | Output limit (tokens) | Accuracy | Error rate | Truncation rate |
| --- | --- | --- | --- | --- | --- |
| GSM8K | 1,319 | 2,048 | 96.82% | 0.00% | 0.00% |

</div>
</div>

The PR used a 2,048-token output cap for GSM8K. The 1017 evaluations in Sections 1–6 allowed 4,096 tokens. [PR accuracy result](https://github.com/user-attachments/assets/ae91c9ca-3d4d-40a6-a431-c9b1e5c52dc6)

## Performance Summary

### End-to-End Serving Performance

At concurrency 32 with a 61,440-token shared prefix, the tail graph deployment saved **348.40 ms** per request over the baseline. The FP8 Indexer configuration saved another **68.79 ms** over the tail graph run. MegaMoE then saved **365.87 ms**, mostly during generation, and MegaMHC saved another **117.06 ms**.

<div style="overflow-x: auto;">
<div style="min-width: 790px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Configuration | TTFT (ms) | TPOT (ms/token) | E2E (ms) | GSM8K | E2E reduction vs. §1 |
|---|---:|---:|---:|---:|---:|
| §1 Baseline | 1,392.72 | 4.873 | 3,882.58 | 96.82% | 0.00% |
| §2 + Tail graph | 904.55 | 5.146 | 3,534.18 | 96.97% | 8.97% |
| §3 + FP8 Indexer | 896.26 | 5.028 | 3,465.39 | 96.82% | 10.75% |
| §4 + MegaMoE | 905.23 | 4.294 | 3,099.52 | 96.82% | 20.17% |
| §5 + MegaMHC | 858.06 | 4.157 | 2,982.46 | 96.51% | 23.18% |

</div>
</div>

By Section 5, mean E2E had fallen **23.18%** from the Section 1 baseline. MegaMoE and MegaMHC together reduced E2E by **13.94%** relative to Section 3. We measured MegaGate separately on the newer draft build. At the same load it reduced E2E from 2,988.80 to 2,976.02 ms, a **0.43%** difference.

**Mean E2E by configuration (ms) and overall reduction**

The last column compares the final deployment (6B) with the baseline (1) at each workload. It includes all changes between deployments, including the DSpark update. To isolate MegaGate, compare 6B with 6A. For intermediate steps, compare Sections 2–5 at 0.93 and Sections 3–5 at 0.50 and 0.70, where the cache procedure changed after Section 2. Section 7 is awaiting measurements, and Section 8 uses a separate benchmark.

<div style="overflow-x: auto;">
<div style="min-width: 1170px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | 1 Baseline | 2 Tail graph | 3 Indexer | 4 MegaMoE | 5 MegaMHC | 6A Gate off | 6B Decode gate | E2E reduction (1 → 6B) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| 0.50 | 4 | 3156.70 | 2836.90 | 2803.87 | 2610.59 | 2537.04 | 2532.54 | 2512.59 | 20.40% |
| 0.50 | 8 | 4704.57 | 3690.45 | 3634.31 | 3281.08 | 3230.08 | 3259.66 | 3250.77 | 30.90% |
| 0.70 | 8 | 3201.38 | 2891.80 | 2843.57 | 2634.35 | 2539.49 | 2531.89 | 2520.52 | 21.27% |
| 0.70 | 16 | 5642.88 | 4459.50 | 4392.95 | 3957.93 | 3903.25 | 3941.65 | 3940.12 | 30.18% |
| 0.93 | 8 | 2665.46 | 2389.46 | 2412.35 | 2217.03 | 2134.11 | 2191.64 | 2104.33 | 21.05% |
| 0.93 | 16 | 3118.77 | 2834.79 | 2794.64 | 2523.34 | 2413.51 | 2421.43 | 2368.35 | 24.06% |
| 0.93 | 24 | 3564.93 | 3258.19 | 3208.13 | 2852.64 | 2763.94 | 2760.52 | 2705.05 | 24.12% |
| 0.93 | 32 | 3882.58 | 3534.18 | 3465.39 | 3099.52 | 2982.46 | 2988.80 | 2976.02 | 23.35% |

</div>
</div>

### GSM8K Accuracy

We used 64 threads and a 4,096-token output limit for Sections 1–6. Each score comes from one evaluation.

<div style="overflow-x: auto;">
<div style="min-width: 530px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Section | Configuration | Correct / total | Accuracy |
| --- | --- | --- | --- |
| 1 | Baseline | 1,277/1,319 | 96.82% |
| 2 | Tail graph | 1,279/1,319 | 96.97% |
| 3 | FP8 Indexer | 1,277/1,319 | 96.82% |
| 4 | MegaMoE | 1,277/1,319 | 96.82% |
| 5 | MegaMHC | 1,273/1,319 | 96.51% |
| 6A | MegaGate off | 1,276/1,319 | 96.74% |
| 6B | MegaGate on Decode | 1,278/1,319 | 96.89% |

</div>
</div>

The two MegaGate configurations answered 1,271 questions correctly in common. Five were correct only with the gate off and seven only with it on. Both runs completed without errors or truncation. The two-question difference leaves the direction of any repeatable accuracy effect uncertain.

## Appendix

### Measurement Methodology

Use SGLang’s `generated-shared-prefix` workload with one group, ten warm-up requests and seed `42 + shared_prefix_length + concurrency`. Start each revision with the worker settings in its section. For the controlled reruns, flush both workers directly before and after warm-up. Verify four successful responses per run and compare newly computed token counts at each concurrency.

For each matched comparison, E2E reduction equals `100 × (1 − treatment mean / control mean)`. A negative reduction means the request took longer.

### Run Order and Cache Validation

- **Sections 2–5, target 0.93.** We ran Section 2 separately and rotated the other three configurations across rounds in the order 3→4→5, 4→5→3 and 5→3→4. All four used the same host, 1017 checkpoint, server seed 42 and worker capacities, with request timing enabled. Sections 2–4 used the same archived DeepGEMM build. The 36 runs for Sections 3–5 covered 18,432 measured requests and 144 successful cache flushes. We repeated a full deployment after a Decode transfer failure and used only the replacement runs.
- **Sections 3–5, targets 0.50 and 0.70.** The earlier router flush failed to clear the workers, leaving the warm-up cache in place. The three stages processed matching new-token counts for each case. We retain these historical comparisons separately from the 0.93 rerun.
- **Section 6.** The 48 runs covered 21,504 measured requests and 192 successful flushes across the two settings on the same build. Request timing was disabled.

At each concurrency level in the 0.93 workload, we checked three runs each for Sections 2–5, 6A and 6B. All 18 runs had the same sequence of input lengths and the same number of newly computed tokens.

<div style="overflow-x: auto;">
<div style="min-width: 610px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Concurrency | Runs checked | New tokens per run | Actual hit rate |
| --- | --- | --- | --- |
| 8 | 18 | 2,297,533 | 93.308% |
| 16 | 18 | 2,246,505 | 93.447% |
| 24 | 18 | 2,274,134 | 93.372% |
| 32 | 18 | 2,298,688 | 93.305% |

</div>
</div>

### Software Revisions and Pull Requests

The revisions identify the builds used in each experiment. The linked PRs describe the implementations, which may have evolved since those runs.

<div style="overflow-x: auto;">
<div style="min-width: 760px; font-size: 15px;">

| Section | SGLang revision | SGLang reference |
|---|---|---|
| 1 · Baseline | [`fba287ba36`](https://github.com/sgl-project/sglang/commit/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6) | [Part I](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/) |
| 2 · Tail graph | `b6c13d767c` | [SGLang #51749](https://github.com/sgl-project/sglang/pull/51749) |
| 3 · FP8 Indexer | `77d752c6c3` | [SGLang #55269](https://github.com/sgl-project/sglang/pull/55269) |
| 4 · MegaMoE | `2b40a66282` | [SGLang #54934](https://github.com/sgl-project/sglang/pull/54934) |
| 5 · MegaMHC | `dbe57d15f7` | [SGLang #55218](https://github.com/sgl-project/sglang/pull/55218) |
| 6 · MegaGate | `71062a96b6` | — |
| 7 · KV prefetch | Pending | [SGLang #47919](https://github.com/sgl-project/sglang/pull/47919) · [SGLang #57007](https://github.com/sgl-project/sglang/pull/57007) |
| 8 · EPLB | PR benchmark | [SGLang #50710](https://github.com/sgl-project/sglang/pull/50710) |

</div>
</div>

The standalone [MegaMHC operator benchmark](https://github.com/sgl-project/DeepGEMM/pull/172) in Section 5 used SGLang `228171847a` as its baseline and DeepGEMM `f0b23797` for the kernel.

**DeepGEMM build.** We started from [`cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681`](https://github.com/sgl-project/DeepGEMM/commit/cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681), which includes SM90 MegaMoE ([#176](https://github.com/sgl-project/DeepGEMM/pull/176)). We cherry-picked the [SM90 MegaMHC and MegaGate changes](https://github.com/SYChen123/DeepGEMM/compare/6cff459f91d2561f442517f5c092f1a2be0e10d6...6fea0144b9cb9ef308f313962b0d7dc3252dc829) and adapted the mHC host dispatch to this base. [DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205) provides both builds on the [`codex/dsv41-h200-sm90-repro` branch](https://github.com/JIANGBOFENG/DeepGEMM/tree/codex/dsv41-h200-sm90-repro).

For Section 5 (experiment `25d73959`), check out [`1d310dcb9f`](https://github.com/JIANGBOFENG/DeepGEMM/commit/1d310dcb9f993b0427cac630949191b6330f5a41) and leave MegaGate disabled. For both arms of Section 6 (experiment `54263939`), use [`857cb9921b`](https://github.com/JIANGBOFENG/DeepGEMM/commit/857cb9921b9a0f6ebad0f4567713399e1323bc32), which adds persistent execution for small, aligned MegaGate projections. At the selected revision, run `bash build_sgl_deep_gemm.sh` from the repository root and install the wheel from `dist/`.

## Reproduction

Use the 1017 checkpoint on one eight-H200 host. For Sections 5 and 6, follow the [checkout and wheel build instructions in DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205) before launching either worker. In each terminal, set `MODEL` to the checkpoint directory and supply the same `SGLANG_ADMIN_API_KEY` through the environment. The commands use `bond0` for Gloo and NCCL. Set `RUN_DIR` to a fresh, existing output directory for each run and `GSM8K_PATH` to the 1,319-question test set.

### Prefill and Decode Launch Commands

Choose one pair of commands. Run Prefill and Decode in separate terminals, then start the router in a third terminal. Use a clean shell for each deployment so flags from a previous run cannot carry over.

<details>
<summary>Section 1 · Baseline Prefill launch command</summary>

```bash
GLOO_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=0,1,2,3 \
MC_TE_METRIC=1 MC_TE_METRIC_INTERVAL_SECONDS=1 MC_SLICE_SIZE=262144 \
MC_INTRA_NVLINK=true MC_INTRANODE_NVLINK=true \
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 \
SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3"}' \
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120 \
sglang serve --model-path "$MODEL" --trust-remote-code --language-model-only \
  --tp 4 --ep 4 --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --moe-runner-backend humming --moe-a2a-backend none \
  --speculative-algorithm DSPARK --swa-full-tokens-ratio 0.05 --watchdog-timeout 1200 \
  --detokenizer-worker-num 8 --tokenizer-worker-num 8 --engram-config '{"placement":"cpu"}' \
  --enable-prefill-cp --cp-strategy interleave --enable-decoder-swa-bounded-replay \
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
  --cuda-graph-backend-prefill disabled \
  --max-running-requests 256 --mem-fraction-static 0.85 --disaggregation-bootstrap-port 8761 \
  --host 127.0.0.1 --dist-init-addr 127.0.0.1:5557 --port 30011
```

</details>

<details>
<summary>Section 1 · Baseline Decode launch command</summary>

```bash
GLOO_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=4,5,6,7 \
MC_TE_METRIC=1 MC_TE_METRIC_INTERVAL_SECONDS=1 MC_SLICE_SIZE=262144 \
MC_INTRA_NVLINK=true MC_INTRANODE_NVLINK=true \
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 \
SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3"}' \
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120 \
sglang serve --model-path "$MODEL" --trust-remote-code --language-model-only \
  --tp 4 --ep 4 --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
  --moe-runner-backend humming --moe-a2a-backend none \
  --speculative-algorithm DSPARK --swa-full-tokens-ratio 0.05 --watchdog-timeout 1200 \
  --detokenizer-worker-num 8 --tokenizer-worker-num 8 --engram-config '{"placement":"cpu"}' \
  --attn-dp-size 4 --enable-dp-lm-head --cuda-graph-max-bs-decode 256 \
  --max-running-requests 384 --mem-fraction-static 0.8 \
  --host 127.0.0.1 --dist-init-addr 127.0.0.1:5757 --port 30012
```

</details>

For Sections 2–5, start from the baseline commands and apply each section’s changes in order. Starting with Section 2, set `--random-seed 42 --speculative-num-draft-tokens 6` on both workers and `--max-total-tokens` to `13147136` on Prefill and `9927680` on Decode. Add `--enable-metrics --enable-request-time-stats-logging` to both workers for the Section 2 rerun and the 0.93 reruns in Sections 3–5.

For the Section 6 comparison, use the builds listed under **Software Revisions and Pull Requests**. The commands below run 6B. To run 6A, change only `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1` to `0` in the Decode command. Restart both workers and the router between deployments.

<details>
<summary>Section 6 · Shared Prefill launch command for 6A and 6B</summary>

```bash
GLOO_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=0,1,2,3 \
MC_TE_METRIC=1 MC_TE_METRIC_INTERVAL_SECONDS=1 MC_SLICE_SIZE=262144 \
MC_INTRA_NVLINK=true MC_INTRANODE_NVLINK=true \
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 \
SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3"}' \
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120 \
SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1 \
SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL=1 SGLANG_OPT_DEEPGEMM_MEGA_GATE=0 \
sglang serve --model-path "$MODEL" --trust-remote-code --language-model-only \
  --tp 4 --ep 4 --disaggregation-mode prefill --disaggregation-transfer-backend mooncake \
  --moe-runner-backend deep_gemm --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --swa-full-tokens-ratio 0.05 --watchdog-timeout 1200 \
  --detokenizer-worker-num 8 --tokenizer-worker-num 8 --engram-config '{"placement":"cpu"}' \
  --random-seed 42 --max-total-tokens 13147136 --speculative-num-draft-tokens 6 \
  --enable-prefill-cp --cp-strategy interleave --enable-decoder-swa-bounded-replay \
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 \
  --cuda-graph-backend-prefill breakable --enable-decoder-tail-cuda-graph \
  --cuda-graph-max-bs-prefill 16384 --cuda-graph-prefill-max-context 1024000 \
  --max-running-requests 256 --mem-fraction-static 0.85 --disaggregation-bootstrap-port 8761 \
  --host 127.0.0.1 --dist-init-addr 127.0.0.1:5557 --port 30011
```

</details>

<details>
<summary>Section 6B · Decode launch command with MegaGate enabled</summary>

```bash
GLOO_SOCKET_IFNAME=bond0 NCCL_SOCKET_IFNAME=bond0 CUDA_VISIBLE_DEVICES=4,5,6,7 \
MC_TE_METRIC=1 MC_TE_METRIC_INTERVAL_SECONDS=1 MC_SLICE_SIZE=262144 \
MC_INTRA_NVLINK=true MC_INTRANODE_NVLINK=true \
SGLANG_MOONCAKE_CUSTOM_MEM_POOL=INTRA_NODE_NVLINK SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1 \
SGLANG_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"float8e4m3"}' \
SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120 \
SGLANG_OPT_DSV41_SM90_FP8_INDEX_DECODE=1 SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1 \
SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE=1 SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 \
sglang serve --model-path "$MODEL" --trust-remote-code --language-model-only \
  --tp 4 --ep 4 --disaggregation-mode decode --disaggregation-transfer-backend mooncake \
  --moe-runner-backend deep_gemm --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --swa-full-tokens-ratio 0.05 --watchdog-timeout 1200 \
  --detokenizer-worker-num 8 --tokenizer-worker-num 8 --engram-config '{"placement":"cpu"}' \
  --random-seed 42 --max-total-tokens 9927680 --speculative-num-draft-tokens 6 \
  --attn-dp-size 4 --enable-dp-lm-head --cuda-graph-max-bs-decode 256 \
  --max-running-requests 384 --mem-fraction-static 0.8 \
  --host 127.0.0.1 --dist-init-addr 127.0.0.1:5757 --port 30012
```

</details>

### Router Launch Command

<details>
<summary>Shared router launch command</summary>

```bash
python -m sglang_router.launch_router --pd-disaggregation \
  --prefill-policy round_robin --decode-policy round_robin \
  --prefill http://127.0.0.1:30011 8761 --decode http://127.0.0.1:30012 \
  --host 127.0.0.1 --port 8009 --disable-circuit-breaker
```

</details>

### Performance Benchmark

The example uses the 0.93 workload at concurrency 24. The seed is `42 + 61440 + 24 = 61506`. For other cases, use the lengths, request count and concurrency from the workload table in the Background section. Set both `--num-prompts` and `--gsp-prompts-per-group` to the request count.

<details>
<summary>Clear both worker caches before warm-up</summary>

```bash
curl -sS -i -X POST 'http://127.0.0.1:30011/flush_cache?timeout=60' \
  -H "Authorization: Bearer $SGLANG_ADMIN_API_KEY"
curl -sS -i -X POST 'http://127.0.0.1:30012/flush_cache?timeout=60' \
  -H "Authorization: Bearer $SGLANG_ADMIN_API_KEY"
```

</details>

<details>
<summary>Serving benchmark · 61,440 shared tokens, concurrency 24</summary>

```bash
python -m sglang.benchmark.serving \
  --backend sglang --host 127.0.0.1 --port 8009 --model "$MODEL" \
  --dataset-name generated-shared-prefix --gsp-num-groups 1 \
  --num-prompts 512 --gsp-prompts-per-group 512 \
  --gsp-system-prompt-len 61440 --gsp-question-len 4096 --gsp-output-len 512 \
  --max-concurrency 24 --seed 61506 --warmup-requests 10 --flush-cache \
  --output-details --output-file "$RUN_DIR/metrics.jsonl" --disable-tqdm
```

</details>

The CLI sends its post-warm-up `--flush-cache` request to the router. The controlled measurements used a benchmark callback that issued the two direct worker requests above again after warm-up, before the first measured request. Check that both workers actually clear their caches at each boundary. A router response of HTTP 206 occurred in the historical runs when both workers returned 401. Such runs belong to the warm-cache group.

### Accuracy Evaluation

<details>
<summary>GSM8K accuracy command · Sections 1–6</summary>

```bash
sgl-eval run gsm8k --base-url http://127.0.0.1:8009/v1 \
  --num-threads 64 --max-tokens 4096 --from-dataset "$GSM8K_PATH" \
  --out-dir "$RUN_DIR/gsm8k"
```

</details>
