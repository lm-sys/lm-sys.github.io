---
title: "Optimizing DeepSeek-V4.1-Flash on H200 with SGLang PD Disaggregation — Part II"
author: "Bofeng Jiang, Bingjia Wang, Siyuan Chen, Jincong Chen, Xiangxiang Gao, Yongxu Ai, Kaixin Shen, Jingtong Wu, Chunmao Zhu and Jiangming Yang — Ant International AI Infra Team"
date: "December 14, 2026"
previewImg: /images/blog/deepseek-v41-flash-h200-1p1d/cover.png
description: "On eight H200s, mean end-to-end latency for DeepSeek-V4.1-Flash fell 21.05–24.12% at a target cache hit rate of 0.93. Historical comparisons at 0.50 and 0.70 showed reductions of 20.40–30.90% with less control over cache state."
type: blog
---

**SGLang base commit** [`fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6`](https://github.com/sgl-project/sglang/commit/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6) · **Checkpoint** DeepSeek-V4.1-Flash-1017 · **Hardware** 8 × NVIDIA H200

**Upstream status (December 18, 2026).** Sections 2–7 use experimental builds. Several SGLang changes are still under review, and Section 7 also uses a modified KV transfer protocol. To reproduce Sections 1–6, use the [pinned revisions](#software-revisions-and-pull-requests) and their matching flags. SGLang `main` alone does not include the full setup. The EPLB fix in Section 8 has merged.

## TL;DR

In our [previous H200 study](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/), we reduced the work needed to process long prompts. Here we look at what still makes users wait for the first token and for each token that follows. We ran DeepSeek-V4.1-Flash with SGLang in a 1P1D configuration, with four H200s for Prefill and four for Decode. On one host, we targeted repeated kernel launches in the Prefill tail, redundant key reads during speculative verification, and the cost of routing tokens, running experts and mixing residual streams. We also studied how to overlap KV transfers across hosts and how to rebalance experts when one GPU receives more work than its peers.

With cache state controlled at each stage, our final 1P1D configuration reduced mean end-to-end latency (E2E) by **21.05–24.12%** versus the baseline across four workloads at a target hit rate of 0.93. The four historical comparisons at 0.50 and 0.70 showed **20.40–30.90%** reductions. At those two hit rates, the workers retained the warm-up cache in Sections 3–5. We report the two-host AgentX replay and the independent expert load balancing benchmark separately.

- **Tail CUDA graphs.** Replaying the Prefill tail cuts CPU kernel launches. Across eight workloads, the graph deployment reduced mean E2E by **8.60–21.56%** versus the baseline. We also fixed the seed and KV capacity and explicitly set the same DSpark verification window that the baseline inferred.
- **FP8 Decode Indexer.** During DSpark verification, eligible queries from the same request share a key tile unpacked from the FP4 cache and score it in FP8. With the 61,440-token prefix, the new configuration lowered time per output token (TPOT) at all four concurrency levels. E2E fell **1.42–1.95%** at concurrency 16, 24 and 32 but **rose 0.96%** at concurrency 8, where the first batch waited longer for its first token.
- **MegaMoE.** Fusing dispatch, expert computation and combination reduced mean E2E by **8.10–11.08%** over the Indexer configuration at four concurrency levels with the 61,440-token prefix.
- **MegaMHC.** Fusing residual mixing and normalization at sublayer boundaries reduced E2E over MegaMoE by **3.11–4.35%** at 0.93 and **1.38–3.60%** at 0.50 and 0.70.
- **MegaGate.** Fusing expert routing with dispatch preparation on Decode reduced mean E2E by **0.04–3.98% in all eight cases relative to the 6A control**, which used the same updated DSpark draft with MegaGate off.
- **HiCache Linker.** Prefill started before the handshake completed, and Decode received cached and newly computed KV blocks in parallel. In a separate two-host AgentX replay at concurrency 96, adding PD coordination to the optimized engine reduced mean time to first token (TTFT) by **4.80%** and median TTFT by **9.36%**.
- **Expert parallel load balancing (EPLB).** Transferring E8M0 scales as bytes allows experts to move across ranks. The merged PR’s independent Prefill benchmark reported up to **9.3% lower TTFT** with balancing enabled.


## Background

### Revisiting Our Previous H200 Optimizations

In our first study, requests queued on the Prefill worker while Decode still had cache capacity. We aligned BF16 Indexer score widths, scored only eligible candidates and fused the score epilogue. Larger Prefill chunks and reduce-scatter for MoE outputs reduced overhead elsewhere. Bounded replay let late decoder layers reuse compressed history and reconstruct sliding-window state over a short tail. [Part I](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/)

With fewer tokens left to process in the tail, we looked at the cost of launching its kernels. Meanwhile, Decode still scores a long history during speculative verification, and both workers route tokens through experts. We measured how client latency changed as we optimized each stage in turn.

### Serving Architecture and Measurement Setup

![Prefill and Decode placement across eight H200 GPUs](/images/blog/deepseek-v41-flash-h200-1p1d/topology.svg)

*Figure 1. In Sections 1–6, one Prefill worker and one Decode worker share eight H200s. The dashed arrows show where each change runs in the measured configurations.*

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
| Target input / output | 65,536 / 512 tokens |

Tensor parallelism (TP) partitions tensor operations and expert parallelism (EP) distributes experts across each worker’s four GPUs. Prefill uses interleaved context parallelism (CP) to split the prompt. Decode uses four attention data-parallel (DP) replicas.

The table gives target hit rates, prefix lengths and suffix lengths. We calculate the actual hit rate by dividing the number of reused Prefill tokens by the measured input token count for each run.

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


**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 550px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | TTFT (ms) | TPOT (ms/token) | E2E (ms) |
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

Our Prefill worker keeps the prefix layers in a breakable CUDA graph and captures separate graphs for supported tail row counts. At startup, the worker prepares those graphs. At request time it selects a matching bucket, refreshes its valid-row metadata and replays the graph. Request-dependent attention and KV metadata updates run in eager breaks. Interleaved CP makes the mapping from local rows to global token positions important, including for the hidden states consumed by DSpark. [SGLang PR #51749](https://github.com/sgl-project/sglang/pull/51749)

![Prefill selects a captured tail graph or falls back to eager execution](/images/blog/deepseek-v41-flash-h200-1p1d/tail-graph.svg)

*Figure 3. Prefill captures supported tail sizes at startup. Each request supplies the valid rows and their global positions.*

The PR includes before-and-after timelines for tail graph replay. The timings below cover the entire request. [Before capture](https://github.com/user-attachments/assets/95b785aa-67b8-4b01-bb3c-e7a908df5e3b) · [After capture](https://github.com/user-attachments/assets/89188070-2a1f-416d-8560-5f313e305158)

**Server setup.** On Prefill, replace the disabled backend with `--cuda-graph-backend-prefill breakable --enable-decoder-tail-cuda-graph`. Set `--cuda-graph-max-bs-prefill 16384 --cuda-graph-prefill-max-context 1024000`. Keep Humming on both workers. For the rerun, set `--random-seed 42 --speculative-num-draft-tokens 6` on both workers and `--max-total-tokens` to `13147136` on Prefill and `9927680` on Decode.

**Baseline.** Section 1 used the same checkpoint with bounded replay enabled and Prefill graph capture disabled. Both workers automatically resolved the [DSpark verification window](https://github.com/sgl-project/sglang/blob/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6/python/sglang/srt/arg_groups/speculative_hook.py#L986-L1010) to six tokens (γ = 5). Setting `--speculative-num-draft-tokens 6` explicitly kept that window unchanged. The baseline chose the seed and KV capacities automatically (14,363,392 tokens on Prefill and 11,144,192 on Decode). The rerun fixed `--random-seed` and `--max-total-tokens` and enabled metrics and request timing. The reported reductions reflect all of these deployment changes. We cannot attribute the full improvement to tail graph capture alone.

We deployed the tail graph configuration three times and ran all eight workloads on each deployment. The 24 runs covered 10,752 measured requests. All 96 direct cache flushes on the two workers succeeded.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT (ms) | TTFT (ms) | Before TPOT (ms/token) | TPOT (ms/token) | Before E2E (ms) | E2E (ms) | E2E reduction |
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

Across all eight workloads, TTFT fell while TPOT rose. The shorter wait for the first token outweighed the extra generation time, reducing mean E2E by **8.60–21.56%**. At 0.93 and concurrency 32, the first token arrived **488.17 ms** sooner. Generating the remaining tokens took **139.77 ms** longer, leaving a net saving of **348.40 ms** per request.

**Checking the TPOT increase.** We also repeated the baseline with Prefill graphs disabled on the same eight GPUs, matching the seed, KV limits, verification window, DeepGEMM build and instrumentation to the Section 2 settings. We tested the two configurations in separate batches. With graphs enabled, TPOT was still **3.90–7.78% higher** across the eight workloads. We also saw less queueing at higher concurrency. At 0.50 and concurrency 8, mean Prefill queue time fell from **1,416.69 to 646.88 ms**, while mean Prefill compute time fell from **1,418.20 to 1,103.54 ms**. Faster Prefill may leave more requests active on Decode at once. We did not isolate the cause of the TPOT increase.

At 0.93 and concurrency 32, generating the remaining tokens still took nearly three quarters of the total request time. We turned to the Decode Indexer, which repeatedly reads the same keys when DSpark verifies several proposed tokens together.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | Baseline | 96.82% | Tail graph | 1,279/1,319 | 96.97% | +0.15 |

</div>
</div>

All 1,319 GSM8K requests completed successfully. The reported accuracy includes one response truncated at the 4,096-token limit.

## 3. Accelerating the Decode Indexer with FP8 and Key Reuse

### 3.1 FP8 Indexer Scoring

The Indexer ranks compressed history positions before sparse attention reads them. On Prefill, [SGLang #50719](https://github.com/sgl-project/sglang/pull/50719) added DeepGEMM FP8 scoring on Hopper for layers that select the full top-k or publish candidate blocks. We also enabled FP8 scoring for layers that consume those blocks ([#49066](https://github.com/sgl-project/sglang/pull/49066)).

On Decode, our SM90 path uses the existing quantization scales to produce an E4M3 query and a scale for each head. The paged scorer can then use FP8 operands while DSpark keeps its packed FP4 key cache.

The FP8 Decode work spans three open PRs. [#55269](https://github.com/sgl-project/sglang/pull/55269) contains the SM90 index-K kernels and tests. [#58718](https://github.com/sgl-project/sglang/pull/58718) builds on those kernels to reuse expanded keys across layers during ordinary Decode. It excludes PD and speculative decoding. The independent DSpark path in [#58719](https://github.com/sgl-project/sglang/pull/58719) groups eligible verification rows and scores long contexts in FP8 directly from the packed cache.

### 3.2 Key Reuse Across Verification Queries

During DSpark verification, several query rows from the same request score the same history. [SGLang #49068](https://github.com/sgl-project/sglang/pull/49068) lets those rows share a key tile unpacked into BF16. Our experimental branch combines that reuse with FP8 scoring while preserving each row’s causal limit. In the measured revision, masked calls use the [balanced scorer](https://github.com/sgl-project/sglang/pull/47387) because each row can have different candidate positions.

![Eligible DSpark verification rows share a key tile for FP8 scoring](/images/blog/deepseek-v41-flash-h200-1p1d/indexer.svg)

*Figure 4. Eligible verification rows reuse a key tile while retaining independent scores and selections.*

**Independent GPU profile.** We profiled an earlier version of our experiment branch against its baseline on four H200s (TP4/EP4) with 64K input tokens, 2K output tokens, a warmed shared prefix (94.92% hit rate) and seed 11. Both configurations used SM90 FP8 Prefill and greedy DSpark decoding with block size 5 and EOS ignored. We captured three verification steps while all 64 concurrent requests were decoding. The table sums paged scoring events per rank per step, excluding query preparation and other kernels. Enabling FP8 and grouping together reduced that time by **19.55%**.

<div style="overflow-x: auto;">
<div style="min-width: 570px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Scoring path | Balanced (ms) | Grouped (ms) | Total (ms) |
|---|---:|---:|---:|
| BF16, grouping off | 19.957 | 0.000 | 19.957 |
| FP8, grouping on | 12.844 | 3.211 | 16.055 |

</div>
</div>

**Server setup.** Keep the tail graph enabled. Set `SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1` on Prefill. On Decode, set `SGLANG_OPT_DSV41_SM90_FP8_INDEX_DECODE=1` for FP8 scoring and `SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE=1` for same-request key reuse. The [FP8 scoring switch](https://github.com/JIANGBOFENG/sglang/blob/4a2515a1bfa8e4bb54f77dfb16a3fdbabf174aae/python/sglang/srt/environ.py#L2370) is specific to the experiment and its reproduction branch. SGLang `main` has no equivalent switch. Following [upstream review](https://github.com/sgl-project/sglang/pull/55269#issuecomment-7479240557), [#58719](https://github.com/sgl-project/sglang/pull/58719) selects FP8 automatically for eligible SM90 verification groups based on shape and context length.

**Baseline.** We compared this configuration with the Section 2 tail graph rerun. The results combine the effects of Prefill candidate scoring, Decode FP8 scoring and verification key reuse.

At 0.93, we measured the two configurations in separate batches on the same host, with identical server seeds, KV cache capacities and cache flushes before and after warm-up. At 0.50 and 0.70, the tail graph runs cleared the warm-up cache and the Indexer runs retained it.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT (ms) | TTFT (ms) | Before TPOT (ms/token) | TPOT (ms/token) | Before E2E (ms) | E2E (ms) | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.50 | 4 | 1213.51 | 1179.26 | 3.177 | 3.180 | 2836.90 | 2803.87 | +1.16%† |
| 0.50 | 8 | 2148.10 | 2105.44 | 3.018 | 2.990 | 3690.45 | 3634.31 | +1.52%† |
| 0.70 | 8 | 1094.76 | 1088.96 | 3.517 | 3.430 | 2891.80 | 2843.57 | +1.67%† |
| 0.70 | 16 | 2653.34 | 2589.29 | 3.535 | 3.530 | 4459.50 | 4392.95 | +1.49%† |
| 0.93 | 8 | 503.30 | 551.72 | 3.691 | 3.641 | 2389.46 | 2412.35 | -0.96% |
| 0.93 | 16 | 645.61 | 632.39 | 4.284 | 4.231 | 2834.79 | 2794.64 | +1.42% |
| 0.93 | 24 | 755.59 | 783.43 | 4.897 | 4.745 | 3258.19 | 3208.13 | +1.54% |
| 0.93 | 32 | 904.55 | 896.26 | 5.146 | 5.028 | 3534.18 | 3465.39 | +1.95% |

</div>
</div>

† At 0.50, mean E2E was **1.16%** lower at concurrency 4 and **1.52%** lower at 8. At 0.70, it was **1.67%** lower at concurrency 8 and **1.49%** lower at 16. These differences include the change in cache state, so we cannot isolate the contribution of the Indexer from these four comparisons.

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

**Limits of the FP8 results.** An [earlier DSpark patch](https://github.com/sgl-project/sglang/pull/58719) also changed masked scoring. Across four restart pairs on four H200s, mean steady Decode throughput fell 10.73% at 4K input and concurrency 1 but rose 11.75% at 64K and concurrency 64. The 4K runs had only one request per seed and varied widely.

In [ordinary Decode tests](https://github.com/sgl-project/sglang/pull/58718) on 61 LongBench v2 prompts, an earlier build averaged 3.28 percentage points below baseline over three restarts. In a later two-run comparison on the same prompts, the baseline and the revised FP8 path both averaged 50.82%. The earlier gap remains unexplained. Neither comparison measures long-document accuracy in this 1P1D deployment.

## 4. Fusing Expert Computation and Communication with MegaMoE

Tokens assigned to remote experts must reach the owning ranks, pass through the expert projections and return for a weighted combination. Materializing and copying intermediate tensors between these stages adds work to both Prefill and Decode.

The routed experts use MXFP4 weights. To run them through MegaMoE on Hopper, our SGLang build repacks the checkpoint weights into DeepGEMM's SM90 layout at load time. During inference it quantizes activations to FP8 in the symmetric communication buffer and invokes the fused MoE kernel. The kernel combines token dispatch, expert computation and the return of expert outputs. Writing quantized inputs directly into the communication buffer avoids a separate staging copy.

[SGLang #54934](https://github.com/sgl-project/sglang/pull/54934) uses the SM90 kernel from [deepseek-ai/DeepGEMM #473](https://github.com/deepseek-ai/DeepGEMM/pull/473), ported to the SGLang fork in [sgl-project/DeepGEMM #176](https://github.com/sgl-project/DeepGEMM/pull/176).

![SM90 MegaMoE weight layout and activation dispatch](/images/blog/deepseek-v41-flash-h200-1p1d/megamoe.svg)

*Figure 5. Expert weights are repacked once. Each batch supplies fresh quantized activations to the fused MoE path.*

**Server setup.** On both workers, select `--moe-runner-backend deep_gemm --moe-a2a-backend megamoe`. Use a DeepGEMM build with the SM90 FP8-activation/MXFP4-weight kernel.

**Baseline.** Section 3 uses the Humming runner and the `none` all-to-all backend. We kept its Indexer settings and switched both workers to MegaMoE.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT (ms) | TTFT (ms) | Before TPOT (ms/token) | TPOT (ms/token) | Before E2E (ms) | E2E (ms) | E2E reduction |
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

The SM90 kernel computes the updated residual streams, the next mixing coefficients and the RMS-normalized input at this boundary. Our SGLang build invokes it after communication has restored the rows owned by each rank.

![MegaMHC fuses post-mixing and pre-mixing at a sublayer boundary](/images/blog/deepseek-v41-flash-h200-1p1d/megamhc.svg)

*Figure 6. A fused boundary combines the residual update after attention with preparation of the feed-forward input.*

**Single-H200 operator benchmark.** DeepGEMM measured one mHC boundary using synthetic activations and the layer-0 feed-forward mHC and RMSNorm weights. Hidden size was 5,120, with four residual streams and 20 Sinkhorn iterations. Each entry is the median of four process medians. [DeepGEMM #172](https://github.com/sgl-project/DeepGEMM/pull/172)

<div style="overflow-x: auto;">
<div style="min-width: 630px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Tokens per rank | SGLang boundary (µs) | MegaMHC boundary (µs) | Speedup |
|---:|---:|---:|---:|
| 32 | 17.298 | 12.079 | 1.432× |
| 4,096 | 207.206 | 148.262 | 1.398× |

</div>
</div>

**Server setup.** These commands require the [pinned SGLang and DeepGEMM builds](#software-revisions-and-pull-requests). Stock SGLang does not support these experimental switches. The [Section 5](https://github.com/JIANGBOFENG/sglang/blob/f715fa169a8f4bae45a3a406ef978ce0dc4b6a2d/python/sglang/srt/environ.py#L2338-L2339) and [Section 6](https://github.com/JIANGBOFENG/sglang/blob/632ee70201435752cd83f5a81eea2e7db3fd13e6/python/sglang/srt/environ.py#L2338-L2339) revisions use separate switches. Set `SGLANG_OPT_DSV41_MEGA_MHC_SM90_PREFILL=1` on Prefill and `SGLANG_OPT_DSV41_MEGA_MHC_SM90_DECODE=1` on Decode. For Section 5, set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=0` on both workers.

[SGLang PR #55218](https://github.com/sgl-project/sglang/pull/55218) has since combined the two MegaMHC switches. On that PR, set `SGLANG_OPT_DSV41_MEGA_MHC_SM90=1` on both workers. This single switch defaults to off and covers CP Prefill, Decode and DSpark verification on SM90. [Upstream review](https://github.com/sgl-project/sglang/pull/55218#issuecomment-7650563020) also proposed enabling MegaMHC automatically on supported GPUs.

**Baseline.** Section 4 has MegaMoE enabled on both workers. For this step we added the SM90 MegaMHC port and kept MegaGate off. [DeepGEMM kernel PR #172](https://github.com/sgl-project/DeepGEMM/pull/172)

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 940px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT (ms) | TTFT (ms) | Before TPOT (ms/token) | TPOT (ms/token) | Before E2E (ms) | E2E (ms) | E2E reduction |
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

With MegaMHC enabled, the model answered four fewer GSM8K questions correctly (1,273 vs. 1,277 out of 1,319), a drop of **0.30 percentage points**. We evaluated each configuration once, so we cannot tell whether this difference would persist across runs.

## 6. Accelerating Expert Routing with MegaGate

A router matrix multiplication produces expert scores for each token. Top-k selection then produces the expert IDs and routing weights needed for dispatch. On eligible SM90 shapes, the MegaGate kernel in [DeepGEMM PR #201](https://github.com/sgl-project/DeepGEMM/pull/201) writes routing outputs directly into MegaMoE buffers. The fused pre-dispatch path writes FP8 activations and their scales into the same buffer, avoiding a second quantization step. MegaGate also extends the persistent execution path to smaller aligned projections used by the draft model and allows eligible draft-extension calls to use the same routing path.

![MegaGate prepares routing metadata and quantized inputs for dispatch](/images/blog/deepseek-v41-flash-h200-1p1d/megagate.svg)

*Figure 7. On supported shapes the gate can populate both routing metadata and quantized inputs for dispatch.*

**Server setup.** Keep the MegaMoE backend and enable MegaMHC on both workers. Set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=0` on Prefill throughout. On Decode, start a separate deployment with the same variable set to `0` for 6A and `1` for 6B. Alternate the order across three pairs, A→B, B→A, A→B.

**Baseline.** Both configurations use the same updated DSpark draft implementation and enable MegaMHC on both workers. **6A** disables MegaGate everywhere. **6B** enables it on Decode only. We use 6A as the control because Section 5 used a different draft implementation. [DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205)

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 1040px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | Before TTFT (ms) | TTFT (ms) | Before TPOT (ms/token) | TPOT (ms/token) | Before E2E (ms) | E2E (ms) | E2E reduction | Pairs faster |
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

Decode-only MegaGate reduced mean E2E in **all eight cases relative to 6A**. Individual runs were faster in **18 of 24 pairs**. At 0.93, concurrency 16 and 24 improved in every pair. At concurrency 8 the mean gain was larger, but only two pairs improved.

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 900px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Baseline | Baseline accuracy | Configuration | Correct / total | Accuracy | Change (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| GSM8K | 6A · Gate off | 96.74% | 6B · Decode only | 1,278/1,319 | 96.89% | +0.15 |

</div>
</div>

## 7. Overlapping Prefill and KV Transfers with HiCache Linker

**We measured all three configurations on the original experimental checkout. The [public port](https://github.com/JIANGBOFENG/sglang/pull/1) has passed isolated CPU checks only. We have yet to run the full SGLang test suite or replay this two-host GPU workload on the port.**

For this experiment, we ran Prefill and Decode on separate hosts with four H200s each. Decode could now receive KV blocks from two sources. A dedicated 1 TiB RDMA memory pool held reusable prefixes, and Prefill supplied the remaining tokens. We used separate network interfaces for pool traffic and direct Prefill-to-Decode transfers.

### 7.1 Starting Prefill Before the Handshake Completes

Prefill can start computing before Decode reports its destination addresses and cached prefix length. If computation finishes first, Prefill prepares the transfer metadata and holds the send until the information arrives. The sender then skips the prefix already available to Decode and queues the remaining KV blocks without waiting for the scheduler’s next poll. [SGLang PR #58039](https://github.com/sgl-project/sglang/pull/58039) implements this deferred send for Mooncake and NIXL.

### 7.2 Restoring the Prefix While Prefill Sends the Suffix

Decode first checks its local radix cache. For reusable blocks missing locally, it reserves device slots and asks Linker to fetch the blocks asynchronously from Mooncake. [SGLang PR #47919](https://github.com/sgl-project/sglang/pull/47919) adds this restore path.

Within a restore, each component needs keys, destination pointers and byte counts. Linker submits one GET to an I/O worker and prepares the next component while the read is in flight. It checks the current read before submitting the next one. [SGLang PR #57007](https://github.com/sgl-project/sglang/pull/57007) pipelines this preparation.

In the basic Linker path, Prefill waits for Decode to confirm how much of the prefix it restored before sending the remaining KV blocks. For the replay, we changed the handshake so Decode publishes destination addresses as soon as it allocates the slots. The Mooncake pool can then write the cached prefix over one network interface while Prefill sends the suffix and sliding-window state over another. Decode waits for both transfers to finish before reading the data. We ported this coordination logic to our SGLang fork in [JIANGBOFENG/sglang #1](https://github.com/JIANGBOFENG/sglang/pull/1).

<div style="overflow-x: auto;">
<div style="min-width: 760px;">

![The basic path finishes restoring the prefix before the direct transfer. In the replay, the Mooncake pool and Prefill write to Decode in parallel.](/images/blog/deepseek-v41-flash-h200-1p1d/decode-prefetch.svg)

</div>
</div>

*Figure 8. Linker overlaps GET preparation with the preceding read. Publishing the destination addresses early also lets Decode receive the prefix and suffix in parallel.*

**Server setup.** On both workers, set [`--disaggregation-decode-allocation-policy early`](https://github.com/JIANGBOFENG/sglang/blob/6ce1161550536d6cd3d21bbf2ff8d11ea0eeefd0/python/sglang/srt/arg_groups/fields/disagg.py#L59-L64) (the default) and enable `--enable-unified-cache-external-linker`. Early allocation is available on SGLang `main`. Publishing the addresses early and splitting the transfer require the [fork changes](https://github.com/JIANGBOFENG/sglang/pull/1).

Point both workers at the same Mooncake store and set `"load_mode":"prefetch"` and `"prefetch_async_lookup":true` in `--unified-cache-external-linker-config`. On Prefill, add `--optimistic-prefill-attempts 1`. On Decode, enable `--disaggregation-decode-enable-radix-cache` and set `"decode_prefetch":true` in the Linker configuration. The fork includes this option, also proposed in [SGLang #47919](https://github.com/sgl-project/sglang/pull/47919). The GET pipeline requires no separate switch.

### 7.3 AgentX Replay on Two Hosts

**Workload.** We used AgentX to replay [SemiAnalysis’s public full-context traces](https://github.com/SemiAnalysisAI/agentx-harness/blob/master/docs/tutorials/weka-trace.md#loading-from-huggingface-no-download-required) (WEKA Full) at concurrency 96. WEKA refers to the trace format. We measured latency on the same two H200 hosts with identical requests and send times across all three configurations. Each configuration contributed **12,000 requests** during minutes 10–60 of the replay.

**Replay configurations.** The replay baseline used the original two-host setup. **Engine only** added the serving engine optimizations while retaining the original handoff between Prefill and Decode. **Engine + PD coordination** kept the same optimized engine, started Prefill before the handshake finished and let Decode receive the prefix and suffix in parallel.

Both tables compare the coordinated run with **engine only**. The reductions include the combined effect of the changes in Sections 7.1 and 7.2.

<div style="overflow-x: auto;">
<div style="min-width: 850px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Metric | Replay baseline | Engine only | Engine + PD coordination | TTFT reduction |
| --- | ---: | ---: | ---: | ---: |
| Mean TTFT (ms) | 2,260.16 | 788.78 | 750.96 | +4.80% |
| P50 TTFT (ms) | 1,226.09 | 336.02 | 304.56 | +9.36% |
| P90 TTFT (ms) | 4,104 | 1,407 | 1,345 | +4.36% |
| P95 TTFT (ms) | 8,583 | 2,297 | 2,224 | +3.20% |

| Metric | Replay baseline | Engine only | Engine + PD coordination | TPOT reduction |
| --- | ---: | ---: | ---: | ---: |
| Mean TPOT (ms/token) | 13.04 | 11.00 | 10.95 | +0.43% |
| P50 TPOT (ms/token) | 13.07 | 10.92 | 10.90 | +0.18% |
| P95 TPOT (ms/token) | 17.53 | 14.84 | 14.60 | +1.57% |

</div>
</div>

The replay reports percentages separately from the rounded latencies shown here.

Median TTFT showed the largest relative improvement, falling from **336.02 to 304.56 ms (9.36%)**. Mean TTFT fell by **37.82 ms (4.80%)** and P95 TTFT by **73 ms (3.20%)**. Mean TPOT fell by **0.43%**, from 11.00 to 10.95 ms/token.

## 8. Enabling Expert Parallel Load Balancing for MXFP4 Models

This section uses the independent Prefill benchmarks from the merged [SGLang PR #50710](https://github.com/sgl-project/sglang/pull/50710). We report these results separately from the single-host 1P1D measurements and the two-host AgentX replay.

When routing concentrates tokens on one rank, the other ranks can finish early and wait for it. Expert parallel load balancing (EPLB) can move an expert to another rank as routing demand changes. With the Humming backend, an expert's weights can carry E8M0 scale tensors. NCCL's point-to-point interface lacked a mapping for that dtype, so a cross-rank migration could fail. The merged fix sends and receives a byte view of each scale tensor. The view shares its storage with the original tensor and preserves every encoded scale. A two-rank regression verified byte equality across local reordering, cross-rank transfers and repeated migrations.

![EPLB transfers E8M0 scales as bytes between ranks](/images/blog/deepseek-v41-flash-h200-1p1d/eplb.svg)

*Figure 9. The transfer changes how NCCL views the scale buffer. The expert on the destination rank reads the original E8M0 values.*

**Server setup.** The PR’s Humming example enables balancing on Prefill with `--enable-eplb --eplb-algorithm auto --eplb-rebalance-num-iterations 10`. It collects routing statistics with `--expert-distribution-recorder-mode stat --expert-distribution-recorder-buffer-size 10`. The byte-view fix applies automatically during migration.

**Baseline.** Each row compares the same Prefill deployment with EPLB disabled and enabled. We calculated E2E reductions from the rounded latencies in the PR. The timings measure the effect of enabling load balancing. The byte-equality regression checks that the scales survive migration.

**Performance results**

<div style="overflow-x: auto;">
<div style="min-width: 1190px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Prefill case | Target hit rate | Concurrency | Before TTFT (ms) | TTFT (ms) | Before TPOT (ms/token) | TPOT (ms/token) | Before E2E (ms) | E2E (ms) | E2E reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EP4/TP4 (a2a=none) | 0.70 | 8 | 2085 | 2018 | 2.27 | 2.26 | 3243 | 3171 | +2.22% |
| EP4/TP4 (a2a=none) | 0.70 | 16 | 5300 | 5180 | 2.30 | 2.25 | 6474 | 6330 | +2.22% |
| EP4/TP4 (a2a=none) | 0.93 | 8 | 855 | 867 | 2.92 | 2.92 | 2348 | 2361 | -0.55% |
| EP4/TP4 (a2a=none) | 0.93 | 16 | 1125 | 1125 | 3.48 | 3.52 | 2898 | 2926 | -0.97% |
| EP4/TP4 (a2a=none) | 0.93 | 24 | 1312 | 1297 | 3.63 | 3.61 | 3169 | 3140 | +0.92% |
| EP4/TP4 (a2a=none) | 0.93 | 32 | 1517 | 1492 | 3.90 | 3.89 | 3508 | 3480 | +0.80% |
| EP4/TP4 (a2a=deepep) | 0.70 | 8 | 2299 | 2085 | 2.20 | 2.26 | 3424 | 3237 | +5.46% |
| EP4/TP4 (a2a=deepep) | 0.70 | 16 | 5706 | 5322 | 2.14 | 2.24 | 6798 | 6467 | +4.87% |
| EP4/TP4 (a2a=deepep) | 0.93 | 8 | 854 | 856 | 2.91 | 2.92 | 2343 | 2346 | -0.13% |
| EP4/TP4 (a2a=deepep) | 0.93 | 16 | 1124 | 1089 | 3.52 | 3.56 | 2925 | 2907 | +0.62% |
| EP4/TP4 (a2a=deepep) | 0.93 | 24 | 1353 | 1306 | 3.61 | 3.62 | 3199 | 3158 | +1.28% |
| EP4/TP4 (a2a=deepep) | 0.93 | 32 | 1609 | 1507 | 3.89 | 3.93 | 3595 | 3513 | +2.28% |

</div>
</div>

Enabling EPLB reduced E2E in **9 of 12 configurations**, including all four cases at the 0.70 target hit rate. The largest TTFT reduction was **9.3%** with DeepEP at concurrency 8 and a target hit rate of 0.70. At the same concurrency with a target hit rate of 0.93, TTFT rose by 12 ms with `a2a=none` and 2 ms with `a2a=deepep`. See the [timing table under Speed Tests and Profiling in #50710](https://github.com/sgl-project/sglang/pull/50710#issue-6415442155).

**Accuracy results**

<div style="overflow-x: auto;">
<div style="min-width: 700px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Dataset | Examples | Output limit (tokens) | Accuracy | Error rate | Truncation rate |
| --- | --- | --- | --- | --- | --- |
| GSM8K | 1,319 | 2,048 | 96.82% | 0.00% | 0.00% |

</div>
</div>

The [GSM8K result in SGLang #50710](https://github.com/sgl-project/sglang/pull/50710#issue-6415442155) used a 2,048-token output cap, compared with 4,096 tokens in Sections 1–6. The published result does not specify whether EPLB was enabled.

## Performance Summary

### End-to-End Serving Performance

On one eight-H200 host, the final configuration reduced mean E2E by **21.05–24.12%** versus Section 1 across the four cache-controlled workloads at 0.93. At concurrency 32 with a 61,440-token shared prefix, mean E2E fell from **3,882.58 to 2,976.02 ms (23.35%)**. The four historical comparisons at 0.50 and 0.70 showed **20.40–30.90%** reductions. Cache state varied across those stages because the router flush left warm-up data on the workers in Sections 3–5.

<div style="overflow-x: auto;">
<div style="min-width: 760px;">

![Mean latency at concurrency 32 with a 61,440-token shared prefix. The final configuration saved 497.73 ms before the first token and 408.83 ms during generation.](/images/blog/deepseek-v41-flash-h200-1p1d/latency-breakdown.svg)

</div>
</div>

*Figure 10. Each bar splits mean E2E into time to first token and the time spent generating the remaining tokens (E2E minus TTFT). The final configuration saved **906.56 ms** per request, with **497.73 ms** saved before the first token and **408.83 ms** after it.* The last bar includes both the DSpark update and MegaGate. The table below separates the two steps.

<div style="overflow-x: auto;">
<div style="min-width: 790px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Configuration | TTFT (ms) | TPOT (ms/token) | E2E (ms) | GSM8K | E2E reduction vs. §1 |
|---|---:|---:|---:|---:|---:|
| §1 Baseline | 1,392.72 | 4.873 | 3,882.58 | 96.82% | 0.00% |
| §2 + Tail graph | 904.55 | 5.146 | 3,534.18 | 96.97% | 8.97% |
| §3 + FP8 Indexer | 896.26 | 5.028 | 3,465.39 | 96.82% | 10.75% |
| §4 + MegaMoE | 905.23 | 4.294 | 3,099.52 | 96.82% | 20.17% |
| §5 + MegaMHC | 858.06 | 4.157 | 2,982.46 | 96.51% | 23.18% |
| §6A Updated DSpark, gate off | 871.73 | 4.143 | 2,988.80 | 96.74% | 23.02% |
| **§6B + MegaGate** | **894.99** | **4.072** | **2,976.02** | **96.89%** | **23.35%** |

</div>
</div>

**Mean E2E by configuration (ms) and overall reduction**

Compare **6A with 6B** to measure the effect of MegaGate. Both use the updated DSpark draft. At 0.93 and concurrency 32, enabling MegaGate on Decode reduced mean E2E by **0.43%**. At concurrency 8, mean E2E rose from 2,134.11 ms in Section 5 to 2,191.64 ms in 6A before falling to 2,104.33 ms in 6B.

At 0.50 with concurrency 8 and 0.70 with concurrency 16, 6B was faster than 6A but slower than Section 5. The last column compares 6B directly with Section 1. This includes the change from Section 5 to 6A, which the per-optimization percentages omit.

<div style="overflow-x: auto;">
<div style="min-width: 1190px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Target hit rate | Concurrency | 1 Baseline | 2 Tail graph | 3 Indexer | 4 MegaMoE | 5 MegaMHC | 6A Gate off | 6B Gate on | E2E reduction (1 → 6B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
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

**§7 · Two-host AgentX replay, concurrency 96**

On the original experimental checkout, we evaluated PD coordination on a two-host deployment using the AgentX replay at concurrency 96. With the engine optimizations already enabled, overlapping Prefill computation and KV transfers further reduced mean TTFT by **4.80%** and median TTFT by **9.36%**.

<div style="overflow-x: auto;">
<div style="min-width: 700px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Configuration | Mean TTFT (ms) | P50 TTFT (ms) | Mean TPOT (ms/token) |
|---|---:|---:|---:|
| Baseline | 2,260.16 | 1,226.09 | 13.04 |
| Engine optimizations | 788.78 | 336.02 | 11.00 |
| + PD coordination | **750.96** | **304.56** | **10.95** |

</div>
</div>

The replay uses a different deployment topology and request schedule, so we report its results separately.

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

For Sections 1–6, use SGLang’s `generated-shared-prefix` workload with one group, ten warm-up requests and seed `42 + shared_prefix_length + concurrency`. Start each revision with the worker settings in its section. For the controlled reruns, flush both workers directly before and after warm-up. Verify four successful responses per run and compare newly computed token counts at each concurrency.

For each matched comparison, E2E reduction equals `100 × (1 − treatment mean / control mean)`. A negative reduction means the request took longer.

### Run Order and Cache Validation

- **Sections 2–5, target 0.93.** We ran Section 2 separately and rotated the other three configurations across rounds in the order 3→4→5, 4→5→3 and 5→3→4. All four used the same host, 1017 checkpoint, server seed 42 and worker capacities, with request timing enabled. Sections 2–4 used the same archived DeepGEMM build. The 36 runs for Sections 3–5 covered 18,432 measured requests and 144 successful cache flushes. We repeated a full deployment after a Decode transfer failure and used only the replacement runs.
- **Sections 3–5, targets 0.50 and 0.70.** The earlier router flush failed to clear the workers, leaving the warm-up cache in place. The three stages processed matching new-token counts for each case. We retain these historical comparisons separately from the 0.93 rerun.
- **Section 6.** The 48 runs covered 21,504 measured requests and 192 successful flushes across the two settings on the same build. Request timing was disabled.

At each concurrency level in the 0.93 workload, we checked three runs each for Sections 2–5, 6A and 6B. All 18 runs had the same sequence of input lengths and the same number of newly computed tokens.

<div style="overflow-x: auto;">
<div style="min-width: 850px; font-size: 15px; font-variant-numeric: tabular-nums;">

| Concurrency | Runs checked | Input tokens per run | Newly computed Prefill tokens per run | Actual hit rate |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 18 | 34,333,885 | 2,297,533 | 93.308% |
| 16 | 18 | 34,282,857 | 2,246,505 | 93.447% |
| 24 | 18 | 34,310,486 | 2,274,134 | 93.372% |
| 32 | 18 | 34,335,040 | 2,298,688 | 93.305% |

</div>
</div>

### Software Revisions and Pull Requests

For Sections 1–6, use the linked **Public checkout** hashes from our [reproduction branch](https://github.com/JIANGBOFENG/sglang/tree/codex/dsv41-flash-h200-1p1d-repro). Each public revision has the same source tree as its corresponding experimental revision. For Section 7, the link points to the merge of the public port into our fork. For Section 8, it points to the upstream EPLB merge.

<div style="overflow-x: auto;">
<div style="min-width: 930px; font-size: 15px;">

| Section | Public checkout | References | Upstream status (Dec 18, 2026) |
|---|---|---|---|
| 1 · Baseline | [`fba287ba36`](https://github.com/JIANGBOFENG/sglang/commit/fba287ba3613bb3d0d997b1c655bcaddd6f1e2d6) | [Part I](https://www.lmsys.org/blog/2026-11-05-deepseek-v41-h200-pd-optimization/) | Base revision |
| 2 · Tail graph | [`1266091adb`](https://github.com/JIANGBOFENG/sglang/commit/1266091adbcd7ac0e042f44ce19d577f4c33a9e4) | [SGLang #51749](https://github.com/sgl-project/sglang/pull/51749) | SGLang open |
| 3 · FP8 Indexer | [`4a2515a1bf`](https://github.com/JIANGBOFENG/sglang/commit/4a2515a1bfa8e4bb54f77dfb16a3fdbabf174aae) | [SGLang #50719](https://github.com/sgl-project/sglang/pull/50719) · [#49066](https://github.com/sgl-project/sglang/pull/49066) · [#49068](https://github.com/sgl-project/sglang/pull/49068)<br>[#55269](https://github.com/sgl-project/sglang/pull/55269) · [#58718](https://github.com/sgl-project/sglang/pull/58718) · [#58719](https://github.com/sgl-project/sglang/pull/58719) | Prefill and BF16 key reuse merged<br>All three FP8 Decode PRs open |
| 4 · MegaMoE | [`11a5dc8b5c`](https://github.com/JIANGBOFENG/sglang/commit/11a5dc8b5cb3ca5d7bdab354fbfbe8463f511957) | [SGLang #54934](https://github.com/sgl-project/sglang/pull/54934) · [deepseek-ai/DeepGEMM #473](https://github.com/deepseek-ai/DeepGEMM/pull/473) · [sgl-project/DeepGEMM #176](https://github.com/sgl-project/DeepGEMM/pull/176) | SGLang and #473 open, #176 merged |
| 5 · MegaMHC | [`f715fa169a`](https://github.com/JIANGBOFENG/sglang/commit/f715fa169a8f4bae45a3a406ef978ce0dc4b6a2d) | [SGLang #55218](https://github.com/sgl-project/sglang/pull/55218) · [DeepGEMM #172](https://github.com/sgl-project/DeepGEMM/pull/172) · [#205](https://github.com/sgl-project/DeepGEMM/pull/205) | SGLang open, #172 merged, #205 open |
| 6 · MegaGate | [`632ee70201`](https://github.com/JIANGBOFENG/sglang/commit/632ee70201435752cd83f5a81eea2e7db3fd13e6) | [DeepGEMM #201](https://github.com/sgl-project/DeepGEMM/pull/201) · [#205](https://github.com/sgl-project/DeepGEMM/pull/205) | Both DeepGEMM PRs open |
| 7 · HiCache Linker | [`6ce1161550`](https://github.com/JIANGBOFENG/sglang/commit/6ce1161550536d6cd3d21bbf2ff8d11ea0eeefd0) | [SGLang #58039](https://github.com/sgl-project/sglang/pull/58039) · [SGLang #47919](https://github.com/sgl-project/sglang/pull/47919) · [SGLang #57007](https://github.com/sgl-project/sglang/pull/57007) · [Fork #1](https://github.com/JIANGBOFENG/sglang/pull/1) | Three SGLang PRs open, port merged in our fork only |
| 8 · EPLB | [`3e0c3c36b2`](https://github.com/sgl-project/sglang/commit/3e0c3c36b25ebf21b78732738908614002767967) | [SGLang #50710](https://github.com/sgl-project/sglang/pull/50710) | Merged upstream |

</div>
</div>

The standalone [MegaMHC operator benchmark](https://github.com/sgl-project/DeepGEMM/pull/172) in Section 5 used an internal SGLang checkout as its baseline and [DeepGEMM `f0b23797`](https://github.com/sgl-project/DeepGEMM/commit/f0b237979daae09c82541ba58873c872d9495d43) for the kernel.

**DeepGEMM build.** We started from [`cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681`](https://github.com/sgl-project/DeepGEMM/commit/cc0f53ee5e7dd8219a26cb018ef4ecd7708ba681), which includes SM90 MegaMoE ([#176](https://github.com/sgl-project/DeepGEMM/pull/176)). We cherry-picked the [SM90 MegaMHC and MegaGate changes](https://github.com/SYChen123/DeepGEMM/compare/6cff459f91d2561f442517f5c092f1a2be0e10d6...6fea0144b9cb9ef308f313962b0d7dc3252dc829) and adapted the mHC host dispatch to this base. [DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205) provides both builds on the [`codex/dsv41-h200-sm90-repro` branch](https://github.com/JIANGBOFENG/DeepGEMM/tree/codex/dsv41-h200-sm90-repro).

For Section 5, check out [`1d310dcb9f`](https://github.com/JIANGBOFENG/DeepGEMM/commit/1d310dcb9f993b0427cac630949191b6330f5a41) and leave MegaGate disabled. For both arms of Section 6, use [`857cb9921b`](https://github.com/JIANGBOFENG/DeepGEMM/commit/857cb9921b9a0f6ebad0f4567713399e1323bc32), which adds persistent execution for small, aligned MegaGate projections. At the selected revision, run `bash build_sgl_deep_gemm.sh` from the repository root and install the wheel from `dist/`.

## Reproduction

The commands below cover Sections 1–6. Use the 1017 checkpoint on one eight-H200 host. The [environment setup guide](https://github.com/JIANGBOFENG/sglang/blob/codex/dsv41-flash-h200-1p1d-repro/REPRODUCE.md#install-the-section-6-environment) uses Section 6 as its example. Before installing SGLang, check out the [public revision](#software-revisions-and-pull-requests) for the section you want to reproduce.

Sections 2–4 used the same archived DeepGEMM wheel. For Section 5, build DeepGEMM at `1d310dcb9f`. For both 6A and 6B, use `857cb9921b`. Follow the [build instructions in DeepGEMM #205](https://github.com/sgl-project/DeepGEMM/pull/205) and install the same wheel on both workers.

In each terminal, set `MODEL` to the checkpoint directory and supply the same `SGLANG_ADMIN_API_KEY` through the environment. The commands use `bond0` for Gloo and NCCL. Set `RUN_DIR` to a fresh, existing output directory for each run and `GSM8K_PATH` to the 1,319-question test set.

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

For the Section 6 comparison, use the builds listed under **Software Revisions and Pull Requests**. The commands below run 6B on the pinned revisions. They use the experiment’s FP8 Indexer switch and separate Prefill and Decode MegaMHC switches. The unified switch in [SGLang #55218](https://github.com/sgl-project/sglang/pull/55218) has no effect on these revisions. To run 6A, change only `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1` to `0` in the Decode command. Restart both workers and the router between deployments.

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

We use SGLang’s `generated-shared-prefix` workload with a [benchmark entry point](https://github.com/JIANGBOFENG/sglang/blob/abe03ca40c227d0c972d819b9fd82be562113e86/benchmark/dsv41_h200_1p1d/benchmark_runner.py) that flushes both workers directly before and after warm-up. When reproducing an earlier revision, obtain this script separately from the reproduction branch.

The following example uses a 61,440-token shared prefix, a 4,096-token request suffix, a target output length of 512 tokens and concurrency 24. The benchmark seed is `42 + 61440 + 24 = 61506`.

<details>
<summary>Serving benchmark · 61,440 shared tokens, concurrency 24</summary>

```bash
python benchmark/dsv41_h200_1p1d/benchmark_runner.py \
  --backend sglang --host 127.0.0.1 --port 8009 --model "$MODEL" \
  --dataset-name generated-shared-prefix --gsp-num-groups 1 \
  --num-prompts 512 --gsp-prompts-per-group 512 \
  --gsp-system-prompt-len 61440 --gsp-question-len 4096 --gsp-output-len 512 \
  --max-concurrency 24 --seed 61506 --warmup-requests 10 --flush-cache \
  --output-details --output-file "$RUN_DIR/metrics.jsonl" --disable-tqdm
```

</details>

Verify that both `VERIFIED_INITIAL_FLUSH` and `VERIFIED_WORKER_FLUSH` report HTTP 200 for the Prefill and Decode workers. Each controlled run should produce four successful cache flushes.

For other workloads, adjust the prefix length, suffix length, concurrency and request count according to the workload table in the Background section. Set both `--num-prompts` and `--gsp-prompts-per-group` to the request count and use `42 + shared_prefix_length + concurrency` as the seed.

### Accuracy Evaluation

<details>
<summary>GSM8K accuracy command · Sections 1–6</summary>

```bash
sgl-eval run gsm8k --base-url http://127.0.0.1:8009/v1 \
  --num-threads 64 --max-tokens 4096 --from-dataset "$GSM8K_PATH" \
  --out-dir "$RUN_DIR/gsm8k"
```

</details>

### Section 7 · Two-Host Replay

Check out [`6ce1161550`](https://github.com/JIANGBOFENG/sglang/commit/6ce1161550536d6cd3d21bbf2ff8d11ea0eeefd0) in [our SGLang fork](https://github.com/JIANGBOFENG/sglang). Run one four-GPU Prefill worker and one four-GPU Decode worker on separate hosts. On each host, dedicate one RDMA interface to the 1 TiB Mooncake store and pass the other GPU-local interfaces to `--disaggregation-ib-device`. See [Section 7 of the reproduction guide](https://github.com/JIANGBOFENG/sglang/blob/6ce1161550536d6cd3d21bbf2ff8d11ea0eeefd0/REPRODUCE.md#7-hicache-linker-with-split-pd-transfers) for the supported layouts and launch settings.

To compare transfer policies in the public port, keep the Prefill, radix cache and Linker settings fixed. On Decode, set `decode_pool_share` to `0` for direct transfer, `50` to query up to half the eligible missing FULL pages (rounded down), or `100` to query all of them. These percentages refer to page counts. The three configurations in Section 7.3 compare engine and PD optimizations, so they do not correspond to these three share values.

For a comparable run, choose a public full-context WEKA dataset and replay it with AgentX at concurrency 96. Keep the requests and send times fixed across configurations. Collect TTFT and TPOT over minutes 10–60 and compare the coordinated run with the engine-only run.

Matching our 12,000-request window exactly requires the same dataset revision, request selection and send schedule. The [public port](https://github.com/JIANGBOFENG/sglang/pull/1) provides the implementation and CPU checks.

## Acknowledgments

Special thanks to [BBuf](https://github.com/BBuf) and [pachi-33](https://github.com/pachi-33) for supporting this work. We also thank the [SGLang](https://github.com/sgl-project/sglang) community for the disaggregated serving framework, the [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) contributors for their work on Hopper kernels, and the [Mooncake](https://github.com/kvcache-ai/Mooncake) team for the KV transfer engine.

Contact: [Bofeng Jiang](https://github.com/JIANGBOFENG) — [1506692951@qq.com](mailto:1506692951@qq.com).
