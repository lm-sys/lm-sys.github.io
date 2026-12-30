---
title: "High-Throughput DeepSeek-V4.1-Flash Serving on H200"
author: "Huaiyu Jiang, Ted Ming, Eva Ma, Elio Fang, Sonny Zhou (Atlas Cloud Inference Optimization Team)"
date: "December 30, 2026"
previewImg: /images/blog/deepseek-v41-flash-h200-throughput/cover.png
ogImage: /images/blog/deepseek-v41-flash-h200-throughput/cover.png
description: "Fused FP4 MoE kernels, efficient sparse attention indexing, and load-aware speculative decoding."
type: blog
---
*Fused FP4 MoE kernels, efficient sparse attention indexing, and load-aware speculative decoding.*

## TL;DR

We rewrote the slowest GPU kernels of DeepSeek-V4.1-Flash for H200 and serve them with SGLang. Our best results:

- **24.0K tok/s of Decode output** (230 concurrent requests at 75K context) **and 109K tok/s of Prefill input** (uncached 12.7K prompts) in SGLang's own benchmark tool, each from one worker with four GPUs.
- **Up to 27% more Decode throughput** than SGLang main at 75K context: 22%, 26% and 27% at concurrency 64, 128 and 230.
- **14% more Prefill throughput** than SGLang main, at 12.7K and at 75K input.
- **57% more Decode and 33% more Prefill throughput** than main without fused communication (FlashInfer with NCCL), at concurrency 230 and at 12.7K input.
- **Up to 21% more Decode throughput when the model explains source code**, against the faster of main's two draft block lengths, 3 and 5.
- **Sparse attention indexer up to 16.9× faster** on Decode than in SGLang v1.0.0. At 75K context and concurrency 230, that alone cut a step from 48.5 to 36.0 ms.
- **FP4 expert layer up to 1.47× faster** on Decode from the new compute kernel. On Prefill, fused communication and larger tiles then made the layer another **1.40×** faster.
- **No visible loss of accuracy.** GSM8K stayed within the range of repeated runs at every step.

Main runs on the same hardware, with one Prefill and one Decode worker; its commits are listed under Measurement Setup. Its fastest path for the experts is DeepGEMM's MegaMoE, which also fuses communication with compute. The indexer and expert layer results come from separate tests. They compare with SGLang v1.0.0, except the 1.40×, which comes on top of our own FP4 kernel with NCCL. Main has since sped up its own Decode indexer, so the gain over current main is smaller (Section 3.5).

![Bar charts of Decode throughput at 75K context and Prefill throughput at 12.7K input for two configurations of SGLang main and three with our pull requests. With our expert kernels and indexers, Decode reaches 23,979 tokens per second and Prefill 109.0K.](/images/blog/deepseek-v41-flash-h200-throughput/throughput_by_configuration.svg)

*Figure 1. Throughput of the configurations in Section 5, measured with SGLang's benchmark tool. The draft block length is 5 except in the last row.*

### How It Works

![Overview of one Prefill and one Decode worker. Rows pass through the indexer and the experts. Each of the five changes is drawn next to what it replaces.](/images/blog/deepseek-v41-flash-h200-throughput/overview.svg)

*Figure 2. The five changes in one Prefill and one Decode worker, schematic. Copper marks rows, navy marks weights, history and the work on them, and grey marks the state before.*

Two parts of the model take up much of a Decode step. The experts are stored in FP4, which Hopper's tensor cores cannot multiply. The indexer in front of sparse attention scores a history that grows with every token. We changed five things:

- **Rebuild the expert kernels around FP4 weights (Section 1).** Converting the experts to FP8 would double the bytes read from memory. Like FlashInfer's kernel, ours keep the weights in FP4 in HBM. They differ in how the work is cut up. The Decode kernel puts up to 64 rows of an expert into one tile, so most weights are fetched only once per step. The Prefill kernel instead uses each widened weight for as many rows as possible. Against FlashInfer's kernel, a Decode step became **14–17%** shorter at 32–60 requests per GPU, and Prefill throughput rose by **11%**.
- **Fuse communication with compute (Section 2).** NCCL makes dispatch, compute and combine wait for each other. We replaced its collectives with small kernels that write straight into the other GPUs' memory over NVLink. Each row goes only to the GPUs that need it, and work on it starts as soon as it arrives. The results are summed in a fixed order, so repeated runs are bitwise identical. Serving throughput rose by **7.6–9.0%** on Decode and by up to **6.9%** on Prefill.
- **Share reads in the Decode indexer (Section 3).** The verification rows of a request look at almost the same history, so the new kernel reads it once for four rows. The last four indexer layers score only the blocks they are allowed to choose from. A step at 75K context now takes about as long as one at 2K.
- **Select while scoring in the Prefill indexer (Section 3).** Twelve rows share one read of the history, and the kernel keeps a short list per row instead of writing out every score. A fast FP16 pass filters, and FP32 decides the close cases. The kernel is **2.1×** faster on average. A whole Prefill step became only **0–5%** shorter, because the expert layers dominate it.
- **Choose the draft length by load (Section 4).** Decode drafts 5 tokens per step when the GPUs have few requests and 3 when they have many. Output speed rose by **16–19%** for a single request, and at concurrency 128–230 it stayed within about 2% of always drafting 3.

The gains of the five parts cannot be added up. Each was measured with and without that one change, on builds that differ from section to section. SGLang main has improved in the same places since, so only Section 5 compares with it.

All five changes are open as pull requests to SGLang: [#63046](https://github.com/sgl-project/sglang/pull/63046) for the experts and their communication, [#63043](https://github.com/sgl-project/sglang/pull/63043) for the Decode indexer, [#63044](https://github.com/sgl-project/sglang/pull/63044) for the Prefill indexer and [#63045](https://github.com/sgl-project/sglang/pull/63045) for the draft length. Section 7 explains how to run them.

## Measurement Setup


| Setting                    | Value                                                                                                                                                     |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hardware                   | NVIDIA H200 SXM. Runs marked 1P1D use one Prefill and one Decode engine with four GPUs each. The others use a single four-GPU engine                      |
| Checkpoint                 | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), FP4 expert weights. Every configuration quantizes the expert inputs to FP8, which is not SGLang's default on Hopper |
| Parallelism                | Experts split over the four GPUs of an engine (EP4), attention data-parallel over the same four (DP4)                                                     |
| Speculative decoding       | DSpark with block length 3, so 4 verification rows per request. Section 4 switches between 3 and 5. The benchmark-tool runs of Section 5 use 5 unless stated                                                        |
| Framework for Sections 1–4 | SGLang v1.0.0 with the kernels of the preceding sections, plus other changes that are the same on both sides of each comparison                           |
| Section 5, benchmark tool  | SGLang main at commit [`a856b04998`](https://github.com/sgl-project/sglang/commit/a856b04998), default settings, with and without the four pull requests |
| Section 5, code and prose  | SGLang main at commit [`89cc193fdd`](https://github.com/sgl-project/sglang/commit/89cc193fdd537e2b2ddbe41880a72fdb01091b59) with its three optional indexer switches on, with and without our kernels |


A **row** is one token position computed in a step. A Decode GPU with 60 requests processes 240 rows. With EP4, every GPU sees the rows of all four GPUs and computes those routed to its own 96 experts. Concurrency counts requests over all four Decode GPUs.

The "other changes" are open or since-merged SGLang pull requests and smaller fixes of ours. In Sections 2–4 they include [#55218](https://github.com/sgl-project/sglang/pull/55218), which enables MegaMHC on Hopper, on both sides of each comparison. They were added over time. This is why the "before" of one section is not the "after" of the previous one. Compare within a table, not between tables.

We report the **step time** next to throughput. Output speed also depends on how predictable the text is, because that decides how many drafted tokens are accepted. Step time does not. Our prompts ask for essays (Section 2), explanations of source code (Section 3), or code and everyday tasks (Section 4). The model accepted between 2.4 and 3.3 tokens per step on them.

Serving comparisons in Sections 1–3 have at least two runs per build. We alternated between the builds, or ran them side by side and then swapped their GPUs. In Section 4, each setting was started once and every point was measured three times; block length 3 was started twice. Per-kernel timings replay inputs captured from a running server. Where a number comes from a single run, we say so.

## 1. Expert Kernels That Read FP4 Directly

### 1.1 Why Not Convert to FP8?

Hopper's tensor cores take FP8 operands. The simple way to run FP4 experts is to convert them to FP8 when the model loads. That doubles the bytes read from HBM. At Decode batch sizes most experts have few rows, so there is little arithmetic per weight, and reading the weights sets the pace.

Our kernels keep FP4 in HBM and widen it to FP8 just before the multiply. WGMMA takes one operand from shared memory and can take the other from registers. The weights are the register operand, so the widened form never has to be stored. A lookup with the `prmt` instruction expands four weights at a time and applies their block exponent in the same step.

Keeping the weights in FP4 is not new. The scheme follows [Humming](https://github.com/vllm-project/humming), and FlashInfer's FP8×MXFP4 kernel for Hopper, the baseline of this section, also stores them in FP4. Our kernels differ in how the rows of an expert are cut into tiles, how the work is spread over warps, and how often a weight is fetched and widened.

Decode and Prefill put very different loads on this scheme, so each has its own kernel.

### 1.2 Decode: One Pass over the Weights

With 32 requests per GPU, a Decode step routes 512 rows, 128 from each of the four GPUs, over the experts. Routing is skewed: the hottest expert on a GPU receives about 78 rows on average, and many receive only a few.

The FlashInfer configuration chosen by autotuning splits the rows of an expert into tiles of 16. Autotuning uses uniform routing, where that is a good choice. With real routing, a hot expert is split into several tiles, and each tile pulls the expert's 12.5 MB of up-projection weights from L2 again.

![Left: three tiles of 16 rows each fetch the 12.5 MB of weights of an expert. Right: one tile with all 48 rows fetches them once.](/images/blog/deepseek-v41-flash-h200-throughput/expert_tiles.svg)

*Figure 3. One popular expert with 48 rows, schematic.*

Our kernel is built around reading each weight once:

- **Tiles of up to 64 rows.** Most experts fit in one tile, so their weights are fetched once. The WGMMA width is 16, 32 or 64, whichever is the smallest that fits.
- **One persistent CTA per SM.** Each CTA claims work from an atomic counter. Experts are sorted by row count, so the hot ones start first and the small ones fill the gaps at the end.
- **Specialized warps.** One warp loads data, 16 warps widen and multiply, and three warps quantize the activation between the up and down projections. The down projection of an expert starts as soon as its own up projection is done.
- **Reordered columns.** An inner product does not depend on column order. We permute the columns at load time so that the 32 weights a thread holds from one row share one exponent, and one table lookup setup serves all of them.

![Left: in checkpoint order, the 32 weights a thread holds come from four groups with four exponents. Right: after the columns are reordered, all 32 share one exponent.](/images/blog/deepseek-v41-flash-h200-throughput/weight_columns.svg)

*Figure 4. The weights one thread holds from 128 columns of a weight row, schematic. The input columns are reordered in the same way, so the result does not change.*


| Rows over four GPUs | Requests per GPU | FlashInfer | Ours     | Speedup |
| -------------------: | ----------------: | ----------: | --------: | -------: |
| 128                 | 8                | 259.6 µs   | 196.0 µs | 1.32×   |
| 256                 | 16               | 366.2 µs   | 273.5 µs | 1.34×   |
| 512                 | 32               | 504.1 µs   | 363.6 µs | 1.39×   |
| 640                 | 40               | 557.6 µs   | 379.3 µs | 1.47×   |
| 1,024               | 64               | 607.6 µs   | 420.8 µs | 1.44×   |


*One expert layer on one GPU, without communication, on captured inputs.*

![Grouped bars of the expert layer time for five row counts. Our kernel is 1.32 to 1.47 times faster than FlashInfer.](/images/blog/deepseek-v41-flash-h200-throughput/expert_layer_by_rows.svg)

*Figure 5. The layer times of the table above.*

At 512 rows, about 79 of the 96 experts on a GPU receive rows. One pass over their weights at HBM speed takes about 365 µs by our estimate. The kernel reaches that, so little is left to gain there. The design does not carry over to Prefill: at 8,192 rows it is 1.68× *slower* than FlashInfer.

### 1.3 Prefill: Reuse Every Widened Weight

A Prefill step routes 8,192 rows. Popular experts receive hundreds of them. Each weight is now multiplied many times per read, and the limit moves from HBM to the tensor cores and the widening work in front of them. The Prefill kernel is derived from [Humming](https://github.com/vllm-project/humming). For popular experts it uses clusters of two CTAs, and each CTA multiplies 128 rows by 256 weight rows, so one widened weight serves many rows. Experts with at most 32 rows go to a separate launch with small tiles. These weights are rearranged at load time too: the up and gate rows of a channel are stored close together, so one tile computes both. On captured steps of 8,192 rows, the layer took 1,087 µs instead of 1,350 µs with FlashInfer (1.24×).

### 1.4 Serving Results


| Workload                             | FlashInfer   | Ours         | Change |
| ------------------------------------ | ------------: | ------------: | ------: |
| Decode step, 1 request per GPU       | 15.6 ms      | 13.9 ms      | −11.1% |
| Decode step, 32 requests per GPU     | 41.1 ms      | 34.6 ms      | −15.9% |
| Decode step, 40 requests per GPU     | 47.3 ms      | 39.3 ms      | −17.0% |
| Decode step, 60 requests per GPU     | 51.3 ms      | 44.0 ms      | −14.3% |
| Prefill, 12.7K inputs, all GPUs busy | 85,600 tok/s | 94,600 tok/s | +10.6% |
| Prefill, 2K inputs, all GPUs busy    | 84,500 tok/s | 94,000 tok/s | +11.3% |


*Single four-GPU engines. Decode used short contexts. Prefill counts uncached input tokens.*

## 2. Fusing Communication with Compute

### 2.1 The Cost of Dispatch and Combine

With experts spread over four GPUs, every layer sends rows out and collects partial results. SGLang v1.0.0 uses NCCL collectives for both on this path, and the three phases wait for each other. With the faster kernels of Section 1, this communication took **27–29%** of the expert layer on Prefill and **19–24%** on Decode.

Fusing communication with compute is not a new idea. DeepGEMM's MegaMoE, which SGLang main supports, does it as well. The kernels below, together with the expert kernels of Section 1, are our redesigned MegaMoE for this model on H200. Section 5 compares the two.

### 2.2 Five Kernels in a Chain

We replaced the collectives with small kernels around the expert GEMM. They share symmetric memory, so a kernel can write straight into another GPU's buffer over NVLink.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/deepseek-v41-flash-h200-throughput/expert_layer_timeline.svg">
  <img src="/images/blog/deepseek-v41-flash-h200-throughput/expert_layer_timeline.gif" alt="Two schematic timelines of one expert layer. With NCCL, gather, expert GEMM and reduce run one after another. In the fused chain, push, route, scatter, GEMM and sum overlap." width="880" height="428" loading="lazy" style="display: block; width: 100%; height: auto;" />
</picture>

*Figure 6. One expert layer on one GPU, schematic and not to scale. The bars show order and overlap, not measured durations.*

1. **Push.** Each GPU quantizes its own rows to FP8 once and writes each row only to the GPUs that own one of its six experts. After a system fence it sets a flag for that row.
2. **Route.** At the same time, a small kernel (a single CTA on Decode) builds the row list and the tiles of every local expert. On Prefill it runs first and also sets the sending order: rows that need small experts go out first, so the first tiles are complete early.
3. **Scatter.** As soon as the flag of a row is set, the row is copied to its place in the GEMM's operand layout. It does not wait for the rest of the batch. On Prefill, idle warps of the expert kernels do this copy, and a tile starts as soon as its rows are there.
4. **Compute.** The expert GEMM runs. Each partial result goes to a staging slot on the GPU that owns the row, with no separate send step. On Prefill the down projection writes it there directly. On Decode it stores locally, and idle warps of the same kernel forward the results in 128-byte lines. Decode applies the router weight before the write, Prefill in the sum.
5. **Sum.** When all four GPUs have reported that their partial results are complete, each owner adds the results of its rows in a fixed order.

On Decode these are five kernels. On Prefill the scatter step is part of the expert kernels.

The kernels are linked by programmatic dependent launch, so each one can start before its predecessor has drained.

Two details make this safe inside a replayed CUDA graph and repeatable:

- **Flags hold a call number.** A flag counts as set when it equals the number of the current call. Buffers need no reset between calls, and a graph can be replayed without host work.
- **No atomic adds on results.** The order of atomic adds changes from run to run, and so does their rounding. Here every partial result has its own slot, indexed by row and by position among the row's six experts. The sum runs over those slots in a fixed order in FP32, so repeated runs are bitwise identical.

### 2.3 Larger Tiles for Popular Experts

On Prefill we also changed the compute kernel. In the version of Section 1, both CTAs of a cluster widened the same weights when an expert had more than 128 rows. For batches above 4,096 rows, the new form gives both CTAs all 256 rows, shared by multicast, and 128 weight rows each. Every widened weight now serves 256 rows, and tensor-core activity while computing those tiles rose from 63% to 73%. We also shortened the code that stores the results, and reordered the rows of the down projection at load time so that each warp writes its results in larger contiguous pieces.


| One expert layer on four GPUs | NCCL     | Fused communication | + larger tiles | + earlier start, forwarding | Total speedup |
| ----------------------------- | --------: | -------------------: | --------------: | ---------------------------: | -------------: |
| Prefill, 2,048 rows per GPU   | 1,784 µs | 1,451 µs            | 1,334 µs       | 1,267 µs                    | 1.40×         |
| Decode, 256 rows per GPU      | 594 µs   | 480 µs              | –              | 462 µs                      | 1.29×         |
| Decode, 128 rows per GPU      | 489 µs   | 404 µs              | –              | 397 µs                      | 1.24×         |


*Captured inputs. The last two steps were measured in later runs, whose NCCL times were within 0.3% of the first column. The total speedup uses the NCCL time of its own run. "Earlier start, forwarding" is the last refinement: Prefill starts computing while rows still arrive, and Decode forwards its results from idle warps, as described in Section 2.2.*

![Bars of the expert layer time after each step. Prefill falls from 1,784 to 1,267 microseconds, Decode from 594 to 462 at 256 rows and from 489 to 397 at 128 rows.](/images/blog/deepseek-v41-flash-h200-throughput/expert_layer_steps.svg)

*Figure 7. The steps of the table above.*

### 2.4 Serving Results


| Workload, 1P1D               | NCCL         | Fused         | Throughput            |
| ---------------------------- | ------------: | -------------: | ---------------------: |
| Decode step, concurrency 64  | 26.3 ms      | 24.7 ms       | +8.3%                 |
| Decode step, concurrency 128 | 33.5 ms      | 30.4 ms       | +9.0%                 |
| Decode step, concurrency 230 | 40.1 ms      | 37.2 ms       | +7.6%                 |
| Prefill, 12.7K inputs        | 94,900 tok/s | 101,400 tok/s | +6.9%                 |
| Prefill, 2K inputs           | 93,900 tok/s | 95,600 tok/s  | +1.9%                 |


*Two runs per build, on SGLang v1.0.0 and before the last refinement of Section 2.3. In service that refinement made Decode steps at concurrency 64–230 another 1.1–1.4% shorter at 75K context, and Prefill steps about 0.5%. Section 5 includes it. Decode throughput is total output and also contains differences in acceptance between runs; the step time does not.*

Prefill gained much less than the 1.34× of a single layer suggests, for two reasons. Only the first 20 layers process 2,048 rows per GPU; the last 20 run on the final 128 rows of each request. And the bottleneck moved. In a separate profile of a single Prefill engine, GPU work per step fell by about 13 ms, but the step only became 7 ms shorter, because the GPU now waited for the CPU to launch kernels.

## 3. Indexer Kernels That Share Reads and Skip Work

### 3.1 Where the Time Went

Before sparse attention, an indexer scores the history and picks 512 positions for every row. The model does this in eight layers:

- **Three layers** score the whole history.
- **The fourth, the source layer,** also scores the whole history. In addition it publishes, for every row, the 2,048 best blocks of 8 positions.
- **The last four, the consumer layers,** may only choose among the 16,384 positions in those blocks.

In a verification step of Decode, the path we started from scored the entire visible history in all eight layers, once per row. Its cost grew with context length times concurrency. At 75K context and concurrency 230, the step took 48.5 ms, and a trace attributed about 14.4 ms of it to the indexer.

Two observations led to the new kernel. The consumer layers do not need most of those scores. And the four verification rows of a request look at almost the same history, so reading it four times is waste.

### 3.2 The Decode Kernel

![Left: four rows of a request each read the whole history. Right: one shared read of the history in the first four layers, then a read of only the merged candidate blocks in the last four, with a four-bit row mask per block.](/images/blog/deepseek-v41-flash-h200-throughput/indexer_candidate_scan.svg)

*Figure 8. What the indexer reads for one request, before and after. Schematic: a real history has thousands of blocks, and up to 2,048 of them per row are candidates.*

Each call runs three overlapping kernels: prepare, score and select.

- **Candidates only.** The consumer layers score just the candidate blocks. The candidate lists of a request's four rows are merged, and a 4-bit mask records which row wants which block.
- **One read per request.** Keys are read in tiles of 64. Each tile is read once and scored against 4 rows × 32 heads = 128 query columns.
- **Full tensor-core tiles.** The old scoring code also used the tensor cores, but kept them only about 3% busy. Now three loader warps stream FP4 keys into a ring buffer, and three warpgroups widen them to FP8 in registers and score 128 query columns per WGMMA.
- **A cheaper ReLU.** The score is a weighted sum of ReLUs over 32 heads. Since relu(x) = (x + |x|) / 2, half of the sum is linear in the key. The kernel gets that half from 8 extra WGMMA columns and only has to accumulate the absolute values itself.
- **Selection in two stages.** The scoring kernel also stores the maximum of every 8 positions. Selection picks the 512 blocks with the highest maxima, then the best 512 positions inside them. Any other block has at least 512 positions ahead of it, one in each picked block, so the selection is exact for the given scores. Ties go to the earlier position, which makes it repeatable.

### 3.3 Decode Results


| Indexer time per step, one GPU, captured inputs | Before   | After   | Speedup |
| ----------------------------------------------- | --------: | -------: | -------: |
| 32 rows, long contexts                          | 3.01 ms  | 0.33 ms | 9.1×    |
| 64 rows, long contexts                          | 5.51 ms  | 0.44 ms | 12.5×   |
| 128 rows, long contexts                         | 11.04 ms | 0.70 ms | 15.8×   |
| 240 rows, long contexts                         | 17.39 ms | 1.03 ms | 16.9×   |
| 20 rows, one request with 1.05M tokens          | 3.98 ms  | 0.42 ms | 9.5×    |


| Decode step by concurrency | 2K context       | Throughput | 75K context      | Throughput |
| -------------------------- | ----------------: | ----------: | ----------------: | ----------: |
| 1                          | 11.95 → 11.81 ms | +1.2%      | 12.28 → 11.92 ms | +3.0%      |
| 4                          | 12.00 → 11.89 ms | +0.9%      | 12.27 → 11.94 ms | +2.8%      |
| 16                         | 15.94 → 15.87 ms | +0.4%      | 16.85 → 15.74 ms | +7.1%      |
| 64                         | 22.21 → 21.82 ms | +1.8%      | 25.82 → 21.89 ms | +18.0%     |
| 128                        | 27.50 → 26.90 ms | +2.2%      | 34.16 → 27.14 ms | +25.9%     |
| 230                        | 36.48 → 35.42 ms | +3.0%      | 48.47 → 36.01 ms | **+34.6%** |


*A single four-GPU engine, mean of two rounds. Throughput is compared at equal acceptance length.*

![Two line charts of Decode step time over concurrency. At 2K context the two lines almost coincide. At 75K context they separate with load and reach 48.5 ms before and 36.0 ms after at concurrency 230.](/images/blog/deepseek-v41-flash-h200-throughput/decode_step_by_concurrency.svg)

*Figure 9. The step times of the table above.*

The gain is large where the indexer was expensive, with long contexts and many requests, and small elsewhere. With the new kernel, a step at 75K context takes about as long as one at 2K. No tested concurrency became slower, and KV capacity did not change.

The kernel works on groups of four rows, which fits block length 3. For block length 5, a request's six rows are scored as two overlapping groups. Other row counts use the standard path.

### 3.4 The Prefill Kernel

Prefill runs the same eight layers on far more rows. The first three score 2,048 or 4,096 rows per step against the whole history. The source and consumer layers only run on the last 128 rows of a request, in the step in which its prompt ends.

The old path computed every score of a layer into one large buffer and then ran a separate top-512 pass over it. At long contexts that buffer reaches 2 GiB. The new kernel never writes it:

- **Twelve rows share one read.** Consecutive prompt positions see almost the same history, as the verification rows do in Decode. Three warpgroups score four rows each against the same key tile.
- **Selection while scoring.** Every row keeps a short list in shared memory. A score enters only if it beats the row's current bound, and trimming a full list raises the bound.
- **Fast filter, precise decision.** The scan over the whole history accumulates in FP16, because FP32 accumulators limited the main loop. It keeps every position near the cut, and those are scored again in FP32. How close is "near" follows from a statistical error bound, not a proof. The kernel therefore checks the bound at run time and repeats a group of rows in FP32 if the check fails. In serving that happened for 0.02–0.06% of the groups.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/deepseek-v41-flash-h200-throughput/prefill_indexer_flow.svg">
  <img src="/images/blog/deepseek-v41-flash-h200-throughput/prefill_indexer_flow.gif" alt="Before: score everything, write a buffer of up to 2 GiB, then select. After: one read for 12 rows, an FP16 filter, a short list per row, and FP32 for close scores." width="880" height="496" loading="lazy" style="display: block; width: 100%; height: auto;" />
</picture>

*Figure 10. Selection in the Prefill indexer, before and after. Schematic.*


| Indexer time per Prefill step, one GPU | Middle of a prompt |         | End of a prompt  |         |
| -------------------------------------- | ------------------: | -------: | ----------------: | -------: |
| Context                                | Before → after     | Speedup | Before → after   | Speedup |
| 8K                                     | 0.74 → 0.51 ms     | 1.46×   | 1.60 → 0.94 ms   | 1.71×   |
| 32K                                    | 1.48 → 1.03 ms     | 1.44×   | 3.37 → 1.66 ms   | 2.03×   |
| 75K                                    | 2.82 → 1.72 ms     | 1.64×   | 5.71 → 2.46 ms   | 2.32×   |
| 150K                                   | 5.28 → 2.98 ms     | 1.77×   | 9.97 → 3.85 ms   | 2.59×   |
| 300K                                   | 10.02 → 5.32 ms    | 1.89×   | 18.32 → 6.48 ms  | 2.83×   |
| 520K                                   | 17.08 → 8.83 ms    | 1.94×   | 30.51 → 10.27 ms | 2.97×   |


Averaged over the benchmark, the kernel is 2.1× faster. A whole Prefill step gained much less:


| Single Prefill engine, two starts per build        | Change         |
| -------------------------------------------------- | --------------: |
| Step time, one GPU busy with 4,096 rows            | −2.8% to −5.3% |
| Step time, four GPUs busy with 2,048 rows each     | −0.2% to −2.8% |
| Time to first token of an uncached prompt, 8K–300K | −2.6% to −5.6% |
| Throughput with all GPUs busy, 12.7K–150K inputs   | −0.1% to +1.5% |


The table explains why. In the middle of a 75K prompt the kernel saves 1.1 ms, and a Prefill step takes tens of milliseconds, most of it in the expert layers.

The new kernel also needs less temporary memory. Compared with the old path of our own v1.0.0 build, the temporary memory of the indexer fell from at most 2,097 MiB to at most 211 MiB per step, and the lowest free memory per GPU under load rose from 0.3–2.7 GiB to 15.4–16.7 GiB. The KV pool is the same size as before. Against current main the saving is smaller: in a kernel test at 75K context with 4,096 rows the peak fell from 876 to 336 MiB, and at 2K it did not fall. We have not compared free memory under load with main.

### 3.5 Against Current SGLang Main

SGLang main has made its own Decode indexer faster since the versions in the "before" columns. Our Decode gain over current main is therefore smaller than the tables above show. With the kernels of Sections 1–3 added to main at commit `89cc193fdd`, a step at 75K context and concurrency 230 took **38.0 ms** against **44.8 ms** on main. The indexer accounts for **3.2 ms** of that difference: without it our step took 41.2 ms.

For Prefill, the "before" path includes one fix of ours to v1.0.0. Without it, the consumer layers of a step with many rows fall back to a slower loop over requests once the context exceeds 32K. That commit of main still has this fallback.

## 4. Choosing the Draft Length by Load

### 4.1 No Fixed Length Is Right

DSpark drafts a block of tokens, and the model verifies them together in one step. With block length 3 a request brings 4 rows into the step, with block length 5 it brings 6. Whether that pays off depends on how busy the GPU is:

- **Few requests.** Much of a step is fixed cost, so two more rows are nearly free and every extra accepted token is a gain.
- **Many requests.** The rows themselves set the step time. At concurrency 230 on code, block length 5 raised the number of accepted tokens per step by about 22%, but the step became 28% longer.

### 4.2 Switching the Whole Step

The server starts with block length 5 and also prepares a second form with block length 3. Decode uses the short form once the busiest GPU has more than 10 requests and returns to the long one at 7 or fewer. The gap between the two limits keeps it from switching back and forth.

These are the limits of the build measured here. The pull request ([#63045](https://github.com/sgl-project/sglang/pull/63045)) switches later: to block length 3 from 48 requests on the busiest GPU, and back at 43 or fewer. On SGLang main, the longer draft stays ahead up to a higher load for code. Prose favors the short form earlier, and `--speculative-adaptive-config` sets other limits.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/deepseek-v41-flash-h200-throughput/draft_length_switch.svg">
  <img src="/images/blog/deepseek-v41-flash-h200-throughput/draft_length_switch.gif" alt="Two boxes and an example load curve. The long form drafts 5 tokens and verifies 6 rows per request, the short form drafts 3 and verifies 4. Decode switches to the short form above 10 requests on the busiest GPU and back at 7 or fewer." width="880" height="352" loading="lazy" style="display: block; width: 100%; height: auto;" />
</picture>

*Figure 11. The two forms and the rule that switches between them, with an example load.*

- **Draft and verification switch together.** Cutting a long draft to three tokens is not the same as drafting three. DSpark's draft attends in both directions inside its block, so the first tokens change with the block length, and most of the drafting cost would remain.
- **No extra communication.** All GPUs must use the same form in a step, because the expert exchange needs equal shapes. Every GPU already knows the request counts of the others and derives the same decision from them.
- **The output distribution stays the same.** In both forms the target model accepts or rejects every drafted token.

### 4.3 Results


| Concurrency, workload      | Block length 3       | Fixed 5       | Switching     |
| -------------------------- | --------------------: | -------------: | -------------: |
| 1, code, 75K context       | 333 tok/s            | +17.9%        | +19.1%        |
| 4, code, 75K context       | 1,069 tok/s          | +9.1%         | +8.0%         |
| 32, code / everyday tasks  | 3,862 / 2,896 tok/s  | +4.3% / +2.0% | +4.2% / +2.8% |
| 64, code / everyday tasks  | 5,941 / 4,426 tok/s  | +1.4% / +0.6% | −1.5% / −0.5% |
| 128, everyday tasks        | 7,058 tok/s          | −3.5%         | +1.1%         |
| 192, code / everyday tasks | 12,782 / 8,381 tok/s | −6.4% / −8.7% | +0.1% / −2.1% |
| 230, code / everyday tasks | 13,628 / 8,933 tok/s | −5.8% / −5.8% | −0.7% / +1.7% |


*Total output on a single four-GPU engine. Code prompts from concurrency 32 upward have 8K tokens of context; everyday tasks are short prompts. Percentages are relative to block length 3 and are means of three runs, or six for block length 3. Its two starts differed by up to 1.9%.*

*The switching column was measured with limits of 12 and 8 requests, except for concurrency 64, which was repeated with the final limits of 10 and 7. With the final limits, one run each gave +16% at concurrency 1 and +20% at 4. The other rows use the same block length under either setting.*

At concurrency 1 and 4, fixed 5 and switching run the same code, so the difference between those two columns shows the noise of the measurement.

Switching keeps the gain at low load and avoids the loss at high load. KV capacity does not change. Prefill and Decode must both be launched with block length 5.

## 5. End-to-End Results

Every configuration runs as 1P1D on eight H200 GPUs. The SGLang cookbook has no 1P1D recipe for this model on H200, so the baseline uses DeepGEMM's MegaMoE, main's fastest path for the experts on this GPU. It also fuses communication with compute and needs a DeepGEMM build newer than the released package.

### 5.1 SGLang's Benchmark Tool

The draft block length is 5 unless stated. Section 7 lists the commands and flags.

| Configuration                             | Decode tok/s, concurrency 64 / 128 / 230 | Prefill tok/s, 12.7K / 75K |
| ----------------------------------------- | ----------------------------------------: | --------------------------: |
| SGLang main, FlashInfer with NCCL         | 8,708 / 11,394 / 15,272                  | 82.1K / 81.9K              |
| SGLang main, MegaMoE                      | 11,115 / 15,295 / 18,932                 | 95.4K / 93.0K              |
| + Our MegaMoE (#63046)                    | 11,762 / 16,899 / 19,912                 | 98.8K / 97.8K              |
| + Both indexers (#63043, #63044)          | 13,541 / 19,251 / **23,979**             | **109.0K** / 106.2K        |
| + Draft length by load (#63045)           | 13,907 / 18,470 / 22,881                 | 109.8K / 106.2K            |


*Throughput as printed by the tool, total over the four GPUs of a worker. Decode requests share a 75K-token prefix and generate 4,000 tokens each. Prefill inputs are not cached. The rows "SGLang main, MegaMoE" and "+ Both indexers" are medians of three launches, spread over two identical machines; the other rows are single launches.*

**Against MegaMoE,** the faster path of main, our expert kernels and indexers raise Decode throughput by 22%, 26% and 27% at concurrency 64, 128 and 230, and Prefill throughput by 14% at both lengths. In all of these cases the slowest of our three launches was faster than the fastest of main's. At concurrency 1 and 16 our medians were 3% and 8% higher, but the launches of the two builds overlap. With block length 3 both builds are slower at concurrency 128 and 230, and ours leads by 31% and 23%.

**Where the gain comes from.** Our MegaMoE alone adds 5–10% on Decode and 4–5% on Prefill. The indexers add the larger part here: 14–20% on Decode and 9–10% on Prefill.

**Time to first token.** With one uncached request at a time, the kernels and indexers cut time to first token from 99 to 90 ms at 2K input (−9%), from 465 to 363 ms at 12.7K (−22%) and from 2.33 to 2.03 s at 75K (−13%). These are medians, averaged over one launch per build on each of the two machines.

**Draft length by load.** With these prompts the model accepts almost every drafted token, so at concurrency 230 a fixed block length of 5 is faster than switching to 3. On source code, switching wins (Section 4.3).

**Against FlashInfer with NCCL,** main without fused communication, Decode throughput is 57% higher at concurrency 230, and Prefill throughput 33% higher at 12.7K and 30% at 75K.

### 5.2 Code and Prose

On source code and prose the model accepts fewer drafted tokens, and the best block length depends on the load. The next table compares our kernels, choosing the draft length by load, against the faster of main's two block lengths at each point:

| Answers, context | Concurrency | Main, block 3 | Main, block 5 | Ours, by load | Against the faster one |
| ---------------- | -----------: | -------------: | -------------: | -------------: | ----------------------: |
| Code, 75K        | 1           | 268           | 307           | 326           | +6%                    |
| Code, 75K        | 16          | 2,731         | 2,964         | 3,340         | +13%                   |
| Code, 75K        | 64          | 7,246         | 7,798         | 8,753         | +12%                   |
| Code, 75K        | 128         | 11,657        | 11,691        | 14,157        | +21%                   |
| Code, 75K        | 230         | 15,774        | 14,540        | 18,594        | +18%                   |
| Code, 2K         | 1           | 259           | 294           | 307           | +4%                    |
| Code, 2K         | 16          | 2,622         | 2,871         | 3,289         | +15%                   |
| Code, 2K         | 64          | 7,231         | 7,919         | 8,519         | +8%                    |
| Code, 2K         | 128         | 12,053        | 12,033        | 13,948        | +16%                   |
| Code, 2K         | 230         | 16,923        | 15,570        | 18,374        | +9%                    |
| Prose, 2K        | 1           | 170           | 173           | 171           | −1%                    |
| Prose, 2K        | 16          | 1,852         | 1,741         | 1,929         | +4%                    |
| Prose, 2K        | 64          | 5,226         | 4,876         | 6,053         | +16%                   |
| Prose, 2K        | 128         | 8,594         | 7,364         | 9,899         | +15%                   |
| Prose, 2K        | 230         | 11,668        | 9,411         | 12,794        | +10%                   |


*Decode output in tok/s, medians over two launches with two passes each. All requests run at once on documents that Prefill has already cached. Decoding is greedy with a fixed output length.*

![Grouped bars of Decode throughput for code at 75K and 2K context and prose at 2K, at concurrency 16 to 230. Our gain is between 4 and 21 percent.](/images/blog/deepseek-v41-flash-h200-throughput/decode_vs_main.svg)

*Figure 12. Decode throughput from the table above, at concurrency 16 and more.*

At 75K the gain is largest at concurrency 128. With a single request the output speed depends mostly on the text: at 75K the individual runs ranged from 275 to 347 tok/s on main with block length 5 and from 266 to 402 with our kernels, so the difference there is within the spread.

The switch assumes that longer drafts pay off at low load. For code they do. For prose they do not: at concurrency 16 our kernels reached 2,029 tok/s with block length 3 and 1,929 with switching, which had chosen 5. From concurrency 64 upward both use block length 3 and perform the same.

## 6. Accuracy

None of the new expert and indexer kernels is bitwise equal to the path it replaces: sums run in a different order or at a different precision. The expert kernels and the Decode indexer are repeatable: the same input gives the same output bits. The Prefill indexer is not always, because positions with equal scores can be chosen differently from run to run. The path it replaces has the same property.


| Change                                     | GSM8K before | GSM8K after     |
| ------------------------------------------ | ------------: | ---------------: |
| FP4 expert kernel, Decode                  | 96.66%       | 96.36%          |
| FP4 expert kernel, Prefill                 | –            | 96.66%          |
| Fused communication, both workers          | 96.59%       | 97.04%          |
| Decode indexer                             | 96.51%       | 96.44%          |
| Prefill indexer                            | 96.59%       | 96.89%          |
| Draft length by load, concurrency 32 / 192 | –            | 96.66% / 96.59% |


*All 1,319 questions, one run per cell. Repeated runs of unchanged builds ranged from 96.1% to 97.0%.*

GSM8K prompts are short and say little about the indexers. We therefore also hid codes in long documents. With the new Decode indexer the model returned all 768 codes at 40K–200K tokens, and succeeded in 8 of 8 trials at about 860K tokens. With the new Prefill indexer it returned all 512 codes at 40K–400K tokens. Both results are the same as before the change.

We also ran the old and the new Prefill indexer side by side in a server on about 26.6 million rows. They chose different positions in 658 rows, and every difference lay within the rounding error of the scores.

With the four pull requests applied together, GSM8K was 96.59% in one run. In the code and prose runs of Section 5, SGLang main scored 96.36–96.59% and our kernels 96.29–96.82%, with two runs per configuration.

## 7. Reproduction

The five changes are open as four pull requests to SGLang main:


| Pull request | Contents | Section |
| ------------ | -------- | ------- |
| [#63046](https://github.com/sgl-project/sglang/pull/63046) | Expert kernels for Decode and Prefill, with fused communication | 1, 2 |
| [#63043](https://github.com/sgl-project/sglang/pull/63043) | Decode indexer | 3 |
| [#63044](https://github.com/sgl-project/sglang/pull/63044) | Prefill indexer | 3 |
| [#63045](https://github.com/sgl-project/sglang/pull/63045) | Draft length by load | 4 |


The benchmark-tool results in Section 5 were measured with these pull requests, applied together to main at commit `a856b04998`. No `SGLANG_OPT_DSV41_...` variable is set. [#63043](https://github.com/sgl-project/sglang/pull/63043) and [#63044](https://github.com/sgl-project/sglang/pull/63044) touch some of the same lines, and the merge keeps both sides.

- **What turns them on.** The expert kernels replace MegaMoE when a server runs with `--moe-a2a-backend megamoe`. `--speculative-adaptive` on the Decode worker chooses the draft length by load. The two indexers need no flag.
- **Where the expert kernels apply.** They run on the Prefill and Decode workers of a disaggregated deployment with four GPUs per worker. All other servers keep MegaMoE.
- **One switch to leave off.** With main's `SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL=1`, [#63044](https://github.com/sgl-project/sglang/pull/63044) leaves Prefill to the DeepGEMM path.

<details>
<summary><b>DeepGEMM with MegaMoE for Hopper</b></summary>

The released `sgl-deep-gemm` 0.3.0 package lacks MegaMoE for FP4 weights on this GPU. We built it from source, with CUDA 13.4 and GCC 13:

```bash
apt-get install -y libdw-dev libelf-dev
git clone https://github.com/sgl-project/DeepGEMM.git && cd DeepGEMM
git checkout b23aba83ade4e1fe61a706363a39a0beeff6d213
git submodule update --init --recursive
echo 0.3.0+git.b23aba83 > sgl_deep_gemm/VERSION   # keeps SGLang's version pin satisfied
bash build_sgl_deep_gemm.sh
pip install --no-deps --force-reinstall dist/sgl_deep_gemm-*.whl
```

</details>

<details>
<summary><b>Prefill worker</b></summary>

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
SGLANG_DEFAULT_THINKING=1 SGLANG_DSV41_REASONING_EFFORT=high \
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tp 4 --attn-dp-size 4 --enable-dp-lm-head --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --speculative-use-block-verification \
  --swa-prefix-tails 1024 --engram-config '{"placement":"cpu","replication":"none","lookup":"auto"}' \
  --tokenizer-backend fastokens --reasoning-parser auto --enable-cache-report \
  --max-running-requests 256 --mem-fraction-static 0.84 \
  --chunked-prefill-size 16384 --max-prefill-tokens 4096 \
  --disaggregation-mode prefill --disaggregation-ib-device mlx5_0 --disaggregation-bootstrap-port 8998 \
  --host 127.0.0.1 --port 30000 > prefill.log 2>&1
```

</details>

<details>
<summary><b>Decode worker</b></summary>

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
SGLANG_DEFAULT_THINKING=1 SGLANG_DSV41_REASONING_EFFORT=high \
python -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tp 4 --attn-dp-size 4 --enable-dp-lm-head --moe-a2a-backend megamoe \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --speculative-use-block-verification \
  --swa-prefix-tails 1024 --engram-config '{"placement":"cpu","replication":"none","lookup":"auto"}' \
  --tokenizer-backend fastokens --reasoning-parser auto --enable-cache-report \
  --max-running-requests 256 --mem-fraction-static 0.84 \
  --speculative-adaptive \
  --disaggregation-mode decode --disaggregation-ib-device mlx5_4 \
  --host 127.0.0.1 --port 30001 > decode.log 2>&1
```

`mlx5_0` and `mlx5_4` are the network cards next to the first GPU of each worker on our machine. Use your own.

</details>

<details>
<summary><b>Router</b></summary>

```bash
sgl-router --worker-urls http://127.0.0.1:30000 http://127.0.0.1:30001 \
  --model-id deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tokenizer-path /path/to/DeepSeek-V4.1-Flash-1214/tokenizer.json --tokenizer-backend fast \
  --policy session_aware --session-id-header x-session-id --dp-aware --retry-max-attempts 1 \
  --host 127.0.0.1 --port 8000
```

</details>

The first start compiles all kernels and took 18.5 minutes until both workers were ready. With a warm compile cache it took about 8 minutes.

These are the flags of the last row of the first table in Section 5. The other rows differ as follows:


| Row | Difference |
| --- | ---------- |
| + Both indexers, block length 5 or 3 | without `--speculative-adaptive`; for 3, `--speculative-dspark-block-size 3` on both workers |
| + Our MegaMoE | main with that pull request alone, without `--speculative-adaptive` |
| SGLang main, MegaMoE | main without the pull requests and without `--speculative-adaptive`, block length 5 or 3 |
| SGLang main, FlashInfer with NCCL | as the row above with block length 5, `--ep-size 4 --moe-a2a-backend none --moe-runner-backend flashinfer_mxfp4 --flashinfer-mxfp4-moe-precision fp8`, and `--mem-fraction-static 0.82` |


<details>
<summary><b>Throughput tests</b></summary>

These commands use SGLang's own benchmark tool. It sends greedy requests with a fixed output length by default.

```bash
# Prefill: new text, one output token. LEN:CONC:NUM
for x in 12700:48:384 75000:16:64; do IFS=: read LEN CONC NUM <<< "$x"
  python -m sglang.benchmark.server_traffic --backend sglang --base-url http://127.0.0.1:8000 \
    --tokenizer deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --dataset-name random --random-input-len $LEN --random-output-len 1 --random-range-ratio 1 \
    --num-prompts $NUM --max-concurrency $CONC --warmup-requests $CONC --flush-cache --cache-report
done

# Decode: a shared 75,000-token prefix, 4,000 output tokens. CONC:NUM
for x in 1:8 16:48 64:128 128:256 230:460; do IFS=: read CONC NUM <<< "$x"
  python -m sglang.benchmark.server_traffic --backend sglang --base-url http://127.0.0.1:8000 \
    --tokenizer deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --dataset-name generated-shared-prefix --gsp-num-groups 1 --gsp-prompts-per-group $NUM \
    --gsp-system-prompt-len 75000 --gsp-question-len 128 --gsp-output-len 4000 --tokenize-prompt \
    --max-concurrency $CONC --warmup-requests $CONC --flush-cache --cache-report
done
```

Every point warms up with its own requests and then empties the cache, so no result comes from an earlier run. After the flush, each Prefill GPU computes the shared prefix once.

For time to first token, run the Prefill loop with the points `2000:1:100 12700:1:40 75000:1:20`. Run it twice and use the second pass, because the first one still warms up the server.

</details>

<details>
<summary><b>GSM8K</b></summary>

```bash
OPENAI_API_KEY=none sgl-eval run gsm8k \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --base-url http://127.0.0.1:8000/v1 \
  --num-examples 1319 --num-threads 64 --max-tokens 8192 --thinking
```

</details>

## Acknowledgments

This work builds on the work of others:

- **SGLang** is the serving framework.
- [**Humming**](https://github.com/vllm-project/humming) is the origin of our Prefill expert kernel, including its FP4 widening and WGMMA helpers.
- **FlashInfer** provides the FP8×MXFP4 kernels that Section 1 compares with.
- **DeepGEMM** and **Mooncake** provide the dense FP8 kernels and the KV transfer.
