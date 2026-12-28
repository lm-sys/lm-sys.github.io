---
title: "SGLang Diffusion and Miles Add Day-0 Support for MAGI-2"
author: "SGLang Diffusion Team"
date: "December 29, 2026"
previewImg: /images/blog/magi-2-day0-support/cover.png
ogImage: /images/blog/magi-2-day0-support/cover.png
description: "Day-0 support for MAGI-2 in SGLang Diffusion and Miles-Diffusion across NVIDIA (B300, B200, H200) and AMD (MI355X, MI350X) GPUs — 10-second 720p video+audio in 115.5–122.6 s on 8× H200 / 4× B300 and 56.6 s on 8× MI355X ($1.89–$2.64/min)."
type: blog
---

We are excited to announce Day-0 support for **[MAGI-2](https://sand.ai)** (482B) in **[SGLang Diffusion](https://github.com/sgl-project/sglang)** and **[Miles-Diffusion](https://github.com/radixark/miles_diffusion)**, launching simultaneously on **NVIDIA** (B300, B200, H200) and **AMD** (MI355X, MI350X) GPUs.

On the released [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) weights, SGLang Diffusion generates a 10-second 720p video with synchronized 44.1 kHz stereo audio in **115.5 s** on 8× H200 and **122.6 s** on 4× B300, and down to **68.5 s** (speech-safe Balanced FP8) or **56.6 s** (Fast MXFP4) on 8× MI355X. This brings self-hosted cost down to **<span class="mathjax_ignore">&#36;0.031–&#36;0.044/sec</span> (<span class="mathjax_ignore">&#36;1.89–&#36;2.64/min</span>)** — 4.8×–8.0× below Seedance 2.5/2.6 720p API pricing.

![SGLang Diffusion and Miles Day-0 Support for MAGI-2](/images/blog/magi-2-day0-support/cover.png)

## Highlights

- **Frontier audio-video quality, open weights:** Native 720p / 25 fps video (up to 30 s) with synchronized 44.1 kHz stereo dialogue, foley, and music in 16 denoising steps. On the Artificial Analysis Video Arena, MAGI-2 reaches ~1,149–1,165 Elo and debuts #1 in Image-to-Video with audio.
- **14.6× the parameters of MiniMax-H3:** 482B total (~28B active) Multi-Head Latent MoE with 4,096 routed experts per layer, ~1 TB of BF16 weights, and 227,285 tokens per 10-second 720p clip.
- **Dual-platform Day-0 support:** Silicon-tuned recipes for NVIDIA Blackwell/Hopper (B300, B200, H200) and AMD CDNA4 (MI355X/MI350X, including half-node 4× MI355X serving), starting from a **2.34×** byte-exact BF16 speedup over the native reference.
- **Audio-preserving acceleration:** Modality-split quantization, asymmetric step caching, and early-step-protected Sol-Attn deliver another **1.9×–2.4×** speedup while helping preserve speech and lip-sync.
- **Fast multi-reference encoder stack:** Per-media Qwen3.5 ViT caching with data-parallel vision encoding, a hybrid KV + GatedDeltaNet radix prefix cache, and Qwen3.5-27B tensor parallelism speed up multi-reference conditioning by **4×–7.4×**.

## Cost Analysis

Unit cost per generated video-second determines commercial viability. Below we compare **Seedance 2.6** and **Seedance 2.5** public API pricing against verified self-hosted MAGI-2 recipes on **SGLang Diffusion** (10-second 720p joint video+audio clips):

| Model & Deployment | 10 s Latency | Cost / Video-Sec | Cost / Video-Min |
| --- | ---: | ---: | ---: |
| **Seedance 2.6**<br>*(Official API, 720p)* | — | <span class="mathjax_ignore">&#36;0.21–&#36;0.25</span> | <span class="mathjax_ignore">&#36;12.60–&#36;15.00</span> |
| **Seedance 2.5**<br>*(Official API, 720p)* | — | <span class="mathjax_ignore">&#36;0.21–&#36;0.23</span> | <span class="mathjax_ignore">&#36;12.60–&#36;13.80</span> |
| **MAGI-2 on SGLang**<br>*(4× B300, Fast)* | 122.6 s | <span class="mathjax_ignore">&#36;0.082–&#36;0.129</span> | <span class="mathjax_ignore">&#36;4.90–&#36;7.76</span> |
| **MAGI-2 on SGLang**<br>*(8× H200, Fast)* | 115.5 s | <span class="mathjax_ignore">&#36;0.090–&#36;0.116</span> | <span class="mathjax_ignore">&#36;5.39–&#36;6.93</span> |
| **MAGI-2 on SGLang**<br>*(8× MI355X, Balanced)* | **68.5 s** | **<span class="mathjax_ignore">&#36;0.038–&#36;0.053</span>** | **<span class="mathjax_ignore">&#36;2.28–&#36;3.20</span>** |
| **MAGI-2 on SGLang**<br>*(8× MI355X, Fast)* | **56.6 s** | **<span class="mathjax_ignore">&#36;0.031–&#36;0.044</span>** | **<span class="mathjax_ignore">&#36;1.89–&#36;2.64</span>** |

<p class="mathjax_ignore" style="color: #6b7280; font-size: 0.9rem; line-height: 1.5; margin-top: 0.5rem;"><strong>Methodology:</strong> Steady-state compute cost across representative cloud GPU bands (B300 &#36;6.00–&#36;9.50, H200 &#36;3.50–&#36;4.50, MI355X &#36;2.50–&#36;3.50/GPU-hr) on warm 10 s 720p (250 frames, 16 steps, 44.1 kHz stereo) clips using the released <a href="https://huggingface.co/sand-ai/MAGI-2">sand-ai/MAGI-2</a> weights through decoding, excluding cold load and MP4 muxing. Seedance 2.5/2.6 720p API ranges reflect official Volcengine and BytePlus pay-as-you-go token rates without video input (Seedance 2.5 Flash 720p is &#36;0.14–&#36;0.15/s; Seedance 2.6 1080p is &#36;0.47–&#36;0.62/s). On NVIDIA, <strong>4× H200</strong> runs Fast at 217.2 s (&#36;0.084–&#36;0.109/s). On AMD, <strong>Balanced</strong> (dense FP8, 68.5 s, PCM cosine 0.983) is recommended for dialogue-heavy clips, while <strong>Fast</strong> (MXFP4, 56.6 s, 89.0 GiB/GPU) offers the lowest cost and VRAM for ambient or non-speech clips; half-node <strong>4× MI355X</strong> matches Balanced unit cost at 137.0 s (2 replicas/node).</p>

Self-hosting MAGI-2 on SGLang Diffusion brings unit cost **4.8×–8.0×** below Seedance 2.5/2.6 720p API pricing on AMD MI355X (and **1.6×–3.0×** below on NVIDIA 4× B300 and 8× H200).

## Architecture: Why Serving MAGI-2 Is Hard

Compared to **[MiniMax-H3](/blog/2026-08-27-minimax-h3-h200)** (33B dense), MAGI-2 scales total capacity by **14.6×** through a sparse Multi-Head Latent MoE backbone:

| Dimension | MiniMax-H3 | MAGI-2 |
| --- | --- | --- |
| Total / active params | 33B / 33B (dense) | **482B / ~28B** (14.6× total) |
| Backbone & MoE | 50 dense layers | 40 layers (36 MoE), 16 heads × 256 experts (4,096/layer), 4-stream mHC |
| Attention & sequence | 56Q MHA, 50 steps | 64Q / 8KV GQA + learned sinks, 16 steps (227k tokens at 10 s) |
| Encoders & codecs | Text + 3D/Audio VAE | Qwen3.5-27B + Wan2.2 ref + TurboVAE + EAR-VAE |

On a warm 4× B300 BF16 run, **attention takes 71.7%** of wall time and **MoE + expert parallelism takes 18.5%**. This creates four distinct serving challenges:

1. **1 TB memory and cold-load wall:** Full BF16 weights exceed 8× H200 / 8× B200 HBM, naive loading takes over 4 minutes, and BF16-to-FP8 staging OOMs 4-GPU nodes.
2. **Skewed 4,096-expert MoE:** Narrow experts with up to 31.4× intra-layer routing skew and 4 All-to-Alls per layer underutilize standard LLM MoE kernels.
3. **Quadratic attention wall:** At 227k+ tokens, dense FlashAttention already approaches compute roofline, so expert quantization alone mostly saves VRAM rather than wall time.
4. **Multimodal audio fragility:** Audio and text make up **<0.3% of tokens** yet carry ~35× activation outliers; naive quantization, step-skipping, or sparsity garbles speech or introduces 300–400 ms audio-video drift even when video PSNR stays high.

## How We Solved It

Every deployment maps cleanly to **EP = Ulysses = N GPUs** (4 or 8 GPUs evenly partitioning the 8 KV heads and 16 MoE heads) across three quality tiers (exact, lossless, and high).

### Lossless BF16 foundation across NVIDIA and AMD

We built hardware-native grouped MoE kernels for each target architecture — 2-CTA Blackwell Gluon tcgen05, Hopper 9-warp Gluon cooperative GEMM, and zero-spill CDNA4 Triton/HIP — paired with fused mHC, RMSNorm, SwiGLU7, QKNorm + PartialRoPE, QKV, and persistent TMA BF16×3 router kernels, 12-bit lossless Hopper expert offload packing (-25% PCIe traffic), and direct communication overlap (NVLink Direct EP / `SM90_EP_DIRECT` on NVIDIA; zero-CU HSA SDMA on AMD). Together, these deliver a **2.34×** byte-exact BF16 speedup over the official native baseline on 4× B300 10-second clips.

### Protecting the 0.3% audio tokens

Ablating speech prompts independently across quantization, caching, and sparsity revealed one consistent rule: **protect both the <0.3% non-video tokens and the early denoising steps**.

- **Modality-split MXFP8/BF16 attention & non-video MoE bypass:** ~99.6% of attention FLOPs (video×video) run in MXFP8 while audio/text attention, boundary layers, and the opening steps stay in BF16. Non-video MoE tokens either use retained BF16 experts when HBM permits (8× MI355X) or zero-extra-VRAM on-the-fly W8A16/W4A16 dequantization (4× MI355X and MXFP4), restoring speech envelope correlation from 0.489 to 0.981.
- **Asymmetric Cache-DiT:** Late video denoising steps are skipped while audio and text are recomputed on all 16 steps against cached video KV — adding just 1.3% overhead while lifting speech Audio SNR from 9.8 dB to 27.8–34.2 dB.

### Audio-protected Sol-Attn sparse attention

We integrate **Sol-Attn** on NVIDIA (CuTe) and as an opt-in path on AMD (AITER MHA v4). On NVIDIA, we address MAGI-2's 8:1 GQA head-chunking, learned attention sinks, exact protection for audio/text/anchor blocks, and automatic dense fallback below 65k tokens or with video references. Keeping the opening denoising steps dense (first 3 steps on B300) eliminates early-step audio lag (0 ms drift, PCM cosine 0.969–0.986) and speeds up generation by **1.25×–1.66×** over dense attention with caching. On AMD, AITER Sol-Attn is opt-in; we still recommend dense MXFP8 for dialogue.

### Accelerating the Qwen3.5-27B multimodal encoder

MAGI-2 pairs its 482B DiT with a 27B hybrid Qwen3.5 multimodal encoder (47 GatedDeltaNet + 15 full-attention layers) alongside Wan2.2 and EAR-VAE reference encoders. In interactive multi-reference workflows — tweaking a prompt or swapping one of 20 reference images — naive pipelines re-decode and re-encode every asset from scratch (4–7 s per turn). SGLang Diffusion attacks each bottleneck end-to-end:

- **Per-media caching, DP vision encoding & CPU/GPU overlap:** Content-keyed reference latent caching, per-image/video Qwen3.5 ViT caching, and 4/8-GPU data-parallel vision encoding eliminate redundant media work (**2.5×–4.75×** faster cold vision encoding and **8×–31×** faster single-edit prep, bit-exact), while Stage 1 GPU VAE execution overlaps peer-rank EAR-VAE and Stage 2 CPU preprocessing.
- **Hybrid KV + GatedDeltaNet radix prefix cache:** Caches both full-attention KV and linear-attention recurrent states at aligned per-reference boundaries with layer-streamed pageable offload (0 MiB pinned RAM, up to 4.25 GiB lower peak VRAM), accelerating 20-image prompt edits by **2.89×** and single-image swaps by **2.19×** on top of ViT caching (**4.15×** cumulative).
- **Qwen3.5-27B tensor parallelism:** Opt-in TP across 4 or 8 GPUs shards the 62-layer encoder, cutting layerwise-offloaded prefill latency by up to **7.4×** (3.1× at 16k tokens) and encoder load time by **5.7×** while preserving >0.9995 cosine parity.

### Fast model load and 0.31 s decode

Streaming direct-I/O loading with double-buffered pinned `preadv` and on-the-fly quantization loads 482B without a BF16 staging spike — **~42 s cold** on 4× B300 and **42 s cold / 10 s warm** on 8× MI355X, while speeding up offloaded H200 cold loads by **3.88×** after eliminating Linux THP compaction stalls. Distributed TurboVAE overlapped with fused EAR-VAE and CPU frame assembly decodes 250 frames plus stereo audio in **0.31 s**.

## Performance Summary

Warm **10-second 720p (250 frames, 16 steps) T2VA with 44.1 kHz stereo audio** on the released [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) weights (through decoding, excluding cold load and MP4 muxing). Speedups are measured against each platform's own BF16 reference:

| Hardware | BF16 Reference | Balanced (FP8 + Cache) | Fast | Best Speedup (Peak VRAM) |
| --- | ---: | ---: | ---: | ---: |
| **4× NVIDIA B300** | 229.8 s | 153.5 s (1.50×) | **122.6 s** (Sol D3) | **1.87×** (192.4 GiB) |
| **8× NVIDIA H200** | 269.0 s | 179.0 s (1.50×) | **115.5 s** (Sol D4) | **2.33×** (114.5 GiB) |
| **4× NVIDIA H200** | 518.4 s | 360.9 s (1.44×) | **217.2 s** (Sol D2) | **2.39×** (110.4 GiB) |
| **8× AMD MI355X** | 133.0 s | **68.5 s** (1.94×) | **56.6 s** (MXFP4) | **2.35×** (89.0 GiB) |

<p class="mathjax_ignore" style="color: #6b7280; font-size: 0.9rem; line-height: 1.5; margin-top: 0.5rem;">4× B300 BF16 is already 2.34× faster than the official native reference. On AMD, prefer <strong>Balanced FP8</strong> for dialogue-heavy clips; half-node <strong>4× MI355X</strong> runs Balanced FP8 in 137.0 s (193.3 GiB/GPU, 2 independent replicas per 8-GPU node; opt-in non-speech Sol-Attn reaches 105.7 s). Full I2VA, multi-reference, and per-tier fidelity numbers are listed in the <a href="https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2">SGLang MAGI-2 Cookbook</a>.</p>

**Faster options on 8× MI355X.** With AITER Sol-Attn (β=0.5) and a seven-skip cache schedule, a 10-second 720p clip takes **47.7 s**, 1.44× the speed of Balanced. This profile is opt-in. Prefer Balanced for dialogue and for clips longer than 15 seconds.

**540p at 12.5 fps.** A 10-second clip takes **9.2 s** (Balanced) or **8.5 s** (Fast) on 8× MI355X, less time than it takes to play. Balanced takes 18.4 s on 8× H200 and 19.7 s on 4× B300.

## Post-Training with Miles-Diffusion

Beyond inference serving, SGLang Diffusion pairs with **[Miles-Diffusion](https://github.com/radixark/miles_diffusion)** to bridge high-throughput diffusion rollouts and reinforcement learning post-training workflows.

- **SGLang Diffusion rollouts from day 0.** Joint video and audio rollouts via `/rollout/generate`, each stream with its own sampler (SDE, CPS or ODE) on any subset of steps, for both T2VA and Ref2VA.
- **Expert parallelism for training.** `--expert-parallel-size` splits MAGI-2's experts across GPUs and shards the rest with FSDP, so LoRA on the full 482B model trains on a single 8-GPU node.
- **Sequence parallelism.** Ulysses up to the 8 KV heads, with all-gather context parallelism beyond, composed with expert parallelism for long packed video and audio sequences.
- **Per-expert LoRA.** Every projection and every expert gets its own adapter, merged into the weights before they are synced, so the rollout engine needs no LoRA support of its own.
- **DiffusionART and ART-Flash.** DiffusionART is a built-in loss (`--loss-type art`). It trains MAGI-2's video and audio streams on their own steps, rewards and guidance, and its loss and gradient match the reference kernels to `1.4e-7`. ART-Flash trains on a random subset of the denoising steps.

## Get Started

Select your hardware and serving profile below to generate the launch command and video generation request payload (full installation steps and checkpoint layout live in the **[SGLang MAGI-2 Cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2)**):

<iframe src="/images/blog/magi-2-day0-support/command-picker.html" title="Interactive MAGI-2 launch command picker for NVIDIA and AMD GPUs" width="100%" height="670" style="display:block;width:100%;border:0;margin-top:0.75rem;"></iframe>

<p class="mathjax_ignore" style="color: #6b7280; font-size: 0.9rem; line-height: 1.5; margin-top: 0.4rem;">Set <strong>MODEL_PATH</strong> to your local <a href="https://huggingface.co/sand-ai/MAGI-2">sand-ai/MAGI-2</a> directory. Switch between <strong>Server launch</strong> and <strong>Request cURL</strong> above to copy both commands. For NVIDIA <strong>Fast</strong> (<code>sol_attn</code>), first install the isolated Sol 0.5.0 LSE-return setup from the <a href="https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2#try-sol-on-nvidia-gpus">Cookbook</a>; <strong>Balanced</strong> (<code>fa</code>) runs out of the box.</p>

## Acknowledgments

We thank the **Sand.ai** team for the MAGI-2 release and Day-0 collaboration, and the **NVIDIA** and **AMD** engineering teams for close hardware and kernel co-design across Blackwell, Hopper, and CDNA4.
