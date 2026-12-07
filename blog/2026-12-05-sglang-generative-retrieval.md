---
title: "Generative Retrieval in SGLang: Production-Scale Constrained Beam Search, Built Together"
author: "LinkedIn, NVIDIA, RadixArk, Tencent, Peking University, and the SGLang community"
date: "December 5, 2026"
previewImg: /images/blog/sglang-generative-retrieval/fig1-gr-overview.png
type: blog
---

<!-- TODO: individual names per organization -->

## Highlights:

Generative retrieval (GR) is now part of core SGLang. It uses a language model to generate catalog IDs with wide, catalog-constrained beam search, on the same server teams already run for chat and scoring. Most of the optimizations in this post ship in [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0):

- **More load per GPU at the same latency.** On one H200 at a 1.2 s p95 target, measured on the build in our paper [[1]](https://arxiv.org/abs/2611.22309), LinkedIn's qualification retrieval goes from 3 to **28 QPS** and Hiring Assistant sourcing from 6 to **24 QPS**. That is the same load on 11% to 25% of the inference GPUs.
- **Beam search is now a request parameter.** Set `beam_width` on SGLang's native HTTP and Python APIs, and it runs alongside chat and scoring traffic. Catalog constraints add one file shipped with the model.
- **The catalog lives inside the model.** Trie-Head, a model-native output head, keeps decoding on valid catalog IDs while preserving full-vocabulary scores, with no Python callbacks and no retraining.
- **Shared-context attention** now reads a request's prompt once per tile of up to 128 beams, not once per beam.
- **Lower launch overhead for beam decoding.** NVIDIA's sync-free launch reduces mean latency by 12.2% to 22.5% on an RTX PRO 6000. Beam CUDA graphs, arriving in the next release, reduce mean latency by up to **66.9%** on a B300 (0.6B model, one request in flight) and produce results bit-identical to eager decoding. In a separate [OneRec-1.7B benchmark](#onerec-latency-across-four-gpus) without catalog constraints, the in-review SGLang build showed **1.7–5.7× speedups on L20** and **1.9–4.7× on H20** over earlier published SGLang results, measured using whole-batch P99 latency.

## What Is Generative Retrieval?

Imagine the scenario where the recruiter types what they are looking for: a senior backend engineer with distributed-systems depth, Kubernetes experience, and a preference for Austin. Behind the search box, a model has well under a second to turn that intent into a pool of a few thousand candidates worth reviewing. Each candidate must be a real member of the catalog, and none may be invented.

Some of those engineers list Kubernetes as a skill. Others describe the clusters they've built and operated. Hiring Assistant draws on several retrieval methods, including keyword and embedding search, to find potential matches. It combines the ranked results from these sources and reranks the pool before the recruiter sees it.

A common way to run embedding search is with a **two-tower model**. One encoder turns profiles into vectors ahead of time. When the recruiter searches, the other encodes the request. An **approximate nearest-neighbor (ANN)** index finds nearby vectors and returns their **item IDs** so the system can look up the corresponding profiles. Each profile gets one similarity score, so a senior engineer with deep Kubernetes experience can score highly even if they live outside Austin.

Generative retrieval gives every catalog entry a **semantic ID (SID)**, a short sequence of codes such as `(17, 4, 9)`, each drawn from a small codebook. Related entries share prefixes, and the model *generates* IDs one code at a time, conditioned on the whole request. GR is a complementary candidate source; downstream ranking and human review still decide what users see.

Serving it is hard for two reasons. First, most code combinations name nothing, so the valid IDs form a **trie** and decoding must never leave it. Second, a candidate pool needs many IDs, so the engine runs **beam search**, keeping the best B partial IDs at each step. In the LinkedIn workloads below, B is 1,800 to 2,000.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig1-gr-overview.png">
  <img id="retrieval-animation" src="/images/blog/sglang-generative-retrieval/fig1-gr-overview.gif" alt="Generative retrieval in one picture: a hiring-intent request goes through a GR decoder model, and a beam of width 4 expands through a three-level SID trie, pruning prefixes with no catalog entry and resolving finished SIDs to catalog entries" width="960" height="498" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 1.</strong> The beam frontier expands through a three-level SID trie. Prefixes with no catalog entry are pruned, and finished SIDs resolve to items. Decoding is only three steps deep but very wide, and validity is checked at every step.</p>

The result looks nothing like chat: a long prompt, three decode steps, and thousands of sequences per request. Two costs dominate. The model scores the entire vocabulary for every beam, only for a constraint check to discard almost all of it. And every beam re-reads the same prompt, though beams differ by a token or two. SGLang's GR stack removes that repeated work.

### GR at LinkedIn and beyond

LinkedIn runs GR on two production-derived workloads with different catalogs, inputs, and serving goals [[1]](https://arxiv.org/abs/2611.22309):

| Workload | Model input | What the SIDs name | Serving goal |
| --- | --- | --- | --- |
| Hiring Assistant sourcing | A recruiter's hiring intent: role, skills, experience, and location, refined as the recruiter reviews early results | Members (sparse trie, 8,192 codes per codebook) | Online; p95 latency under load |
| Qualification retrieval | A member profile (~1,653 tokens) | Qualifications: skills, experience, education, licenses (dense trie, 256 codes) | Throughput for catalog-wide labeling |

Each SID is 3 codes from 3 codebooks, and only a small fraction of code triples name a real entry. A separate, access-controlled service resolves the generated SIDs, and the candidates join those from existing Boolean and semantic retrieval before ranking and recruiter review. Qualification labels are model predictions and are never used alone to make decisions about members.

The same shape fits far beyond hiring: articles and videos for a news or media feed, ad candidates for an auction, products in a store, jobs for a seeker. TIGER [[6]](https://arxiv.org/abs/2305.05065) introduced SID-based retrieval for recommendation, and industrial generative recommenders such as OneRec [[5]](https://arxiv.org/abs/2502.18965) decode semantic IDs with beam search. Swap the catalog, codebooks, and trie; the serving path stays the same.

## Why SGLang for Generative Retrieval

Teams that adopt GR often end up with a fork or a single-model engine. We wanted the opposite: GR as an ordinary feature of a server teams already run.

**Using it is simple.** Beam search is one sampling parameter, `beam_width`, on the native `/generate` HTTP API or the Python `sgl.Engine`; catalog constraints add a trie file and one config flag. Ranked IDs and per-sequence scores come back in `meta_info.beam_results`.

**It is flexible and extensible.** Any Hugging Face causal LM whose vocabulary includes SID tokens works. The trie is optional, the width is set per request (tested at up to 5,000 beams), and beam, chat, and scoring requests share one server. The catalog is a documented tensor file that ships with the model, fast paths are switched by flags, and constraints a trie can't express can still use a custom logit processor.

**It is also performant, and it is part of mainstream SGLang.** You get several times the load per GPU (see [Results](#results-49-the-load-at-the-same-latency) below) with full-vocabulary scores kept by default. Beam search, Trie-Head, and shared-context attention ship in [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0), not a fork, so GR users inherit every release, hardware enablement, and CI run.

There are a few ways to adopt it. Run SGLang as your **retrieval service** and call `/generate`. Keep your existing inference engine for chat or ranking and add SGLang **alongside it** as a retrieval sidecar; GR returns a list of IDs, so nothing downstream changes. Use `sgl.Engine` for **offline batch** jobs such as qualification labeling. Or consolidate: LinkedIn's next stage, LLM ranking with JEV-like decision models that score candidates, already runs on SGLang's Score API [[2]](https://lmsys.org/blog/2026-09-25-sglang-decision-models/).

## Results: 4–9× the Load at the Same Latency

Our paper [[1]](https://arxiv.org/abs/2611.22309) replays both LinkedIn workloads on one H200 against SGLang 0.5.19 beam search with a Python custom logit processor (CLP), the usual way to constrain decoding. The model and checkpoint are unchanged. Capacity is the highest offered load at which the mean per-run p95 latency stays within 1.2 s and at least 98% of requests complete. These numbers come from the paper's build of Trie-Head and shared-context attention, before NVIDIA's sync-free launch and CUDA-graph work landed.

<img src="/images/blog/sglang-generative-retrieval/fig2-linkedin-capacity.png" alt="LinkedIn workloads on one H200: closed-loop throughput at concurrency 1 to 32 and open-loop p95 latency against offered load, for qualification retrieval and Hiring Assistant sourcing, comparing SGLang 0.5.19 beam search plus a Python CLP with Trie-Head plus shared-context attention" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0;" />
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 2.</strong> LinkedIn production replays on the paper's build. Left: completed QPS at concurrency 1 to 32. Right: mean per-run p95 latency against offered load (log scale); a load passes when p95 stays within 1.2 s and at least 98% of requests complete. The highest passing load is ringed. B is beam width; C is codes per codebook.<br><strong>What to notice:</strong> capacity within the objective rises from 3 to 28 QPS (qualification retrieval) and 6 to 24 QPS (Hiring Assistant).</p>

<details id="capacity-animation" style="scroll-margin-top: 5rem;">
  <summary>Show the original open-loop capacity animation</summary>
  <picture>
    <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig2-linkedin-capacity.png">
    <img id="capacity-animation-image" src="/images/blog/sglang-generative-retrieval/fig2-linkedin-capacity.gif" alt="Animated open-loop p95 curves for both LinkedIn workloads: the highest passing offered load rises from 3 to 28 QPS for qualification retrieval and from 6 to 24 QPS for Hiring Assistant" width="960" height="460" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0;" />
  </picture>
</details>

The two mechanisms explained [below](#how-the-wide-beam-path-works) work together. On qualification retrieval, Trie-Head alone gives 1.21×, shared-context attention 2.52×, and both 4.23× in closed-loop throughput at concurrency 4. These rows come from different builds in the paper, so they aren't a strict ablation.

### What it means for cost

Capacity at a fixed latency target maps directly to GPUs. Serving the same Hiring Assistant load takes about 25% of the inference GPUs, and qualification retrieval about 11%. For offline labeling, closed-loop gains cut inference GPU-hours to 18–28% of the baseline. These are inference-only estimates, not measured production savings: tokenization, ID resolution, and other CPU work don't shrink with GPU time.

### OneRec latency across four GPUs

The speedups show up on a public model too. On OneRec-1.7B [[5]](https://arxiv.org/abs/2502.18965), without catalog constraints, we compared earlier publicly reported SGLang latencies with runs of NVIDIA's trie-free selection branch, still in review, on H20, RTX PRO 6000, A100, and L20, at 1,024 input tokens, 128 or 256 beams, and batches of 1, 4, or 8. This is whole-batch P99, not the production p95 above, and builds and some settings differ, so treat it as an end-to-end upgrade, not a measure of any single optimization.

<img src="/images/blog/sglang-generative-retrieval/fig3-onerec-latency.png" alt="OneRec-1.7B whole-batch P99 latency, old versus new SGLang, on H20, RTX PRO 6000, A100 and L20 at batch sizes 1, 4 and 8 with 128 or 256 beams" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0;" />
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 3.</strong> Whole-batch P99 at matched GPU, batch size and beam width; orange is old, blue is new, and panel axes scale independently. Builds and some settings differ, so this is an end-to-end comparison, not a same-build ablation.<br><strong>What to notice:</strong> new SGLang is 1.43–6.58× faster across all 24 pairs.</p>

## How the Wide Beam Path Works

Three changes make wide, constrained beams cheap: beam groups make beam search an ordinary request, Trie-Head puts the catalog inside the model, and shared-context attention reads the prompt once. NVIDIA's runtime work, in the next section, then keeps the GPU busy.

### Beam groups: beam search as a request parameter

We started by making beam search an ordinary part of SGLang rather than a special mode. A request sets `beam_width`, and `n` controls how many sequences come back. Internally, the request becomes a *beam group*: its rows share the prompt's KV cache instead of copying it, and a coordinator picks the next frontier across all of them. Beam groups live in the same continuous batches and memory pools as everything else, so widths can change per request with no restart. The scheduler reserves exactly the decode slots a group needs and never preempts part of a group.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig4-mixed-width-batching.png">
  <img id="mixed-batching-animation" src="/images/blog/sglang-generative-retrieval/fig4-mixed-width-batching.gif" alt="Mixed-width continuous batching: requests with 16, 64, 256 and 2,000 beams and three chat requests run in one decode batch, each beam group pointing at one shared prompt KV block, and the all-beam decode step replays the next captured CUDA graph size" width="960" height="568" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 4.</strong> After admission, requests with 16, 64, 256, and 2,000 beams run in one decode batch with chat requests; each beam group's rows point at one shared prompt KV block, and, with mixed-width replay (in review), a step of beam rows only replays the next captured CUDA graph size, padding the remainder.<br><strong>What to notice:</strong> one server and one memory pool serve every width and ordinary traffic.</p>

### Trie-Head: putting the catalog inside the model

The usual way to constrain decoding is a CLP: a Python callback that looks up each partial ID in a trie and masks everything else. At two thousand beams it sits in the hottest part of the loop. The LM head scores every vocabulary token on every beam, Python builds a vocabulary-wide mask, and selection runs over all of it.

Trie-Head [[1]](https://arxiv.org/abs/2611.22309) moves the constraint into the model's output path, a model-native output head that replaces the Python callback. The trie ships with the model as a small tensor file that SGLang validates at load time and keeps on the GPU. Each step projects only the active codebook, a few hundred to a few thousand tokens instead of the full vocabulary, and checks valid children on the device.

The subtle part is scoring. Beams compete for slots, so each beam must still be normalized over the *entire* vocabulary. Trie-Head streams that normalizer through the LM head in chunks, discarding each as it goes, so every valid token keeps its full-vocabulary score, the same value dense decoding computes, with no retraining. And because SID steps have no stop tokens, it keeps B candidates per step (B is the beam width) instead of twice B.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig5-trie-head.png">
  <img id="trie-head-animation" src="/images/blog/sglang-generative-retrieval/fig5-trie-head.gif" alt="Trie-Head data flow on the GPU: hidden states go through an active-codebook head and a streamed full-vocabulary normalizer, then GPU trie membership and per-request top-B selection, with no Python on the decode path" width="960" height="508" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 5.</strong> After Trie-Head: each step projects only the active codebook, streams the full-vocabulary normalizer, and checks the trie on the GPU, replacing the dense vocabulary-wide scores, Python callback and top-2B selection of the baseline.<br><strong>What to notice:</strong> retained scores shrink from N × V to N × C, Python leaves the decode loop, and the model's scores do not change.</p>

### Shared-context attention: read the prompt once

After the first step, all beams of a request attend to the same prompt and differ only in a one- or two-token tail. Ordinary decode attention treats each beam as its own sequence, so the prompt is read once per beam.

Shared-context attention applies the shared-prefix idea of prior work such as Hydragen [[4]](https://arxiv.org/abs/2402.05099) to beam groups. It groups beams into tiles of up to 128 and reads the prompt once per tile. It attends each tail separately and combines the two with an online-softmax merge that is mathematically exact; results differ from other attention backends only by floating-point order. At 2,000 beams, prompt reads per step fall from 2,000 to 16, and the saving grows with prompt length and beam width.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig6-shared-context-attention.png">
  <img id="shared-attention-animation" src="/images/blog/sglang-generative-retrieval/fig6-shared-context-attention.gif" alt="Shared-context attention: the shared prompt K/V is streamed once per 128-beam tile, each beam's private tail is read separately, and the two softmax states are merged exactly" width="960" height="478" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 6.</strong> Shared-context attention streams the prompt once per tile of beams, reads each beam's short private tail separately, and merges the two softmax states. Row-wise attention, the starting point, streams the whole prompt to every beam.<br><strong>What to notice:</strong> at B = 2,000, prompt reads per step drop from 2,000 to 16.</p>

## Lower launch overhead for beam decoding

With the math fixed, a new bottleneck appeared: on an RTX PRO 6000, the GPU sat idle for 69% of a 256-beam request while the host launched kernels, synchronized, and collected garbage. Xinyu Liu of NVIDIA DevTech APAC brought sync-free launch and beam decode CUDA graphs to SGLang.

First, the beam decoding path stopped waiting on the host. Inputs upload without blocking and unnecessary ops are skipped for pure beam batches, so beam selection starts GPU work almost immediately while the host prepares the next step. Next, beam decode steps became CUDA graphs that replay bit-identically to eager decoding. Both merged just after the v1.0 release branch was cut, so they ship in the next SGLang release. Follow-ups in review extend replay to mixed beam widths and speed up selection when there is no trie, cutting batch latency by 8.9%–15.3% for OneRec-1.7B at 256 beams on an RTX PRO 6000.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig7-cuda-graphs.png">
  <img id="cuda-graphs-animation" src="/images/blog/sglang-generative-retrieval/fig7-cuda-graphs.gif" alt="From GPU bubbles to graph replay: CPU and GPU lanes for one beam request, with four measurement cards for eager decode, sync-free launch, beam decode CUDA graphs, and graphs for any mix of widths" width="960" height="490" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 7.</strong> CPU and GPU lanes in the final stage: with variable-width graphs (in review), every decode step, including mixed-width batches, is one graph replay. It builds on three earlier stages: eager decoding, where the host launches every kernel and the GPU waits; sync-free launch; and fixed-width beam CUDA graphs.<br><strong>What to notice:</strong> each stage is labeled with its own setup; stages are not multiplicative.</p>

## Correctness and Limits

The fast paths do not change what the model returns. The trie artifact is checked against the catalog it encodes, and a dense-scoring oracle confirms that Trie-Head's compact scores match dense scoring. A faster mode that approximates the full-vocabulary normalizer exists, but it is opt-in, never the default. Against the Python-CLP baseline, full result sets overlap 97.5% for qualification retrieval and 93.6% for Hiring Assistant sourcing. The differences come from floating-point summation order, which reorders near-tied beams at the cutoff, and every returned ID is a valid catalog item.

There are limits today. Beam search is exposed on the native API, not yet the OpenAI-compatible one. SIDs have a fixed depth, so `max_new_tokens` must equal the number of codebooks. Beam decode graphs replay one fixed width per server until mixed-width replay lands. Beam search does not yet combine with speculative decoding, prefill-decode disaggregation, or DP attention, and constraints a trie cannot express, such as per-request eligibility, still need a custom logit processor. Most of these are on the roadmap under [What's Next](#whats-next-and-how-to-contribute).

## Getting Started

Install [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) (`uv pip install -U "sglang==1.0.0.*"`); it includes beam search, Trie-Head, and shared-context attention. To serve a GR model with catalog constraints, add `"beam_trie_output_head": true` to its `config.json` and ship `trie_output_head.safetensors` with the weights. The format is documented in `python/sglang/srt/beam_search/trie_config.py`. Then launch with shared-context attention enabled and send a request with `beam_width`:

```bash
SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1 \
python -m sglang.launch_server --model-path <your-gr-model> \
  --attention-backend flashinfer \
  --cuda-graph-bs-decode 256 512 1024 2048 --max-running-requests 2560

curl -s localhost:30000/generate -H 'Content-Type: application/json' -d '{
  "text": "<request context>",
  "sampling_params": {"beam_width": 256, "n": 256, "max_new_tokens": 3}}' \
  | jq '.meta_info.beam_results[:3]
        | map({ids: .output_ids, score: .meta_info.sequence_score})'
```

For offline batch jobs, the Python engine takes the same sampling parameters:

```python
import sglang as sgl

llm = sgl.Engine(model_path="<your-gr-model>", attention_backend="flashinfer")
out = llm.generate("<request context>",
                   {"beam_width": 256, "n": 256, "max_new_tokens": 3})
top3 = out["meta_info"]["beam_results"][:3]
```

Each beam counts as one row toward `--max-running-requests` and the CUDA-graph sizes, and `max_new_tokens` should equal the number of codebooks.

NVIDIA's beam decode CUDA graphs arrive in the next SGLang release. There, add two variables to the launch command above:

```bash
SGLANG_ENABLE_BEAM_DECODE_GRAPH=1 \
SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH=256 \
SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1 \
python -m sglang.launch_server ...
```

Until mixed-width replay lands, set `SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH` to your most common beam width; other widths run eagerly.

## Built Together: A Year Upstream

No single pull request delivered this; the work was handed forward. In December 2025, Tencent proposed a complete beam search design for SGLang, with per-request widths, per-sequence scores, and OpenAI-compatible endpoints. That pull request did not merge, but its design shaped what followed.

In mid-2026, LinkedIn rebased that work for production parity, and RadixArk's Liangsheng Yin rebuilt it as a first-class request parameter that merged in August. In November, LinkedIn added Trie-Head and shared-context attention and published the accompanying paper; both are part of [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0). Within two weeks, NVIDIA's sync-free launch and CUDA-graph work followed.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig8-timeline.png">
  <img id="timeline-animation" src="/images/blog/sglang-generative-retrieval/fig8-timeline.gif" alt="Timeline of beam search work in SGLang from January 2025 to December 2026, colored by organization: Tencent, LinkedIn, RadixArk, NVIDIA, Peking University and the community" width="960" height="478" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 8.</strong> Milestones from January 2025 to December 2026, colored by organization, with community fix and extension PRs clustered beneath them.<br><strong>What to notice:</strong> the work was handed forward across Tencent, LinkedIn, RadixArk, NVIDIA, Peking University and the community.</p>

Nearly 20 contributors have opened beam-search pull requests, from scheduler fixes to tensor-parallel selection. The [appendix](#appendix-pull-requests) lists the main ones.

## What's Next and How to Contribute

GR serving in SGLang is still nascent. Below tracks the remaining work where your contribution would matter the most:

| Priority | Work item | Why it matters |
| --- | --- | --- |
| **P0** | Tensor-parallel Trie-Head and distributed selection (in review) | Serves larger GR models and vocabularies across GPUs. |
| **P0** | Opt-in RecSys mode for catalog-constrained SID beam search with paged KV | An opt-in switch restricts SID beam expansion to valid catalog prefixes, and beam search supports larger KV pages, releasing per-request beam KV buffers when the search completes. |
| **P0** | Beam search with speculative decoding, prefill-decode disaggregation, and data-parallel attention | Lets GR run on the same deployment topologies as chat. |
| **P1** | Richer constraints: variable-depth IDs, per-request eligibility or freshness | Lifts the fixed-depth limit and filters during generation instead of after it. |
| **P1** | Beam search on the OpenAI-compatible API | Lets existing OpenAI SDK clients adopt GR without the native API. |
| **P1** | Hybrid-attention models and hierarchical KV caching (HiCache) for long user histories (in review) | Longer histories and newer model families at the same cost. |
| **P2** | Cookbooks for public GR models, and accelerators beyond NVIDIA GPUs | Lowers the barrier to a first deployment and widens hardware choice. |

If you run generative retrieval or recommendation in production, open an issue or a pull request in [sgl-project/sglang](https://github.com/sgl-project/sglang), or find us on the [SGLang Slack](https://slack.sglang.io).

## Acknowledgements

We thank cswuyg from Tencent, whose beam search design laid the foundation for this work, and Liangsheng Yin from RadixArk, who landed beam search in SGLang and has shepherded every major change since.

From LinkedIn, the work was led by Vedant Jhaveri, Arashpreet Singh Mor, Satyam Kumar, Alex Tsun, Qing Lan, Shaunak Mishra, Sriram Vasudevan, Chunnan Yao, Fedor Borisyuk, and Shirisha Singh.

From NVIDIA's DevTech APAC team, we thank Xinyu Liu, Junyi Qiu, Yulu Liu (intern), Bin Chai, and Alex Liu for the many discussions and GPU optimizations they contributed to SGLang.

We also thank the community contributors: laixinn, LingZ315, chenxb002, ishandhanani, yych0745, joshuuuasu, davidliuk, deep1blue, apex-mochen, geoffreyQiu, wangwu-30, kjuuii, GEJXD, and Haoyang Ping (Peking University).

Finally, we thank Lingyan Hao from SGLang and Lomis Chen from NVIDIA for bringing the community together and for product, prioritization, and alignment support.

## Benchmark Setup

**Production replays** [[1]](https://arxiv.org/abs/2611.22309):

- **Hardware:** one H200 per run, with BF16 weights and KV cache.
- **Qualification retrieval:** 0.6B model, B = 1,800, a dense trie over 3 codebooks of 256 codes, and 1,653-token prompts on average, with prefix caching on.
- **Hiring Assistant:** 1.7B model, B = 2,000, a sparse trie over 3 codebooks of 8,192 codes, and 252-token prompts, with prefix caching off.
- **Protocol:** five runs of 1,000 measured requests each. A load passes when the mean per-run p95 stays within 1.2 s and at least 98% of requests complete.
- **Baseline:** SGLang 0.5.19 native beam search with a Python CLP. The new path is the paper's build.
- **Component gains** are closed-loop throughput at concurrency 4 (qualification retrieval) and 8 (Hiring Assistant).

**Graph replay:** B300, Qwen3-0.6B with a one-million-item trie, 2,048-token prompts, 256 beams, and three new tokens. Results are mean latency at one request in flight.

**Sync-free launch:** RTX PRO 6000 (SM120) at concurrency 1–4. **Mixed-width graphs:** H100, Qwen3-0.6B, one request in flight cycling through widths 16/64/256. **Trie-free selection:** RTX PRO 6000, OneRec-1.7B (vocabulary 176,384), 1,024 input tokens, 3 output tokens, whole-batch latency.

**Four-GPU OneRec P99:** OpenOneRec/OneRec-1.7B, BF16, 1,024 input tokens, three generated SID tokens, full vocabulary, and catalog constraints off. New runs use the in-review trie-free selection branch at revision a3551f5 and time 48 whole batches after three warmups with prefix caching disabled. Earlier values are previously published SGLang results read from charts, so settings and sample counts vary.

**Cost estimates** divide baseline GPU demand by the measured capacity or throughput ratio. They cover GPU inference only, not tokenization, ID resolution, or other pipeline stages.

## References

1. Jhaveri et al. [*Efficient Wide-Beam Generative Retrieval with Model-Native Trie Decoding and Shared-Context Attention*](https://arxiv.org/abs/2611.22309). arXiv:2611.22309, 2026.
2. Ramachandran et al. [*Scaling JEV-like Decision Models with SGLang*](https://lmsys.org/blog/2026-09-25-sglang-decision-models/). LMSYS blog, September 2026.
3. NVIDIA recsys-examples, [*SID-GR Inference*](https://github.com/NVIDIA/recsys-examples/tree/main/examples/sid-gr-inference).
4. Juravsky et al. [*Hydragen: High-Throughput LLM Inference with Shared Prefixes*](https://arxiv.org/abs/2402.05099). arXiv:2402.05099, 2024.
5. Deng et al. [*OneRec: Unifying Retrieve and Rank with Generative Recommender and Iterative Preference Alignment*](https://arxiv.org/abs/2502.18965). arXiv:2502.18965, 2025.
6. Rajput et al. [*Recommender Systems with Generative Retrieval*](https://arxiv.org/abs/2305.05065). NeurIPS 2023.

## Appendix: Pull Requests

The main [sgl-project/sglang](https://github.com/sgl-project/sglang) pull requests behind this post. NVIDIA's merged changes were re-landed by RadixArk with authorship preserved.

| PR | Contribution | Author |
| --- | --- | --- |
| **In SGLang v1.0.0** | | |
| [#31626](https://github.com/sgl-project/sglang/pull/31626) | Beam search as a per-request parameter on the native API | RadixArk (hnyls2002) |
| [#44349](https://github.com/sgl-project/sglang/pull/44349) | Trie-Head and shared-context attention | LinkedIn (vedantjh2) |
| [#46855](https://github.com/sgl-project/sglang/pull/46855) | Scheduler: reserve rows for beam leaders admitted in the same prefill | Community (apex-mochen) |
| [#47381](https://github.com/sgl-project/sglang/pull/47381) | Scheduler: retire the beam group of an aborted chunked leader | RadixArk (hnyls2002) |
| [#48757](https://github.com/sgl-project/sglang/pull/48757) | Scheduler: abort beam groups on retract; close request-drop gaps | RadixArk (hnyls2002) |
| **Merged; next release** | | |
| [#53660](https://github.com/sgl-project/sglang/pull/53660) | Sync-free launch, with opt-in SM120 GEMM and split-KV | NVIDIA (Xinyu Liu) |
| [#53659](https://github.com/sgl-project/sglang/pull/53659) | Beam decode CUDA graphs | NVIDIA (Xinyu Liu) |
| [#53658](https://github.com/sgl-project/sglang/pull/53658) | Shared-context kernel: K/V past 2^31 elements | RadixArk (hnyls2002) |
| **In review** | | |
| [#53919](https://github.com/sgl-project/sglang/pull/53919) | CUDA-graph replay for any mix of beam widths | NVIDIA (lauthu) |
| [#54346](https://github.com/sgl-project/sglang/pull/54346) | Faster beam search without a trie | NVIDIA (lauthu) |
| [#54092](https://github.com/sgl-project/sglang/pull/54092) | Candidate selection distributed across tensor-parallel ranks | Peking University (HaoyangPing0324) |
| [#49451](https://github.com/sgl-project/sglang/pull/49451) | Paged KV and item-catalog constraints (proof of concept) | Community (geoffreyQiu) |
| [#53292](https://github.com/sgl-project/sglang/pull/53292) | Recurrent hybrid-attention models | LinkedIn (vedantjh2) |
| [#44434](https://github.com/sgl-project/sglang/pull/44434) | Beam search with sliding-window hybrid caches | Community (joshuuuasu) |
| [#46371](https://github.com/sgl-project/sglang/pull/46371) | Mixed-width admission fix and lower decode overhead | Community (davidliuk) |
| **Earlier designs (closed)** | | |
| [#3066](https://github.com/sgl-project/sglang/pull/3066) | First beam search prototype | Community (laixinn) |
| [#15645](https://github.com/sgl-project/sglang/pull/15645) | Beam search design with per-request widths and scores | Tencent (cswuyg) |
| [#27716](https://github.com/sgl-project/sglang/pull/27716) | Production-parity rebase of that design, superseded by #31626 | LinkedIn (vedantjh2) |
| [#49429](https://github.com/sgl-project/sglang/pull/49429) | SM120 speedups, re-landed in #53660 | NVIDIA (lauthu) |
| [#52787](https://github.com/sgl-project/sglang/pull/52787) | Beam decode CUDA graphs, re-landed as #53659 | NVIDIA (lauthu) |
