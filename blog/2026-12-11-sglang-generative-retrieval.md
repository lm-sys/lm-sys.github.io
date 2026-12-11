---
title: "Generative Retrieval in SGLang: Production-Scale Constrained Beam Search"
author: "NVIDIA and the SGLang team"
date: "December 11, 2026"
previewImg: /images/blog/sglang-generative-retrieval/fig1-gr-overview.png
type: blog
---

## Highlights:

With [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0), developers can now serve generative retrieval (GR) models for search and recommendation directly in SGLang, using the same inference engine they already use for chat and scoring. Instead of generating text, these models generate ranked lists of valid catalog items, from products and videos to job listings and candidate profiles.

With native support for wide, catalog-constrained beam search, SGLang makes these workloads practical to serve at production scale without a specialized inference engine. The main improvements include:

- **4-9x more load per GPU at the same latency.** For instance, a single NVIDIA H200 GPU went from a QPS of 3 to 28 for qualification retrieval and a QPS from 6 to 24 for Hiring Assistant sourcing at LinkedIn [[1]](https://arxiv.org/abs/2611.22309). That is the same load on 11% to 25% of the inference GPUs.
- **Beam search is now a request parameter.** One can easily set `beam_width` on SGLang's native HTTP and Python APIs, where it runs alongside chat and scoring traffic. Catalog constraints here only add one file shipped with the model.
- **The catalog lives inside the model.** Trie-Head [[1]](https://arxiv.org/abs/2611.22309), a model-native output head, keeps decoding on valid catalog IDs while preserving full-vocabulary scores, with no Python callbacks and no retraining.
- **Shared-context attention** [[1]](https://arxiv.org/abs/2611.22309) where it reads a request's prompt once per tile of up to 128 beams, instead of once per beam.
- **Lower launch overhead for beam decoding.** NVIDIA's sync-free launch reduces mean latency by 12.2% to 22.5% on an NVIDIA RTX PRO 6000 Blackwell (1 to 4 requests in flight), and beam CUDA graphs, arriving in the next release, by up to 66.9% on an NVIDIA B300 (0.6B model, one request in flight) and produce results bit-identical to eager decoding. In a separate [OneRec-1.7B benchmark](#onerec-latency-across-four-gpus) without catalog constraints, the in-review SGLang build showed **1.7–5.7× speedups on L20** and **1.9–4.7× on H20** over earlier published SGLang results, measured using whole-batch P99 latency.

## What Is Generative Retrieval?

Generative retrieval (GR) uses a language model to generate the IDs of catalog items directly, which fits wherever an application needs a shortlist of valid items, whether it be candidates for a hiring search, videos or articles for a feed, ads for an auction, products in a store, or jobs for a seeker.

Imagine the scenario where the recruiter types what they are looking for: *a senior backend engineer with distributed-systems depth, Kubernetes experience, and a preference for Austin*. Behind the search box, a model has less than a second to convert that intent into a pool of a thousand candidates worth reviewing, where each candidate must be a real valid member of the catalog.

Now, some of those engineers list Kubernetes as a skill, while others describe the clusters they've built and operated. GR generates and adds another source of candidates. It then combines the boolean and semantic results, and ranks and reranks the results before the recruiter sees them.

From the technical side, a common way to run embedding search is via a **two-tower model**. One encoder would turn profiles into vectors ahead of time so that when the recruiter searches, an **approximate nearest-neighbor (ANN)** index would find the nearby vectors and return their **item IDs** so the system can look up the corresponding profiles. Here, each profile gets one similarity score, so *a senior engineer with deep Kubernetes experience* can score highly even if they live outside Austin.

Generative retrieval gives every catalog entry a **semantic ID (SID)**, a short sequence of codes such as `(17, 4, 9)`, each drawn from a small codebook. Related entries share prefixes, and the model *generates* IDs one code at a time conditioned on the whole request. Note that GR is acting as a complementary candidate source here, and downstream ranking and human review still decide what the users see.

Serving GR is hard for two reasons [[1]](https://arxiv.org/abs/2611.22309). First, most SID code combinations mean nothing, so the valid IDs that end up forming a **trie** would constrain the exact items that can be decoded. Second, a candidate pool needs many IDs, so the engine needs to run **beam search** to keep the best B partial IDs at each step. In the paper's two LinkedIn workloads, B is set to 1,800 and 2,000 [[1]](https://arxiv.org/abs/2611.22309).

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig1-gr-overview.png">
  <img id="retrieval-animation" src="/images/blog/sglang-generative-retrieval/fig1-gr-overview.gif" alt="Generative retrieval in one picture: a hiring-intent request goes through a GR decoder model, and a beam of width 4 expands through a three-level SID trie, pruning prefixes with no catalog entry and resolving finished SIDs to catalog entries" width="960" height="498" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 1.</strong> The beam frontier expands through a three-level SID trie, as in the paper's three-step trie-constrained beam search. Prefixes with no catalog entry are pruned, and finished SIDs resolve to items. Decoding is only three steps deep but very wide, and validity is checked at every step.</p>

Unlike chat, a GR request has one prompt shared by all beams, only three decode steps, and thousands of candidate sequences. The paper identifies two main costs [[1]](https://arxiv.org/abs/2611.22309). First, the model scores the full vocabulary for every beam, then a constraint check discards nearly all of it. Second, every beam re-reads the same prompt even though beams differ by just a token or two. SGLang's GR stack removes both.

### Paper case study: GR at LinkedIn

The paper evaluates two production-derived LinkedIn workloads with different catalogs, inputs, and serving goals [[1]](https://arxiv.org/abs/2611.22309):

| Workload | Model input | What the SIDs name | Serving goal |
| --- | --- | --- | --- |
| LinkedIn Hiring Assistant sourcing | A recruiter's hiring intent, which may combine role, skills, experience, and location, refined during calibration | Members (sparse trie, 8,192 codes per codebook) | Online; p95 latency under load |
| Qualification Retrieval Platform | A member profile (~1,653 tokens on average) | Qualifications: skills, experience, education, licenses (dense trie, 256 codes) | Throughput for catalog-wide labeling |

In both workloads, each SID is 3 codes from 3 codebooks, and only a small fraction of code triples name a real entry [[1]](https://arxiv.org/abs/2611.22309). Per the paper, mapping generated SIDs to member records happens in a separate, access-controlled service, and the resolved candidates join those from existing Boolean and semantic sourcing before downstream ranking and recruiter review. The paper also notes that predicted qualification labels are not used on their own to make decisions about members.

The same shape fits far beyond hiring: articles and videos for a news or media feed, ad candidates for an auction, products in a store, jobs for a seeker. TIGER [[6]](https://arxiv.org/abs/2305.05065) introduced SID-based retrieval for recommendation, and industrial generative recommenders such as OneRec [[5]](https://arxiv.org/abs/2502.18965) decode semantic IDs with beam search. Swap the catalog, codebooks, and trie; the serving path stays the same.

## Why SGLang for Generative Retrieval

Teams that adopt GR often end up with a fork or a single-model engine. We wanted the opposite: GR as an ordinary feature of a server teams already run.

**Using it is simple.** Beam search is one sampling parameter, `beam_width`, on the native `/generate` HTTP API or the Python `sgl.Engine`; catalog constraints add a trie file and one config flag. Ranked IDs and per-sequence scores come back in `meta_info.beam_results`.

**It is flexible and extensible.** Any Hugging Face causal LM whose vocabulary includes SID tokens works. The trie is optional, the width is set per request (tested at up to 5,000 beams), and beam, chat, and scoring requests share one server. The catalog is a documented tensor file that ships with the model, fast paths are switched by flags, and constraints a trie can't express can still use a custom logit processor.

**It is also performant, and it is part of mainstream SGLang.** You get several times the load per GPU (see [Results](#results-49-the-load-at-the-same-latency) below) with full-vocabulary scores kept by default. Beam search, Trie-Head, and shared-context attention ship in [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0), not a fork, so GR users inherit every release, hardware enablement, and CI run.

There are a few ways to adopt it. Run SGLang as your **retrieval service** and call `/generate`. Keep your existing inference engine for chat or ranking and add SGLang **alongside it** as a retrieval sidecar; GR returns a list of IDs, so nothing downstream changes. Use `sgl.Engine` for **offline batch** jobs such as qualification labeling. If you also run an LLM reranker, you can serve it through SGLang's Score API. Our earlier write-up with LinkedIn shows how to use it for JEV-like decision models [[2]](https://lmsys.org/blog/2026-09-25-sglang-decision-models/).

## Results: 4–9× the Load at the Same Latency

The Trie-Head paper [[1]](https://arxiv.org/abs/2611.22309) replays both LinkedIn workloads on one H200 against [SGLang 0.5.19](https://github.com/sgl-project/sglang/releases/tag/v0.5.19) beam search with a Python custom logit processor (CLP), the usual way to constrain decoding. The model and checkpoint are unchanged. Capacity is the highest offered load at which the mean per-run p95 latency stays within 1.2 s and at least 98% of requests complete. These numbers come from the paper's build of Trie-Head and shared-context attention, before NVIDIA's sync-free launch and NVIDIA CUDA™ graph work landed.

<img src="/images/blog/sglang-generative-retrieval/fig2-linkedin-capacity.png" alt="LinkedIn workloads on one H200: closed-loop throughput at concurrency 1 to 32 and open-loop p95 latency against offered load, for qualification retrieval and Hiring Assistant sourcing, comparing SGLang 0.5.19 beam search plus a Python CLP with Trie-Head plus shared-context attention" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0;" />
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 2.</strong> Production-derived LinkedIn replays from the paper. Left: completed QPS at concurrency 1 to 32. Right: mean per-run p95 latency against offered load (log scale); a load passes when p95 stays within 1.2 s and at least 98% of requests complete. The highest passing load is ringed. B is beam width; C is codes per codebook.<br><strong>What to notice:</strong> capacity within the objective rises from 3 to 28 offered QPS (Qualification Retrieval Platform) and from 6 to 24 (LinkedIn Hiring Assistant).</p>

The paper reports that the two mechanisms explained [below](#how-the-wide-beam-path-works) work together. On the Qualification Retrieval Platform at concurrency 4, Trie-Head alone gives 1.21× closed-loop throughput, shared-context attention alone 2.52×, and both 4.23×. On LinkedIn Hiring Assistant at concurrency 8, each alone gives 1.50× and both 2.37×. The paper notes these rows come from different builds, so they are not a same-build ablation.

### What it means for cost

Capacity at a fixed latency target maps directly to GPUs. Serving the same LinkedIn Hiring Assistant load takes about 25% of the inference GPUs, and the Qualification Retrieval Platform about 11%. For offline labeling, inverting the paper's closed-loop gains on the Qualification Retrieval Platform (3.63–5.57×) [[1]](https://arxiv.org/abs/2611.22309) cuts inference GPU-hours to 18–28% of the baseline. These are derived, inference-only estimates, not measured savings: as noted, tokenization, identifier resolution, and other CPU-side work do not scale with GPU inference time [[1]](https://arxiv.org/abs/2611.22309).

### OneRec latency across four GPUs

The speedups show up on a public model too. On OneRec-1.7B [[5]](https://arxiv.org/abs/2502.18965), without catalog constraints, we compared earlier publicly reported SGLang latencies with runs of current SGLang plus the in-review trie-free selection branch on NVIDIA H20, RTX PRO 6000 Blackwell, A100, and L20 GPUs at 1,024 input tokens, 128 or 256 beams, and batches of 1, 4, or 8. This is whole-batch P99, not the production p95 above, and builds and some settings differ, so treat it as an end-to-end upgrade, not a measure of any single optimization.

<img src="/images/blog/sglang-generative-retrieval/fig3-onerec-latency.png" alt="OneRec-1.7B whole-batch P99 latency, old versus new SGLang, on H20, RTX PRO 6000, A100 and L20 at batch sizes 1, 4 and 8 with 128 or 256 beams" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0;" />
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 3.</strong> Whole-batch P99 at matched GPU, batch size and beam width; orange is old, blue is new, and panel axes scale independently. Builds and some settings differ, so this is an end-to-end comparison, not a same-build ablation.<br><strong>What to notice:</strong> new SGLang is 1.43–6.58× faster across all 24 pairs.</p>

## How the Wide Beam Path Works

There are three changes that make wide, constrained beams affordable:

- Beam groups that make beam search an ordinary request in SGLang,
- Trie-Head that moves catalog items into the model, so each step scores only the valid items instead of the full vocabulary, and
- Shared-context attention [[1]](https://arxiv.org/abs/2611.22309) that reads the shared prompt once per tile of beams, instead of once per beam.

NVIDIA's subsequent runtime work then keeps the GPU utilized.

### Beam groups: beam search as a request parameter

We started by making beam search an ordinary part of SGLang rather than a special mode. The `beam_width` could be set by the request, and the `n` parameter controls how many sequences return. Internally, the request becomes a *beam group*: its rows share the prompt's KV cache instead of copying it, and a coordinator picks the next frontier across all of them. Beam groups here live in the same continuous batches and memory pools as everything else, so widths can change per request with no restart. The paper [[1]](https://arxiv.org/abs/2611.22309) describes this shared prompt with private beam tails, and per-request widths on shared scheduling and memory. The scheduler reserves exactly the decode slots a group needs and never preempts part of a group.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig4-mixed-width-batching.png">
  <img id="mixed-batching-animation" src="/images/blog/sglang-generative-retrieval/fig4-mixed-width-batching.gif" alt="Mixed-width continuous batching: requests with 16, 64, 256 and 2,000 beams and three chat requests run in one decode batch, each beam group pointing at one shared prompt KV block, and the all-beam decode step replays the next captured CUDA graph size" width="960" height="568" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 4.</strong> After admission, requests with 16, 64, 256, and 2,000 beams run in one decode batch with chat requests; each beam group's rows point at one shared prompt KV block, and, with mixed-width replay (in review), a step of beam rows only replays the next captured CUDA graph size, padding the remainder.<br><strong>What to notice:</strong> one server and one memory pool serve every width and ordinary traffic.</p>

### Trie-Head: putting the catalog inside the model

The usual way to constrain decoding is via CLP, which is a Python callback that looks up each partial ID in a trie and masks everything else. With the width of 2,000 beams, it sits in the hottest part of the loop. The LM head scores every vocabulary token on every beam, the Python builds a vocabulary-wide mask, and selection then runs over all of it.

Trie-Head, introduced in [[1]](https://arxiv.org/abs/2611.22309), moves the constraint into the model's output path, a model-native output head that replaces the Python callback. The trie ships with the model as a small tensor file that SGLang validates at load time and keeps on the GPU. Each step projects only the active codebook, a few hundred to a few thousand tokens instead of the full vocabulary, and checks valid children on the device.

The subtle part here is *scoring*. Since beams compete for slots, each beam then must still be normalized over the *entire* vocabulary. Trie-Head streams that normalizer through the LM head in chunks, discarding each as it goes, so every valid token keeps its full-vocabulary score, the same value dense decoding computes, with no retraining. And because SID steps have no stop tokens, it keeps B candidates per step (B is the beam width) instead of twice B.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig5-trie-head.png">
  <img id="trie-head-animation" src="/images/blog/sglang-generative-retrieval/fig5-trie-head.gif" alt="Trie-Head data flow on the GPU: hidden states go through an active-codebook head and a streamed full-vocabulary normalizer, then GPU trie membership and per-request top-B selection, with no Python on the decode path" width="960" height="508" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 5.</strong> After Trie-Head: each step projects only the active codebook, streams the full-vocabulary normalizer, and checks the trie on the GPU, replacing the dense vocabulary-wide scores, Python callback and top-2B selection of the baseline.<br><strong>What to notice:</strong> retained scores shrink from N × V to N × C, Python leaves the decode loop, and the model's scores do not change.</p>

### Shared-context attention: read the prompt once

As the paper describes [[1]](https://arxiv.org/abs/2611.22309), after the first step, all beams of a request attend to the same prompt and differ only in a one- or two-token tail. Ordinary decode attention treats each beam as its own sequence, so the prompt is read once per beam.

Shared-context attention <a class="cite-marker" href="https://arxiv.org/abs/2611.22309">[1, §4]</a> applies the shared-prefix idea of prior work such as Hydragen [[4]](https://arxiv.org/abs/2402.05099) to beam groups. It tiles beam queries and reads the prompt's K/V once per tile; SGLang's kernel uses tiles of up to 128 beams. It attends each tail separately and combines the two with an online-softmax merge that is mathematically exact; results differ from other attention backends only by floating-point order. With 128-beam tiles, 2,000 beams need 16 prompt reads per step instead of 2,000, and the saving grows with prompt length and beam width.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig6-shared-context-attention.png">
  <img id="shared-attention-animation" src="/images/blog/sglang-generative-retrieval/fig6-shared-context-attention.gif" alt="Shared-context attention: the shared prompt K/V is streamed once per 128-beam tile, each beam's private tail is read separately, and the two softmax states are merged exactly" width="960" height="478" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 6.</strong> Shared-context attention streams the prompt once per tile of beams, reads each beam's short private tail separately, and merges the two softmax states. Row-wise attention, the starting point, streams the whole prompt to every beam.<br><strong>What to notice:</strong> with 128-beam tiles at B = 2,000, prompt reads per step drop from 2,000 to 16.</p>

## Lower launch overhead for beam decoding

With the math fixed, a new bottleneck appeared: on an NVIDIA RTX PRO 6000, the GPU sat idle for 69% of a 256-beam request while the host launched kernels, synchronized, and collected garbage. Xinyu Liu of NVIDIA brought sync-free launch and beam decode CUDA graphs to SGLang.

First, the beam decoding path stopped waiting on the host. Inputs upload without blocking and unnecessary ops are skipped for pure beam batches, so beam selection starts GPU work almost immediately while the host prepares the next step. Next, beam decode steps became CUDA graphs that replay bit-identically to eager decoding. Both merged just after the v1.0 release branch was cut, so they ship in the next SGLang release. Follow-ups in review extend replay to mixed beam widths and speed up selection when there is no trie, cutting batch latency by 8.9%–15.3% for OneRec-1.7B at 256 beams on an RTX PRO 6000.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig7-cuda-graphs.png">
  <img id="cuda-graphs-animation" src="/images/blog/sglang-generative-retrieval/fig7-cuda-graphs.gif" alt="From GPU bubbles to graph replay: CPU and GPU lanes for one beam request, with four measurement cards for eager decode, sync-free launch, beam decode CUDA graphs, and graphs for any mix of widths" width="960" height="490" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 7.</strong> CPU and GPU lanes in the final stage: with variable-width graphs (in review), every decode step, including mixed-width batches, is one graph replay. It builds on three earlier stages: eager decoding, where the host launches every kernel and the GPU waits; sync-free launch; and fixed-width beam CUDA graphs.<br><strong>What to notice:</strong> each stage is labeled with its own setup; stages are not multiplicative.</p>

## Correctness and Limits

The fast paths do not change what the model returns. In the paper, the trie artifact is checked against the catalog it encodes, and a dense-scoring oracle confirms that Trie-Head's compact scores match dense scoring <a class="cite-marker" href="https://arxiv.org/abs/2611.22309">[1, §5.3; Appendix B]</a>. A faster mode that approximates the full-vocabulary normalizer exists, but it is opt-in, never the default. Against the Python-CLP baseline, the paper reports full-beam SID set agreement of 97.50% for the Qualification Retrieval Platform and 93.58% for LinkedIn Hiring Assistant, averaged over 1,000 prompts per workload. Set agreement is not a bitwise-equivalence guarantee: the differences come from floating-point summation order, which reorders near-tied beams at the cutoff, and every returned ID is a valid catalog item.

There are limits today. Beam search is exposed on the native API, not yet the OpenAI-compatible one. SIDs have a fixed depth, so `max_new_tokens` must equal the number of codebooks. Beam decode graphs replay one fixed width per server until mixed-width replay lands. Beam search does not yet combine with speculative decoding, prefill-decode disaggregation, or DP attention, and constraints a trie cannot express, such as per-request eligibility, still need a custom logit processor. Most of these are on the roadmap under [What's Next](#whats-next-and-how-to-contribute).

## Getting Started

Get started by installing [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) (`uv pip install -U "sglang==1.0.0.*"`)! It includes the aforementioned improvements around beam search, Trie-Head, and shared-context attention. To serve a GR model with catalog constraints, simply add `"beam_trie_output_head": true` to its `config.json` and specify `trie_output_head.safetensors` with relevant weights. The format is documented in `python/sglang/srt/beam_search/trie_config.py`. You can then launch with shared-context attention enabled and submit the request with specified `beam_width`:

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

Note that each beam counts as one row toward `--max-running-requests` and the CUDA-graph sizes, so `max_new_tokens` should equal the number of codebooks.

NVIDIA's beam decode CUDA graphs arrive in the next SGLang release. There, add two variables to the launch command above:

```bash
SGLANG_ENABLE_BEAM_DECODE_GRAPH=1 \
SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH=256 \
SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION=1 \
python -m sglang.launch_server ...
```

Until mixed-width replay lands, set `SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH` to your most common beam width; other widths run eagerly.

## A Year Upstream

No single team or pull request built this. It took a village where contributors across companies and the SGLang community built on top of one another's work.

In December 2025, Tencent proposed a complete beam search design for SGLang, with per-request widths, per-sequence scores, and OpenAI-compatible endpoints. That pull request did not merge, but its design shaped what followed.

In mid-2026, developers from LinkedIn rebased that work for production parity, and Liangsheng Yin from SGLang rebuilt it as a first-class request parameter that merged in August. In November, developers from LinkedIn added Trie-Head and shared-context attention, described in the accompanying paper [[1]](https://arxiv.org/abs/2611.22309); both are part of [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0). Within two weeks, NVIDIA's sync-free launch and CUDA-graph work followed.

<picture>
  <source media="print, (prefers-reduced-motion: reduce)" srcset="/images/blog/sglang-generative-retrieval/fig8-timeline.png">
  <img id="timeline-animation" src="/images/blog/sglang-generative-retrieval/fig8-timeline.gif" alt="Timeline of beam search work in SGLang from January 2025 to December 2026, colored by contributor group: Tencent, developers from LinkedIn, the SGLang team, NVIDIA, Peking University, and the community" width="960" height="478" loading="lazy" style="display: block; width: 100%; max-width: 100%; height: auto; margin: 0.75rem auto 0; scroll-margin-top: 5rem;" />
</picture>
<p style="color: #6b7280; font-size: 0.875rem; margin-top: 0.25rem; margin-bottom: 1rem;"><strong>Figure 8.</strong> Milestones from January 2025 to December 2026, colored by contributor group, with community fix and extension PRs clustered beneath them.<br><strong>What to notice:</strong> the work was handed forward across Tencent, developers from LinkedIn, the SGLang team, NVIDIA, Peking University, and the community.</p>

Nearly 20 contributors have opened beam-search pull requests, from scheduler fixes to tensor-parallel selection.

## What's Next and How to Contribute

GR serving in SGLang is still nascent. The remaining work, where your contribution would matter the most, is tracked in [this RFC](https://github.com/sgl-project/sglang/issues/48766).

If you run generative retrieval or recommendation in production, please feel free to open an issue or create a pull request in [sgl-project/sglang](https://github.com/sgl-project/sglang), or find us on the [SGLang Slack](https://slack.sglang.io) channel.

## Acknowledgements

We thank Wu Yinguang from Tencent, whose beam search design laid the foundation for this work, and Liangsheng Yin from SGLang, who landed beam search and has shepherded every major change since.

We appreciate the contributions (paper, PRs) from LinkedIn: Vedant Jhaveri, Arashpreet Singh Mor, Satyam Kumar, Alex Tsun, Qing Lan, Shaunak Mishra, Sriram Vasudevan, Chunnan Yao, Fedor Borisyuk, and Shirisha Singh.

From NVIDIA, we thank Xinyu Liu, Junyi Qiu, Yulu Liu (intern), Bin Chai, and Alex Liu for the many discussions and GPU optimizations they contributed to SGLang.

We also thank the community contributors: laixinn, LingZ315, chenxb002, ishandhanani, yych0745, joshuuuasu, davidliuk, deep1blue, apex-mochen, wangwu-30, kjuuii, GEJXD, and Haoyang Ping (Peking University).

Finally, we thank Lingyan Hao from SGLang and Lomis Chen from NVIDIA for bringing the community together and for the broader product, prioritization, and alignment support.

## Benchmark Setup

**Production-derived replays, as reported in the paper** <a class="cite-marker" href="https://arxiv.org/abs/2611.22309">[1, §6.1, Table 1; Appendix C, Table 10]</a>:

- **Hardware:** one H200 per run, with BF16 weights and KV cache.
- **Qualification Retrieval Platform:** 0.6B model, B = 1,800, a dense trie over 3 codebooks of 256 codes, and 1,653-token prompts on average, with prefix caching on.
- **LinkedIn Hiring Assistant:** 1.7B model, B = 2,000, a sparse trie over 3 codebooks of 8,192 codes, and 252-token prompts, with prefix caching off.
- **Protocol:** five runs of 1,000 measured requests each. A load passes when the mean per-run p95 stays within 1.2 s and at least 98% of requests complete.
- **Baseline:** [SGLang 0.5.19](https://github.com/sgl-project/sglang/releases/tag/v0.5.19) native beam search with a Python CLP. The new path is the paper's build.
- **Component gains** are closed-loop throughput at concurrency 4 (Qualification Retrieval Platform) and 8 (LinkedIn Hiring Assistant).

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
