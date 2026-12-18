# Prior work and project positioning

Status: Phase 0 draft, 2026-12-18. Every entry below was checked against its primary source (arXiv listing, proceedings page, official repository or official model card) on that date. Numbers quoted from papers are the authors' own results, on their own benchmarks, and are not comparable to anything this project will measure.

Open items are listed at the end. Entries marked *to read* have been located but not yet read in full.

## 1. Benchmarks for tool use and agents

| Work | Venue / date | What it measures | Overlap with ToolForge |
|---|---|---|---|
| [BFCL: From Tool Use to Agentic Evaluation of LLMs](https://proceedings.mlr.press/v267/patil25a.html) (Patil et al.) · [leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) | ICML 2025 (PMLR 267) | Single, parallel and multiple function calls checked by AST matching; v3/v4 add multi-turn stateful tasks graded on backend state, including missing-function and missing-parameter cases. | Same idea of grading on execution state. BFCL is general-domain and is a natural external sanity check for our models, not a replacement for a domain benchmark. |
| [τ-bench](https://arxiv.org/abs/2406.12045) (Yao, Shinn, Razavi, Narasimhan) · [code](https://github.com/sierra-research/tau-bench) | arXiv 2406.12045, ICLR 2025 | Agent talks to a simulated user and database APIs under a domain policy; success = final database state matches the goal state. Introduces pass^k for reliability across repeated trials. | Final-state grading and pass^k are directly reusable ideas. Successor: τ²-bench (arXiv 2506.07982), *to read*. |
| [ToolSandbox](https://arxiv.org/abs/2408.04682) (Lu et al., Apple) · [code](https://github.com/apple/ToolSandbox) | Findings of NAACL 2025 | Stateful tool execution, implicit state dependencies between tools, user simulator, milestone/minefield scoring. Reports that state dependency and insufficient-information tasks are hard even for strong models. | Very close to our "state consistency" and "abstention" task families. Minefields map to our "unsafe or invalid state changes" metric. |
| [When2Call](https://arxiv.org/abs/2504.18851) (Ross, Mahabaleshwarkar, Suhara, NVIDIA) · [code](https://github.com/NVIDIA/When2Call) | NAACL 2025 | Whether a model should call a tool, ask a follow-up question, or say it cannot answer. Authors report preference optimisation helped more than plain SFT. | Directly relevant to our clarification/abstention suite and to the "SFT vs. later preference tuning" question. |
| [AssetOpsBench](https://arxiv.org/abs/2506.03828) (Patel et al., IBM) · [code](https://github.com/IBM/AssetOpsBench) | arXiv 2506.03828 (v1 June 2025; v3 April 2026, KDD '26) | Agents for industrial asset operations and maintenance: domain agents, human-authored queries, simulated IoT environment (CouchDB). | **Closest domain overlap.** It is an evaluation benchmark for (mostly large-model, multi-agent) systems; it does not study fine-tuning a sub-2B model. We should cite it, and consider whether a subset of its scenarios can serve as an external held-out check. |
| [AgentFloor](https://arxiv.org/abs/2605.00334) (Karmakar, Chatterjee) | arXiv, May 2026 | 30 deterministic tasks in six tiers, 16 open-weight models from 0.27B to 32B, zero-shot. Small models handle single-tool use and simple chains; long-horizon planning is the bottleneck. | Useful prior on where zero-shot small models fail. It evaluates, it does not fine-tune. *Full text to read.* |

## 2. Training data and fine-tuning for function calling

| Work | Venue / date | Summary | Relevance |
|---|---|---|---|
| [ToolACE](https://arxiv.org/abs/2409.00920) (Liu et al.) | ICLR 2025 | Synthetic pipeline: 26,507 generated APIs, multi-agent dialog generation, rule-based plus model-based verification. | Template for our generator + validator split; we use programmatic validation only, against a real simulator. |
| [APIGen-MT](https://arxiv.org/abs/2504.03601) (Salesforce) | arXiv 2504.03601, 2025 | Multi-turn trajectory generation by simulated agent-human interplay; trains the xLAM-2 family. | Shows small (1B-class) models trained on verified multi-turn traces can do well on multi-turn benchmarks. Their models are non-commercial (see §3). |
| [Hammer](https://arxiv.org/abs/2410.04587) (Lin et al.) · [code](https://github.com/MadeAgents/Hammer) | ICLR 2025 | Function masking: during training, function and parameter names are masked so the model relies on descriptions; adds irrelevance-detection examples. | Directly relevant to our "renamed tools / changed schemas" generalisation suite. Function masking is a strong candidate ablation. |
| [TinyAgent](https://arxiv.org/abs/2409.00608) (Erdogan et al., Berkeley) | arXiv 2409.00608, 2024 | Fine-tunes 1.1B and 7B models for function calling on a Mac assistant task; Tool RAG and quantisation for on-device use. | Closest prior "small model, fine-tune, deploy locally" end-to-end system. Different domain and no injected-failure evaluation. |
| [PA-Tool: Don't Adapt SLMs for Tools; Adapt Tool Schemas to the Models](https://arxiv.org/abs/2510.07248) (Lee et al.) | ACL 2026 | Renaming tool schemas to match names the model already knows improves small-model accuracy without training. | Important competing explanation: part of any gain may come from schema wording rather than training. Fits our B1 (prompted) baseline and the "how much is training vs. prompt/schema design" question. |
| [FunctionGemma](https://huggingface.co/google/functiongemma-270m-it) (Google) | model card, updated Jan 2026 | 270M Gemma 3 variant tuned for function calling, meant to be fine-tuned further for a specific task. | A sub-300M reference point; Google reports large gains from task-specific fine-tuning on their own Mobile Actions task. |

## 3. Candidate base models (verified on Hugging Face, 2026-12-18)

| Model | Params (HF) | License | Notes |
|---|---|---|---|
| [Qwen/Qwen3-0.6B](https://hf.co/Qwen/Qwen3-0.6B) | 0.75B | Apache-2.0 | Text-only, chat template with tool calls, thinking/non-thinking modes. Mature llama.cpp/GGUF support. |
| [Qwen/Qwen3-1.7B](https://hf.co/Qwen/Qwen3-1.7B) | 2.03B | Apache-2.0 | Same family; gives a size axis with identical tokenizer and template. |
| [Qwen/Qwen3.5-0.8B](https://hf.co/Qwen/Qwen3.5-0.8B), [Qwen3.5-2B](https://hf.co/Qwen/Qwen3.5-2B) | 0.87B / 2.27B | Apache-2.0 | Released March 2026. Published as image-text-to-text (multimodal) models with a new architecture (`qwen3_5`); PEFT and llama.cpp support must be tested before choosing them. |
| [Qwen/Qwen2.5-1.5B-Instruct](https://hf.co/Qwen/Qwen2.5-1.5B-Instruct) | 1.54B | Apache-2.0 | Older but very well supported; the base of xLAM-2-1b. |
| [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://hf.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | 1.71B | Apache-2.0 | Fully open training data; weaker native tool-call format. |
| [ibm-granite/granite-4.0-1b](https://hf.co/ibm-granite/granite-4.0-1b) | 1.63B | Apache-2.0 | Hybrid Mamba/attention architecture; check llama.cpp and PEFT support. |
| [meta-llama/Llama-3.2-1B-Instruct](https://hf.co/meta-llama/Llama-3.2-1B-Instruct) | 1.24B | Llama 3.2 Community License (gated) | Usable, but the license adds conditions. |
| [google/functiongemma-270m-it](https://hf.co/google/functiongemma-270m-it) | 0.27B | Gemma terms (gated) | Floor reference, not a primary candidate. |
| [Salesforce/xLAM-2-1b-fc-r](https://hf.co/Salesforce/xLAM-2-1b-fc-r) | 1.54B | CC-BY-NC-4.0 | Already tool-tuned. Non-commercial; useful only as a reference baseline (B4-style), not as our base. |

Gemma 4 E2B/E4B (Apache-2.0, April 2026) are above the 0.5–1.5B target and are left out of the first round.

## 4. What ToolForge adds (bounded claim)

None of the above is new to us in isolation: synthetic tool-use data, LoRA fine-tuning of small models, stateful simulators, final-state grading, abstention tests and schema-renaming robustness all exist. The project's contribution is a **controlled, reproducible study in one domain** that puts these together:

1. The same sub-2B model, before and after LoRA SFT, run through one deterministic industrial-maintenance simulator and graded on final simulator state.
2. Held-out splits by template, tool family and schema (renamed tools and fields), so generalisation is measured rather than assumed.
3. Systematic injected tool failures (timeouts, missing fields, malformed responses, invalid arguments) with recovery scored separately.
4. Explicit comparisons against prompt-only and schema-rewording baselines (B1, PA-Tool-style) and constrained decoding (B3), to separate what training changes from what prompt/decoding changes.
5. Local quantised (GGUF) deployment with measured CPU latency and memory.

We do not claim to be the first industrial tool-use benchmark (AssetOpsBench exists) or the first small tool-calling fine-tune (TinyAgent, Hammer, xLAM-2, FunctionGemma exist).

## 5. Open items

- Read τ²-bench, AgentFloor and the BFCL v4 multi-turn write-ups in full; record their scoring rules.
- Check AssetOpsBench's license and whether any scenarios can be adapted as an external test.
- Look for 2026 work on recovery from injected tool failures specifically (only partial coverage found so far).
- Feasibility test of the chosen base model: PEFT LoRA on a free T4/P100, and GGUF conversion + llama.cpp inference on the dev machine.
