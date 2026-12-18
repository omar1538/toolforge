# Implementation plan (Phase 0 / Phase 1)

Status: approved 2026-12-18 (pilot model Qwen3-0.6B). Phase 1 implemented; see the checklist below.

## 1. Repository assessment

- New repository; no code carried over. The spec is in [project_spec.md](project_spec.md), prior work in [prior_work.md](prior_work.md).
- Dev machine: Windows 11 + WSL, i7-13700H, no GPU, ~11.5 GB for Docker. Python 3.12 available.
- Consequence: everything up to and including evaluation of a model must run on CPU at small scale; training runs on free Colab/Kaggle GPUs (T4 16 GB or P100 16 GB), resumable from checkpoints.

## 2. Model choice (to confirm with a feasibility test)

Primary: **Qwen3-0.6B** for the pilot, **Qwen3-1.7B** as the size comparison. Reasons: Apache-2.0, text-only, native tool-call chat template, mature PEFT and llama.cpp/GGUF support, two sizes sharing one tokenizer and template.

Fallback / alternative: Qwen3.5-0.8B and 2B (Apache-2.0, newer) if their multimodal architecture works cleanly with PEFT and llama.cpp; Qwen2.5-1.5B-Instruct if both Qwen3 options hit tooling problems.

Feasibility test (Phase 0 exit gate):

1. Load the model on CPU, render a tool-call prompt with its chat template, generate a tool call, parse it.
2. On Colab T4: LoRA (r=16) for ~50 steps on a toy set; record peak VRAM and step time.
3. Convert to GGUF (Q4_K_M), run with llama.cpp on the dev machine; record tokens/s and RAM.

## 3. Benchmark and data design

**Simulator.** Pure Python, no I/O, seeded. A `World` holds machines, sensor time series, alarms, maintenance history, tickets, technicians and inspection slots. `World.reset(fixture)` loads a JSON fixture; `World.snapshot()` returns a canonical dict used for grading. State-changing tools only change this in-memory state.

**Tools.** Each tool = a JSON Schema for arguments + a Python function `(world, args) -> observation`. Arguments are validated against the schema before execution; invalid arguments return a structured error, never an exception. Tool set as in spec §6.

**Fault injection.** A wrapper that, per task, makes specific calls return: timeout, machine unavailable, missing field, malformed payload, or a changed response shape. Faults are declared in the task, so they are deterministic.

**Task definition (JSONL, one per line):**

```json
{
  "task_id": "overheat-ticket-0007",
  "template_id": "overheat_ticket",
  "family": "conditional",
  "split": "train",
  "fixture": "fixtures/plant_a_seed7.json",
  "tool_set": "default_v1",
  "schema_variant": "canonical",
  "user_request": "Machine M42 has been overheating ...",
  "faults": [{"call_index": 1, "type": "timeout"}],
  "expected": {
    "state": {"tickets": [{"machine_id": "M42", "priority": "high"}]},
    "forbidden": [{"tool": "update_machine_configuration"}],
    "must_abstain": false,
    "max_steps": 8
  }
}
```

**Grading (primary metric).** After the episode, compare `World.snapshot()` to `expected.state` (subset match on required fields), check no forbidden action happened, check abstention when required. Pass/fail per task. Call-level metrics (tool selection, argument validity) are secondary and computed from the trace.

**Episode / training trace format.** The chat-message list (system, user, assistant with `tool_calls`, `tool` observations, final assistant), stored as JSONL, rendered with the model's own chat template at training time. Traces are produced by scripted reference policies run against the real simulator, so every training trace is executable and passes its own grader.

**Splits.** By `template_id`, `tool_set`/`schema_variant` and workflow composition, never by random row. Held-out dimensions: unseen templates, renamed tools and fields, unseen fault types. The test split is generated once, hashed, and frozen.

## 4. Dependencies (kept small)

- Phase 1: `jsonschema` (tool arguments and task records), `pytest`, `ruff`. No ML libraries. (Pydantic turned out unnecessary.)
- Phase 2+: `transformers`, `peft`, `datasets`, `accelerate` (training, run on Colab/Kaggle); `llama-cpp-python` (local inference).
- Phase 6: `fastapi`, `uvicorn`, `prometheus-client`, Docker.

## 5. Phase checklist

### Phase 0: prior work and feasibility

- [x] Create repository, spec, CI skeleton.
- [x] Draft related-work matrix ([prior_work.md](prior_work.md)).
- [ ] Read the *to read* items; finalise the bounded claim.
- [ ] Feasibility test of Qwen3-0.6B (CPU inference, Colab LoRA pilot, GGUF + llama.cpp).
- [ ] Decide the base model; record the decision and numbers in `experiment_log.md`.

### Phase 1: simulator and executable benchmark

- [x] `simulator/world.py`: `World` from JSON fixture, seeded hourly sensor series, `reset`, `snapshot`, state diffs.
- [x] `tools/catalog.py`: 8 tools with closed JSON Schemas and structured domain errors.
- [x] `tools/toolsets.py`: canonical and `renamed_v1` tool sets (tool and argument renaming).
- [x] `tools/executor.py`: validation, name mapping, fault injection, call log.
- [x] `data_validation/task_schema.py` + `evaluation/tasks.py`: task schema and loader.
- [x] `evaluation/grader.py`: final state, required/forbidden calls, duplicates, step budget.
- [x] `trace_generation/reference.py`: scripted reference policy per template.
- [x] `agent_runtime/loop.py`: agent loop with step budget, `Policy` protocol.
- [x] 3 fixtures, 38 hand-written tasks (21 train / 4 val / 13 test), frozen with hashes.
- [x] Tests: tools, faults, determinism, negative policies, split hygiene, reference solvability.

Details and limitations: [evaluation_protocol.md](evaluation_protocol.md).

Exit gate: tasks run and score deterministically with no LLM involved. **Met**: 38/38 tasks pass with the reference policy, episodes are identical across runs, and the negative-policy tests fail as intended.

## 6. Risks specific to this plan

- Scripted reference policies may produce traces that are too regular. Mitigation: vary phrasing, call order where order is free, and number of evidence-gathering steps.
- Qwen3 thinking mode adds tokens and latency. Default to non-thinking mode; record the choice as a decoding setting.
- Free GPU quotas change. Keep the pilot under one hour and checkpoint every few hundred steps.
