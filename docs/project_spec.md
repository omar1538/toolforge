# ToolForge

Fine-Tuning Small Language Models for Reliable Industrial Tool Use

Research-grade AI engineering project specification | 2026

## 1. Project Summary

ToolForge investigates whether a compact open-weight language model can be fine-tuned to execute multi-step industrial workflows through structured tools more reliably than its base model, while generalizing to unseen tool schemas and recovering from execution failures. The project includes a deterministic industrial simulator, a reproducible data and training pipeline, an executable evaluation harness, and a deployable inference service.

This is not a chatbot demo or a claim to invent tool-use fine-tuning. Its value is a carefully controlled engineering study with measurable outcomes, realistic failure modes, reproducible experiments, and a working end-to-end system.

## 2. Problem and Motivation

Large general-purpose models can call tools, but deployment may be constrained by cost, latency, connectivity, data governance, or hardware. Small models often struggle with tool selection, argument construction, sequencing, state tracking, and recovery. The project tests whether task-specific training can narrow this gap without relying on a large cloud model at inference time.

The target domain is simulated industrial maintenance and operations. All tools operate on synthetic machines, sensor readings, maintenance records, tickets, and schedules. No real equipment is controlled.

## 3. Example Workflow

User request: “Machine M42 has been overheating recently. Check its recent readings and maintenance history, identify the likely issue, and create a high-priority maintenance ticket if the evidence supports it.”

Interpret the request and determine what information is needed.

Select and call the appropriate tools with schema-valid arguments.

Use returned observations to decide the next action.

Handle tool errors, missing data, or malformed responses without blindly retrying.

Avoid unsupported conclusions or irreversible actions when evidence is insufficient.

Return a concise, evidence-grounded summary and report any created ticket.

## 4. Research Questions

Does supervised fine-tuning improve executable task success over the same model's base checkpoint?

Does the trained model generalize to unseen tools, renamed fields, new schemas, and workflow compositions?

How does fine-tuning affect recovery from tool errors, missing values, invalid arguments, and changed responses?

What trade-offs emerge between model size, task success, latency, memory use, and prompt/schema length?

Does specialized training degrade general instruction-following or unrelated language capabilities?

How much of the improvement comes from training versus constrained decoding, prompt design, or a stronger orchestration layer?

## 5. System Architecture

| Component | Responsibility |
|---|---|
| Dataset and trace generator | Creates synthetic user requests, tool schemas, environment states, valid traces, edge cases, and expected outcomes. |
| Dataset validator | Checks tool-call schemas, trace consistency, duplicates, split leakage, and target-format correctness. |
| Industrial simulator | Deterministic stateful API exposing machine status, sensor readings, maintenance history, tickets, and inspection scheduling. |
| Model adapter | Runs base and fine-tuned checkpoints using a common interface; supports structured tool-call output. |
| Agent execution loop | Parses model output, validates arguments, invokes tools, appends observations, tracks state, and enforces bounded steps. |
| Evaluation harness | Executes held-out tasks and computes task-level, call-level, robustness, and efficiency metrics. |
| Training pipeline | Fine-tunes with reproducible configuration, checkpointing, logging, and artifact/version tracking. |
| Serving and monitoring | Packages the selected model behind FastAPI and llama.cpp with streaming, metrics, and container deployment. |

## 6. Initial Tool Environment

Start with a small, well-defined tool set and expand only when evaluation needs it.

get_machine_status(machine_id)

get_sensor_readings(machine_id, time_range)

get_maintenance_history(machine_id)

get_alarm_history(machine_id, time_range)

create_maintenance_ticket(machine_id, priority, description, evidence)

schedule_inspection(machine_id, date, inspection_type)

get_available_technicians(date, skill)

update_machine_configuration(machine_id, parameters) — simulated and guarded

Use explicit JSON schemas, clear required/optional fields, bounded parameter values, deterministic tool responses, and documented side effects. Include read-only tools and simulated state-changing tools. The simulator must support resetting to a known state for reproducible tests.

## 7. Dataset Strategy

Create a versioned dataset of tool-use episodes. Each episode should include a user request, available tool definitions, environment state or fixture, assistant action(s), tool observations, final response, and a machine-checkable expected outcome. Use synthetic generation plus human-reviewed templates and programmatic validation. Do not treat unvalidated model-generated traces as ground truth.

Simple single-call tasks: retrieve status, query readings, or inspect history.

Multi-step tasks: gather evidence from multiple tools before deciding or acting.

Conditional workflows: create a ticket only when a threshold or evidence condition is satisfied.

Clarification and abstention tasks: missing machine ID, ambiguous timeframe, insufficient evidence.

Recovery tasks: tool timeout, unavailable machine, malformed response, missing field, invalid argument.

Generalization tasks: unseen tool names, changed schemas, new parameter combinations, and novel workflow compositions.

State consistency tasks: avoid duplicate tickets, respect scheduling conflicts, and use returned state rather than assumptions.

Split by scenario templates, environment configurations, workflow compositions, and selected tool/schema families—not by randomly splitting near-duplicate examples. Keep a sealed test set and document how it differs from training. Report dataset sizes only after the dataset exists.

## 8. Training Plan

Begin with a small instruct model in the approximate 0.5B–1.5B parameter range, selected after checking license, tool-call format, tokenizer, and practical training/inference compatibility. Qwen-family models may be candidates, but do not lock the choice before a short feasibility test.

Establish a base-model baseline before training.

Use Hugging Face Transformers and PEFT for LoRA; consider QLoRA only if the selected GPU and memory budget require it.

Train on validated traces with a consistent serialization format and explicit tool-call boundaries.

Track seeds, dataset version, base checkpoint, training config, and code revision.

Run a small pilot to verify loss behavior, output format, and GPU feasibility before scaling.

Save checkpoints and compare them on validation metrics; do not select a checkpoint using test results.

Only consider preference optimization or GRPO as a later extension if SFT yields a credible baseline and a reliable reward/evaluation signal.

## 9. Baselines and Experimental Matrix

| Baseline | Purpose |
|---|---|
| B0: Base model | Same model without fine-tuning; same tool definitions and execution harness. |
| B1: Prompted base model | Carefully designed instructions and examples, without training. |
| B2: Fine-tuned model | LoRA/QLoRA SFT using training data only. |
| B3: Constrained output variant | Optional comparison using schema-constrained decoding or grammar where supported. |
| B4: Larger model reference | Optional API or local larger-model baseline, clearly labeled and evaluated with comparable task definitions. |

Core ablations:

Training data size and diversity.

Single-step versus multi-step trace inclusion.

Error-recovery examples included versus excluded.

Schema/tool descriptions present versus partially withheld.

LoRA rank and training configuration, within a manageable budget.

Base and fine-tuned model under identical decoding settings.

## 10. Evaluation Metrics

| Metric | Definition |
|---|---|
| End-to-end task success | Fraction of tasks whose final simulator state and required outcomes match the expected result. |
| Tool selection accuracy | Whether the correct tool is selected for each decision point. |
| Argument exactness / semantic validity | Required fields, types, constraints, and semantic correctness of arguments. |
| Workflow completion | Correct ordering and completion of multi-step tasks within a step budget. |
| Recovery success | Fraction of injected tool failures handled correctly without violating task constraints. |
| Abstention / clarification quality | Correctly asks for missing information or declines action when evidence is insufficient. |
| Unsafe or invalid state changes | Count of forbidden, duplicate, unsupported, or inconsistent simulated actions; target zero on test cases. |
| Generalization gap | Performance difference between familiar and held-out tools, schemas, and workflow compositions. |
| Latency and resource use | Time to first action, end-to-end latency, tokens generated, RAM/VRAM, and throughput under stated conditions. |
| Knowledge retention | Small unrelated instruction-following or language task set before/after fine-tuning. |

Report sample counts, confidence intervals or uncertainty estimates where appropriate, exact model and dataset versions, decoding settings, and failure categories. Use task-level execution as the primary measure. JSON validity and LLM-as-judge scores are secondary diagnostics, not substitutes for execution.

## 11. Hardware and Deployment Constraints

Development machine: Windows 11 with WSL, Intel i7-13700H (14 cores / 20 threads), approximately 11.5 GB available for Docker, no local GPU. Training must use free Colab/Kaggle GPU resources where available. Keep the dataset and training scripts portable, checkpointable, and able to resume after session termination. Local inference should use a quantized GGUF model through llama.cpp.

Reuse the existing async FastAPI/llama.cpp serving stack where sensible, but keep this repository independent and avoid adding unnecessary Kubernetes complexity before the model and evaluation are sound.

## 12. Suggested Repository Structure

```text
toolforge/
  README.md
  docs/
    project_spec.md
    prior_work.md
    dataset_card.md
    model_card.md
    evaluation_protocol.md
    experiment_log.md
  configs/
    data/
    training/
    evaluation/
  data/
    raw/
    processed/
    fixtures/
    README.md
  src/
    simulator/
    tools/
    trace_generation/
    data_validation/
    training/
    model_adapter/
    agent_runtime/
    evaluation/
    serving/
    observability/
  tests/
    unit/
    integration/
    simulator/
    evaluation/
  scripts/
    generate_data.py
    validate_data.py
    train_lora.py
    evaluate.py
    export_gguf.md
    run_load_test.py
  notebooks/
    exploratory/
  artifacts/
    .gitkeep
  .github/
    workflows/
```

## 13. Implementation Phases and Exit Gates

### Phase 0 — Prior-work and feasibility review

Find relevant benchmarks, small tool-use models, fine-tuning papers, and robust-agent evaluations. Check licenses and GPU feasibility. Produce a concise related-work matrix and narrow the research claim.

Exit gate: Proceed only with a defensible scope and a runnable candidate base model.

### Phase 1 — Simulator and executable benchmark

Implement typed tools, deterministic fixtures, state reset, task definitions, and a first held-out split. Validate expected outcomes.

Exit gate: Tasks can be executed and scored deterministically; no hidden dependence on model output.

### Phase 2 — Baselines

Run the base and prompt-engineered model through the full execution harness. Categorize errors and establish reproducible baseline results.

Exit gate: Baseline metrics and failure analysis are saved before training

### Phase 3 — Dataset and validation

Generate trace examples, validate them, deduplicate, inspect representative samples, and freeze versioned train/validation/test splits.

Exit gate: No test leakage; data quality checks pass; dataset card documents limitations

### Phase 4 — Fine-tuning pilot and full run

Run a small pilot, inspect learning curves and output quality, then complete a resource-appropriate LoRA/QLoRA run with checkpoints.

Exit gate: Training is reproducible and selected checkpoint is chosen on validation only

### Phase 5 — Robustness and generalization

Run held-out schema, tool, workflow, perturbation, abstention, and recovery suites; compare against baselines and perform ablations.

Exit gate: Results are reproducible and failures are analyzed rather than hidden

### Phase 6 — Quantized deployment

Export or convert to GGUF where supported, run local inference, expose API, add tests, logs, and metrics.

Exit gate: End-to-end demo works offline against simulator; deployment limitations documented

### Phase 7 — Final report and portfolio

Create plots/tables, model and dataset cards, reproducibility instructions, demo script, and concise project summary.

Exit gate: Another engineer can reproduce key evaluation results from documented commands

## 14. Deliverables

Public GitHub repository with clean modular code, tests, and reproducible commands.

Deterministic industrial simulator with typed tools and documented side effects.

Versioned, validated dataset and dataset card; no sensitive or proprietary data.

Training scripts, configs, logs, and checkpoint-selection procedure.

Executable evaluation harness and baseline/fine-tuned results.

Generalization, robustness, recovery, and ablation analysis.

Quantized local model and API demo with deployment instructions.

Model card describing intended use, limitations, failure modes, and license.

Technical report with research question, methodology, results, threats to validity, and future work.

## 15. Acceptance Criteria

The project is complete only when:

A base-model baseline and fine-tuned checkpoint are evaluated on the same frozen test suite.

The primary metric is verified end-to-end simulator task success, not only token or JSON accuracy.

At least one held-out generalization dimension is tested and explicitly reported.

Injected failures and recovery behavior are evaluated systematically.

All reported results are generated by scripts and traceable to configs, model versions, and dataset versions.

The model runs locally in a quantized format behind a documented API, or any conversion/inference blocker is transparently documented.

The repository contains no fabricated metrics, unsupported novelty claims, or hidden test-set tuning.

## 16. Risks and Scope Control

| Risk | Mitigation |
|---|---|
| Synthetic data may be too easy or repetitive | Use compositional generation, varied schemas and states, held-out templates, and manual audits; clearly disclose synthetic benchmark limitations. |
| Fine-tuning may not beat prompting | Treat this as a valid result; investigate data quality, task difficulty, and failure categories rather than forcing a positive claim. |
| Free GPU availability is unpredictable | Use a small model, pilot early, save checkpoints, keep training resumable, and avoid requiring a large multi-day run. |
| Tool calling may be solved by output constraints | Include prompt and constrained-decoding baselines; isolate learned behavior from parser or orchestration benefits. |
| Industrial simulation lacks real-world validity | Describe it as a controlled simulated domain and avoid claims of real plant readiness. |
| Project scope may balloon | Prioritize SFT, execution evaluation, generalization, and local deployment; leave RL, multi-agent systems, and complex digital twins as optional extensions. |

## 17. Instructions for the implementing engineer

You are the senior AI research engineer helping implement ToolForge. Treat this document as the project specification.

Before writing substantial code:
1. Inspect the current repository and report its state, constraints, and any reusable components.
2. Research current relevant prior work, benchmarks, and small tool-use models. Verify claims using primary papers, official model cards, benchmark repositories, and publication dates. Produce docs/prior_work.md with links, concise summaries, overlap, and a clearly bounded project contribution. Do not claim novelty without evidence.
3. Propose a staged implementation plan, dependencies, data formats, initial model candidates, GPU feasibility, and risks. Do not start a large training run or introduce unnecessary infrastructure before approval of the plan.
4. Keep the project reproducible, modular, testable, and resource-aware. Assume Windows 11 + WSL, Intel i7-13700H, no local GPU, limited Docker RAM, and free Colab/Kaggle GPUs only.
5. Build the deterministic simulator and executable evaluation harness before dataset scaling or fine-tuning. Establish and save base-model baselines before training.
6. Validate all generated traces programmatically and manually inspect representative examples. Prevent train/test leakage by splitting on templates, schemas, tools, and workflow compositions as appropriate.
7. Use task-level simulator outcomes as the primary metric. Do not substitute JSON validity, exact token match, or LLM-as-judge for actual task success. Report failures and uncertainty honestly.
8. Keep all model outputs constrained by explicit schemas and safe simulator-side validation. Never allow real industrial equipment control; state-changing tools are simulated only.
9. Record seeds, versions, configs, dataset hashes, training logs, and evaluation commands. Never invent, estimate, or fabricate experimental results.
10. Implement one phase at a time, run tests, summarize changed files and actual test outcomes, and identify the next blocker. Do not silently skip failing tests.
11. Avoid premature Kubernetes complexity, multi-agent architecture, RL, or extra frameworks. First prove a single-model training and evaluation loop.
12. Use clear human-written documentation and practical code. No inflated research claims or marketing language.

First response required: repository assessment, prior-work research plan, candidate base models with verified constraints, proposed benchmark/data design, and Phase 0/1 implementation checklist. Wait for the user's confirmation before making broad architectural changes.

## 18. Final Positioning

The project should be presented as an applied AI engineering and experimental study: training a compact LLM for reliable structured tool use, evaluating generalization and recovery through real execution, and deploying it locally. The strongest outcome is not a headline score; it is a credible answer to what fine-tuning changed, where it generalizes, where it fails, and what it costs to run.

