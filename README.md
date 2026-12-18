# ToolForge

Fine-tuning a small open-weight language model (≈0.5–2B parameters) to carry out multi-step industrial maintenance workflows through structured tools, and measuring, by actually executing the tasks, whether it does so more reliably than the same model before training.

All tools act on a **simulated** plant: synthetic machines, sensor readings, maintenance records, tickets and schedules. Nothing here controls real equipment.

## Status

Phase 1 done: the simulator and benchmark v0 run and score deterministically without any model. No model has been evaluated yet, so there are no results to report.

| Phase | What | State |
|---|---|---|
| 0 | Prior work, model feasibility | in progress (feasibility test pending) |
| 1 | Deterministic simulator + executable benchmark | done (v0, 38 tasks) |
| 2 | Base and prompted-model baselines | planned |
| 3 | Dataset generation and validation | planned |
| 4 | LoRA fine-tuning | planned |
| 5 | Robustness and generalisation | planned |
| 6 | Quantised local deployment (llama.cpp + FastAPI) | planned |
| 7 | Report | planned |

## Documents

- [Project specification](docs/project_spec.md)
- [Prior work and positioning](docs/prior_work.md)
- [Phase 0/1 plan](docs/plan.md)
- [Evaluation protocol](docs/evaluation_protocol.md)
- [Experiment log](docs/experiment_log.md)

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python scripts/run_reference.py   # runs every benchmark task with the scripted reference agent
```

## Layout

```text
configs/     data, training and evaluation configs
data/        fixtures and generated datasets (large files are not committed)
docs/        spec, prior work, plan, cards, experiment log
scripts/     command-line entry points
src/toolforge/  library code
tests/       unit and integration tests
artifacts/   local outputs (not committed)
```

## License

MIT, see [LICENSE](LICENSE). Base models keep their own licenses.
