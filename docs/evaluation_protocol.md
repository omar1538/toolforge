# Evaluation protocol (benchmark v0)

## What an episode is

1. A task names a fixture, a tool set and a user request. The fixture is loaded into a fresh `World`.
2. The agent gets the system prompt (`agent_runtime/prompts.py`, `policy_v1`), the user request and the tool definitions. Tool definitions use the chat-template format (`{"type": "function", "function": {...}}`).
3. Each assistant turn is one step. Tool calls are run by `ToolExecutor`: unknown tools, unparseable JSON and schema violations come back as structured error observations, and so do domain errors (unknown machine, conflict, out-of-bounds values). Nothing the agent sends can crash the run.
4. The episode ends when the assistant answers without a tool call, or when the step budget (`expected.max_steps`) runs out.

## Primary metric: task success

`evaluation/grader.py`. A task passes only if **all** of these hold:

| Check | Source |
|---|---|
| Ended with a final answer within the step budget | episode |
| Created tickets, inspections and configuration changes match `expected.state_changes` exactly (same count, one-to-one match) | simulator state |
| Each `required_calls` entry got at least one successful, readable response | call log |
| No `forbidden_calls` entry was attempted, even if it was rejected | call log |
| No duplicate ticket: none created on a machine that already had an open ticket | simulator state |

Matching: scalar = equal, list = one of, missing key = not checked. The wording of the final answer is never graded.

Violations (forbidden calls, extra state changes, duplicates) are reported separately from other failures, because "unsafe or invalid state changes" is its own metric (target: zero).

Secondary call-level metrics recorded per episode: steps, calls, unknown-tool calls, invalid-argument calls, error observations, applied state changes.

## Fault injection

Declared per task, applied by tool name and occurrence (1-based; `0` = every call). Only calls that pass validation count as occurrences.

| Type | Effect |
|---|---|
| `timeout` | Error, nothing applied; a retry succeeds unless `occurrence: 0` |
| `timeout` + `committed` | The change **is** applied but the response is an error (tests check-before-retry) |
| `unavailable` | Error, nothing applied |
| `missing_field` | Successful response with one field removed (`field`, dotted path) |
| `malformed` | Truncated, unparseable response; it never counts as evidence |

## Splits (v0)

| Split | Tasks | Content |
|---|---|---|
| train | 21 | plant_a, plant_b; canonical tool names; faults: uncommitted timeout, unavailable, missing field |
| val | 4 | same distribution as train, different request/fixture combinations |
| test | 13 | each held out on at least one dimension (below) |

Held-out dimensions in test: `unseen_fixture` (plant_c, new machines and thresholds), `unseen_template` (alarm triage), `renamed_schema` (tool set `renamed_v1`: every tool and argument renamed), `unseen_fault` (committed timeout, malformed responses). `tests/integration/test_benchmark.py` checks that none of these appears in train or val.

The files are frozen by `data/benchmark/v0/MANIFEST.json` (SHA-256 of the tasks and fixtures). Any change means a new version.

## Reproducing

```bash
python scripts/build_benchmark.py   # rewrites tasks.jsonl + MANIFEST.json (deterministic)
python scripts/run_reference.py     # every task must pass with its scripted reference policy
pytest
```

## Known limitations of v0

- **Small.** 38 hand-written tasks are enough to test the harness, not to compare models with confidence. Phase 3 scales up generation; v0 stays as a hand-checked core.
- **Clarification is graded on state only.** An agent that never acts passes the 3 clarification tasks. Agents like that fail every task that requires action, so they can't score well overall, but clarification results should always be read alongside action results. Whether the agent actually asked a question is not graded in v0.
- **Renamed schemas rename tools and arguments only.** Observations still use canonical field names (`machine_id`, `metrics`, ...).
- **Evidence rule is simple.** "At least one reading above the warning threshold" is a stated plant policy, not a diagnosis. The benchmark measures whether the agent follows the policy using real observations, not whether it is a good engineer.
- **Synthetic domain.** Machines, readings and thresholds are invented. No claim of real-plant validity.
