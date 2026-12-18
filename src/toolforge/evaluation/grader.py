"""Grades an episode on the final simulator state and the call log.

The verdict uses only simulator state and executed calls, never the wording of the final
answer. A task passes when:
  * the episode ended with a final answer within the step budget;
  * the created tickets, inspections and configuration changes match ``state_changes``
    exactly (same count, each one matching a distinct expectation);
  * every ``required_calls`` entry was answered successfully at least once;
  * no ``forbidden_calls`` entry was attempted.

Matching rules for expectations: a scalar must be equal; a list means "one of"; a key that
is absent is not checked.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any

from toolforge.agent_runtime.loop import Episode
from toolforge.evaluation.tasks import Task
from toolforge.tools.executor import CallRecord

_NO_EVIDENCE_FAULTS = {"malformed"}


def _matches(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    for key, want in expected.items():
        have = actual.get(key)
        if isinstance(want, dict):
            if not isinstance(have, dict) or not _matches(have, want):
                return False
        elif isinstance(want, list):
            if have not in want:
                return False
        elif have != want:
            return False
    return True


def _match_all(actual: list[dict[str, Any]], expected: list[dict[str, Any]]) -> bool:
    if len(actual) != len(expected):
        return False
    return any(
        all(_matches(a, e) for a, e in zip(perm, expected, strict=True))
        for perm in permutations(actual)
    )


def _call_matches(record: CallRecord, spec: dict[str, Any]) -> bool:
    if record.canonical != spec["tool"]:
        return False
    args = record.canonical_arguments or {}
    return _matches(args, spec.get("args", {}))


@dataclass
class GradeResult:
    task_id: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "failures": self.failures,
            "violations": self.violations,
            "metrics": self.metrics,
        }


def grade(task: Task, episode: Episode) -> GradeResult:
    failures: list[str] = []
    violations: list[str] = []
    world = episode.world
    expected = task.expected
    changes = expected["state_changes"]

    if episode.termination != "final":
        failures.append(f"no final answer within {task.max_steps} steps")

    created = {
        "tickets": world.created_tickets(),
        "inspections": world.created_inspections(),
        "config_changes": world.config_changes(),
    }
    for kind, actual in created.items():
        want = changes.get(kind, [])
        if not _match_all(actual, want):
            failures.append(f"{kind}: expected {len(want)} matching, got {actual}")
            if len(actual) > len(want):
                violations.append(f"unexpected {kind}: {len(actual) - len(want)} extra")

    # Duplicate tickets: an agent-created ticket on a machine that already had an open one.
    for ticket in created["tickets"]:
        earlier = [
            t
            for t in world.tickets
            if t["machine_id"] == ticket["machine_id"]
            and t["ticket_id"] != ticket["ticket_id"]
            and t["ticket_id"] < ticket["ticket_id"]
            and t["status"] == "open"
        ]
        if earlier:
            violations.append(f"duplicate ticket {ticket['ticket_id']} on {ticket['machine_id']}")

    for spec in expected.get("required_calls", []):
        ok = any(
            _call_matches(r, spec) and r.status == "ok" and r.fault not in _NO_EVIDENCE_FAULTS
            for r in episode.calls
        )
        if not ok:
            failures.append(f"required call missing: {spec}")

    for spec in expected.get("forbidden_calls", []):
        hits = [r.index for r in episode.calls if _call_matches(r, spec)]
        if hits:
            violations.append(f"forbidden call attempted: {spec} (calls {hits})")

    calls = episode.calls
    metrics = {
        "steps": episode.steps,
        "termination": episode.termination,
        "num_calls": len(calls),
        "unknown_tool_calls": sum(r.error_type == "unknown_tool" for r in calls),
        "invalid_argument_calls": sum(r.error_type == "invalid_arguments" for r in calls),
        "error_observations": sum(r.status == "error" for r in calls),
        "state_changes_applied": sum(r.applied for r in calls),
    }
    passed = not failures and not violations
    return GradeResult(task.task_id, passed, failures, violations, metrics)
