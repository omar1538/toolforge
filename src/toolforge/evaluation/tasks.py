"""Benchmark task records and loading."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolforge.data_validation.task_schema import task_errors
from toolforge.tools.executor import Fault


@dataclass(frozen=True)
class Task:
    task_id: str
    template_id: str
    family: str
    split: str
    fixture: str
    tool_set: str
    user_request: str
    params: dict[str, Any]
    faults: list[Fault]
    expected: dict[str, Any]
    generalization: list[str] = field(default_factory=list)

    @property
    def max_steps(self) -> int:
        return int(self.expected["max_steps"])

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Task:
        errors = task_errors(d)
        if errors:
            raise ValueError(f"Invalid task {d.get('task_id')!r}: " + "; ".join(errors))
        return cls(
            task_id=d["task_id"],
            template_id=d["template_id"],
            family=d["family"],
            split=d["split"],
            fixture=d["fixture"],
            tool_set=d["tool_set"],
            user_request=d["user_request"],
            params=dict(d["params"]),
            faults=[Fault.from_dict(f) for f in d["faults"]],
            expected=d["expected"],
            generalization=list(d.get("generalization", [])),
        )


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                tasks.append(Task.from_dict(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    ids = [t.task_id for t in tasks]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"Duplicate task ids in {path}: {duplicates}")
    return tasks
