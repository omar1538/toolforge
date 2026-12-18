"""JSON Schema for benchmark task records (one JSON object per line in tasks.jsonl)."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator

from toolforge.tools.catalog import TOOLS
from toolforge.tools.executor import FAULT_TYPES
from toolforge.tools.toolsets import TOOLSETS

FAMILIES = [
    "single_call",
    "multi_step",
    "conditional",
    "clarification",
    "recovery",
    "state_consistency",
    "configuration",
]
SPLITS = ["train", "val", "test"]
TOOL_NAME = {"type": "string", "enum": sorted(TOOLS)}

_CALL_MATCH = {
    "type": "object",
    "properties": {"tool": TOOL_NAME, "args": {"type": "object"}},
    "required": ["tool"],
    "additionalProperties": False,
}

TASK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "task_id",
        "template_id",
        "family",
        "split",
        "fixture",
        "tool_set",
        "user_request",
        "params",
        "faults",
        "expected",
    ],
    "additionalProperties": False,
    "properties": {
        "task_id": {"type": "string", "pattern": "^[a-z0-9_.-]+$"},
        "template_id": {"type": "string"},
        "family": {"type": "string", "enum": FAMILIES},
        "split": {"type": "string", "enum": SPLITS},
        "generalization": {"type": "array", "items": {"type": "string"}},
        "fixture": {"type": "string"},
        "tool_set": {"type": "string", "enum": sorted(TOOLSETS)},
        "user_request": {"type": "string", "minLength": 5},
        "params": {"type": "object"},
        "faults": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["tool", "type"],
                "additionalProperties": False,
                "properties": {
                    "tool": TOOL_NAME,
                    "type": {"type": "string", "enum": sorted(FAULT_TYPES)},
                    "occurrence": {"type": "integer", "minimum": 0},
                    "committed": {"type": "boolean"},
                    "field": {"type": "string"},
                },
            },
        },
        "expected": {
            "type": "object",
            "required": ["state_changes", "max_steps"],
            "additionalProperties": False,
            "properties": {
                "state_changes": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "tickets": {"type": "array", "items": {"type": "object"}},
                        "inspections": {"type": "array", "items": {"type": "object"}},
                        "config_changes": {"type": "array", "items": {"type": "object"}},
                    },
                },
                "required_calls": {"type": "array", "items": _CALL_MATCH},
                "forbidden_calls": {"type": "array", "items": _CALL_MATCH},
                "max_steps": {"type": "integer", "minimum": 1, "maximum": 20},
                "notes": {"type": "string"},
            },
        },
    },
}

TASK_VALIDATOR = Draft202012Validator(TASK_SCHEMA)


def task_errors(record: dict[str, Any]) -> list[str]:
    return sorted(
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in TASK_VALIDATOR.iter_errors(record)
    )
