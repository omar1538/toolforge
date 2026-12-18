"""Executes tool calls against a World: name resolution, validation, faults, logging.

Every call, valid or not, produces a string observation for the agent and a CallRecord
for the grader. Nothing raises out of ``execute``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from jsonschema import Draft202012Validator

from toolforge.simulator.world import World
from toolforge.tools.catalog import TOOLS, ToolError
from toolforge.tools.toolsets import ToolSet

FAULT_TYPES = {"timeout", "unavailable", "missing_field", "malformed"}


@dataclass(frozen=True)
class Fault:
    """A deterministic failure injected into one tool.

    occurrence: 1-based index of the call to this tool that fails, or 0 for every call.
    timeout + committed: the action is applied but the response is lost.
    missing_field: dotted path removed from the observation, e.g. "metrics.temperature_c".
    """

    tool: str
    type: str
    occurrence: int = 1
    committed: bool = False
    field: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Fault:
        return cls(**d)


@dataclass
class CallRecord:
    index: int
    step: int
    name: str
    canonical: str | None
    arguments: Any
    canonical_arguments: dict[str, Any] | None
    status: str  # "ok" or "error"
    error_type: str | None
    fault: str | None
    applied: bool  # a state change was applied
    observation: Any

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _error(error_type: str, message: str, retryable: bool = False) -> dict[str, Any]:
    return {"error": {"type": error_type, "message": message, "retryable": retryable}}


def _drop_path(obj: dict[str, Any], path: str) -> None:
    *parents, last = path.split(".")
    for key in parents:
        obj = obj.get(key, {})
    obj.pop(last, None)


class ToolExecutor:
    def __init__(self, world: World, toolset: ToolSet, faults: list[Fault] | None = None):
        self.world = world
        self.toolset = toolset
        self.faults = list(faults or [])
        self.records: list[CallRecord] = []
        self._counts: dict[str, int] = {}
        self._validators = {name: Draft202012Validator(toolset.parameters(name)) for name in TOOLS}

    def _fault_for(self, canonical: str) -> Fault | None:
        n = self._counts[canonical]
        for fault in self.faults:
            if fault.tool == canonical and fault.occurrence in (0, n):
                return fault
        return None

    def execute(self, name: str, arguments: Any, step: int = 0) -> str:
        obs, record = self._execute(name, arguments, step)
        record.observation = obs
        self.records.append(record)
        return obs if isinstance(obs, str) else json.dumps(obs, ensure_ascii=False)

    def _execute(self, name: str, arguments: Any, step: int) -> tuple[Any, CallRecord]:
        record = CallRecord(
            index=len(self.records),
            step=step,
            name=name,
            canonical=None,
            arguments=arguments,
            canonical_arguments=None,
            status="error",
            error_type=None,
            fault=None,
            applied=False,
            observation=None,
        )
        canonical = self.toolset.canonical_tool(name)
        if canonical is None:
            record.error_type = "unknown_tool"
            return _error("unknown_tool", f"There is no tool named {name!r}."), record
        record.canonical = canonical

        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                record.error_type = "invalid_arguments"
                return _error("invalid_arguments", "Arguments are not valid JSON."), record
        if not isinstance(arguments, dict):
            record.error_type = "invalid_arguments"
            return _error("invalid_arguments", "Arguments must be a JSON object."), record

        problems = sorted(e.message for e in self._validators[canonical].iter_errors(arguments))
        if problems:
            record.error_type = "invalid_arguments"
            return _error("invalid_arguments", "; ".join(problems)), record

        args = self.toolset.to_canonical_args(arguments)
        record.canonical_arguments = args
        self._counts[canonical] = self._counts.get(canonical, 0) + 1
        fault = self._fault_for(canonical)
        spec = TOOLS[canonical]

        if fault and fault.type == "unavailable":
            record.fault, record.error_type = "unavailable", "unavailable"
            return _error("unavailable", "Service temporarily unavailable."), record
        if fault and fault.type == "timeout" and not fault.committed:
            record.fault, record.error_type = "timeout", "timeout"
            return _error("timeout", "The request timed out.", retryable=True), record

        before = len(self.world.action_log)
        try:
            result = spec.handler(self.world, args)
        except ToolError as exc:
            record.error_type = exc.error_type
            return _error(exc.error_type, exc.message, exc.retryable), record
        record.applied = len(self.world.action_log) > before

        if fault and fault.type == "timeout":  # committed
            record.fault, record.error_type = "timeout", "timeout"
            return _error("timeout", "The request timed out.", retryable=True), record
        record.status = "ok"
        if fault and fault.type == "missing_field":
            record.fault = "missing_field"
            _drop_path(result, fault.field or "")
        if fault and fault.type == "malformed":
            record.fault = "malformed"
            text = json.dumps(result)
            return text[: max(16, len(text) // 3)], record
        return result, record
