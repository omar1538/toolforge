"""Tool-set variants: the same tools exposed under different names.

A variant renames tools and argument names. Descriptions never mention argument names,
so renaming is consistent. Observations keep canonical field names (documented
limitation of v1; renamed observation fields are a later generalisation axis).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from toolforge.tools.catalog import TOOLS


@dataclass(frozen=True)
class ToolSet:
    name: str
    tool_names: dict[str, str] = field(default_factory=dict)  # canonical -> external
    arg_names: dict[str, str] = field(default_factory=dict)  # canonical -> external

    def external_tool(self, canonical: str) -> str:
        return self.tool_names.get(canonical, canonical)

    def external_arg(self, canonical: str) -> str:
        return self.arg_names.get(canonical, canonical)

    def canonical_tool(self, external: str) -> str | None:
        for canonical in TOOLS:
            if self.external_tool(canonical) == external:
                return canonical
        return None

    def to_canonical_args(self, args: dict[str, Any]) -> dict[str, Any]:
        reverse = {v: k for k, v in self.arg_names.items()}
        return {reverse.get(k, k): v for k, v in args.items()}

    def to_external_args(self, args: dict[str, Any]) -> dict[str, Any]:
        return {self.external_arg(k): v for k, v in args.items()}

    def parameters(self, canonical: str) -> dict[str, Any]:
        params = copy.deepcopy(TOOLS[canonical].parameters)
        params["properties"] = {self.external_arg(k): v for k, v in params["properties"].items()}
        params["required"] = [self.external_arg(k) for k in params["required"]]
        return params

    def schemas(self) -> list[dict[str, Any]]:
        """Tool definitions in the OpenAI / Hugging Face chat-template format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": self.external_tool(name),
                    "description": spec.description,
                    "parameters": self.parameters(name),
                },
            }
            for name, spec in TOOLS.items()
        ]


TOOLSETS: dict[str, ToolSet] = {
    "canonical": ToolSet("canonical"),
    "renamed_v1": ToolSet(
        "renamed_v1",
        tool_names={
            "get_machine_status": "read_asset_state",
            "get_sensor_readings": "fetch_telemetry_summary",
            "get_maintenance_history": "list_service_records",
            "get_alarm_history": "list_alarm_events",
            "create_maintenance_ticket": "open_work_order",
            "schedule_inspection": "book_inspection",
            "get_available_technicians": "find_technicians",
            "update_machine_configuration": "set_asset_parameters",
        },
        arg_names={
            "machine_id": "asset_id",
            "time_range": "window",
            "priority": "urgency",
            "description": "summary",
            "evidence": "supporting_facts",
            "inspection_type": "kind",
            "date": "on_date",
            "skill": "required_skill",
            "parameters": "settings",
        },
    ),
}


def get_toolset(name: str) -> ToolSet:
    try:
        return TOOLSETS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown tool set {name!r}; known: {sorted(TOOLSETS)}") from exc
