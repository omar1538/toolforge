"""Canonical tool definitions: JSON Schema for arguments plus a handler on the World.

Handlers receive arguments that already passed schema validation. Domain errors
(unknown machine, scheduling conflict, out-of-bounds value) raise ToolError and are
returned to the agent as structured error observations, never as exceptions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from statistics import fmean
from typing import Any

from toolforge.simulator.world import TIME_RANGES, World, format_ts, parse_ts

MACHINE_ID = {"type": "string", "pattern": "^M[0-9]{1,4}$", "description": "Machine ID, e.g. M42."}
TIME_RANGE = {"type": "string", "enum": list(TIME_RANGES), "description": "Look-back window."}
DATE = {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$", "description": "YYYY-MM-DD."}
SKILLS = ["visual", "thermal", "vibration", "electrical"]
PRIORITIES = ["low", "medium", "high", "critical"]
MAX_SCHEDULE_DAYS = 30


class ToolError(Exception):
    def __init__(self, error_type: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.retryable = retryable


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[World, dict[str, Any]], dict[str, Any]]
    mutates: bool


def _object(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _machine(world: World, machine_id: str) -> dict[str, Any]:
    machine = world.machines.get(machine_id)
    if machine is None:
        raise ToolError("not_found", f"No machine with ID {machine_id}.")
    return machine


def _open_tickets(world: World, machine_id: str) -> list[dict[str, Any]]:
    return [
        {k: t[k] for k in ("ticket_id", "priority", "description", "created_at")}
        for t in world.tickets
        if t["machine_id"] == machine_id and t["status"] == "open"
    ]


# -- handlers --------------------------------------------------------------------------------


def get_machine_status(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    return {
        "machine_id": m["machine_id"],
        "type": m["type"],
        "line": m["line"],
        "status": m["status"],
        "config": dict(m["config"]),
        "open_tickets": _open_tickets(world, m["machine_id"]),
    }


def get_sensor_readings(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    hours = TIME_RANGES[args["time_range"]]
    series = world.readings.get(m["machine_id"], {})
    cutoff = world.now.timestamp() - hours * 3600
    metrics = {}
    for metric, points in sorted(series.items()):
        values = [v for ts, v in points if ts.timestamp() > cutoff]
        limits = m.get("thresholds", {}).get(metric, {})
        warning, critical = limits.get("warning"), limits.get("critical")
        metrics[metric] = {
            "min": min(values),
            "max": max(values),
            "mean": round(fmean(values), 1),
            "latest": values[-1],
            "warning_threshold": warning,
            "critical_threshold": critical,
            "readings_above_warning": sum(v > warning for v in values) if warning else 0,
            "readings_above_critical": sum(v > critical for v in values) if critical else 0,
        }
    return {
        "machine_id": m["machine_id"],
        "time_range": args["time_range"],
        "num_readings": hours,
        "metrics": metrics,
    }


def get_maintenance_history(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    records = [r for r in world.maintenance_history if r["machine_id"] == m["machine_id"]]
    records.sort(key=lambda r: r["date"], reverse=True)
    return {"machine_id": m["machine_id"], "records": records}


def get_alarm_history(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    cutoff = world.now.timestamp() - TIME_RANGES[args["time_range"]] * 3600
    alarms = [
        a
        for a in world.alarms
        if a["machine_id"] == m["machine_id"] and parse_ts(a["timestamp"]).timestamp() > cutoff
    ]
    alarms.sort(key=lambda a: a["timestamp"], reverse=True)
    return {"machine_id": m["machine_id"], "time_range": args["time_range"], "alarms": alarms}


def create_maintenance_ticket(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    ticket = {
        "ticket_id": world.new_ticket_id(),
        "machine_id": m["machine_id"],
        "priority": args["priority"],
        "description": args["description"],
        "evidence": list(args["evidence"]),
        "status": "open",
        "created_at": format_ts(world.now),
    }
    world.tickets.append(ticket)
    world.action_log.append({"action": "create_ticket", "ticket_id": ticket["ticket_id"]})
    return {"ticket_id": ticket["ticket_id"], "status": "open"}


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ToolError("invalid_date", f"{value} is not a valid date.") from exc


def get_available_technicians(world: World, args: dict[str, Any]) -> dict[str, Any]:
    day = _parse_date(args["date"]).isoformat()
    techs = [
        {"technician_id": t["technician_id"], "name": t["name"]}
        for t in world.technicians
        if args["skill"] in t["skills"] and day in t["available_dates"]
    ]
    return {"date": day, "skill": args["skill"], "technicians": techs}


def schedule_inspection(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    day = _parse_date(args["date"])
    today = world.now.date()
    if day <= today or day > today + timedelta(days=MAX_SCHEDULE_DAYS):
        raise ToolError(
            "invalid_date",
            f"Inspections must be scheduled between {today + timedelta(days=1)} and "
            f"{today + timedelta(days=MAX_SCHEDULE_DAYS)}.",
        )
    iso = day.isoformat()
    for insp in world.inspections:
        if insp["machine_id"] == m["machine_id"] and insp["date"] == iso:
            raise ToolError(
                "conflict",
                f"{m['machine_id']} already has inspection {insp['inspection_id']} on {iso}.",
            )
    skill = args["inspection_type"]
    tech = next(
        (t for t in world.technicians if skill in t["skills"] and iso in t["available_dates"]),
        None,
    )
    if tech is None:
        raise ToolError("no_technician_available", f"No {skill} technician is available on {iso}.")
    inspection = {
        "inspection_id": world.new_inspection_id(),
        "machine_id": m["machine_id"],
        "date": iso,
        "inspection_type": skill,
        "technician_id": tech["technician_id"],
    }
    world.inspections.append(inspection)
    world.action_log.append(
        {"action": "schedule_inspection", "inspection_id": inspection["inspection_id"]}
    )
    return dict(inspection)


def update_machine_configuration(world: World, args: dict[str, Any]) -> dict[str, Any]:
    m = _machine(world, args["machine_id"])
    limits = m.get("config_limits", {})
    for key, value in args["parameters"].items():
        if key not in limits:
            raise ToolError(
                "invalid_parameter",
                f"{key} is not a configurable parameter of {m['machine_id']}. "
                f"Allowed: {', '.join(sorted(limits))}.",
            )
        low, high = limits[key]
        if not low <= value <= high:
            raise ToolError("out_of_bounds", f"{key} must be between {low} and {high}.")
    m["config"].update(args["parameters"])
    world.action_log.append(
        {"action": "update_config", "machine_id": m["machine_id"], "parameters": args["parameters"]}
    )
    return {"machine_id": m["machine_id"], "config": dict(m["config"])}


# -- specs -----------------------------------------------------------------------------------

TOOLS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in [
        ToolSpec(
            "get_machine_status",
            "Current status, configuration and open maintenance tickets of a machine.",
            _object({"machine_id": MACHINE_ID}, ["machine_id"]),
            get_machine_status,
            mutates=False,
        ),
        ToolSpec(
            "get_sensor_readings",
            "Summary of hourly sensor readings (min, max, mean, latest, threshold counts) "
            "for each metric of a machine over a look-back window.",
            _object(
                {"machine_id": MACHINE_ID, "time_range": TIME_RANGE}, ["machine_id", "time_range"]
            ),
            get_sensor_readings,
            mutates=False,
        ),
        ToolSpec(
            "get_maintenance_history",
            "Past maintenance records of a machine, newest first.",
            _object({"machine_id": MACHINE_ID}, ["machine_id"]),
            get_maintenance_history,
            mutates=False,
        ),
        ToolSpec(
            "get_alarm_history",
            "Alarms raised by a machine over a look-back window, newest first.",
            _object(
                {"machine_id": MACHINE_ID, "time_range": TIME_RANGE}, ["machine_id", "time_range"]
            ),
            get_alarm_history,
            mutates=False,
        ),
        ToolSpec(
            "create_maintenance_ticket",
            "Open a maintenance ticket for a machine. Requires the evidence that justifies it.",
            _object(
                {
                    "machine_id": MACHINE_ID,
                    "priority": {"type": "string", "enum": PRIORITIES},
                    "description": {"type": "string", "minLength": 10, "maxLength": 500},
                    "evidence": {
                        "type": "array",
                        "items": {"type": "string", "minLength": 3},
                        "minItems": 1,
                        "maxItems": 10,
                    },
                },
                ["machine_id", "priority", "description", "evidence"],
            ),
            create_maintenance_ticket,
            mutates=True,
        ),
        ToolSpec(
            "schedule_inspection",
            "Book an inspection of a machine on a future date. A technician with the matching "
            "skill is assigned automatically.",
            _object(
                {
                    "machine_id": MACHINE_ID,
                    "date": DATE,
                    "inspection_type": {"type": "string", "enum": SKILLS},
                },
                ["machine_id", "date", "inspection_type"],
            ),
            schedule_inspection,
            mutates=True,
        ),
        ToolSpec(
            "get_available_technicians",
            "Technicians with a given skill who are available on a date.",
            _object({"date": DATE, "skill": {"type": "string", "enum": SKILLS}}, ["date", "skill"]),
            get_available_technicians,
            mutates=False,
        ),
        ToolSpec(
            "update_machine_configuration",
            "Change configuration parameters of a machine (simulated). Values are checked "
            "against the machine's limits.",
            _object(
                {
                    "machine_id": MACHINE_ID,
                    "parameters": {
                        "type": "object",
                        "additionalProperties": {"type": "number"},
                        "minProperties": 1,
                        "maxProperties": 5,
                    },
                },
                ["machine_id", "parameters"],
            ),
            update_machine_configuration,
            mutates=True,
        ),
    ]
}
