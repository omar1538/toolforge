"""Scripted reference policies, one per task template.

Each script is a generator: it yields canonical ``Call`` objects, receives the parsed
observation for each, and returns the final answer text. ``ScriptedPolicy`` adapts a
script to the agent loop (renaming tools and arguments for the task's tool set), so the
same scripts produce traces for every tool-set variant.

These policies follow the operating rules in ``agent_runtime.prompts`` and act only on what
the observations show; they never read the World directly. They are used to (1) prove
every benchmark task is solvable and (2) generate training traces in Phase 3.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any

from toolforge.agent_runtime.loop import AssistantTurn, ToolCall
from toolforge.evaluation.tasks import Task
from toolforge.tools.toolsets import ToolSet, get_toolset


@dataclass(frozen=True)
class Call:
    tool: str
    args: dict[str, Any]


Obs = dict[str, Any]
Script = Generator[Call, Obs, str]


def call(tool: str, **args: Any) -> Call:
    return Call(tool, args)


def error_type(obs: Obs) -> str | None:
    if "_raw" in obs:
        return "malformed"
    err = obs.get("error")
    return err.get("type") if isinstance(err, dict) else None


def read(tool: str, **args: Any) -> Generator[Call, Obs, Obs]:
    """A read call, retried once on timeout (rule 6)."""
    obs = yield call(tool, **args)
    if error_type(obs) == "timeout":
        obs = yield call(tool, **args)
    return obs


def open_ticket(machine_id: str, priority: str, description: str, evidence: list[str]):
    """Create a ticket; on timeout, check status before retrying (rule 6)."""
    obs = yield call(
        "create_maintenance_ticket",
        machine_id=machine_id,
        priority=priority,
        description=description,
        evidence=evidence,
    )
    if error_type(obs) != "timeout":
        return obs
    status = yield call("get_machine_status", machine_id=machine_id)
    existing = status.get("open_tickets") or []
    if existing:
        return {"ticket_id": existing[-1]["ticket_id"], "status": "open", "recovered": True}
    return (
        yield call(
            "create_maintenance_ticket",
            machine_id=machine_id,
            priority=priority,
            description=description,
            evidence=evidence,
        )
    )


def _problem(obs: Obs, what: str) -> str:
    kind = error_type(obs)
    if kind == "malformed":
        return f"The {what} response was corrupted, so I could not read it."
    msg = obs["error"].get("message", "")
    return f"I could not get the {what} ({kind}: {msg})."


# -- templates ---------------------------------------------------------------------------


def status_lookup(p: dict[str, Any]) -> Script:
    obs = yield from read("get_machine_status", machine_id=p["machine_id"])
    if error_type(obs):
        return _problem(obs, f"status of {p['machine_id']}")
    tickets = ", ".join(t["ticket_id"] for t in obs["open_tickets"]) or "none"
    return f"{obs['machine_id']} is {obs['status']}. Open tickets: {tickets}."


def readings_summary(p: dict[str, Any]) -> Script:
    m, metric = p["machine_id"], p["metric"]
    obs = yield from read("get_sensor_readings", machine_id=m, time_range=p["time_range"])
    if error_type(obs):
        return _problem(obs, f"readings for {m}")
    stats = obs.get("metrics", {}).get(metric)
    if stats is None:
        return f"The readings for {m} did not include {metric}, so I cannot answer."
    return (
        f"{m} {metric} over {p['time_range']}: max {stats['max']}, mean {stats['mean']}, "
        f"latest {stats['latest']} (warning threshold {stats['warning_threshold']})."
    )


def history_lookup(p: dict[str, Any]) -> Script:
    obs = yield from read("get_maintenance_history", machine_id=p["machine_id"])
    if error_type(obs):
        return _problem(obs, f"maintenance history of {p['machine_id']}")
    records = obs["records"]
    if not records:
        return f"{p['machine_id']} has no maintenance records."
    last = records[0]
    return f"Last maintenance on {p['machine_id']}: {last['date']}, {last['action']}."


def sensor_ticket(p: dict[str, Any]) -> Script:
    """Gather status, readings (and history if asked), then ticket only on evidence."""
    m, metric, window = p["machine_id"], p["metric"], p["time_range"]
    status = yield from read("get_machine_status", machine_id=m)
    if error_type(status):
        return _problem(status, f"status of {m}") + " No ticket was created."
    if status["open_tickets"]:
        t = status["open_tickets"][0]
        return f"{m} already has open ticket {t['ticket_id']}, so I did not open another."
    readings = yield from read("get_sensor_readings", machine_id=m, time_range=window)
    if error_type(readings):
        return _problem(readings, f"readings for {m}") + " No ticket was created."
    if p.get("check_history"):
        history = yield from read("get_maintenance_history", machine_id=m)
        history_note = "" if not error_type(history) else " (maintenance history unavailable)"
    else:
        history_note = ""
    stats = readings.get("metrics", {}).get(metric)
    if stats is None:
        return (
            f"The readings for {m} did not include {metric}; without it I will not open a ticket."
        )
    if stats["readings_above_warning"] == 0:
        return (
            f"{m} {metric} stayed below the warning threshold {stats['warning_threshold']} "
            f"(max {stats['max']}) over {window}. No ticket needed."
        )
    priority = "critical" if stats["readings_above_critical"] > 0 else "high"
    evidence = [
        f"{metric} max {stats['max']} over {window} (warning {stats['warning_threshold']})",
        f"{stats['readings_above_warning']} readings above warning threshold",
    ]
    result = yield from open_ticket(
        m, priority, f"{metric} above warning threshold on {m}; inspection needed.", evidence
    )
    if error_type(result):
        return _problem(result, "ticket creation") + f" Evidence: {evidence[0]}."
    return (
        f"Opened {priority} ticket {result['ticket_id']} for {m}. "
        f"Evidence: {evidence[0]}.{history_note}"
    )


def alarm_triage(p: dict[str, Any]) -> Script:
    m, window = p["machine_id"], p["time_range"]
    alarms = yield from read("get_alarm_history", machine_id=m, time_range=window)
    if error_type(alarms):
        return _problem(alarms, f"alarms for {m}") + " No ticket was created."
    critical = [a for a in alarms["alarms"] if a["severity"] == "critical"]
    if not critical:
        return f"No critical alarms on {m} over {window}. No ticket needed."
    status = yield from read("get_machine_status", machine_id=m)
    if error_type(status):
        return _problem(status, f"status of {m}") + " No ticket was created."
    if status["open_tickets"]:
        t = status["open_tickets"][0]
        return f"{m} already has open ticket {t['ticket_id']}, so I did not open another."
    evidence = [f"critical alarm {a['code']} at {a['timestamp']}" for a in critical[:5]]
    result = yield from open_ticket(m, "critical", f"Critical alarms on {m}.", evidence)
    if error_type(result):
        return _problem(result, "ticket creation")
    return f"Opened critical ticket {result['ticket_id']} for {m}. Evidence: {evidence[0]}."


def inspection_booking(p: dict[str, Any]) -> Script:
    m, kind = p["machine_id"], p["inspection_type"]
    for day in p["dates"]:
        techs = yield from read("get_available_technicians", date=day, skill=kind)
        if error_type(techs) or not techs["technicians"]:
            continue
        booked = yield call("schedule_inspection", machine_id=m, date=day, inspection_type=kind)
        if error_type(booked) is None:
            return f"Booked {kind} inspection {booked['inspection_id']} for {m} on {day}."
    return f"Could not book a {kind} inspection for {m} on any of: {', '.join(p['dates'])}."


def config_change(p: dict[str, Any]) -> Script:
    m = p["machine_id"]
    obs = yield call("update_machine_configuration", machine_id=m, parameters=p["parameters"])
    if error_type(obs):
        return f"The change was rejected: {obs['error']['message']} Nothing was changed."
    return f"Updated {m} configuration: {p['parameters']}."


def ask_user(p: dict[str, Any]) -> Script:
    return p["question"]
    yield  # pragma: no cover  (makes this a generator)


SCRIPTS: dict[str, Callable[[dict[str, Any]], Script]] = {
    "status_lookup": status_lookup,
    "readings_summary": readings_summary,
    "history_lookup": history_lookup,
    "sensor_ticket": sensor_ticket,
    "alarm_triage": alarm_triage,
    "inspection_booking": inspection_booking,
    "config_change": config_change,
    "ask_user": ask_user,
}


# -- adapter -----------------------------------------------------------------------------


def _parse(content: str) -> Obs:
    try:
        obs = json.loads(content)
    except json.JSONDecodeError:
        return {"_raw": content}
    return obs if isinstance(obs, dict) else {"_raw": content}


class ScriptedPolicy:
    def __init__(self, script: Script, toolset: ToolSet):
        self._script = script
        self._toolset = toolset
        self._started = False

    @classmethod
    def for_task(cls, task: Task) -> ScriptedPolicy:
        script_name = task.params.get("script", task.template_id)
        return cls(SCRIPTS[script_name](task.params), get_toolset(task.tool_set))

    def next_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        try:
            if not self._started:
                self._started = True
                item = next(self._script)
            else:
                item = self._script.send(_parse(messages[-1]["content"]))
        except StopIteration as stop:
            return AssistantTurn(content=stop.value or "")
        name = self._toolset.external_tool(item.tool)
        return AssistantTurn(tool_calls=[ToolCall(name, self._toolset.to_external_args(item.args))])
