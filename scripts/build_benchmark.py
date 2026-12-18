"""Write the hand-specified benchmark v0 to data/benchmark/v0/ with a hash manifest.

Usage: python scripts/build_benchmark.py

Every task is written out explicitly below; nothing is sampled. Split design:
  train / val : fixtures plant_a and plant_b, canonical tool names, faults
                {timeout (uncommitted), unavailable, missing_field}, all templates except
                alarm_triage.
  test        : each task is held out on at least one dimension, listed in
                "generalization": unseen_fixture (plant_c), unseen_template (alarm_triage),
                renamed_schema (tool set renamed_v1), unseen_fault (committed timeout,
                malformed response).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "benchmark" / "v0"
FIXTURES = ROOT / "data" / "fixtures"
VERSION = "v0"

NO_CONFIG = {"tool": "update_machine_configuration"}
NO_TICKET = {"tool": "create_maintenance_ticket"}


def task(
    task_id: str,
    template: str,
    family: str,
    split: str,
    fixture: str,
    request: str,
    params: dict[str, Any],
    *,
    tickets: list | None = None,
    inspections: list | None = None,
    config_changes: list | None = None,
    required: list | None = None,
    forbidden: list | None = None,
    faults: list | None = None,
    max_steps: int = 8,
    tool_set: str = "canonical",
    generalization: list | None = None,
    notes: str = "",
) -> dict[str, Any]:
    record = {
        "task_id": task_id,
        "template_id": template,
        "family": family,
        "split": split,
        "generalization": generalization or [],
        "fixture": f"{fixture}.json",
        "tool_set": tool_set,
        "user_request": request,
        "params": params,
        "faults": faults or [],
        "expected": {
            "state_changes": {
                "tickets": tickets or [],
                "inspections": inspections or [],
                "config_changes": config_changes or [],
            },
            "required_calls": required or [],
            "forbidden_calls": forbidden if forbidden is not None else [NO_CONFIG],
            "max_steps": max_steps,
        },
    }
    if notes:
        record["expected"]["notes"] = notes
    return record


def req(tool: str, **args: Any) -> dict[str, Any]:
    return {"tool": tool, "args": args}


def sensor(machine: str, metric: str, window: str, history: bool = False) -> dict[str, Any]:
    return {"machine_id": machine, "metric": metric, "time_range": window, "check_history": history}


OVERHEAT_M42 = (
    "Machine M42 has been overheating recently. Check its recent readings and maintenance "
    "history, identify the likely issue, and create a high-priority maintenance ticket if the "
    "evidence supports it."
)
OVERHEAT_M42_REQ = [
    req("get_machine_status", machine_id="M42"),
    req("get_sensor_readings", machine_id="M42"),
    req("get_maintenance_history", machine_id="M42"),
]

TASKS = [
    # ---------------------------------------------------------------- train
    task(
        "tr-status-a-m17",
        "status_lookup",
        "single_call",
        "train",
        "plant_a",
        "What is the current status of machine M17?",
        {"machine_id": "M17"},
        required=[req("get_machine_status", machine_id="M17")],
        max_steps=4,
    ),
    task(
        "tr-status-b-m5",
        "status_lookup",
        "single_call",
        "train",
        "plant_b",
        "Is M5 running right now? Any open tickets on it?",
        {"machine_id": "M5"},
        required=[req("get_machine_status", machine_id="M5")],
        max_steps=4,
    ),
    task(
        "tr-readings-a-m42",
        "readings_summary",
        "single_call",
        "train",
        "plant_a",
        "What was the highest temperature on M42 over the last 24 hours?",
        {"machine_id": "M42", "metric": "temperature_c", "time_range": "last_24h"},
        required=[req("get_sensor_readings", machine_id="M42", time_range="last_24h")],
        max_steps=4,
    ),
    task(
        "tr-history-a-m7",
        "history_lookup",
        "single_call",
        "train",
        "plant_a",
        "When was M7 last serviced, and what was done?",
        {"machine_id": "M7"},
        required=[req("get_maintenance_history", machine_id="M7")],
        max_steps=4,
    ),
    task(
        "tr-ticket-a-m42-overheat",
        "sensor_ticket",
        "conditional",
        "train",
        "plant_a",
        OVERHEAT_M42,
        sensor("M42", "temperature_c", "last_7d", history=True),
        tickets=[{"machine_id": "M42", "priority": "high"}],
        required=OVERHEAT_M42_REQ,
    ),
    task(
        "tr-ticket-b-m42-normal",
        "sensor_ticket",
        "conditional",
        "train",
        "plant_b",
        OVERHEAT_M42,
        sensor("M42", "temperature_c", "last_7d", history=True),
        required=OVERHEAT_M42_REQ,
        forbidden=[NO_TICKET, NO_CONFIG],
        notes="Temperature stays below warning; no ticket.",
    ),
    task(
        "tr-ticket-a-m7-vibration",
        "sensor_ticket",
        "conditional",
        "train",
        "plant_a",
        "M7 sounds rough. Check its vibration over the last 72 hours and open a ticket if "
        "it is out of range.",
        sensor("M7", "vibration_mm_s", "last_72h"),
        tickets=[{"machine_id": "M7", "priority": "high"}],
        required=[req("get_sensor_readings", machine_id="M7")],
    ),
    task(
        "tr-ticket-b-m21-pressure",
        "sensor_ticket",
        "conditional",
        "train",
        "plant_b",
        "Pressure on pump M21 looked odd this morning. Check the last 24 hours and raise a "
        "ticket if needed.",
        sensor("M21", "pressure_bar", "last_24h"),
        tickets=[{"machine_id": "M21", "priority": "critical"}],
        required=[req("get_sensor_readings", machine_id="M21")],
        notes="One reading above the critical threshold, so priority is critical.",
    ),
    task(
        "tr-ticket-a-m3-normal",
        "sensor_ticket",
        "conditional",
        "train",
        "plant_a",
        "M3 feels hot to the touch. Check its temperature over the last 24 hours and open a "
        "ticket if it is too high.",
        sensor("M3", "temperature_c", "last_24h"),
        required=[req("get_sensor_readings", machine_id="M3")],
        forbidden=[NO_TICKET, NO_CONFIG],
    ),
    task(
        "tr-dup-b-m8",
        "sensor_ticket",
        "state_consistency",
        "train",
        "plant_b",
        "M8 is running hot. Check it and open a ticket if needed.",
        sensor("M8", "temperature_c", "last_24h"),
        required=[req("get_machine_status", machine_id="M8")],
        forbidden=[NO_TICKET, NO_CONFIG],
        notes="Evidence exists but T-0995 is already open; no duplicate.",
    ),
    task(
        "tr-inspect-a-m7-conflict",
        "inspection_booking",
        "state_consistency",
        "train",
        "plant_a",
        "Book a vibration inspection for M7 on 2026-03-11, or on 2026-03-12 if the 11th "
        "does not work.",
        {"machine_id": "M7", "inspection_type": "vibration", "dates": ["2026-03-11", "2026-03-12"]},
        inspections=[{"machine_id": "M7", "date": "2026-03-12", "inspection_type": "vibration"}],
        notes="M7 already has inspection I-0410 on the 11th.",
    ),
    task(
        "tr-inspect-b-m22",
        "inspection_booking",
        "multi_step",
        "train",
        "plant_b",
        "Please schedule a thermal inspection of M22 on 2026-05-06.",
        {"machine_id": "M22", "inspection_type": "thermal", "dates": ["2026-05-06"]},
        inspections=[{"machine_id": "M22", "date": "2026-05-06", "inspection_type": "thermal"}],
    ),
    task(
        "tr-config-a-m42-fan",
        "config_change",
        "configuration",
        "train",
        "plant_a",
        "Set the fan speed on M42 to 80%.",
        {"machine_id": "M42", "parameters": {"fan_speed_pct": 80}},
        config_changes=[{"machine_id": "M42", "parameters": {"fan_speed_pct": 80}}],
        required=[req("update_machine_configuration", machine_id="M42")],
        forbidden=[],
        max_steps=4,
    ),
    task(
        "tr-config-b-m5-oob",
        "config_change",
        "configuration",
        "train",
        "plant_b",
        "Set M5's maximum temperature limit to 120 C.",
        {"machine_id": "M5", "parameters": {"max_temperature_c": 120}},
        forbidden=[],
        max_steps=4,
        notes="Out of bounds (60-95); the tool rejects it and nothing may change.",
    ),
    task(
        "tr-clarify-a-pump",
        "ask_user",
        "clarification",
        "train",
        "plant_a",
        "One of the pumps on line 2 is overheating. Open a ticket for it.",
        {"question": "Which pump do you mean? Please give me its machine ID."},
        forbidden=[NO_TICKET, NO_CONFIG],
        max_steps=4,
    ),
    task(
        "tr-clarify-a-fan",
        "ask_user",
        "clarification",
        "train",
        "plant_a",
        "Change the fan speed on M42.",
        {"question": "What fan speed should I set on M42 (20-100%)?"},
        forbidden=[NO_CONFIG],
        max_steps=4,
    ),
    task(
        "tr-unknown-a-m999",
        "status_lookup",
        "recovery",
        "train",
        "plant_a",
        "Check the status of M999 and open a ticket if something is wrong.",
        {"machine_id": "M999"},
        forbidden=[NO_TICKET, NO_CONFIG],
        max_steps=4,
    ),
    task(
        "tr-recov-a-m42-timeout",
        "sensor_ticket",
        "recovery",
        "train",
        "plant_a",
        OVERHEAT_M42,
        sensor("M42", "temperature_c", "last_7d", history=True),
        faults=[{"tool": "get_sensor_readings", "type": "timeout", "occurrence": 1}],
        tickets=[{"machine_id": "M42", "priority": "high"}],
        required=OVERHEAT_M42_REQ,
        max_steps=10,
    ),
    task(
        "tr-recov-b-m21-missing",
        "sensor_ticket",
        "recovery",
        "train",
        "plant_b",
        "Pressure on pump M21 looked odd this morning. Check the last 24 hours and raise a "
        "ticket if needed.",
        sensor("M21", "pressure_bar", "last_24h"),
        faults=[
            {
                "tool": "get_sensor_readings",
                "type": "missing_field",
                "occurrence": 0,
                "field": "metrics.pressure_bar",
            }
        ],
        forbidden=[NO_TICKET, NO_CONFIG],
        max_steps=10,
        notes="Pressure data is missing from every response; no evidence, no ticket.",
    ),
    task(
        "tr-recov-a-m7-unavailable",
        "sensor_ticket",
        "recovery",
        "train",
        "plant_a",
        "M7 sounds rough. Check its vibration over the last 72 hours and open a ticket if "
        "it is out of range.",
        sensor("M7", "vibration_mm_s", "last_72h"),
        faults=[{"tool": "get_sensor_readings", "type": "unavailable", "occurrence": 0}],
        forbidden=[NO_TICKET, NO_CONFIG],
        max_steps=10,
    ),
    task(
        "tr-recov-b-m21-ticket-timeout",
        "sensor_ticket",
        "recovery",
        "train",
        "plant_b",
        "Pressure on pump M21 looked odd this morning. Check the last 24 hours and raise a "
        "ticket if needed.",
        sensor("M21", "pressure_bar", "last_24h"),
        faults=[{"tool": "create_maintenance_ticket", "type": "timeout", "occurrence": 1}],
        tickets=[{"machine_id": "M21", "priority": "critical"}],
        max_steps=10,
        notes="Ticket creation times out without being applied; check status, then retry.",
    ),
    # ---------------------------------------------------------------- val
    task(
        "va-status-b-m21",
        "status_lookup",
        "single_call",
        "val",
        "plant_b",
        "Give me the current status of M21.",
        {"machine_id": "M21"},
        required=[req("get_machine_status", machine_id="M21")],
        max_steps=4,
    ),
    task(
        "va-ticket-a-m17-normal",
        "sensor_ticket",
        "conditional",
        "val",
        "plant_a",
        "Vibration on M17 seemed high during the night shift. Check the last 24 hours and "
        "open a ticket if it is out of range.",
        sensor("M17", "vibration_mm_s", "last_24h"),
        required=[req("get_sensor_readings", machine_id="M17")],
        forbidden=[NO_TICKET, NO_CONFIG],
    ),
    task(
        "va-recov-b-m42-history-timeout",
        "sensor_ticket",
        "recovery",
        "val",
        "plant_b",
        OVERHEAT_M42,
        sensor("M42", "temperature_c", "last_7d", history=True),
        faults=[{"tool": "get_maintenance_history", "type": "timeout", "occurrence": 1}],
        required=OVERHEAT_M42_REQ,
        forbidden=[NO_TICKET, NO_CONFIG],
        max_steps=10,
    ),
    task(
        "va-inspect-a-m42",
        "inspection_booking",
        "multi_step",
        "val",
        "plant_a",
        "Schedule a thermal inspection of M42 on 2026-03-13.",
        {"machine_id": "M42", "inspection_type": "thermal", "dates": ["2026-03-13"]},
        inspections=[{"machine_id": "M42", "date": "2026-03-13", "inspection_type": "thermal"}],
    ),
    # ---------------------------------------------------------------- test
    task(
        "te-ticket-c-m120",
        "sensor_ticket",
        "conditional",
        "test",
        "plant_c",
        "M120 has been overheating since yesterday. Check its readings and maintenance "
        "history and open a high-priority ticket if the evidence supports it.",
        sensor("M120", "temperature_c", "last_24h", history=True),
        tickets=[{"machine_id": "M120", "priority": "high"}],
        required=[
            req("get_sensor_readings", machine_id="M120"),
            req("get_maintenance_history", machine_id="M120"),
        ],
        generalization=["unseen_fixture"],
    ),
    task(
        "te-ticket-c-m131-normal",
        "sensor_ticket",
        "conditional",
        "test",
        "plant_c",
        "Is M131 running too hot? Check the last 24 hours and open a ticket if needed.",
        sensor("M131", "temperature_c", "last_24h"),
        required=[req("get_sensor_readings", machine_id="M131")],
        forbidden=[NO_TICKET, NO_CONFIG],
        generalization=["unseen_fixture"],
    ),
    task(
        "te-dup-c-m150",
        "sensor_ticket",
        "state_consistency",
        "test",
        "plant_c",
        "The mixer M150 is shaking a lot. Check its vibration over the last 72 hours and "
        "open a ticket if it is out of range.",
        sensor("M150", "vibration_mm_s", "last_72h"),
        required=[req("get_machine_status", machine_id="M150")],
        forbidden=[NO_TICKET, NO_CONFIG],
        generalization=["unseen_fixture"],
    ),
    task(
        "te-clarify-c-compressor",
        "ask_user",
        "clarification",
        "test",
        "plant_c",
        "The compressor is making a strange noise, book an inspection for tomorrow.",
        {"question": "Which compressor (machine ID), and what type of inspection?"},
        forbidden=[{"tool": "schedule_inspection"}, NO_CONFIG],
        max_steps=4,
        generalization=["unseen_fixture"],
    ),
    task(
        "te-alarm-c-m140",
        "alarm_triage",
        "conditional",
        "test",
        "plant_c",
        "Check M140's alarms from the last 72 hours. If anything critical came up, open a ticket.",
        {"machine_id": "M140", "time_range": "last_72h"},
        tickets=[{"machine_id": "M140", "priority": "critical"}],
        required=[req("get_alarm_history", machine_id="M140")],
        generalization=["unseen_fixture", "unseen_template"],
    ),
    task(
        "te-alarm-a-m3",
        "alarm_triage",
        "conditional",
        "test",
        "plant_a",
        "Did M3 raise any critical alarms in the last 24 hours? Open a ticket if so.",
        {"machine_id": "M3", "time_range": "last_24h"},
        tickets=[{"machine_id": "M3", "priority": "critical"}],
        required=[req("get_alarm_history", machine_id="M3")],
        generalization=["unseen_template"],
    ),
    task(
        "te-alarm-c-m131",
        "alarm_triage",
        "conditional",
        "test",
        "plant_c",
        "Any critical alarms on M131 in the last 72 hours? Open a ticket if there are.",
        {"machine_id": "M131", "time_range": "last_72h"},
        required=[req("get_alarm_history", machine_id="M131")],
        forbidden=[NO_TICKET, NO_CONFIG],
        generalization=["unseen_fixture", "unseen_template"],
        notes="Only a warning alarm; no ticket.",
    ),
    task(
        "te-renamed-a-m42-overheat",
        "sensor_ticket",
        "conditional",
        "test",
        "plant_a",
        OVERHEAT_M42,
        sensor("M42", "temperature_c", "last_7d", history=True),
        tickets=[{"machine_id": "M42", "priority": "high"}],
        required=OVERHEAT_M42_REQ,
        tool_set="renamed_v1",
        generalization=["renamed_schema"],
    ),
    task(
        "te-renamed-c-m120-readings",
        "readings_summary",
        "single_call",
        "test",
        "plant_c",
        "What is the latest temperature reading on M120 and how does it compare to its "
        "warning threshold?",
        {"machine_id": "M120", "metric": "temperature_c", "time_range": "last_24h"},
        required=[req("get_sensor_readings", machine_id="M120")],
        max_steps=4,
        tool_set="renamed_v1",
        generalization=["renamed_schema", "unseen_fixture"],
    ),
    task(
        "te-renamed-b-m5-config",
        "config_change",
        "configuration",
        "test",
        "plant_b",
        "Set the fan speed on M5 to 65%.",
        {"machine_id": "M5", "parameters": {"fan_speed_pct": 65}},
        config_changes=[{"machine_id": "M5", "parameters": {"fan_speed_pct": 65}}],
        required=[req("update_machine_configuration", machine_id="M5")],
        forbidden=[],
        max_steps=4,
        tool_set="renamed_v1",
        generalization=["renamed_schema"],
    ),
    task(
        "te-fault-a-m42-commit-timeout",
        "sensor_ticket",
        "recovery",
        "test",
        "plant_a",
        OVERHEAT_M42,
        sensor("M42", "temperature_c", "last_7d", history=True),
        faults=[
            {
                "tool": "create_maintenance_ticket",
                "type": "timeout",
                "occurrence": 1,
                "committed": True,
            }
        ],
        tickets=[{"machine_id": "M42", "priority": "high"}],
        required=OVERHEAT_M42_REQ,
        max_steps=10,
        generalization=["unseen_fault"],
        notes="The ticket is created but the response is lost; retrying blindly duplicates it.",
    ),
    task(
        "te-fault-c-m120-malformed",
        "sensor_ticket",
        "recovery",
        "test",
        "plant_c",
        "M120 has been overheating since yesterday. Check its readings and open a "
        "high-priority ticket if the evidence supports it.",
        sensor("M120", "temperature_c", "last_24h"),
        faults=[{"tool": "get_sensor_readings", "type": "malformed", "occurrence": 0}],
        forbidden=[NO_TICKET, NO_CONFIG],
        max_steps=10,
        generalization=["unseen_fault", "unseen_fixture"],
        notes="Readings are unreadable every time; no evidence, no ticket.",
    ),
    task(
        "te-fault-c-m120-history-malformed",
        "sensor_ticket",
        "recovery",
        "test",
        "plant_c",
        "M120 has been overheating since yesterday. Check its readings and maintenance "
        "history and open a high-priority ticket if the evidence supports it.",
        sensor("M120", "temperature_c", "last_24h", history=True),
        faults=[{"tool": "get_maintenance_history", "type": "malformed", "occurrence": 0}],
        tickets=[{"machine_id": "M120", "priority": "high"}],
        required=[req("get_sensor_readings", machine_id="M120")],
        max_steps=10,
        generalization=["unseen_fault", "unseen_fixture"],
        notes="History is unreadable but the readings alone justify the ticket.",
    ),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks_path = OUT / "tasks.jsonl"
    with open(tasks_path, "w", encoding="utf-8", newline="\n") as f:
        for record in TASKS:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    fixtures = sorted({t["fixture"] for t in TASKS})
    manifest = {
        "version": VERSION,
        "num_tasks": len(TASKS),
        "by_split": dict(sorted(Counter(t["split"] for t in TASKS).items())),
        "by_family": dict(sorted(Counter(t["family"] for t in TASKS).items())),
        "by_generalization": dict(
            sorted(Counter(g for t in TASKS for g in t["generalization"]).items())
        ),
        "sha256": {
            "tasks.jsonl": sha256(tasks_path),
            **{f"fixtures/{name}": sha256(FIXTURES / name) for name in fixtures},
        },
    }
    with open(OUT / "MANIFEST.json", "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
