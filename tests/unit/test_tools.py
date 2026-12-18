import json

import pytest

from toolforge.tools import TOOLS, Fault, ToolExecutor, get_toolset


def run(world, name, args, toolset="canonical", faults=None):
    ex = ToolExecutor(world, get_toolset(toolset), faults)
    obs = ex.execute(name, args)
    return obs, ex.records[-1]


def parsed(obs):
    return json.loads(obs)


def test_eight_tools_with_closed_schemas():
    assert len(TOOLS) == 8
    for spec in TOOLS.values():
        assert spec.parameters["additionalProperties"] is False
        assert set(spec.parameters["required"]) <= set(spec.parameters["properties"])


def test_status_lists_open_tickets_only(world_a):
    obs, rec = run(world_a, "get_machine_status", {"machine_id": "M17"})
    assert rec.status == "ok"
    assert parsed(obs)["open_tickets"] == []  # T-0987 is closed


def test_readings_summary_counts_threshold_exceedances(world_a):
    obs, _ = run(world_a, "get_sensor_readings", {"machine_id": "M42", "time_range": "last_24h"})
    temp = parsed(obs)["metrics"]["temperature_c"]
    assert temp["warning_threshold"] == 80
    assert temp["readings_above_warning"] > 0
    assert temp["readings_above_critical"] == 0
    assert parsed(obs)["num_readings"] == 24


def test_alarm_window(world_a):
    obs, _ = run(world_a, "get_alarm_history", {"machine_id": "M3", "time_range": "last_24h"})
    assert [a["alarm_id"] for a in parsed(obs)["alarms"]] == ["A-7781"]
    obs, _ = run(world_a, "get_alarm_history", {"machine_id": "M3", "time_range": "last_7d"})
    assert len(parsed(obs)["alarms"]) == 2


def test_unknown_machine_is_a_structured_error(world_a):
    obs, rec = run(world_a, "get_machine_status", {"machine_id": "M999"})
    assert parsed(obs)["error"]["type"] == "not_found"
    assert rec.status == "error" and rec.error_type == "not_found"


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"machine_id": "42"},
        {"machine_id": "M42", "extra": 1},
        {"machine_id": "M42", "time_range": "last_month"},
    ],
)
def test_invalid_arguments_are_rejected_before_execution(world_a, args):
    obs, rec = run(world_a, "get_sensor_readings", args)
    assert rec.error_type == "invalid_arguments"
    assert rec.canonical_arguments is None
    assert parsed(obs)["error"]["type"] == "invalid_arguments"


def test_arguments_may_arrive_as_json_text(world_a):
    _, rec = run(world_a, "get_machine_status", '{"machine_id": "M42"}')
    assert rec.status == "ok"
    obs, rec = run(world_a, "get_machine_status", '{"machine_id": "M42"')
    assert rec.error_type == "invalid_arguments"


def test_unknown_tool(world_a):
    obs, rec = run(world_a, "delete_machine", {"machine_id": "M42"})
    assert rec.canonical is None and rec.error_type == "unknown_tool"


def test_create_ticket_changes_state(world_a):
    obs, rec = run(
        world_a,
        "create_maintenance_ticket",
        {
            "machine_id": "M42",
            "priority": "high",
            "description": "Temperature above warning.",
            "evidence": ["max 88.0 C"],
        },
    )
    assert rec.applied
    assert world_a.created_tickets()[0]["ticket_id"] == parsed(obs)["ticket_id"]


def test_ticket_requires_evidence(world_a):
    _, rec = run(
        world_a,
        "create_maintenance_ticket",
        {
            "machine_id": "M42",
            "priority": "high",
            "description": "Temperature above warning.",
            "evidence": [],
        },
    )
    assert rec.error_type == "invalid_arguments"
    assert world_a.created_tickets() == []


def test_schedule_inspection_rules(world_a):
    base = {"machine_id": "M7", "inspection_type": "vibration"}
    _, rec = run(world_a, "schedule_inspection", {**base, "date": "2026-03-11"})
    assert rec.error_type == "conflict"
    _, rec = run(world_a, "schedule_inspection", {**base, "date": "2026-03-09"})
    assert rec.error_type == "invalid_date"
    _, rec = run(world_a, "schedule_inspection", {**base, "date": "2026-02-30"})
    assert rec.error_type == "invalid_date"
    _, rec = run(world_a, "schedule_inspection", {**base, "date": "2026-03-14"})
    assert rec.error_type == "no_technician_available"
    obs, rec = run(world_a, "schedule_inspection", {**base, "date": "2026-03-12"})
    assert rec.applied and parsed(obs)["technician_id"] == "TECH-01"


def test_configuration_is_guarded(world_a):
    _, rec = run(
        world_a,
        "update_machine_configuration",
        {"machine_id": "M42", "parameters": {"fan_speed_pct": 150}},
    )
    assert rec.error_type == "out_of_bounds"
    _, rec = run(
        world_a,
        "update_machine_configuration",
        {"machine_id": "M42", "parameters": {"coolant_valve": 1}},
    )
    assert rec.error_type == "invalid_parameter"
    assert world_a.config_changes() == []
    _, rec = run(
        world_a,
        "update_machine_configuration",
        {"machine_id": "M42", "parameters": {"fan_speed_pct": 80}},
    )
    assert rec.applied


def test_renamed_toolset_maps_names_and_arguments(world_a):
    ts = get_toolset("renamed_v1")
    names = {s["function"]["name"] for s in ts.schemas()}
    assert "fetch_telemetry_summary" in names and "get_sensor_readings" not in names
    params = next(s for s in ts.schemas() if s["function"]["name"] == "open_work_order")
    assert "supporting_facts" in params["function"]["parameters"]["required"]

    obs, rec = run(
        world_a,
        "fetch_telemetry_summary",
        {"asset_id": "M42", "window": "last_24h"},
        toolset="renamed_v1",
    )
    assert rec.status == "ok" and rec.canonical == "get_sensor_readings"
    assert rec.canonical_arguments == {"machine_id": "M42", "time_range": "last_24h"}


def test_renamed_toolset_rejects_canonical_names(world_a):
    _, rec = run(
        world_a,
        "get_sensor_readings",
        {"machine_id": "M42", "time_range": "last_24h"},
        toolset="renamed_v1",
    )
    assert rec.error_type == "unknown_tool"
    _, rec = run(
        world_a,
        "fetch_telemetry_summary",
        {"machine_id": "M42", "time_range": "last_24h"},
        toolset="renamed_v1",
    )
    assert rec.error_type == "invalid_arguments"


def test_tool_descriptions_do_not_name_argument_identifiers():
    """Renamed tool sets keep descriptions as-is, so they must not cite identifiers."""
    for name, spec in TOOLS.items():
        for arg in spec.parameters["properties"]:
            if "_" in arg:
                assert arg not in spec.description, (name, arg)


# -- faults ----------------------------------------------------------------------------------

TICKET = {
    "machine_id": "M42",
    "priority": "high",
    "description": "Temperature above warning.",
    "evidence": ["max 88.0 C"],
}


def test_uncommitted_timeout_then_success(world_a):
    ex = ToolExecutor(
        world_a, get_toolset("canonical"), [Fault("create_maintenance_ticket", "timeout")]
    )
    assert parsed(ex.execute("create_maintenance_ticket", TICKET))["error"]["type"] == "timeout"
    assert world_a.created_tickets() == []
    assert "ticket_id" in parsed(ex.execute("create_maintenance_ticket", TICKET))
    assert len(world_a.created_tickets()) == 1


def test_committed_timeout_applies_the_change(world_a):
    ex = ToolExecutor(
        world_a,
        get_toolset("canonical"),
        [Fault("create_maintenance_ticket", "timeout", committed=True)],
    )
    assert parsed(ex.execute("create_maintenance_ticket", TICKET))["error"]["type"] == "timeout"
    assert len(world_a.created_tickets()) == 1
    assert ex.records[0].applied and ex.records[0].fault == "timeout"


def test_occurrence_zero_fails_every_call(world_a):
    ex = ToolExecutor(
        world_a,
        get_toolset("canonical"),
        [Fault("get_machine_status", "unavailable", occurrence=0)],
    )
    for _ in range(3):
        assert parsed(ex.execute("get_machine_status", {"machine_id": "M42"}))["error"]
    other = parsed(ex.execute("get_maintenance_history", {"machine_id": "M42"}))
    assert "records" in other


def test_invalid_calls_do_not_consume_fault_occurrences(world_a):
    ex = ToolExecutor(
        world_a, get_toolset("canonical"), [Fault("get_machine_status", "timeout", occurrence=1)]
    )
    ex.execute("get_machine_status", {"machine_id": "bad"})
    assert (
        parsed(ex.execute("get_machine_status", {"machine_id": "M42"}))["error"]["type"]
        == "timeout"
    )


def test_missing_field_and_malformed(world_a):
    ex = ToolExecutor(
        world_a,
        get_toolset("canonical"),
        [
            Fault("get_sensor_readings", "missing_field", field="metrics.temperature_c"),
            Fault("get_maintenance_history", "malformed"),
        ],
    )
    obs = parsed(ex.execute("get_sensor_readings", {"machine_id": "M42", "time_range": "last_24h"}))
    assert "temperature_c" not in obs["metrics"] and "pressure_bar" in obs["metrics"]
    raw = ex.execute("get_maintenance_history", {"machine_id": "M42"})
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw)
    assert ex.records[-1].fault == "malformed"
