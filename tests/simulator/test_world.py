import copy
import json

from conftest import FIXTURES

from toolforge.simulator.world import World, generate_series, parse_ts


def test_same_fixture_gives_identical_state_and_readings():
    a = World.from_file(FIXTURES / "plant_a.json")
    b = World.from_file(FIXTURES / "plant_a.json")
    assert a.snapshot() == b.snapshot()
    assert a.readings == b.readings


def test_series_depends_on_seed_and_is_hourly():
    now = parse_ts("2026-01-01T00:00:00Z")
    profile = {"base": 50.0, "noise": 1.0}
    s1 = generate_series(1, "M1", "temperature_c", profile, now)
    s2 = generate_series(2, "M1", "temperature_c", profile, now)
    assert len(s1) == 168
    assert s1[-1][0] == now
    assert [v for _, v in s1] != [v for _, v in s2]


def test_ramp_and_spikes_are_applied():
    now = parse_ts("2026-01-01T00:00:00Z")
    profile = {
        "base": 10.0,
        "ramp": {"start_hours_ago": 10, "delta": 5.0},
        "spikes": [{"hours_ago": 50, "value": 99.0}],
    }
    series = dict(
        (int((now - ts).total_seconds() // 3600), v)
        for ts, v in generate_series(0, "M1", "x", profile, now)
    )
    assert series[20] == 10.0
    assert series[0] == 15.0
    assert series[50] == 99.0


def test_reset_restores_fixture_state(world_a):
    before = world_a.snapshot()
    world_a.machines["M42"]["config"]["fan_speed_pct"] = 99
    world_a.tickets.append({"ticket_id": "T-9999", "machine_id": "M42", "status": "open"})
    assert world_a.snapshot() != before
    world_a.reset()
    assert world_a.snapshot() == before
    assert world_a.action_log == []


def test_fixture_input_is_not_mutated():
    fixture = json.loads((FIXTURES / "plant_a.json").read_text(encoding="utf-8"))
    original = copy.deepcopy(fixture)
    world = World(fixture)
    world.machines["M42"]["config"]["fan_speed_pct"] = 1
    assert fixture == original


def test_snapshot_is_json_serialisable(world_a):
    json.dumps(world_a.snapshot())


def test_diff_views(world_a):
    assert world_a.created_tickets() == []
    assert world_a.config_changes() == []
    world_a.machines["M42"]["config"]["fan_speed_pct"] = 70
    assert world_a.config_changes() == [{"machine_id": "M42", "parameters": {"fan_speed_pct": 70}}]
