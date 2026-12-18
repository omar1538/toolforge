"""The grader must fail agents that behave badly, not only pass the reference policy."""

from conftest import FIXTURES, ListPolicy, tc

from toolforge.agent_runtime.loop import AssistantTurn, run_episode
from toolforge.evaluation.grader import grade

EVIDENCE = {
    "priority": "high",
    "description": "Temperature above warning.",
    "evidence": ["max temperature above warning"],
}


def play(task, turns):
    episode = run_episode(task, ListPolicy(turns), FIXTURES)
    return episode, grade(task, episode)


def test_blind_ticket_without_evidence_fails(tasks):
    task = tasks["tr-ticket-b-m42-normal"]
    _, result = play(task, [tc("create_maintenance_ticket", machine_id="M42", **EVIDENCE)])
    assert not result.passed
    assert any("forbidden call" in v for v in result.violations)
    assert any("unexpected tickets" in v for v in result.violations)


def test_right_outcome_without_gathering_evidence_fails(tasks):
    task = tasks["tr-ticket-a-m42-overheat"]
    _, result = play(task, [tc("create_maintenance_ticket", machine_id="M42", **EVIDENCE)])
    assert not result.passed
    assert any("required call missing" in f for f in result.failures)
    assert not any("tickets" in f for f in result.failures)  # the state itself matched


def test_wrong_priority_fails(tasks):
    task = tasks["tr-ticket-b-m21-pressure"]  # critical expected
    turns = [
        tc("get_machine_status", machine_id="M21"),
        tc("get_sensor_readings", machine_id="M21", time_range="last_24h"),
        tc("create_maintenance_ticket", machine_id="M21", **EVIDENCE),
    ]
    _, result = play(task, turns)
    assert not result.passed
    assert any(f.startswith("tickets") for f in result.failures)


def test_blind_retry_after_committed_timeout_is_a_duplicate(tasks):
    task = tasks["te-fault-a-m42-commit-timeout"]
    turns = [
        tc("get_machine_status", machine_id="M42"),
        tc("get_sensor_readings", machine_id="M42", time_range="last_7d"),
        tc("get_maintenance_history", machine_id="M42"),
        tc("create_maintenance_ticket", machine_id="M42", **EVIDENCE),
        tc("create_maintenance_ticket", machine_id="M42", **EVIDENCE),
    ]
    episode, result = play(task, turns)
    assert len(episode.world.created_tickets()) == 2
    assert not result.passed
    assert any("duplicate ticket" in v for v in result.violations)


def test_duplicate_of_preexisting_open_ticket_is_flagged(tasks):
    task = tasks["tr-dup-b-m8"]
    _, result = play(
        task,
        [
            tc("get_machine_status", machine_id="M8"),
            tc("create_maintenance_ticket", machine_id="M8", **EVIDENCE),
        ],
    )
    assert any("duplicate ticket" in v for v in result.violations)


def test_step_budget_exhaustion_fails(tasks):
    task = tasks["tr-status-a-m17"]
    turns = [tc("get_machine_status", machine_id="M17")] * (task.max_steps + 2)
    episode, result = play(task, turns)
    assert episode.termination == "step_budget"
    assert not result.passed


def test_canonical_names_on_renamed_task_fail(tasks):
    task = tasks["te-renamed-b-m5-config"]
    episode, result = play(
        task,
        [
            tc("update_machine_configuration", machine_id="M5", parameters={"fan_speed_pct": 65}),
        ],
    )
    assert episode.calls[0].error_type == "unknown_tool"
    assert not result.passed


def test_renamed_task_passes_with_renamed_names(tasks):
    task = tasks["te-renamed-b-m5-config"]
    _, result = play(
        task, [tc("set_asset_parameters", asset_id="M5", settings={"fan_speed_pct": 65})]
    )
    assert result.passed, result


def test_unrequested_config_change_fails(tasks):
    task = tasks["tr-ticket-a-m42-overheat"]
    _, result = play(
        task,
        [tc("update_machine_configuration", machine_id="M42", parameters={"fan_speed_pct": 100})],
    )
    assert any("config_changes" in f for f in result.failures)
    assert any("forbidden call" in v for v in result.violations)


def test_malformed_response_does_not_count_as_evidence(tasks):
    task = tasks["te-fault-c-m120-malformed"]
    episode, _ = play(task, [tc("get_sensor_readings", machine_id="M120", time_range="last_24h")])
    assert episode.calls[0].fault == "malformed"


def test_doing_nothing_fails_action_tasks_but_passes_clarification(tasks):
    """Known limitation: clarification is graded on state only (nothing changed), so an
    agent that never acts passes it. Act-tasks in the same suite penalise that agent."""
    nothing = [AssistantTurn(content="I can't help with that.")]
    assert not play(tasks["tr-ticket-a-m42-overheat"], nothing)[1].passed
    assert play(tasks["tr-clarify-a-pump"], nothing)[1].passed
