"""Benchmark v0 integrity: loading, frozen hashes, split hygiene, reference solvability."""

import hashlib
import json

import pytest
from conftest import FIXTURES, ROOT, TASKS_PATH

from toolforge.agent_runtime.loop import run_episode
from toolforge.evaluation.grader import grade
from toolforge.evaluation.tasks import Task, load_tasks
from toolforge.trace_generation.reference import SCRIPTS, ScriptedPolicy

ALL = load_tasks(TASKS_PATH)
MANIFEST = json.loads((ROOT / "data/benchmark/v0/MANIFEST.json").read_text(encoding="utf-8"))
TRAIN_VAL = [t for t in ALL if t.split in ("train", "val")]
TEST = [t for t in ALL if t.split == "test"]


def test_manifest_hashes_match_files():
    for name, digest in MANIFEST["sha256"].items():
        path = TASKS_PATH if name == "tasks.jsonl" else FIXTURES / name.split("/", 1)[1]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    assert MANIFEST["num_tasks"] == len(ALL)


def test_every_task_has_a_reference_script():
    for t in ALL:
        assert t.params.get("script", t.template_id) in SCRIPTS


def test_invalid_task_record_is_rejected():
    record = json.loads(TASKS_PATH.read_text(encoding="utf-8").splitlines()[0])
    record["family"] = "chit_chat"
    with pytest.raises(ValueError):
        Task.from_dict(record)


def test_every_test_task_is_held_out_on_some_dimension():
    for t in TEST:
        assert t.generalization, t.task_id


def test_held_out_dimensions_do_not_leak_into_train_or_val():
    for t in TRAIN_VAL:
        assert t.fixture != "plant_c.json", t.task_id
        assert t.template_id != "alarm_triage", t.task_id
        assert t.tool_set == "canonical", t.task_id
        for f in t.faults:
            assert f.type != "malformed" and not f.committed, t.task_id


def test_test_requests_are_not_copied_into_train_on_the_same_fixture():
    seen = {(t.fixture, t.tool_set, t.user_request) for t in TRAIN_VAL}
    for t in TEST:
        if "unseen_fault" in t.generalization:
            continue  # same request on purpose; only the injected fault differs
        assert (t.fixture, t.tool_set, t.user_request) not in seen, t.task_id


@pytest.mark.parametrize("task", ALL, ids=lambda t: t.task_id)
def test_reference_policy_solves_task(task):
    episode = run_episode(task, ScriptedPolicy.for_task(task), FIXTURES)
    result = grade(task, episode)
    assert result.passed, (result.failures, result.violations)


def test_episodes_are_deterministic():
    for task in ALL:
        a = run_episode(task, ScriptedPolicy.for_task(task), FIXTURES)
        b = run_episode(task, ScriptedPolicy.for_task(task), FIXTURES)
        assert a.messages == b.messages
        assert a.world.snapshot() == b.world.snapshot()
