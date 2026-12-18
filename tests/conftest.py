from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from toolforge.agent_runtime.loop import AssistantTurn, ToolCall
from toolforge.evaluation.tasks import load_tasks
from toolforge.simulator.world import World

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"
TASKS_PATH = ROOT / "data" / "benchmark" / "v0" / "tasks.jsonl"


@pytest.fixture
def world_a() -> World:
    return World.from_file(FIXTURES / "plant_a.json")


@pytest.fixture(scope="session")
def tasks():
    return {t.task_id: t for t in load_tasks(TASKS_PATH)}


class ListPolicy:
    """Replays a fixed list of turns, ignoring observations; then answers 'done'."""

    def __init__(self, turns: list[AssistantTurn]):
        self.turns = list(turns)

    def next_turn(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]):
        return self.turns.pop(0) if self.turns else AssistantTurn(content="done")


def tc(name: str, **arguments: Any) -> AssistantTurn:
    return AssistantTurn(tool_calls=[ToolCall(name, arguments)])
