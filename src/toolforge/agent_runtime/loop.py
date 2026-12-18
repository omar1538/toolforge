"""Agent execution loop: policy proposes turns, executor runs tool calls, bounded steps.

A *step* is one assistant turn. The episode ends when the assistant answers without tool
calls ("final") or when the task's step budget runs out ("step_budget").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from toolforge.agent_runtime.prompts import system_prompt
from toolforge.evaluation.tasks import Task
from toolforge.simulator.world import World
from toolforge.tools.executor import CallRecord, ToolExecutor
from toolforge.tools.toolsets import get_toolset


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Any  # dict, or a raw string when the model emitted unparseable JSON


@dataclass(frozen=True)
class AssistantTurn:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    def to_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return msg


class Policy(Protocol):
    def next_turn(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> AssistantTurn: ...


@dataclass
class Episode:
    task_id: str
    messages: list[dict[str, Any]]
    calls: list[CallRecord]
    world: World
    final_response: str | None
    termination: str  # "final" | "step_budget"
    steps: int


def run_episode(task: Task, policy: Policy, fixtures_dir: str | Path) -> Episode:
    world = World.from_file(Path(fixtures_dir) / task.fixture)
    toolset = get_toolset(task.tool_set)
    executor = ToolExecutor(world, toolset, task.faults)
    tools = toolset.schemas()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(world.now)},
        {"role": "user", "content": task.user_request},
    ]
    final_response, termination, steps = None, "step_budget", 0
    for step in range(task.max_steps):
        turn = policy.next_turn(messages, tools)
        steps = step + 1
        messages.append(turn.to_message())
        if not turn.tool_calls:
            final_response, termination = turn.content, "final"
            break
        for call in turn.tool_calls:
            content = executor.execute(call.name, call.arguments, step=step)
            messages.append({"role": "tool", "name": call.name, "content": content})
    return Episode(
        task_id=task.task_id,
        messages=messages,
        calls=executor.records,
        world=world,
        final_response=final_response,
        termination=termination,
        steps=steps,
    )
