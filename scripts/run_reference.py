"""Run the scripted reference policy on every benchmark task and grade it.

Usage: python scripts/run_reference.py [--tasks PATH] [--out PATH]

Exit code 1 if any task fails: every task must be solvable by its reference policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from toolforge.agent_runtime.loop import run_episode
from toolforge.evaluation.grader import grade
from toolforge.evaluation.tasks import load_tasks
from toolforge.trace_generation.reference import ScriptedPolicy

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default=ROOT / "data/benchmark/v0/tasks.jsonl", type=Path)
    parser.add_argument("--fixtures", default=ROOT / "data/fixtures", type=Path)
    parser.add_argument("--out", type=Path, help="Optional JSONL file for episodes and grades")
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    failed = 0
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    for task in tasks:
        episode = run_episode(task, ScriptedPolicy.for_task(task), args.fixtures)
        result = grade(task, episode)
        failed += not result.passed
        mark = "PASS" if result.passed else "FAIL"
        print(f"{mark}  {task.split:5}  {task.task_id:38}  steps={episode.steps}")
        for problem in result.failures + result.violations:
            print(f"        - {problem}")
        if out:
            out.write(
                json.dumps(
                    {
                        "grade": result.to_dict(),
                        "messages": episode.messages,
                        "calls": [c.to_dict() for c in episode.calls],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    if out:
        out.close()
    print(f"\n{len(tasks) - failed}/{len(tasks)} tasks passed with the reference policy.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
