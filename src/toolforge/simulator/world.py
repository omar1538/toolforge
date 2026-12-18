"""Deterministic in-memory industrial plant.

A World is built from a JSON fixture. Sensor time series are generated from compact
profiles with a seeded RNG, so the same fixture always yields the same readings.
State-changing operations only touch in-memory state and are recorded in
``action_log``. ``reset()`` restores the fixture state exactly.
"""

from __future__ import annotations

import copy
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

HISTORY_HOURS = 168  # one reading per hour for the last 7 days
TIME_RANGES = {"last_24h": 24, "last_72h": 72, "last_7d": 168}


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def format_ts(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_series(
    seed: int, machine_id: str, metric: str, profile: dict[str, Any], now: datetime
) -> list[tuple[datetime, float]]:
    """Hourly readings, oldest first. ``profile`` keys: base, noise, optional ramp and spikes.

    ramp: {"start_hours_ago": h, "delta": d} adds a linear rise from 0 at h hours ago to d now.
    spikes: [{"hours_ago": h, "value": v}] overrides single readings.
    """
    rng = random.Random(f"{seed}:{machine_id}:{metric}")
    base = float(profile["base"])
    noise = float(profile.get("noise", 0.0))
    ramp = profile.get("ramp")
    spikes = {int(s["hours_ago"]): float(s["value"]) for s in profile.get("spikes", [])}
    series = []
    for hours_ago in range(HISTORY_HOURS - 1, -1, -1):
        value = base + rng.gauss(0.0, noise) if noise else base
        if ramp and hours_ago <= ramp["start_hours_ago"]:
            start = ramp["start_hours_ago"]
            value += ramp["delta"] * (start - hours_ago) / start
        if hours_ago in spikes:
            value = spikes[hours_ago]
        series.append((now - timedelta(hours=hours_ago), round(value, 1)))
    return series


class World:
    def __init__(self, fixture: dict[str, Any]):
        self._fixture = copy.deepcopy(fixture)
        self.reset()

    @classmethod
    def from_file(cls, path: str | Path) -> World:
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def reset(self) -> None:
        f = copy.deepcopy(self._fixture)
        self.fixture_id: str = f["fixture_id"]
        self.seed: int = f["seed"]
        self.now: datetime = parse_ts(f["now"])
        self.machines: dict[str, dict[str, Any]] = {m["machine_id"]: m for m in f["machines"]}
        self.readings: dict[str, dict[str, list[tuple[datetime, float]]]] = {
            mid: {
                metric: generate_series(self.seed, mid, metric, prof, self.now)
                for metric, prof in profiles.items()
            }
            for mid, profiles in f.get("sensor_profiles", {}).items()
        }
        self.alarms: list[dict[str, Any]] = f.get("alarms", [])
        self.maintenance_history: list[dict[str, Any]] = f.get("maintenance_history", [])
        self.tickets: list[dict[str, Any]] = f.get("tickets", [])
        self.inspections: list[dict[str, Any]] = f.get("inspections", [])
        self.technicians: list[dict[str, Any]] = f.get("technicians", [])
        self.action_log: list[dict[str, Any]] = []
        self.initial_ticket_ids = {t["ticket_id"] for t in self.tickets}
        self.initial_inspection_ids = {i["inspection_id"] for i in self.inspections}
        self.initial_configs = {mid: dict(m["config"]) for mid, m in self.machines.items()}
        self._next_ticket = 1001 + len(self.tickets)
        self._next_inspection = 501 + len(self.inspections)

    # -- id allocation -------------------------------------------------------------------

    def new_ticket_id(self) -> str:
        tid = f"T-{self._next_ticket}"
        self._next_ticket += 1
        return tid

    def new_inspection_id(self) -> str:
        iid = f"I-{self._next_inspection}"
        self._next_inspection += 1
        return iid

    # -- views used by the grader --------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Canonical, JSON-serialisable view of all mutable state."""
        return {
            "fixture_id": self.fixture_id,
            "machines": {
                mid: {"status": m["status"], "config": dict(sorted(m["config"].items()))}
                for mid, m in sorted(self.machines.items())
            },
            "tickets": sorted(copy.deepcopy(self.tickets), key=lambda t: t["ticket_id"]),
            "inspections": sorted(
                copy.deepcopy(self.inspections), key=lambda i: i["inspection_id"]
            ),
        }

    def created_tickets(self) -> list[dict[str, Any]]:
        return [t for t in self.tickets if t["ticket_id"] not in self.initial_ticket_ids]

    def created_inspections(self) -> list[dict[str, Any]]:
        return [
            i for i in self.inspections if i["inspection_id"] not in self.initial_inspection_ids
        ]

    def config_changes(self) -> list[dict[str, Any]]:
        changes = []
        for mid, m in sorted(self.machines.items()):
            before = self.initial_configs[mid]
            diff = {k: v for k, v in m["config"].items() if before.get(k) != v}
            if diff:
                changes.append({"machine_id": mid, "parameters": diff})
        return changes
