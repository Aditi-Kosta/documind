"""Bounded retry queue used by the sample ingestion worker."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Task:
    name: str
    attempts: int = 0
    max_attempts: int = 3
    not_before: float = 0.0
    payload: dict = field(default_factory=dict)


class RetryQueue:
    def __init__(self, capacity: int = 128, backoff: float = 2.0) -> None:
        self.capacity = capacity
        self.backoff = backoff
        self._items: deque[Task] = deque()

    def push(self, task: Task) -> None:
        if len(self._items) >= self.capacity:
            raise RuntimeError("retry queue is full")
        self._items.append(task)

    def pop_ready(self, now: float | None = None) -> Task | None:
        now = time.time() if now is None else now
        for task in list(self._items):
            if task.not_before <= now:
                self._items.remove(task)
                return task
        return None

    def fail(self, task: Task) -> bool:
        """Return True if the task will be retried, False if it is exhausted."""

        task.attempts += 1
        if task.attempts >= task.max_attempts:
            return False
        task.not_before = time.time() + self.backoff ** task.attempts
        self.push(task)
        return True
