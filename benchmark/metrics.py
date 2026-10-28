
"""Zentrale Metrikerfassung für einen MAS-Benchmark-Durchlauf."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class MetricsCollector:
    tool_calls: Counter[str] = field(default_factory=Counter)
    failed_tool_calls: Counter[str] = field(default_factory=Counter)
    test_runs: int = 0
    tokens_by_role: dict[str, dict[str, int]] = field(
        default_factory=dict
    )

    def record_tool(self, name: str, result: str) -> None:
        self.tool_calls[name] += 1

        if result.lstrip().startswith("ERROR:"):
            self.failed_tool_calls[name] += 1

    def record_test(self) -> None:
        self.test_runs += 1

    def record_tokens(
        self,
        role: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        usage = self.tokens_by_role.setdefault(
            role,
            {"input_tokens": 0, "output_tokens": 0},
        )
        usage["input_tokens"] += input_tokens
        usage["output_tokens"] += output_tokens

    def snapshot(self) -> dict:
        return {
            "tool_calls": sum(self.tool_calls.values()),
            "tool_calls_by_name": dict(self.tool_calls),
            "failed_tool_calls": sum(
                self.failed_tool_calls.values()
            ),
            "failed_tool_calls_by_name": dict(
                self.failed_tool_calls
            ),
            "patch_attempts": self.tool_calls.get(
                "apply_patch", 0
            ),
            "failed_patch_attempts": self.failed_tool_calls.get(
                "apply_patch", 0
            ),
            "test_runs": self.test_runs,
            "tokens_by_role": {
                role: dict(usage)
                for role, usage in self.tokens_by_role.items()
            },
        }


_active_collector: ContextVar[MetricsCollector | None] = (
    ContextVar("mas_metrics_collector", default=None)
)


@contextmanager
def collect_metrics() -> Iterator[MetricsCollector]:
    collector = MetricsCollector()
    token = _active_collector.set(collector)

    try:
        yield collector
    finally:
        _active_collector.reset(token)


def record_tool(name: str, result: str) -> None:
    collector = _active_collector.get()
    if collector is not None:
        collector.record_tool(name, result)


def record_test() -> None:
    collector = _active_collector.get()
    if collector is not None:
        collector.record_test()


def record_tokens(
    role: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    collector = _active_collector.get()
    if collector is not None:
        collector.record_tokens(
            role, input_tokens, output_tokens
        )
