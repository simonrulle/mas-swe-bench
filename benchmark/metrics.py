"""Zentrale Metrikerfassung und Tokenbudget pro MAS-Benchmark-Durchlauf.

Das Budget wird *nach* jeder erhaltenen Modellantwort geprüft. Der letzte
Aufruf darf die Grenze daher überschreiten, weitere Aufrufe unterbleiben.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator

from core.limits import MAX_AGENT_INVOCATION_TOKENS, AGENT_INVOCATION_BUDGET_FRACTION


class TokenLimitExceeded(RuntimeError):
    """Abbruchsignal für das vollständige Agentensystem nach einem Modellaufruf."""

    def __init__(self, limit: int, consumed: int) -> None:
        self.limit = limit
        self.consumed = consumed
        super().__init__(
            f"Tokenobergrenze erreicht: {consumed} von {limit} Tokens verbraucht."
        )


@dataclass
class MetricsCollector:
    max_total_tokens: int | None = None
    tool_calls: Counter[str] = field(default_factory=Counter)
    failed_tool_calls: Counter[str] = field(default_factory=Counter)
    test_runs: int = 0
    agent_invocations_started: Counter[str] = field(default_factory=Counter)
    failed_tool_samples: list[dict[str, str]] = field(default_factory=list)
    model_calls: int = 0
    model_call_usage: list[dict[str, int | str]] = field(default_factory=list)
    tool_response_chars_by_name: Counter[str] = field(default_factory=Counter)
    input_tokens: int = 0
    output_tokens: int = 0
    tokens_by_role: dict[str, dict[str, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.max_total_tokens is not None and self.max_total_tokens < 1:
            raise ValueError("max_total_tokens muss mindestens 1 sein")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def record_agent_start(self, role: str) -> None:
        # Erfasst auch einen beim Tokenlimit unterbrochenen Coder-Durchlauf.
        self.agent_invocations_started[role] += 1

    def record_tool(self, name: str, result: str) -> None:
        self.tool_calls[name] += 1
        self.tool_response_chars_by_name[name] += len(result)
        if result.lstrip().startswith("ERROR:"):
            self.failed_tool_calls[name] += 1
            self.failed_tool_samples.append({
                "name": name,
                "message": result[:1500],
            })
            # Wenige exemplarische Meldungen genügen zur Fehlerdiagnose.
            self.failed_tool_samples = self.failed_tool_samples[-8:]

    def record_test(self) -> None:
        self.test_runs += 1

    def record_tokens(
        self,
        role: str,
        input_tokens: int,
        output_tokens: int,
    ) -> None:
        if min(input_tokens, output_tokens) < 0:
            raise ValueError("Tokenzahlen dürfen nicht negativ sein")
        if input_tokens + output_tokens == 0:
            raise RuntimeError(
                "LLM-Antwort ohne Token-Nutzungsdaten: Tokenlimit kann nicht "
                "verlässlich überwacht werden; Durchlauf wird als Fehler beendet."
            )

        # Ein Eintrag entspricht genau einer abgeschlossenen Modellantwort.
        self.model_calls += 1
        self.model_call_usage.append({
            "role": role, "input_tokens": input_tokens, "output_tokens": output_tokens,
        })
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        usage = self.tokens_by_role.setdefault(
            role,
            {"input_tokens": 0, "output_tokens": 0, "model_calls": 0},
        )
        usage["input_tokens"] += input_tokens
        usage["output_tokens"] += output_tokens
        usage["model_calls"] += 1

        # Bewusst erst NACH dem Modellaufruf: leichte Überschreitung erlaubt.
        if (
            self.max_total_tokens is not None
            and self.total_tokens >= self.max_total_tokens
        ):
            raise TokenLimitExceeded(self.max_total_tokens, self.total_tokens)

    def snapshot(self) -> dict:
        return {
            "model_calls": self.model_calls,
            "model_call_usage": list(self.model_call_usage),
            "tool_response_chars_by_name": dict(self.tool_response_chars_by_name),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "tool_calls": sum(self.tool_calls.values()),
            "tool_calls_by_name": dict(self.tool_calls),
            "failed_tool_calls": sum(self.failed_tool_calls.values()),
            "failed_tool_calls_by_name": dict(self.failed_tool_calls),
            "patch_attempts": (
                self.tool_calls.get("apply_patch", 0)
                + self.tool_calls.get("replace_text", 0)
            ),
            "failed_patch_attempts": (
                self.failed_tool_calls.get("apply_patch", 0)
                + self.failed_tool_calls.get("replace_text", 0)
            ),
            "test_runs": self.test_runs,
            "agent_invocations_started": dict(self.agent_invocations_started),
            "failed_tool_samples": list(self.failed_tool_samples),
            "tokens_by_role": {
                role: dict(usage)
                for role, usage in self.tokens_by_role.items()
            },
        }


_active_collector: ContextVar[MetricsCollector | None] = ContextVar(
    "mas_metrics_collector", default=None
)


@contextmanager
def collect_metrics(
    max_total_tokens: int | None = None,
) -> Iterator[MetricsCollector]:
    collector = MetricsCollector(max_total_tokens=max_total_tokens)
    token = _active_collector.set(collector)
    try:
        yield collector
    finally:
        _active_collector.reset(token)


def record_agent_start(role: str) -> None:
    collector = _active_collector.get()
    if collector is not None:
        collector.record_agent_start(role)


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
        collector.record_tokens(role, input_tokens, output_tokens)


def agent_invocation_token_soft_limit(
    max_tokens: int, fraction: float = AGENT_INVOCATION_BUDGET_FRACTION,
) -> int:
    """Gleiche Budgetregel für Analyst und Coder aller Architekturen."""
    if max_tokens < 1 or not 0 < fraction <= 1:
        raise ValueError("Ungueltiges Agentenbudget")
    return max(4000, min(MAX_AGENT_INVOCATION_TOKENS, int(max_tokens * fraction)))


def current_agent_soft_token_limit() -> int:
    """Weicher Tokenrahmen für EINEN lokalen Agentenaufruf."""
    collector = _active_collector.get()
    if collector is None or collector.max_total_tokens is None:
        return MAX_AGENT_INVOCATION_TOKENS
    return agent_invocation_token_soft_limit(collector.max_total_tokens)
