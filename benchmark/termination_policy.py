"""Stabile Abbruchgründe unabhängig von eventuell veralteten Graphzuständen."""
from __future__ import annotations


def resolve_termination_reason(run_status: str, existing: str | None,
                               state: dict, architecture: str,
                               max_coder_attempts: int) -> str | None:
    """Ein Ausnahmeabbruch hat Vorrang vor einem früheren Reviewstatus."""
    if run_status != "completed":
        return existing
    if state.get("termination_reason"):
        return state["termination_reason"]
    if state.get("stagnant_patch_count", 0) > 0:
        return "no_patch_progress"
    if (architecture == "cyclic"
            and state.get("iteration_count", 0) >= max_coder_attempts
            and state.get("review_status") == "needs_revision"):
        return "max_coder_attempts"
    return existing
