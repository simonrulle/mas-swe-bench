# =============================================================================
# KI-TRANSPARENZHINWEIS
# -----------------------------------------------------------------------------
# Dieser Quellcode wurde im Rahmen der Masterarbeit
# "Vergleichende Analyse sequenzieller, hierarchischer und zyklischer
# Multi-Agenten-Architekturen zur automatisierten Code-Reparatur"
# unter Zuhilfenahme generativer KI (ChatGPT, OpenAI, GPT-6 Sol) erstellt
# und/oder überarbeitet.
#
# Die KI wurde zur Unterstützung bei der Codegenerierung, Optimierung,
# Fehleranalyse und Dokumentation eingesetzt.
# Die Verantwortung für die Implementierung, Überprüfung und
# Verwendung des Quellcodes liegt beim Verfasser.
# =============================================================================

"""Deterministische Grenzen für alle drei MAS-Topologien.

Die LLM-Routenwahl im Supervisor bleibt autonom, soweit die gewählte
Aktion im aktuellen Zustand zulässig ist. Diese Limits verhindern technische
Schleifen, doppelte Reviews und das Beenden eines ungeprüften Patches.
"""

MAX_CODER_ATTEMPTS = 10
MAX_ANALYST_INVOCATIONS = 6
MAX_SUPERVISOR_STEPS = 48
MAX_MODEL_ROUNDS_PER_AGENT = 40
MAX_TOOL_HISTORY_ROUNDS = 3
TOOL_RESULT_CHAR_LIMITS = {
    "read_file": 3500,
    "search_code": 2200,
    "list_files": 1600,
    "get_git_diff": 12000,
    "apply_patch": 3000,
    "replace_text": 3000,
    "default": 3500,
}
# Globales Standardbudget je SWE-bench-Instanz und Architektur.
DEFAULT_BENCHMARK_TOKEN_LIMIT = 1_000_000

# Separater weicher Rahmen je einzelnem Agentenaufruf (nicht das Laufbudget).
MAX_AGENT_INVOCATION_TOKENS = 500000
AGENT_INVOCATION_BUDGET_FRACTION = 1.0
AGENT_FINALIZATION_RESERVE = 2000
MAX_TOOL_CALLS_PER_AGENT = 120
MAX_IDENTICAL_TOOL_CALLS = 2
GRAPH_RECURSION_LIMIT = 192
REVIEW_PROTOCOL_VERSION = "llm-review-v5-generated-tests-analyst-audit"
SUPERVISOR_ROUTING_POLICY_VERSION = "llm-every-transition-guarded-v1"


# Beim Evaluator-Optimizer entscheidet der gemeinsame Reviewer über
# Revisionsbedarf; Python erzwingt zusätzlich Fortschritts- und Versuchsgrenzen.
def cyclic_next(state: dict) -> str:
    """Nur nach negativer Review und bei Fortschritt eine Coder-Revision."""
    if state.get("stagnant_patch_count", 0) > 0:
        return "end"
    if state.get("review_status") != "needs_revision":
        return "end"
    if state.get("iteration_count", 0) >= MAX_CODER_ATTEMPTS:
        return "end"
    return "coder"


def supervisor_hard_stop(state: dict, next_steps: int) -> tuple[bool, str]:
    """Absolute Notbremsen, sonst entscheidet das Supervisor-LLM."""
    if state.get("stagnant_patch_count", 0) > 0:
        return True, "no_patch_progress"
    if next_steps > MAX_SUPERVISOR_STEPS:
        return True, "max_supervisor_steps"
    attempts = state.get("iteration_count", 0)
    if attempts >= MAX_CODER_ATTEMPTS:
        # Falls die letzte Patch-Version noch ungeprüft ist, bekommt das LLM
        # eine letzte Chance, den Reviewer aufzurufen; sonst ist Schluss.
        if not str(state.get("current_patch") or "").strip() or state.get("reviewed_iteration", 0) >= attempts:
            return True, "max_coder_attempts"
    return False, ""


def supervisor_allowed_routes(state: dict) -> tuple[str, ...]:
    """Zulässige Optionen, *keine* vorherbestimmte nächste Route.

    Zwischen gültigen Routen wählt das LLM. Nur harte Sicherheitsinvarianten
    verhindern unzulässige Aktionen, z.B. Reviewer vor einem Patch, doppelte
    Reviews und FINISH mit unreviewtem Patch.
    """
    attempts = int(state.get("iteration_count", 0))
    reviewed = int(state.get("reviewed_iteration", 0))
    analysts = int(state.get("analyst_invocations", 0))
    patch_exists = bool(str(state.get("current_patch") or "").strip())

    # Noch keine gültige Patchversion: der Supervisor kann den Analysten
    # befragen, direkt coden oder einen begründeten erfolglosen Abschluss wählen.
    if not patch_exists:
        routes = []
        if analysts < MAX_ANALYST_INVOCATIONS:
            routes.append("analyst")
        if attempts < MAX_CODER_ATTEMPTS:
            routes.append("coder")
        routes.append("FINISH")
        return tuple(routes)

    if reviewed < attempts:
        # Der aktuell eingereichte Patch muss vor FINISH geprüft werden.
        # Vor dem Review darf der Supervisor jedoch neue Analyse oder eine
        # weitere Coder-Änderung veranlassen, solange Limits dies erlauben.
        routes = []
        if (analysts < MAX_ANALYST_INVOCATIONS
                and state.get("last_analyzed_unreviewed_iteration", 0) < attempts):
            routes.append("analyst")
        if attempts < MAX_CODER_ATTEMPTS:
            routes.append("coder")
        routes.append("reviewer")
        return tuple(routes)

    # Letzter Patch ist geprüft – auch bei 'accepted' darf der Supervisor
    # selbst entscheiden, ob er abschließt oder eine begründete Revision startet.
    routes = []
    if (analysts < MAX_ANALYST_INVOCATIONS
            and state.get("last_analyzed_reviewed_iteration", 0) < reviewed):
        routes.append("analyst")
    if attempts < MAX_CODER_ATTEMPTS:
        routes.append("coder")
    routes.append("FINISH")
    return tuple(routes)


def supervisor_sanitize_choice(state: dict, choice: str) -> str:
    """Korrigiert nur ungültige Entscheidungen, ersetzt nicht das LLM-Routing."""
    allowed = supervisor_allowed_routes(state)
    if choice in allowed:
        return choice
    # Ungeprüfte Patches benötigen mindestens ein Review vor FINISH.
    if "reviewer" in allowed:
        return "reviewer"
    # Nach abgelehnter Review und ungültiger Nachanalyse darf der
    # Supervisor nicht unbemerkt abbrechen, obwohl Revision möglich ist.
    if state.get("review_status") == "needs_revision" and "coder" in allowed:
        return "coder"
    # Nach akzeptiertem Review keine Kosten nur wegen einer ungültigen
    # wiederholten Reviewer-Wahl erzeugen.
    if state.get("reviewed_iteration", 0) >= state.get("iteration_count", 0) > 0 and "FINISH" in allowed:
        return "FINISH"
    if "coder" in allowed:
        return "coder"
    if "analyst" in allowed:
        return "analyst"
    return "FINISH"
