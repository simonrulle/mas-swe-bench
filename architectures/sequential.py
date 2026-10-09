from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState
from agents import (
    llm_with_tools, 
    tools, 
    invoke_llm_with_tracking, 
    ANALYST_PROMPT, 
    CODER_PROMPT, 
    TESTER_PROMPT
)

tool_node = ToolNode(tools)

# HELFER: STATE-METRIKEN AKKUMULIEREN
def update_state_with_metrics(state: AgentState, response_msg, metrics: dict) -> dict:
    """Addiert die Token- & Kostenwerte auf den bisherigen State auf."""
    return {
        "messages": [response_msg],
        "prompt_tokens": state.get("prompt_tokens", 0) + metrics.get("prompt_tokens", 0),
        "completion_tokens": state.get("completion_tokens", 0) + metrics.get("completion_tokens", 0),
        "total_cost_usd": state.get("total_cost_usd", 0.0) + metrics.get("cost_usd", 0.0)
    }

# 1. KNOTEN-DEFINITIONEN

def analyst_node(state: AgentState):
    messages = [
        SystemMessage(content=ANALYST_PROMPT),
        HumanMessage(content=f"Issue: {state['issue_description']}\nAnalysiere die relevanten Dateien.")
    ]
    
    # --- TRACKING ANWENDEN ---
    response, metrics = invoke_llm_with_tracking(llm_with_tools, messages)
    return update_state_with_metrics(state, response, metrics)

def coder_node(state: AgentState):
    messages = [SystemMessage(content=CODER_PROMPT)] + list(state["messages"]) + [
        HumanMessage(content=(
            "Setze den Fix genau so um, wie im Issue gefordert!\n"
            "WICHTIG: Wenn der Divisor b == 0 ist, muss die Funktion explizit 0 zurückgeben (return 0).\n"
            "Nutze zwingend das Tool `write_file`."
        ))
    ]
    
    # --- TRACKING ANWENDEN ---
    response, metrics = invoke_llm_with_tracking(llm_with_tools, messages)
    return update_state_with_metrics(state, response, metrics)

def tester_node(state: AgentState):
    messages = [SystemMessage(content=TESTER_PROMPT)] + list(state["messages"]) + [
        HumanMessage(content="Führe jetzt Unittests mit dem Tool `run_pytest` aus und gib das Ergebnis an.")
    ]
    
    # --- TRACKING ANWENDEN ---
    response, metrics = invoke_llm_with_tracking(llm_with_tools, messages)
    return update_state_with_metrics(state, response, metrics)

def evaluator_node(state: AgentState):
    """Wertet den State NACH der Ausführung des Test-Tools aus."""
    messages = state.get("messages", [])
    
    # Prüfe alle Nachrichten auf Erfolgsmeldungen
    has_success = False
    for msg in messages:
        content_str = str(getattr(msg, "content", ""))
        if "SUCCESS" in content_str or "1 passed" in content_str:
            has_success = True
            break

    return {"is_resolved": has_success}

# 2. GRAPH-AUFBAU

workflow = StateGraph(AgentState)

# Knoten registrieren
workflow.add_node("analyst", analyst_node)
workflow.add_node("tools_analyst", tool_node)
workflow.add_node("coder", coder_node)
workflow.add_node("tools_coder", tool_node)
workflow.add_node("tester", tester_node)
workflow.add_node("tools_tester", tool_node)
workflow.add_node("evaluator", evaluator_node)

# Fluss
workflow.add_edge(START, "analyst")
workflow.add_edge("analyst", "tools_analyst")
workflow.add_edge("tools_analyst", "coder")
workflow.add_edge("coder", "tools_coder")
workflow.add_edge("tools_coder", "tester")
workflow.add_edge("tester", "tools_tester")
workflow.add_edge("tools_tester", "evaluator")
workflow.add_edge("evaluator", END)

sequential_graph = workflow.compile()