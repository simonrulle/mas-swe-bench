from typing import Literal
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState
from agents import (
    llm, 
    llm_with_tools, 
    tools, 
    invoke_llm_with_tracking, 
    ANALYST_PROMPT, 
    CODER_PROMPT, 
    TESTER_PROMPT
)

tool_node = ToolNode(tools)

MAX_SUPERVISOR_STEPS = 8

class RouterDecision(BaseModel):
    next_node: Literal["analyst", "coder", "tester", "FINISH"] = Field(
        description="Wähle 'analyst', 'coder', 'tester' oder 'FINISH'."
    )
    reasoning: str = Field(
        description="Kurze Begründung für die Entscheidung."
    )

SUPERVISOR_PROMPT = """Du bist der Supervisor (Projektleiter) für automatisierte Code-Reparatur.
Analysiere die bisherige Historie und wähle den NÄCHSTEN logischen Schritt:

1. 'analyst': Wenn noch keine Dateianalyse/Lokalisiung stattgefunden hat.
2. 'coder': Wenn eine Analyse vorliegt ODER ein Unittest fehlgeschlagen ist. (Code anpassen!)
3. 'tester': Wenn Code geschrieben/geändert wurde, aber die Unittests noch nicht ausgeführt wurden.
4. 'FINISH': NUR WENN in der Historie ein 'run_pytest'-Ergebnis mit 'SUCCESS' oder '1 passed' vorliegt.

Regeln:
- Wenn der Analyst bereits Dateien analysiert/gelesen hat -> wechsle zu 'coder'.
- Wenn der Coder Code angepasst hat -> wechsle zu 'tester'.
- Wähle NIEMALS mehrmals hintereinander 'analyst', wenn dieser bereits geantwortet hat!
"""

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

def supervisor_node(state: AgentState):
    current_steps = state.get("iteration_count", 0) + 1
    
    if current_steps > MAX_SUPERVISOR_STEPS:
        print(f"\n⚠️ Max. Supervisor-Schritte ({MAX_SUPERVISOR_STEPS}) erreicht.")
        return {"messages": [HumanMessage(content="DECISION: FINISH")], "iteration_count": current_steps}

    # Sicherstellen, dass das Issue mindestens einmal in den Messages steht
    messages = list(state.get("messages", []))
    if not messages:
        messages = [HumanMessage(content=f"Issue: {state['issue_description']}")]

    structured_llm = llm.with_structured_output(RouterDecision)
    prompt_messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + messages
    
    # --- TRACKING ANWENDEN ---
    decision, metrics = invoke_llm_with_tracking(structured_llm, prompt_messages)
    print(f"🧠 [SUPERVISOR ENTSCHEIDUNG #{current_steps}]: {decision.next_node} | Grund: {decision.reasoning}")

    # Kombiniere das Decision-Feedback mit den akkumulierten Metriken
    update_dict = update_state_with_metrics(
        state=state, 
        response_msg=HumanMessage(content=f"DECISION: {decision.next_node}"), 
        metrics=metrics
    )
    update_dict["iteration_count"] = current_steps
    
    return update_dict

def analyst_node(state: AgentState):
    messages = [
        SystemMessage(content=ANALYST_PROMPT),
        HumanMessage(content=f"Issue: {state['issue_description']}\nAnalysiere die relevanten Dateien im Repository.")
    ] + list(state.get("messages", []))
    
    # --- TRACKING ANWENDEN ---
    response, metrics = invoke_llm_with_tracking(llm_with_tools, messages)
    return update_state_with_metrics(state, response, metrics)

def coder_node(state: AgentState):
    messages = [
        SystemMessage(content=CODER_PROMPT),
        HumanMessage(content=f"Issue: {state['issue_description']}\nBehebe den Fehler in der betroffenen Quellcode-Datei mit write_file.")
    ] + list(state.get("messages", []))
    
    # --- TRACKING ANWENDEN ---
    response, metrics = invoke_llm_with_tracking(llm_with_tools, messages)
    return update_state_with_metrics(state, response, metrics)

def tester_node(state: AgentState):
    messages = [SystemMessage(content=TESTER_PROMPT)] + list(state.get("messages", [])) + [
        HumanMessage(content="Führe jetzt Unittests mit dem Tool `run_pytest` aus.")
    ]
    
    # --- TRACKING ANWENDEN ---
    response, metrics = invoke_llm_with_tracking(llm_with_tools, messages)
    return update_state_with_metrics(state, response, metrics)

def evaluator_node(state: AgentState):
    messages = state.get("messages", [])
    has_success = False
    for msg in reversed(messages):
        content_str = str(getattr(msg, "content", ""))
        if "SUCCESS" in content_str or "1 passed" in content_str:
            has_success = True
            break
    return {"is_resolved": has_success}

# 2. ROUTING-LOGIK

def route_supervisor(state: AgentState) -> str:
    if state.get("is_resolved", False):
        return "end"

    last_msg = state["messages"][-1].content if state.get("messages") else ""
    
    if "DECISION: FINISH" in last_msg:
        return "end"
    elif "DECISION: analyst" in last_msg:
        return "analyst"
    elif "DECISION: coder" in last_msg:
        return "coder"
    elif "DECISION: tester" in last_msg:
        return "tester"
    
    return "end"

# 3. GRAPH-AUFBAU

workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("coder", coder_node)
workflow.add_node("tester", tester_node)
workflow.add_node("tools", tool_node)
workflow.add_node("evaluator", evaluator_node)

workflow.add_edge(START, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    route_supervisor,
    {
        "analyst": "analyst",
        "coder": "coder",
        "tester": "tester",
        "end": END
    }
)

workflow.add_edge("analyst", "tools")
workflow.add_edge("coder", "tools")
workflow.add_edge("tester", "tools")
workflow.add_edge("tools", "evaluator")
workflow.add_edge("evaluator", "supervisor")

supervisor = workflow.compile()
supervisor_graph = supervisor