from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from state import AgentState
from agents import llm_with_tools, tools, ANALYST_PROMPT, CODER_PROMPT, TESTER_PROMPT

MAX_ITERATIONS = 3  # Abbruchbedingung für Schleifen

tool_node = ToolNode(tools)

# 1. KNOTEN-DEFINITIONEN

def analyst_node(state: AgentState):
    messages = [
        SystemMessage(content=ANALYST_PROMPT),
        HumanMessage(content=f"Issue: {state['issue_description']}\nAnalysiere die relevanten Dateien.")
    ]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response], "iteration_count": 0}

def coder_node(state: AgentState):
    current_iteration = state.get("iteration_count", 0) + 1
    
    if current_iteration == 1:
        prompt_text = (
            "Setze den Fix genau so um, wie im Issue gefordert! "
            "Nutze zwingend das Tool `write_file`."
        )
    else:
        prompt_text = (
            f"Dies ist Korrekturversuch #{current_iteration}.\n"
            "Der vorherige Testlauf ist fehlgeschlagen! Schau dir das Testergebnis in den letzten Nachrichten an "
            "und passe den Code mit `write_file` entsprechend an."
        )

    messages = [SystemMessage(content=CODER_PROMPT)] + list(state["messages"]) + [
        HumanMessage(content=prompt_text)
    ]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response], "iteration_count": current_iteration}

def tester_node(state: AgentState):
    messages = [SystemMessage(content=TESTER_PROMPT)] + list(state["messages"]) + [
        HumanMessage(content="Führe jetzt Unittests mit dem Tool `run_pytest` aus und gib das Ergebnis an.")
    ]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def evaluator_node(state: AgentState):
    """Wertet den State NACH der Ausführung des Test-Tools aus."""
    messages = state.get("messages", [])
    
    has_success = False
    for msg in messages:
        content_str = str(getattr(msg, "content", ""))
        if "SUCCESS" in content_str or "1 passed" in content_str:
            has_success = True
            break

    return {"is_resolved": has_success}

# 2. BEDINGTES ROUTING (Conditional Edge)

def should_continue(state: AgentState) -> str:
    """Prüft, ob der Graph erneut zum Coder springen soll."""
    if state.get("is_resolved", False):
        return "end"
    
    if state.get("iteration_count", 0) >= MAX_ITERATIONS:
        print(f"\n⚠️ Max. Anzahl an Iterationen ({MAX_ITERATIONS}) erreicht. Abbruch.")
        return "end"
    
    print(f"\n🔄 Test fehlgeschlagen! Starte Feedback-Schleife (Iteranz {state.get('iteration_count', 0)}/{MAX_ITERATIONS})...")
    return "coder"

# 3. GRAPH-AUFBAU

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

# Bedingte Kante
workflow.add_conditional_edges(
    "evaluator",
    should_continue,
    {
        "coder": "coder",
        "end": END
    }
)

evaluator_optimizer_graph = workflow.compile()