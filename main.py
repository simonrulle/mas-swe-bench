import argparse
from architectures.sequential import sequential_graph
from architectures.evaluator_optimizer import evaluator_optimizer_graph
from architectures.supervisor import supervisor_graph                  

# Standard-Testfall für lokale Experimente
DUMMY_ISSUE = {
    "issue_description": "In 'calculator.py' schlägt die Division durch Null fehl. Passe die Funktion so an, dass 0 zurückgegeben wird.",
    "repo_path": "./",
    "messages": [],
    "current_patch": "",
    "test_output": "",
    "is_resolved": False,
    "iteration_count": 0,
    # Token- & Kosten-Metriken initialisieren
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_cost_usd": 0.0
}

def run_architecture(arch_name: str, issue_data: dict):
    graphs = {
        "sequential": sequential_graph,
        "cyclic": evaluator_optimizer_graph,
        "supervisor": supervisor_graph
    }

    if arch_name not in graphs:
        raise ValueError(f"Unbekannte Architektur '{arch_name}'. Options: {list(graphs.keys())}")

    print("\n" + "="*60)
    print(f"🚀 STARTE LAUF MIT ARCHITEKTUR: {arch_name.upper()}")
    print("="*60 + "\n")

    # Initial-State mit Metrik-Standardwerten absichern, falls nicht aus dem Dataset übergeben
    state_to_run = issue_data.copy()
    state_to_run.setdefault("prompt_tokens", 0)
    state_to_run.setdefault("completion_tokens", 0)
    state_to_run.setdefault("total_cost_usd", 0.0)

    selected_graph = graphs[arch_name]
    final_state = selected_graph.invoke(state_to_run)

    # 1. DETAILLIERTER NACHRICHTEN- UND TOOL-VERLAUF
    print("\n" + "="*60)
    print("💬 PROZESS- UND TOOL-LOGS")
    print("="*60 + "\n")

    for idx, msg in enumerate(final_state.get("messages", []), 1):
        msg_type = type(msg).__name__

        if msg_type == "HumanMessage":
            print(f"👤 [PROMPT/SYSTEM-FEEDBACK #{idx}]:\n{msg.content.strip()}\n" + "-"*50)

        elif msg_type == "AIMessage":
            if msg.content.strip():
                print(f"🤖 [AGENT #{idx}]:\n{msg.content.strip()}\n")
            
            # Prüfen, ob der Agent Tools aufgerufen hat
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tool_call in msg.tool_calls:
                    print(f"🛠️ [TOOL-AUFRUF]: {tool_call['name']} | Argumente: {tool_call['args']}")
            print("-" * 50)

        elif msg_type == "ToolMessage":
            print(f"🔧 [TOOL-RESULTAT #{idx}]:\n{msg.content.strip()}\n" + "-"*50)

    # 2. ERGEBNIS-SUMMARY
    prompt_tokens = final_state.get("prompt_tokens", 0)
    completion_tokens = final_state.get("completion_tokens", 0)
    total_cost = final_state.get("total_cost_usd", 0.0)

    print("\n" + "="*60)
    print("📊 ERGEBNIS-SUMMARY")
    print("="*60)
    print(f"Architektur:       {arch_name}")
    print(f"Status gelöst:     {final_state.get('is_resolved', False)}")
    print(f"Iterationen:       {final_state.get('iteration_count', 0)}")
    print(f"Prompt Tokens:     {prompt_tokens:,}")
    print(f"Completion Tokens: {completion_tokens:,}")
    print(f"Total Tokens:      {prompt_tokens + completion_tokens:,}")
    print(f"Gesamtkosten ($):  ${total_cost:.4f}")
    print("="*60 + "\n")

    return final_state

if __name__ == "__main__":
    run_architecture(arch_name="sequential", issue_data=DUMMY_ISSUE)