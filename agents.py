import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_community.callbacks import get_openai_callback
from tools import read_file, write_file, run_pytest, run_pytest_in_docker

# Lädt den API-Key aus der .env-Datei
load_dotenv()

# Das einheitliche LLM für alle Agenten
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o")
llm = ChatOpenAI(model=MODEL_NAME, temperature=0)

# Werkzeuge, die den Agenten zur Verfügung stehen (jetzt inkl. Docker-Pytest)
tools = [read_file, write_file, run_pytest, run_pytest_in_docker]
llm_with_tools = llm.bind_tools(tools)


# --- TOKEN & COST TRACKING HELFER ---

def invoke_llm_with_tracking(model, messages):
    """
    Ruft das LLM auf und erfasst automatisch die exakten Token-Mengen sowie die geschätzten Kosten.
    """
    with get_openai_callback() as cb:
        response = model.invoke(messages)
        
        metrics = {
            "prompt_tokens": cb.prompt_tokens,
            "completion_tokens": cb.completion_tokens,
            "total_tokens": cb.total_tokens,
            "cost_usd": cb.total_cost
        }
        
    return response, metrics


# --- SYSTEM PROMPTS (Konstant gehalten für faire Evaluierung) ---

SYSTEM_CONSTRAINT_NO_TEST_EDITS = """
STRENGSTES VERBOT:
- Du darfst NIEMALS Testdateien (z. B. `test_*.py`, `tests/` Ordner) verändern, überschreiben oder löschen!
- Deine Aufgabe ist es AUSSCHLIESSLICH, den tatsächlichen Anwendungscode zu reparieren.
"""

ANALYST_PROMPT = f"""Du bist ein erfahrener Software-Analyst.
Deine Aufgabe ist es, das GitHub-Issue zu analysieren und den relevanten Code im Repository zu finden.
Verwende die Werkzeuge zum Lesen von Dateien, um das Problem genau zu lokalisieren.
Gib als Ergebnis eine klare Analyse ab, welche Dateien und Zeilen geändert werden müssen.

{SYSTEM_CONSTRAINT_NO_TEST_EDITS}"""

CODER_PROMPT = f"""Du bist ein präziser Python-Entwickler.
Deine Aufgabe ist es, den fehlerhaften Code basierend auf dem Issue und der Analyse genau wie gefordert zu korrigieren.
WICHTIG: Nutze ZWINGEND das Werkzeug `write_file`, um den korrigierten Code direkt in die Datei zu schreiben!

{SYSTEM_CONSTRAINT_NO_TEST_EDITS}"""

TESTER_PROMPT = f"""Du bist ein QA-Ingenieur für automatisierte Unittests.
Deine Aufgabe ist es, die Unittests mit dem Werkzeug `run_pytest` (oder `run_pytest_in_docker`) auszuführen.
Prüfe genau, ob die Tests bestanden wurden.
Wenn Tests fehlschlagen, liefere einen präzisen Fehlerbericht für die Entwickler.

{SYSTEM_CONSTRAINT_NO_TEST_EDITS}"""