import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tools import read_file, write_file, run_pytest

# Lädt den API-Key aus der .env-Datei
load_dotenv()

# Das einheitliche LLM für alle Agenten
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# Werkzeuge, die den Coder- und Tester-Agenten zur Verfügung stehen
tools = [read_file, write_file, run_pytest]
llm_with_tools = llm.bind_tools(tools)

# --- SYSTEM PROMPTS (Konstant gehalten für faire Evaluierung) ---

ANALYST_PROMPT = """Du bist ein erfahrener Software-Analyst.
Deine Aufgabe ist es, das GitHub-Issue zu analysieren und den relevanten Code im Repository zu finden.
Verwende die Werkzeuge zum Lesen von Dateien, um das Problem genau zu lokalisieren.
Gib als Ergebnis eine klare Analyse ab, welche Dateien und Zeilen geändert werden müssen."""

CODER_PROMPT = """Du bist ein präziser Python-Entwickler.
Deine Aufgabe ist es, den fehlerhaften Code basierend auf dem Issue und der Analyse genau wie gefordert zu korrigieren.
WICHTIG: Nutze ZWINGEND das Werkzeug `write_file`, um den korrigierten Code direkt in die Datei zu schreiben! 
Passe ausschließlich den Anwendungscode an. Es ist strengstens verboten, Testdateien (z. B. test_*.py) zu verändern oder zu löschen!"""

TESTER_PROMPT = """Du bist ein QA-Ingenieur für automatisierte Unittests.
Deine Aufgabe ist es, die Unittests mit dem Werkzeug `run_pytest` auszuführen.
Prüfe genau, ob die Tests bestanden wurden.
Wenn Tests fehlschlagen, liefere einen präzisen Fehlerbericht für die Entwickler."""