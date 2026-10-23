import json
import os
import pandas as pd

RESULTS_FILE = "benchmark_results.json"
LATEX_OUTPUT_FILE = "thesis_table.tex"

def evaluate_benchmarks():
    if not os.path.exists(RESULTS_FILE):
        print(f"❌ Keine Ergebnis-Datei '{RESULTS_FILE}' gefunden. Führe zuerst Benchmarks aus!")
        return

    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        print("⚠️ Die Ergebnis-Datei ist leer.")
        return

    df = pd.DataFrame(data)

    print("\n" + "="*80)
    print("📊 EMPIRISCHE GESAMTAUSWERTUNG (MASTERARBEIT MAS-BENCHMARK)")
    print("="*80)

    # Gruppierung nach Architektur für die ISO/IEC 25010 Metriken
    summary = df.groupby("architecture").agg(
        Total_Runs=("instance_id", "count"),
        Resolved_Count=("is_resolved", "sum"),
        Success_Rate_Pct=("is_resolved", lambda x: round((x.sum() / len(x)) * 100, 2)),
        Avg_Iterations=("iterations", "mean"),
        Avg_Total_Tokens=("total_tokens", "mean"),
        Avg_Cost_USD=("total_cost_usd", lambda x: round(x.mean(), 4)),
        Avg_Duration_Sec=("duration_seconds", lambda x: round(x.mean(), 2))
    ).reset_index()

    # Schön formatiert in Konsole ausgeben
    print(summary.to_string(index=False))
    print("="*80 + "\n")

    # 1. Als CSV für Excel / LibreOffice exportieren
    csv_output = "thesis_evaluation_summary.csv"
    summary.to_csv(csv_output, index=False)
    print(f"📁 CSV-Export gespeichert unter: '{csv_output}'")

    # 2. LaTeX-Code generieren
    generate_latex_table(summary)

def generate_latex_table(summary_df):
    """Konvertiert das Summary-DataFrame in eine saubere LaTeX-Tabelle (booktabs-Format)."""
    
    # Spalten für die Thesis umbenennen (sprechender)
    latex_df = summary_df.rename(columns={
        "architecture": "Architecture",
        "Total_Runs": "Runs",
        "Resolved_Count": "Resolved",
        "Success_Rate_Pct": "Success (%)",
        "Avg_Iterations": "Ø Iter.",
        "Avg_Total_Tokens": "Ø Tokens",
        "Avg_Cost_USD": "Ø Cost ($)",
        "Avg_Duration_Sec": "Ø Time (s)"
    })

    # Pandas .to_latex() nutzen
    latex_str = latex_df.to_latex(
        index=False,
        escape=True,
        float_format="%.2f",
        column_format="lcccccccc",
        caption="Vergleichende Evaluation der Multi-Agenten-Architekturen nach ISO/IEC 25010",
        label="tab:mas_evaluation"
    )

    # Ein paar booktabs-Anpassungen für wissenschaftliche LaTeX-Dokumente
    latex_str = latex_str.replace("\\begin{tabular}", "\\centering\n\\begin{tabular}")
    # wrap with table environment if not already fully formatted by pandas options
    # Pandas .to_latex(..., table_env='table') macht das automatisch ab neueren Versionen, 
    # wir sichern es hier sauber ab:
    
    full_latex = f"""% Benötigt in deiner Präambel: \\usepackage{{booktabs}}
\\begin{{table*}}[htbp]
  \\centering
  \\caption{{Empirischer Vergleich der MAS-Architekturen auf Basis des Test-Datasets}}
  \\label{{tab:mas_evaluation}}
  \\begin{{tabular}}{{l c c c c c c}}
    \\toprule
    \\textbf{{Architecture}} & \\textbf{{Runs}} & \\textbf{{Success (\\% )}} & \\textbf{{Ø Iter.}} & \\textbf{{Ø Tokens}} & \\textbf{{Ø Cost (\\$)}} & \\textbf{{Ø Time (s)}} \\\\
    \\midrule
"""

    for _, row in summary_df.iterrows():
        arch = row["architecture"].capitalize()
        runs = int(row["Total_Runs"])
        success = row["Success_Rate_Pct"]
        iters = round(row["Avg_Iterations"], 1)
        tokens = int(row["Avg_Total_Tokens"])
        cost = f"{row['Avg_Cost_USD']:.4f}"
        duration = f"{row['Avg_Duration_Sec']:.2f}"
        
        full_latex += f"    {arch} & {runs} & {success:.1f}\\% & {iters} & {tokens:,} & \\${cost} & {duration} \\\\\n"

    full_latex += """    \\bottomrule
  \\end\\textbf{{tabular}}
\\end\\table*"""

    # Korrigiere kleinen Tabellen-Befehlsfehler im String oben
    full_latex = full_latex.replace("\\end\\textbf{tabular}", "\\end{tabular}")

    # In Datei schreiben
    with open(LATEX_OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(full_latex)

    print(f"📄 LaTeX-Tabelle erfolgreich generiert und gespeichert in: '{LATEX_OUTPUT_FILE}'\n")
    print("--- LaTeX Vorschau ---")
    print(full_latex)
    print("----------------------\n")

if __name__ == "__main__":
    evaluate_benchmarks()