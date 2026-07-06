# -*- coding: utf-8 -*-
"""bench.py — mide el puntaje real /10 (evaluator oficial) y el tiempo por caso
para varias configuraciones de few-shot, cargando el modelo UNA sola vez.

No modifica los archivos oficiales; solo los importa.
"""
import json, time, sys
from llm_engine import qwen                      # carga el modelo al importar
from evaluator import calcular_score_plan
import student_agent
from student_agent import AssemblyAgent

N = int(sys.argv[1]) if len(sys.argv) > 1 else 40

# (etiqueta, retrieve, shots)
CONFIGS = [
    ("retr  +16", True,  16),
    ("retr  +20", True,  20),
    ("retr  +24", True,  24),
    ("retr  +32", True,  32),
]

casos = json.load(open("Examples.json", encoding="utf-8"))[:N]
agente = AssemblyAgent()

rows = []
for label, retr, shots in CONFIGS:
    student_agent.EXTRA_SHOTS = shots
    student_agent.RETRIEVE = retr
    total = 0.0
    t0 = time.perf_counter()
    for c in casos:
        plan = agente.solve(c["scenario_context"], qwen)
        total += calcular_score_plan(plan, c["target_action_sequence"])
    dt = time.perf_counter() - t0
    avg = total / len(casos)
    rows.append((label, avg, dt / len(casos)))
    print("[%s] score %.2f/10 | %.1fs/caso (proy 50: %.0fs)"
          % (label, avg, dt / len(casos), dt / len(casos) * 50), flush=True)

print("\n==== RESUMEN (N=%d) ====" % N)
print("%-10s %10s %12s %12s" % ("config", "score/10", "s/caso", "proy 50 (s)"))
for label, avg, spc in rows:
    print("%-10s %10.2f %12.1f %12.0f" % (label, avg, spc, spc * 50))
