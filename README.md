# LAB-DL — Planificación con Qwen3-8B (PlanBench)

Solución determinista para el reto de planificación lógica multi-paso del LAB6, usando
**únicamente Qwen/Qwen3-8B** (4-bit, `temperature=0.0`, sin *thinking*) sobre el **andamiaje
oficial** del laboratorio.

La idea: cada `scenario_context` es un prompt few-shot que el modelo **completa**; se le
inyectan los ejemplos **más similares** del dataset (retrieval) y la respuesta se **normaliza**
al formato canónico `(verbo args)`. Toda la lógica frágil se hace en Python determinista.

## Estructura

| Archivo | Descripción |
|---|---|
| `student_agent.py` | **Nuestra implementación**: `AssemblyAgent.solve()` con retrieval few-shot + normalizador. Único archivo del alumno. |
| `llm_engine.py`, `submit.py`, `evaluator.py`, `dev_test.py` | Andamiaje **oficial** (sin modificar). |
| `bench.py` | Utilidad de desarrollo: mide puntaje /10 y tiempo por caso para varias configs. |
| `Colab_LAB6_oficial.ipynb` | Notebook autocontenido para Colab. |
| `Task.json` | 50 escenarios de evaluación. |
| `Examples.json` | 574 ejemplos resueltos (few-shot + `dev_test.py`). |
| `submission.json` | **Mejor entrega** (retrieval+16). Formato: `assembly_task_id`, `complexity_level`, `target_action_sequence`. |

## Uso

### Opción A — Colab
Sube `Colab_LAB6_oficial.ipynb`, activa GPU (`Entorno de ejecución → Cambiar tipo → GPU`),
ejecuta todas las celdas y sube `Task.json`/`Examples.json` cuando se pidan.

### Opción B — línea de comandos (GPU)
```bash
pip install -r requirements.txt
python dev_test.py     # puntaje local /10 sobre Examples.json
python submit.py       # genera submission.json sobre Task.json
```

## Configuración (variables de entorno)

| Variable | Default | Efecto |
|---|---|---|
| `LAB6_SHOTS` | `16` | Nº de ejemplos few-shot **más similares** a inyectar. Óptimo ≈16; **>20 satura y el score colapsa**; baja a 12/8 si la GPU es lenta (T4). |
| `LAB6_RETRIEVE` | `1` | `1` = few-shot por similitud (recomendado); `0` = primeros N del dominio. |
| `LAB6_MAXTOK` | `160` | Tokens máximos por generación. |

```bash
LAB6_SHOTS=12 python submit.py
```

## Métrica (`evaluator.py`, /10 por tarea)

`+2` si la longitud coincide · `+3 × (prefijo correcto / L_gold)` · `+5` si es exacto.

## Resultados (GPU A100, evaluador oficial, sin *leakage*)

| few-shot | puntaje /10 | tiempo 50 casos |
|---|---|---|
| primeros 8 | 2.04 | ~93 s |
| retrieval 12 | 3.09 | ~105 s |
| **retrieval 16** | **3.53** | ~111 s |
| retrieval 20 | 3.56 | ~113 s |
| retrieval 24+ | colapsa (~2.2) | — |

Con Qwen3-8B puro, **~3.5/10 es un techo realista** (10/10 exigiría resolver todos los
problemas de forma óptima y exacta, fuera del alcance de un modelo 8B en PlanBench).

## Determinismo / auditoría

Inferencia **greedy** (`do_sample=False`, `temperature=0.0`), sin *thinking*, vía la `qwen()`
oficial → reproducible. El retrieval solo elige **qué** ejemplos mostrar (ingeniería de prompt,
permitida). Para bit-determinismo estricto: `export CUBLAS_WORKSPACE_CONFIG=:4096:8`.
Solo **Qwen/Qwen3-8B** en 4-bit nf4, sin fine-tuning.
