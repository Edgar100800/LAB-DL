# -*- coding: utf-8 -*-
"""
student_agent.py — AssemblyAgent para el andamiaje oficial de LAB6.

Estrategia (determinista, solo Qwen3-8B via el qwen() provisto):
  - El scenario_context ya es un prompt 1-shot; se le INYECTAN few-shot extra del
    mismo dominio (leidos de Examples.json) para reforzar formato y prefijo.
  - Se llama al motor con temperature=0.0, do_sample=False, enable_thinking=False.
  - La respuesta se normaliza a acciones canonicas "(verbo args)".

Metrica (evaluator.py): +2 si la longitud coincide, +3*(prefijo correcto/L_gold),
+5 si es exacto. Por eso importa el formato fiel y el ORDEN desde el inicio.
"""

import os
import re
import json

# Cuantas demostraciones (por SIMILITUD) inyectar. Optimo medido: 16 (score ~3.5/10).
# Mas de ~20 satura el prompt y el score colapsa. Baja este valor si tu GPU va lenta.
EXTRA_SHOTS    = int(os.environ.get("LAB6_SHOTS", "16"))
MAX_NEW_TOKENS = int(os.environ.get("LAB6_MAXTOK", "160"))

# --------------------------------------------------------------------------- #
# Normalizador  (validado: 3860/3860 lineas de Examples.json)
# --------------------------------------------------------------------------- #
KNOWN_VERBS = {"attack", "succumb", "overcome", "feast",
               "engage_payload", "release_payload", "mount_node", "unmount_node"}

_PATTERNS = [
    (re.compile(r"^attack\s+object\s+(\w+)\b", re.I), "attack"),
    (re.compile(r"^succumb\s+object\s+(\w+)\b", re.I), "succumb"),
    (re.compile(r"^overcome\s+object\s+(\w+)\s+from\s+object\s+(\w+)\b", re.I), "overcome"),
    (re.compile(r"^feast\s+object\s+(\w+)\s+from\s+object\s+(\w+)\b", re.I), "feast"),
    (re.compile(r"^pick up the (\w+) block", re.I), "engage_payload"),
    (re.compile(r"^put down the (\w+) block", re.I), "release_payload"),
    (re.compile(r"^mount_node the (\w+) block on top of the (\w+) block", re.I), "mount_node"),
    (re.compile(r"^unmount_node the (\w+) block from on top of the (\w+) block", re.I), "unmount_node"),
    (re.compile(r"^stack the (\w+) block on top of the (\w+) block", re.I), "mount_node"),
    (re.compile(r"^unstack the (\w+) block from on top of the (\w+) block", re.I), "unmount_node"),
]
_CANON = re.compile(r"^\(?\s*(\w+)\s+(\w+)(?:\s+(\w+))?\s*\)?$", re.I)


def norm_line(line):
    line = line.strip()
    if not line:
        return None
    for rx, verb in _PATTERNS:
        m = rx.match(line)
        if m:
            return "(%s %s)" % (verb, " ".join(a.lower() for a in m.groups() if a))
    m = _CANON.match(line)
    if m:
        g = [x for x in m.groups() if x]
        if g[0].lower() in KNOWN_VERBS:
            return "(%s %s)" % (g[0].lower(), " ".join(x.lower() for x in g[1:]))
    return None


def normalize(text):
    seq, seen = [], set()
    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        low = ln.lower()
        if "[plan end]" in low or "[statement]" in low or "[plan]" in low:
            break
        a = norm_line(ln)
        if a is None:
            continue
        if a in seen:
            break
        seen.add(a)
        seq.append(a)
    return seq


# --------------------------------------------------------------------------- #
# Few-shot: denormalizar el gold a texto e inyectar demos del mismo dominio
# --------------------------------------------------------------------------- #
_DENORM = {"attack": "attack object %s", "succumb": "succumb object %s",
           "overcome": "overcome object %s from object %s",
           "feast": "feast object %s from object %s",
           "engage_payload": "pick up the %s block", "release_payload": "put down the %s block",
           "mount_node": "mount_node the %s block on top of the %s block",
           "unmount_node": "unmount_node the %s block from on top of the %s block"}


def denormalize(a):
    p = a.strip("()").split()
    return _DENORM[p[0]] % tuple(p[1:])


def is_blocks(ctx):
    return "block" in ctx.lower()


# Seleccion de few-shot: 1 = por similitud (retrieval), 0 = los primeros N del dominio.
RETRIEVE = os.environ.get("LAB6_RETRIEVE", "1") not in ("0", "", "false", "False")

_WORD = re.compile(r"[a-z_]+")


def _open_stmt(ctx):
    """Texto del ultimo [STATEMENT] (condiciones iniciales + meta)."""
    return ctx[ctx.rfind("[STATEMENT]"):]


def _feats(stmt):
    """Bolsa de tokens de contenido del statement (ignora palabras vacias comunes)."""
    stop = {"the", "is", "on", "of", "that", "and", "have", "to", "i", "a", "as",
            "object", "block", "top", "conditions", "initial", "my", "goal", "plan",
            "statement", "following", "are", "with", "in", "it"}
    return set(t for t in _WORD.findall(stmt.lower()) if t not in stop)


def _pick_examples(ctx, pool, n_shots):
    """Elige n_shots ejemplos del MISMO dominio: por similitud (Jaccard) o los primeros."""
    dom = is_blocks(ctx)
    same = [e for e in pool if is_blocks(e["scenario_context"]) == dom]
    q_stmt = _open_stmt(ctx)
    # excluir el propio caso (mismo statement) para no filtrar la respuesta
    same = [e for e in same if _open_stmt(e["scenario_context"]).strip() != q_stmt.strip()]
    if not RETRIEVE:
        return same[:n_shots]
    qf = _feats(q_stmt)
    scored = []
    for idx, e in enumerate(same):
        ef = _feats(_open_stmt(e["scenario_context"]))
        inter = len(qf & ef)
        union = len(qf | ef) or 1
        scored.append((inter / union, idx, e))   # idx desempata de forma estable/determinista
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [e for _, _, e in scored[:n_shots]]


def build_prompt(ctx, pool, n_shots):
    if n_shots <= 0 or not pool:
        return ctx
    shots = []
    for e in _pick_examples(ctx, pool, n_shots):
        stmt = e["scenario_context"][e["scenario_context"].rfind("[STATEMENT]"):]
        plan = "\n".join(denormalize(x) for x in e["target_action_sequence"])
        shots.append("%s\n%s\n[PLAN END]\n" % (stmt, plan))
    head, _, tail = ctx.rpartition("[STATEMENT]")
    return head + "".join(shots) + "[STATEMENT]" + tail


# --------------------------------------------------------------------------- #
# Agente
# --------------------------------------------------------------------------- #
class AssemblyAgent:
    def __init__(self):
        # System sobrio: pedir SOLO las lineas del plan, sin explicaciones.
        self.system_prompt = ("Eres un planificador determinista. Completa el plan del ultimo "
                              "[STATEMENT] imitando exactamente el formato de los ejemplos: una "
                              "accion por linea, sin explicaciones, y termina con [PLAN END].")
        self.pool = []
        try:
            with open("Examples.json", "r", encoding="utf-8") as f:
                self.pool = json.load(f)
        except Exception:
            self.pool = []   # sin few-shot si no esta disponible

    def solve(self, scenario_context: str, llm_engine_func) -> list:
        prompt = build_prompt(scenario_context, self.pool, EXTRA_SHOTS)
        respuesta = llm_engine_func(
            prompt=prompt,
            system=self.system_prompt,
            temperature=0.0,
            do_sample=False,
            max_new_tokens=MAX_NEW_TOKENS,
            enable_thinking=False,
        )
        return normalize(respuesta)
