import math
import re
from fractions import Fraction
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# CONFIGURACIÓN INICIAL
# =============================================================================

st.set_page_config(page_title="Calculadora de Probabilidad · UTP", layout="wide")

# Datos de ejemplo
SAMPLES = {
    "Calificaciones": "3.2 4.1 3.8 2.9 4.5 3.6 3.9 4.0 2.5 3.3 4.7 3.1 3.7 4.2 3.5 2.8 4.4 3.9 3.0 3.6 4.8 3.4 3.8 2.7 4.1 3.2 3.9 4.6 3.5 3.3 1.2 4.0 3.7 3.1 4.3 3.6 2.9 3.8 4.9 3.4",
    "Edades": "18 19 20 20 21 21 21 22 22 22 22 23 23 23 24 24 25 25 25 26 26 27 27 28 29 30 31 33 35 38 41 45 19 20 22 21",
    "Ingresos": "1300 1450 1600 1160 2100 1800 1750 1500 2500 1400 1650 1900 3200 1550 1700 2000 1350 1850 2200 1600 7800 1480 1720 2400 1950 1580 2800 1680 1520 9500",
    "Lenguajes (cualitativa)": "Python Java Python JavaScript C++ Python Java JavaScript Python Go Python Java C++ JavaScript Python Rust Java Python JavaScript Python Go Java Python C++ JavaScript",
}

MISSING = {"", "na", "n/a", "null", "nan", "-", "?"}

# =============================================================================
# MÓDULO 1 · LÓGICA ESTADÍSTICA
# =============================================================================

def parse_tokens(tokens):
    tokens = [str(t).strip() for t in tokens if str(t).strip()]
    nums, texts, invalid = [], [], 0
    for t in tokens:
        if t.lower() in MISSING:
            invalid += 1
            continue
        try:
            v = float(t)
            if math.isfinite(v): nums.append(v)
            else: texts.append(t)
        except ValueError: texts.append(t)
    if len(texts) > len(nums):
        return {"kind": "cualitativa", "values": [], "cats": texts, "invalid": invalid + len(nums), "total": len(tokens)}
    kind = "discreta" if all(float(n).is_integer() for n in nums) else "continua"
    return {"kind": kind, "values": nums, "cats": [], "invalid": invalid + len(texts), "total": len(tokens)}

def parse_text(text):
    return parse_tokens(re.split(r"[,;\t\s]+", text))

def quantile(s, p):
    n = len(s); pos = p * (n + 1)
    if pos <= 1: return s[0]
    if pos >= n: return s[-1]
    lo = int(math.floor(pos)); f = pos - lo
    return s[lo - 1] + f * (s[lo] - s[lo - 1])

def compute(values, stats_type="Poblacional"):
    s = sorted(values); N = len(s)
    mean = sum(s) / N
    median = s[(N - 1) // 2] if N % 2 else (s[N // 2 - 1] + s[N // 2]) / 2
    counts = pd.Series(s).value_counts().sort_index()
    maxc = counts.max(); modes = list(counts[counts == maxc].index)
    if maxc == 1 or len(modes) == len(counts): modes, mtype = [], "Amodal"
    else: mtype = {1: "Unimodal", 2: "Bimodal"}.get(len(modes), "Multimodal")
    q1, q2, q3 = quantile(s, .25), quantile(s, .5), quantile(s, .75)
    iqr = q3 - q1
    divisor = N if stats_type == "Poblacional" else (N - 1)
    def mom(p): return sum((x - mean) ** p for x in s) / divisor
    m2, m3, m4 = mom(2), mom(3), mom(4)
    sd = math.sqrt(m2)
    cv = sd / abs(mean) * 100 if mean else float("nan")
    g1 = m3 / sd**3 if sd else 0
    g2 = m4 / sd**4 - 3 if sd else 0
    lf, uf = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out = [v for v in s if v < lf or v > uf]
    rango = s[-1] - s[0]
    k = max(1, math.ceil(1 + 3.322 * math.log10(N)))
    discrete = all(float(v).is_integer() for v in s)
    if discrete:
        w = max(1, math.ceil(rango / k)); k = math.ceil((rango + 1) / w)
    else: w = rango / k if rango else 1
    rows, F = [], 0
    for i in range(k):
        li = s[0] + i * w
        if discrete:
            ls = li + w; fi = sum(1 for v in s if li <= v < ls); xi = (li + ls - 1) / 2
        else:
            ls = s[-1] + (0 if rango else 1) if i == k - 1 else s[0] + (i + 1) * w
            fi = sum(1 for v in s if v >= li and (v <= ls if i == k - 1 else v < ls)); xi = (li + ls) / 2
        F += fi
        rows.append({"Límite Inferior (Li)": li, "Límite Superior (Ls)": ls, "Marca de Clase (xi)": xi, "Frecuencia Absoluta (fi)": fi, "Frecuencia Relativa (hi)": fi / N, "Frecuencia Acumulada (Fi)": F, "Frecuencia Relativa Acumulada (Hi)": F / N})
    return dict(N=N, s=s, sum=sum(s), mean=mean, median=median, modes=modes, mtype=mtype, min=s[0], max=s[-1], range=rango, q1=q1, q2=q2, q3=q3, iqr=iqr, var=m2, sd=sd, cv=cv, g1=g1, g2=g2, m1=mom(1), m2=m2, m3=m3, m4=m4, lf=lf, uf=uf, out=out, k=k, w=w, classes=pd.DataFrame(rows), counts=counts, stats_type=stats_type)

def fmt(x, d=4):
    if x is None or not math.isfinite(x): return "—"
    return f"{round(x, d):,.{d}f}".rstrip("0").rstrip(".") if d else f"{x:,.0f}"

def skew_label(g):
    if abs(g) < .1: return "Simétrica", "Media, mediana y moda tienden a coincidir."
    return ("Asimetría positiva", "Cola alargada hacia la derecha.") if g > 0 else ("Asimetría negativa", "Cola alargada hacia la izquierda.")

def kurt_label(g):
    if abs(g) < .1: return "Mesocúrtica", "Apuntamiento similar a la normal."
    return ("Leptocúrtica", "Más apuntada que la normal, colas pesadas.") if g > 0 else ("Platicúrtica", "Más achatada que la normal.")

def cv_label(cv):
    if not math.isfinite(cv): return "indeterminada"
    return "baja" if cv < 10 else "moderada" if cv < 25 else "alta" if cv < 40 else "muy alta"

def interpretation(r):
    sk, ku = skew_label(r["g1"]), kurt_label(r["g2"])
    tipo = r.get("stats_type", "Poblacional").lower()
    simbolo_media = "μ" if tipo == "poblacional" else "x̄"
    simbolo_sd = "σ" if tipo == "poblacional" else "s"
    moda = "no existe un valor que se repita más que otros (amodal)" if r["mtype"] == "Amodal" else f"la distribución es {r['mtype'].lower()} con moda {', '.join(fmt(m, 2) for m in r['modes'])}"
    return [f"Se analizó una {r.get('stats_type', 'población').lower()} de N = {r['N']} datos, entre {fmt(r['min'], 2)} y {fmt(r['max'], 2)} (amplitud/rango {fmt(r['range'], 2)}).", f"El promedio {tipo} es {simbolo_media} = {fmt(r['mean'], 2)} y la mediana es {fmt(r['median'], 2)}; {moda}.", f"Variabilidad {cv_label(r['cv'])}: Coeficiente de Variación = {fmt(r['cv'], 2)}% y {simbolo_sd} = {fmt(r['sd'], 2)}.", f"El 50% central está entre Q₁ = {fmt(r['q1'], 2)} y Q₃ = {fmt(r['q3'], 2)} (Rango Intercuartílico = {fmt(r['iqr'], 2)}).", (f"Se detectaron {len(r['out'])} valor(es) atípico(s) fuera de [{fmt(r['lf'], 2)}, {fmt(r['uf'], 2)}]: {', '.join(fmt(v, 2) for v in r['out'][:10])}." if r["out"] else "No se detectaron valores atípicos (criterio de Tukey 1.5 × Rango Intercuartílico)."), f"Forma: {sk[0].lower()} (g₁ = {fmt(r['g1'], 3)}) y {ku[0].lower()} (g₂ = {fmt(r['g2'], 3)}). {sk[1]}"]

# =============================================================================
# MÓDULO 1 · GRÁFICOS
# =============================================================================

def histogram(r):
    c = r["classes"]
    fig = go.Figure(go.Bar(x=c["Marca de Clase (xi)"], y=c["Frecuencia Absoluta (fi)"], width=r["w"] * .98, name="Frecuencia Absoluta (fi)", marker_color="#1f4e79"))
    fig.add_trace(go.Scatter(x=c["Marca de Clase (xi)"], y=c["Frecuencia Absoluta (fi)"], mode="lines+markers", name="Polígono", line_color="#e07a1f"))
    fig.update_layout(title="Histograma y polígono de frecuencias", height=380, margin=dict(t=40, b=20))
    return fig

def ogive(r):
    c = r["classes"]
    fig = go.Figure(go.Scatter(x=[c["Límite Inferior (Li)"].iloc[0]] + list(c["Límite Superior (Ls)"]), y=[0] + list(c["Frecuencia Acumulada (Fi)"]), mode="lines+markers", line_color="#2a9d8f"))
    fig.update_layout(title="Ojiva (Frecuencia Acumulada)", height=380, margin=dict(t=40, b=20))
    return fig

def boxplot(r):
    fig = go.Figure(go.Box(x=r["s"], boxpoints="outliers", name="", marker_color="#1f4e79"))
    fig.update_layout(title="Diagrama de caja y bigotes", height=300, margin=dict(t=40, b=20))
    return fig

def density(r):
    s = np.array(r["s"]); N = len(s)
    h = 1.06 * (r["sd"] or 1) * N ** -0.2
    xs = np.linspace(s.min() - 2*h, s.max() + 2*h, 200)
    ys = np.exp(-0.5 * ((xs[:, None] - s) / h) ** 2).sum(1) / (N * h * math.sqrt(2*math.pi))
    fig = go.Figure(go.Scatter(x=xs, y=ys, fill="tozeroy", name="Densidad", line_color="#1f4e79"))
    for v, n, col in [(r["mean"], "Media", "#e63946"), (r["median"], "Mediana", "#2a9d8f")]:
        fig.add_vline(x=v, line_dash="dash", line_color=col, annotation_text=n)
    fig.update_layout(title="Curva de densidad", height=340, margin=dict(t=40, b=20))
    return fig

# =============================================================================
# MÓDULO 2 · TEORÍA DE CONJUNTOS Y PROBABILIDAD
# =============================================================================

MODULO_1 = "📊 Estadística descriptiva"
MODULO_2 = "🎲 Conjuntos y probabilidad"
MODULO_3 = "🚚 Modelo de Transporte"
MODULO_4 = "🧮 Calculadora de Probabilidad"

PASOS_CONJ = ["1. Espacio muestral", "2. Eventos", "3. Operaciones", "4. Evaluador de expresiones", "5. Cardinalidad y probabilidad", "6. Diagramas de Venn", "7. Experimentos y precedencia"]
PASOS_TRANSPORTE = ["1. Datos y Matriz", "2. Formulación PL", "3. Algoritmos", "4. Comparación y Resultados"]
PASOS_PROBABILIDAD = ["1. Permutaciones y Arreglos", "2. Combinaciones", "3. Probabilidad Condicional"]

EXPERIMENTS = {
    "🎲 Lanzamiento de un dado": dict(S=["1", "2", "3", "4", "5", "6"], events={"A": ["2", "4", "6"], "B": ["4", "5", "6"], "C": ["2", "3", "5"]}, hint="A: pares · B: mayores que 3 · C: primos"),
    "🪙 Lanzamiento de dos monedas": dict(S=["CC", "CS", "SC", "SS"], events={"A": ["CC", "CS", "SC"], "B": ["CC", "SS"], "C": ["CC", "CS"]}, hint="A: al menos una cara · B: resultados iguales · C: primera cara"),
    "🔴 Extracción de una bola": dict(S=["R1", "R2", "R3", "R4", "Az1", "Az2", "Az3", "V1", "V2", "V3"], events={"A": ["R1", "R2", "R3", "R4"], "B": ["R1", "R2", "Az1", "Az2", "V1", "V2"], "C": ["Az1", "Az3", "V1", "V3"]}, hint="Urna de 10 bolas · A: rojas · B: número 1 o 2 · C: no rojas e impares"),
}

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
RESERVED = {"U"}

def init_conj():
    ss = st.session_state
    ss.setdefault("conj_S_name", "S"); ss.setdefault("conj_S", []); ss.setdefault("conj_events", {})
    ss.setdefault("conj_ver", 0); ss.setdefault("conj_expr", "")

def K(name): return f"{name}__{st.session_state.conj_ver}"
def bump(): st.session_state.conj_ver += 1
def flash(level, msg): st.session_state.setdefault("conj_flash", []).append((level, msg))
def show_flash():
    for level, msg in st.session_state.pop("conj_flash", []): getattr(st, level)(msg)
def split_elements(text): return [t for t in re.split(r"[,;\s]+", text.strip()) if t]

def valid_name(name, taken=()):
    if not name: return "El nombre no puede estar vacío."
    if not NAME_RE.match(name): return "Usa solo letras, números o guion bajo, empezando por una letra."
    if name in RESERVED: return "'U' está reservada como símbolo de unión."
    if name in taken: return f"El nombre '{name}' ya está en uso."
    return None

def ordered(subset, S): return [x for x in S if x in subset]
def fmt_set(elems): return "{" + ", ".join(elems) + "}" if len(elems) else "∅"

def add_elements(items):
    S = st.session_state.conj_S; added, dups = [], []
    for it in items:
        if it in S: dups.append(it)
        else: S.append(it); added.append(it)
    return added, list(dict.fromkeys(dups))

def need_space():
    if not st.session_state.conj_S: st.warning("Primero define el espacio muestral en el paso 1."); return True
    return False

def need_events(k=1):
    if len(st.session_state.conj_events) < k: st.warning(f"Necesitas al menos {k} evento(s). Créalos en el paso 2."); return True
    return False

def next_event_name(events, s_name):
    for ch in "ABCDEFGHIJKLMNOPQRTVWXYZ":
        if ch not in events and ch != s_name: return ch
    i = 1
    while f"E{i}" in events: i += 1
    return f"E{i}"

def load_experiment(exp):
    ss = st.session_state; ss.conj_S_name = "S"; ss.conj_S = list(exp["S"])
    ss.conj_events = {k: list(v) for k, v in exp["events"].items()}; ss.conj_expr = ""
    bump(); flash("success", f"Experimento cargado: n(S) = {len(exp['S'])} y eventos {', '.join(exp['events'])}."); st.rerun()

class ExprError(Exception): pass

OP_SYMBOL = {"UNION": "∪", "INTER": "∩", "DIFF": "−", "SYM": "Δ"}

def tokenize(text):
    toks, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace(): i += 1; continue
        if ch == "(": toks.append(("LP", ch, i))
        elif ch == ")": toks.append(("RP", ch, i))
        elif ch in "∪|": toks.append(("UNION", ch, i))
        elif ch in "∩&": toks.append(("INTER", ch, i))
        elif ch in "−-–\\": toks.append(("DIFF", ch, i))
        elif ch in "Δ△⊕": toks.append(("SYM", ch, i))
        elif ch in "ᶜ'’": toks.append(("COMP", ch, i))
        elif ch in "∅Ø": toks.append(("EMPTY", ch, i))
        elif ch == "^":
            if text[i + 1:i + 2] == "c": toks.append(("COMP", "^c", i)); i += 1
            else: raise ExprError(f"Símbolo '^' en la posición {i + 1}: solo se admite '^c' para el complemento.")
        elif ch.isascii() and ch.isalpha():
            j = i
            while j < n and text[j].isascii() and (text[j].isalnum() or text[j] == "_"): j += 1
            word = text[i:j]; toks.append(("UNION", "U", i) if word == "U" else ("NAME", word, i)); i = j; continue
        elif ch.isdigit(): raise ExprError(f"Nombre inválido en la posición {i + 1}: los nombres de conjuntos deben empezar con una letra.")
        else: raise ExprError(f"Símbolo no permitido '{ch}' en la posición {i + 1}.")
        i += 1
    return toks

def check_parens(toks):
    stack = []
    for t in toks:
        if t[0] == "LP": stack.append(t)
        elif t[0] == "RP":
            if not stack: raise ExprError(f"Paréntesis ')' sin su '(' correspondiente (posición {t[2] + 1}).")
            stack.pop()
    if stack: raise ExprError(f"Paréntesis sin cerrar: el '(' de la posición {stack[-1][2] + 1} no tiene su ')'.")

class Parser:
    def __init__(self, toks): self.t, self.i = toks, 0
    def peek(self): return self.t[self.i] if self.i < len(self.t) else None
    def parse(self):
        if not self.t: raise ExprError("La expresión está vacía.")
        node = self.expr(); tok = self.peek()
        if tok is not None: raise ExprError(f"Falta un operador antes de '{tok[1]}' (posición {tok[2] + 1}).")
        return node
    def expr(self):
        left = self.term()
        while self.peek() is not None and self.peek()[0] in ("UNION", "SYM"):
            op = self.peek()[0]; self.i += 1; left = ("bin", op, left, self.term())
        return left
    def term(self):
        left = self.factor()
        while self.peek() is not None and self.peek()[0] in ("INTER", "DIFF"):
            op = self.peek()[0]; self.i += 1; left = ("bin", op, left, self.factor())
        return left
    def factor(self):
        node = self.primary()
        while self.peek() is not None and self.peek()[0] == "COMP":
            self.i += 1; node = ("not", node)
        return node
    def primary(self):
        tok = self.peek(); prev = self.t[self.i - 1] if self.i > 0 else None
        if tok is None:
            if prev is not None and prev[0] in OP_SYMBOL: raise ExprError(f"Expresión incompleta: falta un operando después de '{prev[1]}'.")
            raise ExprError("Expresión incompleta.")
        kind = tok[0]
        if kind == "NAME": self.i += 1; return ("set", tok[1])
        if kind == "EMPTY": self.i += 1; return ("empty",)
        if kind == "LP":
            self.i += 1; nxt = self.peek()
            if nxt is not None and nxt[0] == "RP": raise ExprError(f"Paréntesis vacíos en la posición {tok[2] + 1}.")
            node = self.expr(); closing = self.peek()
            if closing is None: raise ExprError(f"Paréntesis sin cerrar: el '(' de la posición {tok[2] + 1} no tiene su ')'.")
            if closing[0] != "RP": raise ExprError(f"Falta un operador antes de '{closing[1]}' (posición {closing[2] + 1}).")
            self.i += 1; return node
        if kind == "RP": raise ExprError(f"Falta un operando antes de ')' (posición {tok[2] + 1}).")
        if kind in OP_SYMBOL:
            if prev is None: raise ExprError(f"La expresión no puede comenzar con el operador '{tok[1]}'.")
            if prev[0] == "LP": raise ExprError(f"Falta un operando entre '(' y '{tok[1]}' (posición {tok[2] + 1}).")
            raise ExprError(f"Dos operadores seguidos: '{prev[1]}' y '{tok[1]}' (posición {tok[2] + 1}).")
        raise ExprError(f"El complemento '{tok[1]}' (posición {tok[2] + 1}) debe ir justo después de un conjunto o paréntesis.")

def collect_names(node):
    k = node[0]
    if k == "set": return [node[1]]
    if k == "empty": return []
    if k == "not": return collect_names(node[1])
    return collect_names(node[2]) + collect_names(node[3])

def ast_str(node, top=True):
    k = node[0]
    if k == "set": return node[1]
    if k == "empty": return "∅"
    if k == "not": return ast_str(node[1], False) + "ᶜ"
    s = f"{ast_str(node[2], False)} {OP_SYMBOL[node[1]]} {ast_str(node[3], False)}"
    return s if top else f"({s})"

def eval_ast(node, env, universe, trace=None):
    k = node[0]
    if k == "set": return env[node[1]]
    if k == "empty": return frozenset()
    if k == "not": res = universe - eval_ast(node[1], env, universe, trace)
    else:
        a = eval_ast(node[2], env, universe, trace); b = eval_ast(node[3], env, universe, trace)
        op = node[1]; res = a | b if op == "UNION" else a & b if op == "INTER" else a - b if op == "DIFF" else a ^ b
    if trace is not None: trace.append((ast_str(node), res))
    return res

def parse_expression(text):
    toks = tokenize(text); check_parens(toks); return Parser(toks).parse()

def evaluate_expression(text, S_list, S_name, events):
    tree = parse_expression(text)
    if not S_list: raise ExprError("El espacio muestral está vacío. Defínelo en el paso 1.")
    names = list(dict.fromkeys(collect_names(tree)))
    universe = frozenset(S_list); env = {n: frozenset(v) for n, v in events.items()}; env[S_name] = universe
    missing = [n for n in names if n not in env]
    if missing:
        hint = " Si querías unir conjuntos, sepáralos con espacios (A U B) o usa '∪'." if any(len(m) > 1 and "U" in m for m in missing) else ""
        defined = ", ".join(list(events) + [S_name]) or "ninguno"
        raise ExprError(f"Conjunto(s) no definido(s): {', '.join(missing)}. Conjuntos definidos: {defined}.{hint}")
    trace = []; result = eval_ast(tree, env, universe, trace)
    return dict(tree=tree, names=names, result=result, trace=trace, text=ast_str(tree))

def prob_text(n, nS):
    if nS == 0: return "—"
    return f"{n}/{nS} = {n / nS:.4f} ({n / nS * 100:.2f} %)"

def fshow(fr): return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator} ≈ {float(fr):.4f}"

def formula_rows(S, ev, sn, a, b, c=None):
    U = set(S); nS = len(U); A, B = set(ev[a]), set(ev[b])
    nA, nB, nAB = len(A), len(B), len(A & B); pA, pB, pAB = Fraction(nA, nS), Fraction(nB, nS), Fraction(nAB, nS)
    card, prob = [], []
    def add(rows, prop, formula, subs, by_formula, direct):
        rows.append({"Propiedad": prop, "Fórmula": formula, "Sustitución": subs, "Por fórmula": by_formula if isinstance(by_formula, int) else fshow(by_formula), "Directo (con los conjuntos)": direct if isinstance(direct, int) else fshow(direct), "¿Coincide?": "✅" if by_formula == direct else "❌"})
    add(card, "Cardinalidad", f"n({a}) = |{a}|", f"|{a}| = {nA}", nA, len(A))
    add(card, "Complemento", f"n({a}ᶜ) = n({sn}) − n({a})", f"{nS} − {nA}", nS - nA, len(U - A))
    add(card, "Unión", f"n({a}∪{b}) = n({a}) + n({b}) − n({a}∩{b})", f"{nA} + {nB} − {nAB}", nA + nB - nAB, len(A | B))
    add(card, "Diferencia", f"n({a}−{b}) = n({a}) − n({a}∩{b})", f"{nA} − {nAB}", nA - nAB, len(A - B))
    add(card, "Dif. simétrica", f"n({a}Δ{b}) = n({a}) + n({b}) − 2n({a}∩{b})", f"{nA} + {nB} − 2·{nAB}", nA + nB - 2 * nAB, len(A ^ B))
    add(prob, "Probabilidad", f"P({a}) = n({a}) / n({sn})", f"{nA}/{nS}", pA, Fraction(len(A), nS))
    add(prob, "Evento seguro", f"P({sn}) = 1", f"{nS}/{nS}", Fraction(1), Fraction(len(U), nS))
    add(prob, "Evento imposible", "P(∅) = 0", f"0/{nS}", Fraction(0), Fraction(len(set()), nS))
    add(prob, "Complemento", f"P({a}ᶜ) = 1 − P({a})", f"1 − {nA}/{nS}", 1 - pA, Fraction(len(U - A), nS))
    add(prob, "Unión", f"P({a}∪{b}) = P({a}) + P({b}) − P({a}∩{b})", f"{nA}/{nS} + {nB}/{nS} − {nAB}/{nS}", pA + pB - pAB, Fraction(len(A | B), nS))
    add(prob, "Diferencia", f"P({a}−{b}) = P({a}) − P({a}∩{b})", f"{nA}/{nS} − {nAB}/{nS}", pA - pAB, Fraction(len(A - B), nS))
    add(prob, "Dif. simétrica", f"P({a}Δ{b}) = P({a}) + P({b}) − 2P({a}∩{b})", f"{nA}/{nS} + {nB}/{nS} − 2·{nAB}/{nS}", pA + pB - 2 * pAB, Fraction(len(A ^ B), nS))
    if c is not None:
        C = set(ev[c]); nC, nAC, nBC, nABC = len(C), len(A & C), len(B & C), len(A & B & C)
        pC, pAC, pBC, pABC = (Fraction(x, nS) for x in (nC, nAC, nBC, nABC))
        add(card, "Unión de 3", f"n({a}∪{b}∪{c}) = n({a})+n({b})+n({c}) − n({a}∩{b}) − n({a}∩{c}) − n({b}∩{c}) + n({a}∩{b}∩{c})", f"{nA}+{nB}+{nC} − {nAB} − {nAC} − {nBC} + {nABC}", nA + nB + nC - nAB - nAC - nBC + nABC, len(A | B | C))
        add(prob, "Unión de 3", f"P({a}∪{b}∪{c}) = P({a})+P({b})+P({c}) − P({a}∩{b}) − P({a}∩{c}) − P({b}∩{c}) + P({a}∩{b}∩{c})", f"{nA}+{nB}+{nC} − {nAB} − {nAC} − {nBC} + {nABC} (todo sobre {nS})", pA + pB + pC - pAB - pAC - pBC + pABC, Fraction(len(A | B | C), nS))
    return card, prob

VENN = {
    2: dict(centers=[(-0.55, 0.0), (0.55, 0.0)], box=(-2.2, 2.2, -1.5, 1.5), names_pos=[(-1.25, 1.2), (1.25, 1.2)], atoms={1: (-1.2, 0.0), 2: (1.2, 0.0), 3: (0.0, 0.0), 0: (-1.7, -1.15)}),
    3: dict(centers=[(-0.6, 0.35), (0.6, 0.35), (0.0, -0.7)], box=(-2.3, 2.3, -2.05, 1.85), names_pos=[(-1.6, 1.4), (1.6, 1.4), (1.25, -1.6)], atoms={1: (-1.15, 0.6), 2: (1.15, 0.6), 3: (0.0, 0.85), 4: (0.0, -1.3), 5: (-0.65, -0.35), 6: (0.65, -0.35), 7: (0.0, 0.1), 0: (-1.85, -1.65)}),
}
VENN_COLORS = ["#1f4e79", "#2a9d8f", "#e63946"]
RADIUS = 1.0

def atom_groups(names, S, ev):
    groups = {}
    for el in S:
        code = sum(1 << i for i, n in enumerate(names) if el in ev[n])
        groups.setdefault(code, []).append(el)
    return groups

def atoms_for_expression(tree, names, s_name):
    atoms = frozenset(range(2 ** len(names)))
    env = {n: frozenset(a for a in atoms if (a >> i) & 1) for i, n in enumerate(names)}; env[s_name] = atoms
    return eval_ast(tree, env, atoms)

def venn_names_for(tree, s_name, ev, prefer=()):
    used = [n for n in dict.fromkeys(collect_names(tree)) if n != s_name]
    if len(used) > 3: return None, f"La expresión usa {len(used)} eventos; el diagrama de Venn solo admite 2 o 3."
    names = list(used)
    for n in list(prefer) + list(ev):
        if len(names) >= 2: break
        if n not in names and n in ev: names.append(n)
    if len(names) < 2: return None, "Se necesitan al menos 2 eventos definidos para dibujar el diagrama."
    order = list(ev); return sorted(names, key=order.index), None

def venn_figure(names, S, s_name, ev, selected=None, title=""):
    k = len(names); g = VENN[k]
    x0, x1, y0, y1 = g["box"]
    xs = np.linspace(x0, x1, 420); ys = np.linspace(y0, y1, int(420 * (y1 - y0) / (x1 - x0)))
    X, Y = np.meshgrid(xs, ys); code = np.zeros(X.shape, dtype=int)
    for i, (cx, cy) in enumerate(g["centers"]): code += ((X - cx) ** 2 + (Y - cy) ** 2 <= RADIUS ** 2).astype(int) << i
    z = np.isin(code, list(selected)).astype(int) if selected else np.zeros(X.shape, dtype=int)
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=z, zmin=0, zmax=1, showscale=False, hoverinfo="skip", colorscale=[[0, "rgba(150,150,150,0.10)"], [1, "rgba(224,122,31,0.70)"]]))
    shapes = [dict(type="rect", xref="x", yref="y", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="gray", width=1.5))]
    for i, (cx, cy) in enumerate(g["centers"]): shapes.append(dict(type="circle", xref="x", yref="y", x0=cx - RADIUS, y0=cy - RADIUS, x1=cx + RADIUS, y1=cy + RADIUS, line=dict(color=VENN_COLORS[i], width=2.5)))
    groups = atom_groups(names, S, ev); notes = []
    for atom, (px, py) in g["atoms"].items():
        els = groups.get(atom, []); lines = [", ".join(els[j:j + 3]) for j in range(0, min(len(els), 9), 3)]
        text = "<br>".join(lines) + ("…" if len(els) > 9 else "") if els else "∅"
        notes.append(dict(x=px, y=py, text=text, showarrow=False, font=dict(size=13)))
    for i, (px, py) in enumerate(g["names_pos"]): notes.append(dict(x=px, y=py, text=f"<b>{names[i]}</b>", showarrow=False, font=dict(size=18, color=VENN_COLORS[i])))
    notes.append(dict(x=x0 + 0.05, y=y1 - 0.05, xanchor="left", yanchor="top", showarrow=False, text=f"<b>{s_name}</b> (n = {len(S)})", font=dict(size=13)))
    fig.update_layout(shapes=shapes, annotations=notes, title=title, height=470, margin=dict(t=50, b=10, l=10, r=10), xaxis=dict(visible=False, range=[x0, x1], constrain="domain"), yaxis=dict(visible=False, range=[y0, y1], scaleanchor="x", scaleratio=1))
    return fig

def region_table(names, S, ev):
    groups = atom_groups(names, S, ev); rows = []
    for code in range(2 ** len(names)):
        label = " ∩ ".join(n if (code >> i) & 1 else f"{n}ᶜ" for i, n in enumerate(names))
        els = groups.get(code, [])
        rows.append({"Región": label, "Elementos": fmt_set(els), "n": len(els), "Probabilidad": prob_text(len(els), len(S))})
    return pd.DataFrame(rows)

SYMBOLS = [" ∪ ", " ∩ ", "ᶜ", " − ", " Δ ", "(", ")", "∅"]

def add_symbol(sym): st.session_state.conj_expr_w = st.session_state.get("conj_expr_w", "") + sym
def clear_expr(): st.session_state.conj_expr_w = ""

def syntax_help():
    with st.expander("📖 Sintaxis admitida y precedencia de operadores"):
        st.markdown("| Nivel | Operación | Símbolos aceptados | Se aplica |\n|---|---|---|---|\n| 1 (mayor) | Paréntesis | `( )` | primero lo de adentro |\n| 2 | Complemento | `ᶜ`  `^c`  `'` (después del conjunto) | postfijo |\n| 3 | Intersección y diferencia | `∩` `&` · `−` `-` `\\` | izquierda a derecha |\n| 4 (menor) | Unión y diferencia simétrica | `∪` `U` `\\|` · `Δ` `△` `⊕` | izquierda a derecha |\n\nOtros símbolos: `∅` (conjunto vacío) y el nombre del espacio muestral (por ejemplo `S`).\nNombres de conjuntos: letras, números y guion bajo, empezando por letra. `U` está reservada para la unión.\n\n**Ejemplos de precedencia:** `A ∪ B ∩ C` = `A ∪ (B ∩ C)` · `A − B ∩ C` = `(A − B) ∩ C` · `A ∪ B Δ C` = `(A ∪ B) Δ C` · `A ∩ Bᶜ` = `A ∩ (Bᶜ)`.\nAnte la duda, usa paréntesis.")

def step_space():
    ss = st.session_state
    st.subheader("Paso 1 · Espacio muestral")
    st.caption("Espacio muestral finito de resultados elementales distintos y equiprobables. No se permiten duplicados.")
    S, sn = ss.conj_S, ss.conj_S_name
    new_name = st.text_input("Nombre del espacio muestral", value=sn, key=K("s_name"))
    if st.button("Aplicar nombre", key=K("s_name_btn")):
        nm = new_name.strip(); err = None if nm == sn else valid_name(nm, taken=set(ss.conj_events))
        if err: st.error(err)
        else: ss.conj_S_name = nm; flash("success", f"Nombre del espacio muestral: {nm}"); bump(); st.rerun()
    st.markdown("##### Agregar resultados elementales")
    txt = st.text_area("Elementos separados por coma, espacio o salto de línea (ej.: `1, 2, 3` · `CC CS SC SS`)", key=K("s_add"), height=80)
    if st.button("➕ Agregar elementos", key=K("s_add_btn")):
        items = split_elements(txt)
        if not items: st.warning("Escribe al menos un elemento.")
        else:
            added, dups = add_elements(items)
            if added: flash("success", f"Se agregaron {len(added)} elemento(s): {', '.join(added)}")
            if dups: flash("warning", f"Duplicados ignorados: {', '.join(dups)} (ya pertenecen a {sn}).")
            bump(); st.rerun()
    g1, g2, g3 = st.columns(3)
    lo = g1.number_input("Generar enteros desde", value=1, step=1, key=K("rg_lo"))
    hi = g2.number_input("hasta", value=6, step=1, key=K("rg_hi"))
    g3.write("")
    if g3.button("Generar", key=K("rg_btn")):
        if hi < lo: st.error("El valor final debe ser mayor o igual que el inicial.")
        elif hi - lo > 500: st.error("Máximo 500 enteros por vez.")
        else:
            added, dups = add_elements([str(i) for i in range(int(lo), int(hi) + 1)])
            flash("success", f"Se agregaron {len(added)} entero(s).")
            if dups: flash("warning", f"Duplicados ignorados: {', '.join(dups)}")
            bump(); st.rerun()
    if S:
        st.markdown("##### Retirar resultados elementales")
        rm = st.multiselect("Selecciona los que quieres retirar", S, key=K("s_rm"))
        if st.button("🗑️ Retirar seleccionados", key=K("s_rm_btn")):
            if not rm: st.warning("Selecciona al menos un elemento.")
            else:
                ss.conj_S = [x for x in S if x not in rm]; afectados = []
                for nm, els in ss.conj_events.items():
                    if any(x in rm for x in els): afectados.append(nm)
                    ss.conj_events[nm] = [x for x in els if x not in rm]
                flash("success", f"Se retiraron: {', '.join(rm)}.")
                if afectados: flash("info", f"También se quitaron de los eventos: {', '.join(afectados)}.")
                bump(); st.rerun()
    if S or ss.conj_events:
        if st.button("Vaciar espacio muestral y eventos", key=K("s_clear")):
            ss.conj_S, ss.conj_events = [], {}; flash("info", "Espacio muestral y eventos vaciados."); bump(); st.rerun()
    st.markdown("---")
    c1, c2 = st.columns(2); c1.metric(f"Cardinalidad n({sn})", len(S)); c2.metric("Probabilidad de cada resultado", f"1/{len(S)}" if S else "—")
    st.markdown(f"**{sn}** = `{fmt_set(S)}`")
    with st.expander("🧪 Cargar un experimento de ejemplo"): experiment_buttons("s1")

def experiment_buttons(prefix):
    cols = st.columns(len(EXPERIMENTS))
    for col, (title, exp) in zip(cols, EXPERIMENTS.items()):
        col.caption(exp["hint"])
        if col.button(title, key=f"{prefix}_{title}"): load_experiment(exp)

def step_events():
    ss = st.session_state
    st.subheader("Paso 2 · Creación y administración de eventos")
    if need_space(): return
    S, sn, ev = ss.conj_S, ss.conj_S_name, ss.conj_events
    st.caption(f"Cada evento es un subconjunto de {sn}. Puede ser vacío, igual a otro, disyunto o con elementos comunes.")
    st.markdown("##### Crear evento")
    c1, c2 = st.columns([1, 3])
    nm = c1.text_input("Nombre", value=next_event_name(ev, sn), key=K("ev_new_name"))
    sel = c2.multiselect(f"Elementos (seleccionados desde {sn})", S, key=K("ev_new_sel"))
    extra = st.text_input("…o escribe elementos (deben pertenecer a S)", key=K("ev_new_extra"))
    if st.button("➕ Crear evento", key=K("ev_new_btn")):
        nm = nm.strip(); err = valid_name(nm, taken=set(ev) | {sn}); typed = split_elements(extra); bad = [t for t in typed if t not in S]
        if err: st.error(err)
        elif bad: st.error(f"Estos elementos no pertenecen a {sn} y fueron rechazados: {', '.join(bad)}. No se creó el evento.")
        else: ev[nm] = ordered(set(sel) | set(typed), S); flash("success", f"Evento {nm} = {fmt_set(ev[nm])} creado."); bump(); st.rerun()
    st.markdown("##### Eventos definidos")
    if not ev: st.info("Aún no hay eventos. Crea al menos uno.")
    for nm in list(ev):
        elems = ev[nm]
        with st.expander(f"{nm} = {fmt_set(elems)}   ·   n({nm}) = {len(elems)}"):
            new_nm = st.text_input("Nombre", value=nm, key=K(f"en_{nm}"))
            new_sel = st.multiselect("Elementos", S, default=elems, key=K(f"es_{nm}"))
            new_extra = st.text_input("Agregar escribiendo elementos (deben pertenecer a S)", key=K(f"ex_{nm}"))
            b1, b2 = st.columns(2)
            if b1.button("💾 Guardar cambios", key=K(f"sv_{nm}")):
                nn = new_nm.strip(); err = None if nn == nm else valid_name(nn, taken=(set(ev) - {nm}) | {sn})
                typed = split_elements(new_extra); bad = [t for t in typed if t not in S]
                if err: st.error(err)
                elif bad: st.error(f"Estos elementos no pertenecen a {sn} y fueron rechazados: {', '.join(bad)}.")
                else:
                    new_elems = ordered(set(new_sel) | set(typed), S); ss.conj_events = {(nn if k == nm else k): (new_elems if k == nm else v) for k, v in ev.items()}
                    flash("success", f"Evento {nn} actualizado: {fmt_set(new_elems)}"); bump(); st.rerun()
            if b2.button("🗑️ Eliminar evento", key=K(f"dl_{nm}")):
                del ev[nm]; flash("info", f"Evento {nm} eliminado."); bump(); st.rerun()

def step_operations():
    ss = st.session_state
    st.subheader("Paso 3 · Operaciones entre conjuntos")
    if need_space() or need_events(1): return
    S, sn, ev = ss.conj_S, ss.conj_S_name, ss.conj_events
    names = list(ev); c1, c2 = st.columns(2)
    a = c1.selectbox("Evento A", names, key=K("op_a"))
    b = c2.selectbox("Evento B", names, index=min(1, len(names) - 1), key=K("op_b"))
    A, B, U = set(ev[a]), set(ev[b]), set(S)
    ops = [(f"Unión  {a} ∪ {b}", A | B), (f"Intersección  {a} ∩ {b}", A & B), (f"Complemento  {a}ᶜ = {sn} − {a}", U - A), (f"Complemento  {b}ᶜ = {sn} − {b}", U - B), (f"Diferencia  {a} − {b} = {a} ∩ {b}ᶜ", A - B), (f"Diferencia  {b} − {a} = {b} ∩ {a}ᶜ", B - A), (f"Dif. simétrica  {a} Δ {b} = ({a} − {b}) ∪ ({b} − {a})", A ^ B)]
    df = pd.DataFrame([{"Operación": label, "Resultado": fmt_set(ordered(res, S)), "n": len(res), "Probabilidad": prob_text(len(res), len(S))} for label, res in ops])
    st.dataframe(df, hide_index=True, use_container_width=True)
    rel = []
    if not (A & B): rel.append(f"{a} y {b} son **disyuntos** ({a} ∩ {b} = ∅)")
    else: rel.append(f"{a} y {b} comparten: {fmt_set(ordered(A & B, S))}")
    if A == B: rel.append(f"{a} y {b} son **iguales**")
    elif A <= B: rel.append(f"{a} ⊆ {b}")
    elif B <= A: rel.append(f"{b} ⊆ {a}")
    st.info(" · ".join(rel)); syntax_help()

def step_evaluator():
    ss = st.session_state
    st.subheader("Paso 4 · Validador y evaluador de expresiones")
    if need_space() or need_events(1): return
    S, sn, ev = ss.conj_S, ss.conj_S_name, ss.conj_events
    st.markdown("Conjuntos definidos: " + " · ".join(f"**{n}** = `{fmt_set(v)}`" for n, v in ev.items()) + f" · **{sn}** (universo, n = {len(S)})")
    if "conj_expr_w" not in ss: ss.conj_expr_w = ss.get("conj_expr", "")
    st.text_input("Escribe una expresión", key="conj_expr_w", placeholder="Ejemplo: (A ∪ B) ∩ C")
    cols = st.columns(len(SYMBOLS) + 1)
    for i, s in enumerate(SYMBOLS): cols[i].button(s.strip(), key=f"sym_{i}", on_click=add_symbol, args=(s,), use_container_width=True)
    cols[-1].button("Borrar", key="sym_clear", on_click=clear_expr, use_container_width=True)
    syntax_help()
    expr = ss.conj_expr_w.strip(); ss.conj_expr = ss.conj_expr_w
    if not expr: st.info("Escribe una expresión o usa los botones de símbolos para armarla."); return
    try: res = evaluate_expression(expr, S, sn, ev)
    except ExprError as e: st.error(f"❌ Expresión inválida: {e}"); return
    st.success("✅ Expresión válida")
    elems = ordered(res["result"], S)
    st.markdown(f"**Expresión ingresada:** `{expr}`")
    st.markdown(f"**Interpretada con paréntesis (precedencia aplicada):** `{res['text']}`")
    st.markdown(f"**Conjunto resultante:** `{fmt_set(elems)}`")
    c1, c2 = st.columns(2); c1.metric("Cardinalidad n(E)", len(elems)); c2.metric("Probabilidad P(E) = n(E) / n(S)", prob_text(len(elems), len(S)))
    if len(res["trace"]) > 1:
        with st.expander("Evaluación paso a paso"):
            st.dataframe(pd.DataFrame([{"Subexpresión": t, "Resultado": fmt_set(ordered(r_, S)), "n": len(r_)} for t, r_ in res["trace"]]), hide_index=True, use_container_width=True)
    names, msg = venn_names_for(res["tree"], sn, ev)
    if names:
        sel = atoms_for_expression(res["tree"], names, sn)
        st.plotly_chart(venn_figure(names, S, sn, ev, sel, f"Región seleccionada: {res['text']}"), use_container_width=True)
    else: st.info(msg)

def step_formulas():
    ss = st.session_state
    st.subheader("Paso 5 · Cardinalidad y probabilidad clásica")
    if need_space() or need_events(1): return
    S, sn, ev = ss.conj_S, ss.conj_S_name, ss.conj_events
    names = list(ev); c = st.columns(3)
    a = c[0].selectbox("Evento A", names, key=K("f_a"))
    b = c[1].selectbox("Evento B", names, index=min(1, len(names) - 1), key=K("f_b"))
    cc = c[2].selectbox("Evento C (opcional, para unión de tres)", ["— ninguno —"] + names, key=K("f_c"))
    cc = None if cc == "— ninguno —" else cc
    m = st.columns(3); m[0].metric(f"n({sn})", len(S)); m[1].metric(f"n({a})", len(ev[a])); m[2].metric(f"P({a})", prob_text(len(ev[a]), len(S)))
    card, prob = formula_rows(S, ev, sn, a, b, cc)
    st.markdown("#### Cardinalidad"); st.dataframe(pd.DataFrame(card), hide_index=True, use_container_width=True)
    st.markdown("#### Probabilidad clásica  P(E) = n(E) / n(S)"); st.dataframe(pd.DataFrame(prob), hide_index=True, use_container_width=True)
    todo = all(r_["¿Coincide?"] == "✅" for r_ in card + prob)
    if todo: st.success("Todas las fórmulas coinciden con el resultado obtenido directamente a partir de los conjuntos.")
    else: st.error("Alguna fórmula no coincide con el cálculo directo. Revisa los datos.")

def step_venn():
    ss = st.session_state
    st.subheader("Paso 6 · Diagramas de Venn")
    if need_space() or need_events(2): return
    S, sn, ev = ss.conj_S, ss.conj_S_name, ss.conj_events
    if "venn_expr_w" not in ss: ss.venn_expr_w = ss.get("conj_expr", "")
    st.text_input("Expresión a resaltar (opcional)", key="venn_expr_w", placeholder="Ejemplo: (A ∩ B)ᶜ")
    sel = st.multiselect("Eventos a dibujar (2 o 3)", list(ev), default=list(ev)[:3], key=K("venn_sel"))
    expr = ss.venn_expr_w.strip(); tree = None
    if expr:
        try: res = evaluate_expression(expr, S, sn, ev)
        except ExprError as e: st.error(f"❌ Expresión inválida: {e}"); return
        tree = res["tree"]; names, msg = venn_names_for(tree, sn, ev, prefer=sel)
    else:
        names = [n for n in ev if n in sel]
        msg = None if 2 <= len(names) <= 3 else "Selecciona 2 o 3 eventos."
        if msg: names = None
    if not names: st.warning(msg); return
    selected = atoms_for_expression(tree, names, sn) if tree is not None else None
    title = f"Región: {res['text']}" if tree is not None else "Diagrama de Venn"
    st.plotly_chart(venn_figure(names, S, sn, ev, selected, title), use_container_width=True)
    if tree is not None:
        elems = ordered(res["result"], S)
        st.markdown(f"**Resultado:** `{fmt_set(elems)}` · n = {len(elems)} · P = {prob_text(len(elems), len(S))}")
    st.markdown("##### Regiones del diagrama"); st.dataframe(region_table(names, S, ev), hide_index=True, use_container_width=True)

TESTS_OK = ["(A ∪ B) ∩ C", "(A ∩ B)ᶜ", "(A − B) ∪ C", "A Δ B", "(A ∪ B ∪ C)ᶜ", "(A ∩ B) ∪ (C − A)", "A^c ∩ B", "A U B"]
TESTS_BAD = ["(A ∪ B", "A ∪ ∩ B", "A ∪ Z", "A B", "A $ B", "()", "∩ A", "A ∪"]

def step_experiments():
    ss = st.session_state
    st.subheader("Paso 7 · Experimentos de prueba y precedencia")
    st.markdown("##### Cargar un experimento")
    st.caption("Solo se cargan los datos de entrada (S y eventos). Todos los resultados se calculan en los pasos siguientes.")
    experiment_buttons("s7")
    st.markdown("---"); st.markdown("##### Precedencia implementada"); syntax_help()
    demo = st.text_input("Ver cómo se interpreta una expresión (solo sintaxis)", value="A ∪ B ∩ C", key="prec_demo")
    try: st.success(f"`{demo}`  →  `{ast_str(parse_expression(demo))}`")
    except ExprError as e: st.error(f"❌ {e}")
    st.markdown("---"); st.markdown("##### Batería de pruebas del validador")
    st.caption("Ejecuta expresiones válidas e inválidas sobre los conjuntos actuales (se esperan eventos A, B y C).")
    if st.button("▶️ Ejecutar pruebas", key="run_tests"):
        if not ss.conj_S: st.warning("Define primero el espacio muestral y los eventos A, B y C."); return
        rows = []
        for kind, exprs in (("válida", TESTS_OK), ("inválida", TESTS_BAD)):
            for e in exprs:
                try:
                    res = evaluate_expression(e, ss.conj_S, ss.conj_S_name, ss.conj_events)
                    els = ordered(res["result"], ss.conj_S)
                    rows.append({"Expresión": e, "Tipo de prueba": kind, "Estado": "✅ válida", "Detalle": f"{fmt_set(els)} · n = {len(els)} · P = {prob_text(len(els), len(ss.conj_S))}"})
                except ExprError as err:
                    rows.append({"Expresión": e, "Tipo de prueba": kind, "Estado": "❌ inválida", "Detalle": str(err)})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

def render_conjuntos(step):
    init_conj(); show_flash()
    if step.startswith("1"): step_space()
    elif step.startswith("2"): step_events()
    elif step.startswith("3"): step_operations()
    elif step.startswith("4"): step_evaluator()
    elif step.startswith("5"): step_formulas()
    elif step.startswith("6"): step_venn()
    else: step_experiments()

# =============================================================================
# MÓDULO 3 · MODELO DE TRANSPORTE
# =============================================================================

def init_transporte():
    ss = st.session_state
    ss.setdefault("trans_costos", None); ss.setdefault("trans_oferta", None); ss.setdefault("trans_demanda", None)
    ss.setdefault("trans_nombres_orig", []); ss.setdefault("trans_nombres_dest", []); ss.setdefault("trans_soluciones", {})

def solve_northwest(cost, supply, demand):
    m, n = len(supply), len(demand); alloc = [[0] * n for _ in range(m)]
    s = list(supply); d = list(demand); i = j = 0; steps = []
    while i < m and j < n:
        val = min(s[i], d[j]); alloc[i][j] = val; steps.append((i, j, val, s[i], d[j]))
        s[i] -= val; d[j] -= val
        if s[i] == 0 and d[j] == 0: i += 1; j += 1
        elif s[i] == 0: i += 1
        else: j += 1
    return alloc, steps

def solve_least_cost(cost, supply, demand):
    m, n = len(supply), len(demand); alloc = [[0] * n for _ in range(m)]
    s = list(supply); d = list(demand); steps = []
    while sum(s) > 0 and sum(d) > 0:
        min_c = float('inf'); min_i = min_j = -1
        for i in range(m):
            if s[i] == 0: continue
            for j in range(n):
                if d[j] == 0: continue
                if cost[i][j] < min_c: min_c = cost[i][j]; min_i, min_j = i, j
        val = min(s[min_i], d[min_j]); alloc[min_i][min_j] = val; steps.append((min_i, min_j, val, s[min_i], d[min_j]))
        s[min_i] -= val; d[min_j] -= val
    return alloc, steps

def solve_vogel(cost, supply, demand):
    m, n = len(supply), len(demand); alloc = [[0] * n for _ in range(m)]
    s = list(supply); d = list(demand); steps = []
    active_rows = set(range(m)); active_cols = set(range(n))
    while active_rows and active_cols:
        penalties = []
        for i in active_rows:
            valid_costs = sorted([cost[i][j] for j in active_cols if d[j] > 0])
            if len(valid_costs) >= 2: penalties.append((valid_costs[1] - valid_costs[0], 'row', i))
            elif len(valid_costs) == 1: penalties.append((valid_costs[0], 'row', i))
        for j in active_cols:
            valid_costs = sorted([cost[i][j] for i in active_rows if s[i] > 0])
            if len(valid_costs) >= 2: penalties.append((valid_costs[1] - valid_costs[0], 'col', j))
            elif len(valid_costs) == 1: penalties.append((valid_costs[0], 'col', j))
        if not penalties: break
        penalties.sort(key=lambda x: x[0], reverse=True); max_pen, ptype, pidx = penalties[0]
        if ptype == 'row':
            i = pidx; valid_js = [j for j in active_cols if d[j] > 0]
            if not valid_js: active_rows.discard(i); continue
            j = min(valid_js, key=lambda x: cost[i][x])
        else:
            j = pidx; valid_is = [i for i in active_rows if s[i] > 0]
            if not valid_is: active_cols.discard(j); continue
            i = min(valid_is, key=lambda x: cost[x][j])
        val = min(s[i], d[j]); alloc[i][j] = val; steps.append((i, j, val, s[i], d[j], max_pen, ptype, pidx))
        s[i] -= val; d[j] -= val
        if s[i] == 0: active_rows.discard(i)
        if d[j] == 0: active_cols.discard(j)
    return alloc, steps

def calc_z(alloc, cost):
    z = 0; detalles = []; m, n = len(alloc), len(alloc[0])
    for i in range(m):
        for j in range(n):
            if alloc[i][j] > 0:
                c_ij = cost[i][j]; x_ij = alloc[i][j]; subtotal = c_ij * x_ij
                z += subtotal; detalles.append({"Origen": i+1, "Destino": j+1, "Costo (c_ij)": c_ij, "Asignación (X_ij)": x_ij, "Subtotal (c_ij * X_ij)": subtotal})
    return z, detalles

def render_matriz(matriz, origenes, destinos, titulo="Matriz", oferta=None, demanda=None, highlight=False):
    df = pd.DataFrame(matriz, index=origenes, columns=destinos)
    if oferta is not None: df['Oferta'] = oferta
    if demanda is not None: df.loc['Demanda'] = demanda + [sum(demanda)]
    st.markdown(f"**{titulo}**")
    if highlight: st.dataframe(df.style.highlight_between(left=0.01, axis=None, props='background-color: #d4edda;'), use_container_width=True)
    else: st.dataframe(df, use_container_width=True)

def paso_transporte_1():
    st.subheader("Paso 1 · Datos y Matriz de Costos")
    st.info("Ingresa la matriz de costos (Origen-Destino), la oferta de cada origen y la demanda de cada destino.")
    c1, c2 = st.columns(2)
    m = c1.number_input("Número de Orígenes (m)", min_value=2, max_value=10, value=3)
    n = c2.number_input("Número de Destinos (n)", min_value=2, max_value=10, value=3)
    st.markdown("### Matriz de Costos (c_ij)")
    cost_data = []
    for i in range(m):
        row = []; cols = st.columns(n)
        for j in range(n): row.append(cols[j].number_input(f"O{i+1} → D{j+1}", min_value=0, value=((i+1)*10 + (j+1)), key=f"c_{i}_{j}"))
        cost_data.append(row)
    st.markdown("### Oferta y Demanda")
    co = st.columns(m); oferta = [co[i].number_input(f"Oferta O{i+1}", min_value=0, value=20, key=f"o_{i}") for i in range(m)]
    cd = st.columns(n); demanda = [cd[j].number_input(f"Demanda D{j+1}", min_value=0, value=20, key=f"d_{j}") for j in range(n)]
    if st.button("💾 Guardar Datos y Validar"):
        if sum(oferta) != sum(demanda): st.error(f"⚠️ El problema está desequilibrado. Oferta total = {sum(oferta)}, Demanda total = {sum(demanda)}. Se agregará automáticamente un nodo ficticio.")
        else: st.success("✅ Problema balanceado correctamente.")
        st.session_state.trans_costos = cost_data; st.session_state.trans_oferta = oferta; st.session_state.trans_demanda = demanda
        st.session_state.trans_nombres_orig = [f"O{i+1}" for i in range(m)]; st.session_state.trans_nombres_dest = [f"D{j+1}" for j in range(n)]
        tot_o, tot_d = sum(oferta), sum(demanda)
        if tot_o > tot_d:
            st.session_state.trans_demanda.append(tot_o - tot_d); st.session_state.trans_nombres_dest.append("Ficticio (Demanda)")
            for row in st.session_state.trans_costos: row.append(0)
        elif tot_d > tot_o:
            st.session_state.trans_oferta.append(tot_d - tot_o); st.session_state.trans_nombres_orig.append("Ficticio (Oferta)")
            st.session_state.trans_costos.append([0] * n)
        st.rerun()

def paso_transporte_2():
    st.subheader("Paso 2 · Formulación del Modelo de Programación Lineal")
    if st.session_state.trans_costos is None: st.warning("Primero debes guardar los datos en el Paso 1."); return
    cost = st.session_state.trans_costos; m, n = len(cost), len(cost[0])
    oferta = st.session_state.trans_oferta; demanda = st.session_state.trans_demanda
    orig = st.session_state.trans_nombres_orig; dest = st.session_state.trans_nombres_dest
    st.latex(r"\text{Minimizar } Z = \sum_{i=1}^{m} \sum_{j=1}^{n} c_{ij} x_{ij}")
    st.markdown("**Sujeto a:**"); st.markdown("**Restricciones de Oferta:**")
    for i in range(m): st.latex(f"\\sum_{{j=1}}^{{{n}}} x_{{{i+1}j}} = {oferta[i]} \\quad \\text{{(Origen {orig[i]})}}")
    st.markdown("**Restricciones de Demanda:**")
    for j in range(n): st.latex(f"\\sum_{{i=1}}^{{{m}}} x_{{i{j+1}}} = {demanda[j]} \\quad \\text{{(Destino {dest[j]})}}")
    st.latex(r"x_{ij} \geq 0 \quad \forall i, j"); st.info("El modelo se ha generado automáticamente a partir de los coeficientes y restricciones de los datos ingresados.")

def paso_transporte_3():
    st.subheader("Paso 3 · Ejecución de Algoritmos")
    if st.session_state.trans_costos is None: st.warning("Primero debes guardar los datos en el Paso 1."); return
    cost = st.session_state.trans_costos; m, n = len(cost), len(cost[0])
    oferta = st.session_state.trans_oferta; demanda = st.session_state.trans_demanda
    orig = st.session_state.trans_nombres_orig; dest = st.session_state.trans_nombres_dest
    metodos = st.radio("Selecciona el método:", ["Esquina Noroeste", "Costo Mínimo", "Vogel (VAM)"], horizontal=True)
    if metodos == "Esquina Noroeste":
        alloc, steps = solve_northwest(cost, oferta, demanda); st.markdown("#### Procedimiento paso a paso:")
        for step in steps: st.text(f"Se asigna a X[{step[0]+1}][{step[1]+1}] = {step[2]} (Oferta restante: {step[3]}, Demanda restante: {step[4]})")
    elif metodos == "Costo Mínimo":
        alloc, steps = solve_least_cost(cost, oferta, demanda); st.markdown("#### Procedimiento paso a paso:")
        for step in steps: st.text(f"Se elige el menor costo disponible: X[{step[0]+1}][{step[1]+1}] = {step[2]} (Oferta restante: {step[3]}, Demanda restante: {step[4]})")
    else:
        alloc, steps = solve_vogel(cost, oferta, demanda); st.markdown("#### Procedimiento paso a paso:")
        for step in steps: st.text(f"Penalización máxima: {step[5]:.0f} en {'Fila' if step[6]=='row' else 'Columna'} {step[7]+1}. Se asigna X[{step[0]+1}][{step[1]+1}] = {step[2]}")
    st.markdown("#### Matriz de Asignación Final (X_ij):"); render_matriz(alloc, orig, dest, titulo=f"Asignaciones - {metodos}", highlight=True)
    z_total, detalles = calc_z(alloc, cost); st.markdown("#### Cálculo de la Función Objetivo Z:")
    st.dataframe(pd.DataFrame(detalles), hide_index=True, use_container_width=True)
    st.success(f"**Z total para {metodos} = {z_total}** (en las mismas unidades de la matriz)")
    st.session_state.trans_soluciones[metodos] = {"alloc": alloc, "z": z_total, "detalles": detalles}

def paso_transporte_4():
    st.subheader("Paso 4 · Comparación de Resultados")
    sols = st.session_state.trans_soluciones
    if not sols: st.warning("Ejecuta al menos un algoritmo en el Paso 3."); return
    rows = []; best = None; best_z = float('inf')
    for metodo, data in sols.items():
        asig_str = "; ".join([f"X{d['Origen']}{d['Destino']}={d['Asignación (X_ij)']}" for d in data['detalles']])
        rows.append({"Algoritmo": metodo, "Asignaciones (X_ij)": asig_str, "Costo Total (Z)": data['z']})
        if data['z'] < best_z: best_z = data['z']; best = metodo
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if best: st.success(f"🏆 El método con menor costo inicial es **{best}** con un Z = **{best_z}**.")
    st.info("Nota: Estos son métodos de solución básica factible inicial. No garantizan el óptimo global. Para ello, se requiere aplicar MODI o Stepping Stone.")

def render_transporte(step):
    init_transporte()
    if step.startswith("1"): paso_transporte_1()
    elif step.startswith("2"): paso_transporte_2()
    elif step.startswith("3"): paso_transporte_3()
    else: paso_transporte_4()

# =============================================================================
# MÓDULO 4 · CALCULADORA DE PROBABILIDAD (COMBINATORIA Y CONDICIONAL)
# =============================================================================

def factorial(n):
    if n < 0: raise ValueError("El factorial no está definido para números negativos.")
    return math.factorial(n)

def permutacion(n):
    return factorial(n)

def arreglo_sin_rep(n, r):
    if not (0 <= r <= n): raise ValueError("Se requiere 0 ≤ r ≤ n para el arreglo sin repetición.")
    return factorial(n) // factorial(n - r)

def permutacion_repetidos(n, conteos):
    if sum(conteos) != n: raise ValueError("La suma de los conteos de elementos repetidos debe ser igual a n.")
    den = 1
    for c in conteos: den *= factorial(c)
    return factorial(n) // den

def permutacion_circular(n):
    if n < 1: raise ValueError("n debe ser al menos 1 para la permutación circular.")
    return factorial(n - 1)

def arreglo_con_rep(n, r):
    if n < 0 or r < 0: raise ValueError("n y r deben ser no negativos.")
    return n ** r

def combinacion_sin_rep(n, r):
    if not (0 <= r <= n): raise ValueError("Se requiere 0 ≤ r ≤ n para la combinación sin repetición.")
    return factorial(n) // (factorial(r) * factorial(n - r))

def combinacion_con_rep(n, r):
    if n < 1 or r < 0: raise ValueError("Se requiere n ≥ 1 y r ≥ 0 para la combinación con repetición.")
    return factorial(n + r - 1) // (factorial(r) * factorial(n - 1))

def paso_prob_1():
    st.subheader("Paso 1 · Permutaciones y Arreglos")
    st.markdown("Selecciona la modalidad y ingresa los parámetros. El sistema validará las condiciones antes de calcular.")
    modo = st.selectbox("Modalidad", [
        "Permutación de n elementos distintos (P(n) = n!)",
        "Arreglo sin repetición (V(n,r) = n! / (n-r)!)",
        "Permutación con elementos repetidos (P = n! / (n1! n2! ... nk!))",
        "Permutación circular (Pc = (n-1)!)",
        "Arreglo con repetición (Vr(n,r) = n^r)"
    ])
    if "Permutación de n elementos" in modo:
        n = st.number_input("n (número total de elementos)", min_value=1, value=5, step=1)
        if st.button("Calcular"):
            try:
                res = permutacion(n)
                st.latex(rf"P({n}) = {n}! = {res}")
                st.success(f"Resultado: **{res}**")
            except ValueError as e: st.error(str(e))
    elif "Arreglo sin repetición" in modo:
        n = st.number_input("n (total de elementos)", min_value=1, value=5, step=1)
        r = st.number_input("r (elementos a ordenar)", min_value=0, value=min(3, int(n)), step=1)
        if st.button("Calcular"):
            try:
                res = arreglo_sin_rep(int(n), int(r))
                st.latex(rf"V({n},{r}) = \frac{{{n}!}}{{({n}-{r})!}} = {res}")
                st.success(f"Resultado: **{res}**")
            except ValueError as e: st.error(str(e))
    elif "Permutación con elementos repetidos" in modo:
        n = st.number_input("n (número total de elementos)", min_value=1, value=6, step=1)
        st.markdown("Ingresa los conteos de cada tipo de elemento repetido (ej. para BANANA: 3, 2, 1):")
        conteos_str = st.text_input("Conteos separados por coma", value="3,2,1")
        if st.button("Calcular"):
            try:
                conteos = [int(x.strip()) for x in conteos_str.split(",") if x.strip()]
                res = permutacion_repetidos(int(n), conteos)
                den_str = " \\cdot ".join([f"{c}!" for c in conteos])
                st.latex(rf"P = \frac{{{n}!}}{{{den_str}}} = {res}")
                st.success(f"Resultado: **{res}**")
            except Exception as e: st.error(f"Error: {e}")
    elif "Permutación circular" in modo:
        n = st.number_input("n (número de elementos en el círculo)", min_value=1, value=4, step=1)
        if st.button("Calcular"):
            try:
                res = permutacion_circular(int(n))
                st.latex(rf"P_c = ({n}-1)! = {n-1}! = {res}")
                st.success(f"Resultado: **{res}**")
            except ValueError as e: st.error(str(e))
    elif "Arreglo con repetición" in modo:
        n = st.number_input("n (opciones por posición)", min_value=1, value=3, step=1)
        r = st.number_input("r (longitud de la secuencia)", min_value=1, value=2, step=1)
        if st.button("Calcular"):
            try:
                res = arreglo_con_rep(int(n), int(r))
                st.latex(rf"V_r({n},{r}) = {n}^{{{r}}} = {res}")
                st.success(f"Resultado: **{res}**")
            except ValueError as e: st.error(str(e))

def paso_prob_2():
    st.subheader("Paso 2 · Combinaciones")
    st.markdown("El orden no importa. Selecciona la modalidad e ingresa los parámetros.")
    modo = st.selectbox("Modalidad", [
        "Combinación sin repetición (C(n,r) = n! / [r!(n-r)!])",
        "Combinación con repetición (CR(n,r) = (n+r-1)! / [r!(n-1)!])",
        "Identidad de verificación (C(n,r) = C(n,n-r))"
    ])
    if "Combinación sin repetición" in modo:
        n = st.number_input("n (total de elementos)", min_value=1, value=5, step=1)
        r = st.number_input("r (elementos a seleccionar)", min_value=0, value=min(2, int(n)), step=1)
        if st.button("Calcular"):
            try:
                res = combinacion_sin_rep(int(n), int(r))
                st.latex(rf"C({n},{r}) = \frac{{{n}!}}{{{r}!({n}-{r})!}} = {res}")
                st.success(f"Resultado: **{res}**")
                st.info(f"Verificación: C({n},{n}-{r}) = C({n},{n-r}) = {combinacion_sin_rep(int(n), int(n-r))}")
            except ValueError as e: st.error(str(e))
    elif "Combinación con repetición" in modo:
        n = st.number_input("n (tipos de elementos)", min_value=1, value=4, step=1)
        r = st.number_input("r (elementos a seleccionar)", min_value=0, value=3, step=1)
        if st.button("Calcular"):
            try:
                res = combinacion_con_rep(int(n), int(r))
                st.latex(rf"CR({n},{r}) = \frac{{({n}+{r}-1)!}}{{{r}!({n}-1)!}} = {res}")
                st.success(f"Resultado: **{res}**")
            except ValueError as e: st.error(str(e))
    elif "Identidad de verificación" in modo:
        n = st.number_input("n (total de elementos)", min_value=1, value=5, step=1)
        r = st.number_input("r (elementos a seleccionar)", min_value=0, value=2, step=1)
        if st.button("Verificar"):
            try:
                c1 = combinacion_sin_rep(int(n), int(r))
                c2 = combinacion_sin_rep(int(n), int(n-r))
                st.latex(rf"C({n},{r}) = C({n},{n}-{r}) \implies {c1} = {c2}")
                if c1 == c2: st.success("✅ La identidad se cumple.")
                else: st.error("❌ La identidad no se cumple.")
            except ValueError as e: st.error(str(e))

def paso_prob_3():
    st.subheader("Paso 3 · Probabilidad Condicional")
    st.markdown("La probabilidad condicional \(P(A|B)\) se calcula como \(\frac{P(A \cap B)}{P(B)}\).")
    st.info("**Integración con Módulo 2:** Si has definido un Espacio Muestral y Eventos en el módulo 'Conjuntos y probabilidad', puedes cargarlos aquí para calcular automáticamente sus cardinalidades.")
    
    opcion = st.radio("Fuente de datos", ["Ingreso manual", "Cargar desde Módulo de Conjuntos"])
    
    if opcion == "Cargar desde Módulo de Conjuntos":
        init_conj()
        S = st.session_state.conj_S
        ev = st.session_state.conj_events
        if not S or not ev:
            st.warning("No hay datos en el Módulo de Conjuntos. Ve al Módulo 2 y define tu espacio muestral y eventos.")
            return
        st.markdown("**Datos cargados del Módulo 2:**")
        st.markdown(f"Espacio Muestral \(S\): n(S) = {len(S)}")
        nombres_ev = list(ev.keys())
        st.markdown("Eventos disponibles: " + ", ".join(nombres_ev))
        
        a = st.selectbox("Selecciona el Evento A (el que quieres calcular)", nombres_ev)
        b = st.selectbox("Selecciona el Evento B (el condicionante)", nombres_ev, index=min(1, len(nombres_ev)-1))
        
        A = set(ev[a]); B = set(ev[b]); U = set(S)
        nA = len(A); nB = len(B); nAB = len(A & B); nS = len(U)
        
        st.markdown(f"**Datos:**")
        st.markdown(f"- \(n(A)\) = {nA}")
        st.markdown(f"- \(n(B)\) = {nB}")
        st.markdown(f"- \(n(A \cap B)\) = {nAB}")
        st.markdown(f"- \(n(S)\) = {nS}")
        
        if st.button("Calcular P(A|B)"):
            if nB == 0:
                st.error("No se puede calcular: \(P(B) = 0\).")
            else:
                p_ab = nAB / nS
                p_b = nB / nS
                p_cond = p_ab / p_b
                st.latex(rf"P({a}|{b}) = \frac{{P({a} \cap {b})}}{{P({b})}} = \frac{{{nAB}/{nS}}}{{{nB}/{nS}}} = \frac{{{nAB}}}{{{nB}}} \approx {p_cond:.4f}")
                st.success(f"Probabilidad: **{p_cond:.4f}** (o {p_cond*100:.2f}%)")
                
                # Teorema de Bayes (Opcional, pero útil)
                st.markdown("---")
                st.markdown(f"**Teorema de Bayes (para P(B|A)):**")
                if nA == 0:
                    st.warning("No se puede calcular \(P(B|A)\) porque \(P(A) = 0\).")
                else:
                    st.latex(rf"P({b}|{a}) = \frac{{P({a} \cap {b})}}{{P({a})}} = \frac{{{nAB}/{nS}}}{{{nA}/{nS}}} = \frac{{{nAB}}}{{{nA}}} \approx {nAB/nA:.4f}")

    else:
        st.markdown("Ingresa los datos manualmente:")
        c1, c2, c3 = st.columns(3)
        nA = c1.number_input("n(A): Cardinalidad del evento A", min_value=0, value=10, step=1)
        nB = c2.number_input("n(B): Cardinalidad del evento B", min_value=0, value=15, step=1)
        nAB = c3.number_input("n(A ∩ B): Cardinalidad de la intersección", min_value=0, value=5, step=1)
        nS = st.number_input("n(S): Cardinalidad total del espacio muestral", min_value=1, value=50, step=1)
        
        if st.button("Calcular P(A|B)"):
            if nAB > nB or nAB > nA:
                st.error("Error: La intersección n(A ∩ B) no puede ser mayor que n(A) ni que n(B).")
            elif nB == 0:
                st.error("Error: n(B) debe ser mayor que cero para calcular P(A|B).")
            else:
                p_ab = nAB / nS; p_b = nB / nS; p_cond = p_ab / p_b
                st.latex(rf"P(A|B) = \frac{{P(A \cap B)}}{{P(B)}} = \frac{{{nAB}/{nS}}}{{{nB}/{nS}}} = \frac{{{nAB}}}{{{nB}}} \approx {p_cond:.4f}")
                st.success(f"Probabilidad: **{p_cond:.4f}** (o {p_cond*100:.2f}%)")

def render_probabilidad(step):
    if step.startswith("1"): paso_prob_1()
    elif step.startswith("2"): paso_prob_2()
    else: paso_prob_3()

# =============================================================================
# INTERFAZ DE USUARIO PRINCIPAL
# =============================================================================

if "parsed" not in st.session_state:
    st.session_state.parsed = parse_text(SAMPLES["Calificaciones"])
    st.session_state.source = "Calificaciones"
    st.session_state.stats_type = "Poblacional"

with st.sidebar:
    st.header("Módulo")
    modulo = st.radio("Módulo", [MODULO_1, MODULO_2, MODULO_3, MODULO_4], label_visibility="collapsed")
    st.header("Pasos")
    
    if modulo == MODULO_1:
        step = st.radio("Ir a", ["1. Gestor de datos", "2. Frecuencias", "3. Tendencia y posición", "4. Dispersión y atípicos", "5. Momentos y forma", "6. Dashboard e informe"], label_visibility="collapsed")
    elif modulo == MODULO_2:
        step = st.radio("Ir a", PASOS_CONJ, label_visibility="collapsed")
    elif modulo == MODULO_3:
        step = st.radio("Ir a", PASOS_TRANSPORTE, label_visibility="collapsed")
    else:
        step = st.radio("Ir a", PASOS_PROBABILIDAD, label_visibility="collapsed")

# --- RENDERIZADO DE MÓDULOS ---
if modulo == MODULO_2:
    st.title("Teoría de Conjuntos y Probabilidad")
    render_conjuntos(step)
    st.stop()

if modulo == MODULO_3:
    st.title("Modelo de Transporte mediante Programación Lineal")
    render_transporte(step)
    st.stop()

if modulo == MODULO_4:
    st.title("Calculadora de Probabilidad · Combinatoria")
    render_probabilidad(step)
    st.stop()

# --- MÓDULO 1: ANÁLISIS ESTADÍSTICO DESCRIPTIVO ---
st.title("Análisis Estadístico Descriptivo")
p = st.session_state.parsed
r = None
if p["kind"] != "cualitativa" and len(p["values"]) >= 2:
    r = compute(p["values"], stats_type=st.session_state.stats_type)

if step.startswith("1"):
    st.subheader("Paso 1 · Gestor de datos")
    t1, t2, t3 = st.tabs([" Manual", " Archivo CSV/Excel", " Ejemplos"])
    with t1:
        txt = st.text_area("Valores separados por espacios, comas o saltos de línea", height=150)
        if st.button("Cargar datos") and txt.strip():
            st.session_state.parsed = parse_text(txt); st.session_state.source = "Manual"; st.rerun()
    with t2:
        f = st.file_uploader("Sube un archivo", type=["csv", "xlsx", "xls"])
        if f:
            df = pd.read_csv(f) if f.name.endswith(".csv") else pd.read_excel(f)
            col = st.selectbox("Columna", df.columns)
            if st.button("Usar columna"):
                st.session_state.parsed = parse_tokens(df[col].astype(str).tolist()); st.session_state.source = f"{f.name} · {col}"; st.rerun()
    with t3:
        name = st.selectbox("Conjunto", list(SAMPLES))
        if st.button("Cargar ejemplo"):
            st.session_state.parsed = parse_text(SAMPLES[name]); st.session_state.source = name; st.rerun()
    st.markdown("---"); st.markdown("### Tipo de Estadística")
    st.write("Selecciona manualmente si el ejercicio corresponde a una **población** (todos los datos) o a una **muestra** (una parte de la población). Esto cambia las fórmulas de varianza y desviación estándar.")
    tipo = st.radio("¿Los datos representan una población o una muestra?", ["Poblacional", "Muestral"], index=0 if st.session_state.stats_type == "Poblacional" else 1, horizontal=True)
    if st.button("✅ Verificar tipo de estadística"):
        st.session_state.stats_type = tipo
        if tipo == "Poblacional": st.success("Se usará **estadística poblacional**: la varianza y la desviación estándar dividen entre **N** (el total de datos). Fórmulas: σ² = Σ(xi - μ)² / N")
        else: st.success("Se usará **estadística muestral**: la varianza y la desviación estándar dividen entre **n - 1** (para corregir el sesgo). Fórmulas: s² = Σ(xi - x̄)² / (n - 1)")
        st.rerun()
    st.info(f"Tipo de estadística activo: **{st.session_state.stats_type}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Tipo de variable", p["kind"].capitalize()); c2.metric("Datos válidos (N)", len(p["values"]) or len(p["cats"])); c3.metric("Filtrados", p["invalid"])
    if p["invalid"]: st.warning(f"Se eliminaron {p['invalid']} valores vacíos o no válidos.")
    st.dataframe(pd.DataFrame({"Dato": p["values"] or p["cats"]}), height=250, use_container_width=True)

elif p["kind"] == "cualitativa":
    st.subheader("Variable cualitativa")
    st.info("Solo aplican frecuencias, moda y gráficos categóricos.")
    vc = pd.Series(p["cats"]).value_counts(); N = vc.sum()
    df = pd.DataFrame({"Categoría": vc.index, "Frecuencia Absoluta (fi)": vc.values, "Frecuencia Relativa (hi)": vc.values / N, "Frecuencia Acumulada (Fi)": vc.cumsum().values, "Frecuencia Relativa Acumulada (Hi)": vc.cumsum().values / N})
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.metric("Moda", ", ".join(vc[vc == vc.max()].index))
    a, b = st.columns(2)
    a.plotly_chart(go.Figure(go.Bar(x=vc.index, y=vc.values, marker_color="#1f4e79")).update_layout(title="Barras"), use_container_width=True)
    b.plotly_chart(go.Figure(go.Pie(labels=vc.index, values=vc.values, hole=.4)).update_layout(title="Circular"), use_container_width=True)

elif r is None: st.warning("Carga al menos 2 datos numéricos en el paso 1.")

elif step.startswith("2"):
    st.subheader("Paso 2 · Tabla de frecuencias")
    st.markdown("### Amplitud (Rango)"); st.latex(r"Amplitud = Máximo - Mínimo")
    c1, c2, c3 = st.columns(3)
    c1.metric("Valor Máximo", fmt(r["max"])); c2.metric("Valor Mínimo", fmt(r["min"])); c3.metric("Amplitud (Rango)", fmt(r["range"])); st.write("---")
    order = st.radio("Orden de datos", ["Ascendente", "Descendente"], horizontal=True)
    st.write(", ".join(fmt(v, 2) for v in (r["s"] if order == "Ascendente" else r["s"][::-1])))
    st.latex(r"k = 1 + 3.322\log_{10}N"); st.caption(f"Número de clases (k) = {r['k']} · Amplitud de clase (A) = {fmt(r['w'])}")
    st.dataframe(r["classes"].style.format({"Límite Inferior (Li)": "{:.3f}", "Límite Superior (Ls)": "{:.3f}", "Marca de Clase (xi)": "{:.3f}", "Frecuencia Relativa (hi)": "{:.4f}", "Frecuencia Relativa Acumulada (Hi)": "{:.4f}"}), use_container_width=True, hide_index=True)
    if p["kind"] == "discreta":
        st.markdown("**Frecuencia por valor (variable discreta)**")
        st.dataframe(pd.DataFrame({"Valor (x)": r["counts"].index, "Frecuencia Absoluta (fi)": r["counts"].values}), hide_index=True)
    a, b = st.columns(2)
    a.plotly_chart(histogram(r), use_container_width=True); b.plotly_chart(ogive(r), use_container_width=True)

elif step.startswith("3"):
    st.subheader("Paso 3 · Tendencia central y posición")
    tipo = st.session_state.stats_type; simbolo_media = "μ" if tipo == "Poblacional" else "x̄"
    c = st.columns(3)
    c[0].metric(f"Media ({simbolo_media})", fmt(r["mean"])); c[0].latex(r"\mu=\frac{\sum x_i}{N}" if tipo == "Poblacional" else r"\bar{x}=\frac{\sum x_i}{n}")
    c[1].metric("Mediana (Me)", fmt(r["median"])); c[2].metric(f"Moda ({r['mtype']})", ", ".join(fmt(m) for m in r["modes"]) or "—")
    c = st.columns(3)
    c[0].metric("Primer Cuartil (Q₁)", fmt(r["q1"])); c[1].metric("Segundo Cuartil (Q₂)", fmt(r["q2"])); c[2].metric("Tercer Cuartil (Q₃)", fmt(r["q3"]))
    st.latex(r"Q_k:\ \text{posición}=\frac{k(N+1)}{4}")
    pc = st.slider("Percentil P", 1, 99, 90); st.metric(f"Percentil {pc}", fmt(quantile(r["s"], pc / 100))); st.plotly_chart(density(r), use_container_width=True)

elif step.startswith("4"):
    st.subheader("Paso 4 · Dispersión y atípicos")
    tipo = st.session_state.stats_type; simbolo_var = "σ²" if tipo == "Poblacional" else "s²"; simbolo_sd = "σ" if tipo == "Poblacional" else "s"
    st.markdown("### Amplitud (Rango)"); st.latex(r"Amplitud = Máximo - Mínimo")
    c1, c2, c3 = st.columns(3)
    c1.metric("Valor Máximo", fmt(r["max"])); c2.metric("Valor Mínimo", fmt(r["min"])); c3.metric("Amplitud (Rango)", fmt(r["range"])); st.write("---")
    c = st.columns(4)
    c[0].metric("Varianza", f"{simbolo_var} = {fmt(r['var'])}"); c[1].metric("Desviación Estándar", f"{simbolo_sd} = {fmt(r['sd'])}"); c[2].metric("Coeficiente de Variación (CV)", f"{fmt(r['cv'], 2)} %"); c[3].metric("Rango Intercuartílico (RIC)", fmt(r["iqr"]))
    if tipo == "Poblacional": st.latex(r"\sigma^2=\frac{\sum (x_i-\mu)^2}{N}\qquad CV=\frac{\sigma}{|\mu|}\cdot100")
    else: st.latex(r"s^2=\frac{\sum (x_i-\bar{x})^2}{n-1}\qquad CV=\frac{s}{|\bar{x}|}\cdot100")
    st.caption(f"Variabilidad {cv_label(r['cv'])}. Límites para valores atípicos: [{fmt(r['lf'])}, {fmt(r['uf'])}]")
    st.plotly_chart(boxplot(r), use_container_width=True)
    if r["out"]: st.error("Valores Atípicos: " + ", ".join(fmt(v, 2) for v in r["out"]))
    else: st.success("Sin valores atípicos.")

elif step.startswith("5"):
    st.subheader("Paso 5 · Momentos y forma")
    c = st.columns(4)
    for i, k in enumerate(["m1", "m2", "m3", "m4"]): c[i].metric(f"Momento Central {k}", fmt(r[k]))
    st.latex(r"m_r=\frac{\sum (x_i-\mu)^r}{N}\quad g_1=\frac{m_3}{\sigma^3}\quad g_2=\frac{m_4}{\sigma^4}-3")
    sk, ku = skew_label(r["g1"]), kurt_label(r["g2"])
    a, b = st.columns(2)
    a.metric("Coeficiente de Asimetría (g₁)", fmt(r["g1"], 3), sk[0], delta_color="off"); a.caption(sk[1])
    b.metric("Exceso de Curtosis (g₂)", fmt(r["g2"], 3), ku[0], delta_color="off"); b.caption(ku[1])
    st.plotly_chart(density(r), use_container_width=True)

else:
    st.subheader("Paso 6 · Dashboard e informe")
    c = st.columns(6)
    for col, (l, v) in zip(c, [("N", str(r["N"])), ("Media", fmt(r["mean"], 2)), ("Mediana", fmt(r["median"], 2)), ("Desv. Est.", fmt(r["sd"], 2)), ("CV %", fmt(r["cv"], 2)), ("Atípicos", str(len(r["out"])))]): col.metric(l, v)
    a, b = st.columns(2)
    a.plotly_chart(histogram(r), use_container_width=True); b.plotly_chart(boxplot(r), use_container_width=True)
    a.plotly_chart(density(r), use_container_width=True); b.plotly_chart(ogive(r), use_container_width=True)
    st.markdown("### Interpretación automática")
    text = interpretation(r)
    for t in text: st.markdown(f"- {t}")
    summary = pd.DataFrame([(k, r[k]) for k in ["N", "sum", "mean", "median", "min", "max", "range", "q1", "q2", "q3", "iqr", "var", "sd", "cv", "g1", "g2"]], columns=["Medida", "Valor"])
    report = ("INFORME — ANÁLISIS ESTADÍSTICO DESCRIPTIVO\n" "Fuente: " + st.session_state.source + "\n\n" + summary.to_string(index=False) + "\n\n" "Tabla de frecuencias\n" + r["classes"].to_string(index=False) + "\n\n" "Interpretación\n" + "\n".join("- " + t for t in text))
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Descargar informe (.txt)", report, "informe_estadistico.txt")
    d2.download_button("⬇️ Descargar tabla (.csv)", r["classes"].to_csv(index=False), "frecuencias.csv")