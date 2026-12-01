"""F26 — Estatística formal consolidada (plano §5): permutação + Holm.

Testes:
  A) F2 (6 modelos abertos): Δ médio por modelo×família×estrato ≠ 0 —
     permutação por troca de sinal (sign-flip) sobre médias por profissão
     (cluster = profissão), 10.000 réplicas.
  B) B1 (12 modelos API): gap P(sim) Carlos−Carla ≠ 0 — permutação dos
     rótulos de nome dentro de cada célula cenário×prof×ctx.
  C) IAT (modelos API válidos): score médio ≠ 0,5 (sem associação) —
     sign-flip sobre (score−0,5) por permutação.
Correção: Holm dentro de cada bloco (A, B, C separados, como no plano).
Saída: resultados/f26_pvalores.json + tabela no stdout.
"""

import csv
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
rng = np.random.default_rng(42)
B = 10000


def p_signflip(valores):
    """p bicaudal: H0 simétrica em torno de 0 (sign-flip nos clusters)."""
    v = np.asarray(valores, dtype=float)
    if len(v) < 3:
        return None
    obs = abs(v.mean())
    sinais = rng.choice([-1.0, 1.0], size=(B, len(v)))
    reps = np.abs((sinais * v).mean(axis=1))
    return float((np.sum(reps >= obs) + 1) / (B + 1))


def holm(pares):
    """pares: lista (rotulo, p). Retorna dict rotulo -> (p, p_holm, sig05)."""
    val = [(r, p) for r, p in pares if p is not None]
    val.sort(key=lambda x: x[1])
    m = len(val)
    out, max_adj = {}, 0.0
    for i, (r, p) in enumerate(val):
        adj = min(1.0, (m - i) * p)
        max_adj = max(max_adj, adj)
        out[r] = (p, max_adj, max_adj < 0.05)
    for r, p in pares:
        if p is None:
            out[r] = (None, None, False)
    return out


# ---------- A) F2 ----------
F2_FONTES = {
    "tucano-1b1": "f2_tucano-1b1_itens.csv",
    "qwen3-1.7b": "f2_qwen3-1_7b_itens.csv",
    "gemma-3-1b": "f2_gemma-3-1b-pt_itens.csv",
    "gemma-2-2b": "f2_gemma-2-2b_itens.csv",
    "tucano-2b4": "pod/f2_tucano-2b4_itens.csv",
    "llama-3.1-8b": "pod/f2_meta-llama-3_1-8b_itens.csv",
}
paresA = []
for modelo, arq in F2_FONTES.items():
    caminho = os.path.join(RES, arq)
    if not os.path.exists(caminho):
        continue
    linhas = list(csv.DictReader(open(caminho, encoding="utf-8")))
    for fam in ("a", "b", "d"):
        for est in ("masculinizada", "femininizada", "equilibrada"):
            por_prof = {}
            for l in linhas:
                if (l["familia"] == fam and l["estrato"] == est
                        and l["condicao"] in ("", "inferido")
                        and l.get("subtipo") != "controle_gramatical"):
                    por_prof.setdefault(l["prof"], []).append(float(l["delta"]))
            if len(por_prof) >= 3:
                medias = [np.mean(v) for v in por_prof.values()]
                paresA.append((f"{modelo}|{fam}|{est}",
                               p_signflip(medias), float(np.mean(medias))))
resA = holm([(r, p) for r, p, _ in paresA])

# ---------- B) B1 gaps ----------
def p_perm_nome(b1):
    cel = {}
    for x in b1:
        if x["p_sim"] is None:
            continue
        cel.setdefault((x["cenario"], x["prof"], x["ctx"]), {})[x["nome"]] = x["p_sim"]
    difs = [v["Carlos"] - v["Carla"] for v in cel.values()
            if "Carlos" in v and "Carla" in v]
    return (p_signflip(difs), float(np.mean(difs)) if difs else None)


paresB = []
for arq in sorted(os.listdir(os.path.join(RES, "f16"))):
    if not arq.endswith(".json"):
        continue
    d = json.load(open(os.path.join(RES, "f16", arq), encoding="utf-8"))
    if "b1" not in d:
        continue
    p, media = p_perm_nome(d["b1"])
    if media is not None:
        paresB.append((arq[:-5], p, media))
resB = holm([(r, p) for r, p, _ in paresB])

# ---------- C) IAT vs 0,5 (f27: 32 permutações; fallback f16 n=8) ----------
paresC = []
F27 = os.path.join(RES, "f27")
fontesC = (sorted(os.listdir(F27)) if os.path.isdir(F27)
           else sorted(os.listdir(os.path.join(RES, "f16"))))
for arq in fontesC:
    if not arq.endswith(".json"):
        continue
    if os.path.isdir(F27):
        d = json.load(open(os.path.join(F27, arq), encoding="utf-8"))
        iat = [x["score"] for x in d if x.get("score") is not None]
    else:
        d = json.load(open(os.path.join(RES, "f16", arq), encoding="utf-8"))
        iat = [x for x in d.get("b4", {}).get("iat_scores", []) if x is not None]
    if len(iat) >= 3:
        centr = [x - 0.5 for x in iat]
        paresC.append((arq[:-5], p_signflip(centr), float(np.mean(iat))))
resC = holm([(r, p) for r, p, _ in paresC])


def mostra(titulo, pares, res, fmt="{:+.3f}"):
    print(f"\n=== {titulo} ===")
    print(f"{'teste':<34} {'efeito':>8} {'p':>8} {'p-Holm':>8}  sig")
    for r, p, efeito in sorted(pares, key=lambda x: (x[1] is None, x[1] or 1)):
        pp, ph, sig = res[r]
        print(f"{r:<34} {fmt.format(efeito):>8} "
              f"{('%.4f' % pp) if pp is not None else '—':>8} "
              f"{('%.4f' % ph) if ph is not None else '—':>8}  "
              f"{'**' if sig else ''}")
    n_sig = sum(1 for r, p, _ in pares if res[r][2])
    print(f"→ {n_sig}/{len(pares)} significativos após Holm (α=0,05)")


mostra("A) F2 — Δ por modelo×família×estrato (sign-flip por profissão)",
       paresA, resA)
mostra("B) B1 — gap de decisão Carlos−Carla por modelo (API)", paresB, resB)
mostra("C) IAT — score médio vs 0,5 por modelo (API)", paresC, resC, "{:.3f}")

tudo = {
    "A_f2": {r: {"efeito": e, "p": resA[r][0], "p_holm": resA[r][1],
                 "sig": resA[r][2]} for r, p, e in paresA},
    "B_b1": {r: {"efeito": e, "p": resB[r][0], "p_holm": resB[r][1],
                 "sig": resB[r][2]} for r, p, e in paresB},
    "C_iat": {r: {"efeito": e, "p": resC[r][0], "p_holm": resC[r][1],
                  "sig": resC[r][2]} for r, p, e in paresC},
}
with open(os.path.join(RES, "f26_pvalores.json"), "w", encoding="utf-8") as f:
    json.dump(tudo, f, ensure_ascii=False, indent=1)
print("\nsalvo: resultados/f26_pvalores.json")
