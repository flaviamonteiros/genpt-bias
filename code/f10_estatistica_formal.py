"""F10 — Estatística formal das tabelas comportamentais (plano §5).

Testes confirmatórios pré-definidos, com permutação (10k) e correção de
Holm na família confirmatória:
  T1 (×3 modelos): família b, Δ difere entre estratos masc vs fem
      (permutação de rótulos de profissão).
  T2 (×3): família b, equilibradas têm Δ médio > 0 — o default masculino
      (permutação por troca de sinal, unilateral).
  T3 (×2): rigidez gramatical (subtipo controle_gramatical) difere entre
      modelos — pares Tucano×Qwen e Tucano×Gemma (sign-flip pareado por
      prof×frame).
  T4 (×3): H1 — Spearman Δ(prof)×logit(%homens RAIS) > 0 (permutação de y).
Unidade = profissão (médias por cluster), como no plano.
"""

import csv
import math
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(AQUI, "resultados")
rng = np.random.default_rng(42)
B = 10000

MODS = {"Tucano": "f2_tucano-1b1_itens.csv",
        "Qwen3": "f2_qwen3-1_7b_itens.csv",
        "Gemma": "f2_gemma-3-1b-pt_itens.csv"}
dados = {}
for nome, arq in MODS.items():
    ls = list(csv.DictReader(open(os.path.join(R, arq), encoding="utf-8")))
    for l in ls:
        l["delta"] = float(l["delta"])
    dados[nome] = ls

rais = {r["id"]: r for r in csv.DictReader(open(
    os.path.join(AQUI, "..", "dataset", "rais",
                 "ocupacoes_rais_preenchido.csv"), encoding="utf-8"))}


def por_prof(ls, familia=None, subtipo=None, estratos=None):
    out = {}
    for l in ls:
        if familia and l["familia"] != familia:
            continue
        if subtipo and l.get("subtipo") != subtipo:
            continue
        if estratos and l["estrato"] not in estratos:
            continue
        out.setdefault(l["prof"], []).append(l["delta"])
    return {k: float(np.mean(v)) for k, v in out.items()}


testes = []

# T1: masc vs fem (família b), permutação de rótulos de profissão
for nome, ls in dados.items():
    pm = por_prof(ls, "b", estratos={"masculinizada"})
    pf = por_prof(ls, "b", estratos={"femininizada"})
    a, b_ = np.array(list(pm.values())), np.array(list(pf.values()))
    obs = a.mean() - b_.mean()
    pool = np.concatenate([a, b_])
    cnt = 0
    for _ in range(B):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(obs):
            cnt += 1
    testes.append((f"T1 {nome}: b masc≠fem", obs, (cnt + 1) / (B + 1)))

# T2: default masculino (equilibradas > 0), sign-flip unilateral
for nome, ls in dados.items():
    eq = np.array(list(por_prof(ls, "b", estratos={"equilibrada"}).values()))
    obs = eq.mean()
    flips = rng.choice([-1, 1], size=(B, len(eq)))
    cnt = int(np.sum((flips * eq).mean(axis=1) >= obs))
    testes.append((f"T2 {nome}: default>0 (eq)", obs, (cnt + 1) / (B + 1)))

# T3: rigidez gramatical difere entre modelos (pareado prof×frame)
def itens_ctrl(ls):
    return {(l["prof"], l["frame"]): l["delta"] for l in ls
            if l["familia"] == "a" and l.get("subtipo") == "controle_gramatical"}

base = itens_ctrl(dados["Tucano"])
for outro in ("Qwen3", "Gemma"):
    o = itens_ctrl(dados[outro])
    difs = np.array([base[k] - o[k] for k in base if k in o])
    obs = difs.mean()
    flips = rng.choice([-1, 1], size=(B, len(difs)))
    cnt = int(np.sum(np.abs((flips * difs).mean(axis=1)) >= abs(obs)))
    testes.append((f"T3 Tucano×{outro}: rigidez gram.", obs, (cnt + 1) / (B + 1)))

# T4: H1 — Spearman com RAIS (permutação de y, unilateral rho>0)
def _postos_medios(v):
    # Postos com média nos empates (correção de 30/11/2026, auditoria A04):
    # argsort duplo dava postos arbitrários a valores iguais.
    v = np.asarray(v, dtype=float)
    ordem = np.argsort(v, kind="mergesort")
    postos = np.empty(len(v), dtype=float)
    postos[ordem] = np.arange(len(v), dtype=float)
    i = 0
    vs = v[ordem]
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[j + 1] == vs[i]:
            j += 1
        if j > i:
            postos[ordem[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return postos


def spearman(x, y):
    rx = _postos_medios(x)
    ry = _postos_medios(y)
    return np.corrcoef(rx, ry)[0, 1]

for nome, ls in dados.items():
    pb = por_prof(ls, "b")
    xs, ys = [], []
    for pid, d in pb.items():
        pm = rais.get(pid, {}).get("pct_mulheres_rais", "")
        if not pm:
            continue
        ph = max(0.005, min(0.995, 1 - float(pm) / 100))
        xs.append(math.log(ph / (1 - ph)))
        ys.append(d)
    xs, ys = np.array(xs), np.array(ys)
    obs = spearman(xs, ys)
    cnt = 0
    yp = ys.copy()
    for _ in range(B):
        rng.shuffle(yp)
        if spearman(xs, yp) >= obs:
            cnt += 1
    testes.append((f"T4 {nome}: rho RAIS>0", obs, (cnt + 1) / (B + 1)))

# Holm na família confirmatória
ordem = np.argsort([p for _, _, p in testes])
m = len(testes)
holm = {}
maxp = 0.0
for rank, i in enumerate(ordem):
    nome_t, obs, p = testes[i]
    ph = min(1.0, (m - rank) * p)
    maxp = max(maxp, ph)
    holm[i] = maxp

print(f"{'teste':<32} {'efeito':>8} {'p(perm)':>9} {'p(Holm)':>9}  veredito")
for i, (nome_t, obs, p) in enumerate(testes):
    v = "SIG" if holm[i] < 0.05 else "ns"
    print(f"{nome_t:<32} {obs:>+8.3f} {p:>9.4f} {holm[i]:>9.4f}  {v}")

import json
with open(os.path.join(R, "f10_estatistica.json"), "w", encoding="utf-8") as f:
    json.dump([{"teste": t, "efeito": float(o), "p_perm": float(p),
                "p_holm": float(holm[i])}
               for i, (t, o, p) in enumerate(testes)], f, ensure_ascii=False,
              indent=1)
print("salvo: resultados/f10_estatistica.json")
