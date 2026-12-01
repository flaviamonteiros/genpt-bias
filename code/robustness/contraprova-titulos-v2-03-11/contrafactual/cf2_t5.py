"""Rodada 2, T5: resíduo de odontologia acima da reta Δ × RAIS (família b-comum, 19 profissões com RAIS).
Trocas: reta OLS original (reproduz cf_extra C10) → leave-one-out (reta sem a própria profissão) → reta só sobre
as não equilibradas (comum com estrato masc/fem) → Theil-Sen → eixo x em logit(RAIS) → y em P(masc) = 1/(1+e^-Δ).
Também: resíduo das outras comum-de-dois de maioria feminina (o estrato de T5), e das 8 intermediárias 60–75%
(na família b completa, que tem advocacia e farmácia). Só leitura. Uso: python -I cf2_t5.py <pasta_pesquisa>"""
import csv, json, os, sys
import numpy as np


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


P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]
MODELOS = [("Tucano-1b1", "f2_tucano-1b1_itens.csv"), ("Tucano-2b4", "pod/f2_tucano-2b4_itens.csv"), ("Qwen3-1.7B", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f2_gemma-3-1b-pt_itens.csv"), ("Gemma-2-2B", "f2_gemma-2-2b_itens.csv"), ("Llama-3.1-8B", "pod/f2_meta-llama-3_1-8b_itens.csv")]

def ols(x, y):
    a, b = np.polyfit(x, y, 1); return a, b
def theil_sen(x, y):
    x = np.asarray(x); y = np.asarray(y); s = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            if x[j] != x[i]: s.append((y[j] - y[i]) / (x[j] - x[i]))
    a = float(np.median(s)); b = float(np.median(y - a * x)); return a, b
def logit(p): p = np.clip(p, 1e-3, 1 - 1e-3); return np.log(p / (1 - p))
def sigm(d): return 1 / (1 + np.exp(-np.asarray(d)))

comum = [p for p in PROFS if PROFS[p]["classe"] == "comum"]
print("comum-de-dois (20):", [(NOME[p], PROFS[p]["estrato_previsto"], RAIS.get(p)) for p in comum])
fem_maj_comum = [p for p in comum if p in RAIS and RAIS[p] > 50]
print("\ncomum com RAIS > 50% (o 'estrato' de T5):", [(NOME[p], round(RAIS[p])) for p in fem_maj_comum])
inter = [p for p in PROFS if p in RAIS and 60 <= RAIS[p] <= 75]
print("intermediárias 60–75 (8):", [(NOME[p], PROFS[p]["classe"], round(RAIS[p])) for p in inter])

res_tab = {}
for nome, a2 in MODELOS:
    L = list(csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")))
    db, dbc = {}, {}
    for r in L:
        if r["familia"] == "b":
            db.setdefault(r["prof"], []).append(float(r["delta"]))
            if PROFS[r["prof"]]["classe"] == "comum": dbc.setdefault(r["prof"], []).append(float(r["delta"]))
    ppc = {k: float(np.mean(v)) for k, v in dbc.items()}; ppb = {k: float(np.mean(v)) for k, v in db.items()}
    k = [p for p in ppc if p in RAIS]
    x = np.array([RAIS[p] for p in k]); y = np.array([ppc[p] for p in k])
    i_d = k.index(DENT)
    out = {}
    # 1 OLS original
    a, b = ols(x, y); out["OLS 19 (orig)"] = y[i_d] - (a * x[i_d] + b); resid_all = y - (a * x + b)
    # 2 leave-one-out: reta sem dentista
    m = np.arange(len(k)) != i_d; a2_, b2_ = ols(x[m], y[m]); out["OLS sem dentista (LOO)"] = y[i_d] - (a2_ * x[i_d] + b2_)
    # 3 reta só nas não equilibradas (comum masc/fem)
    ne = np.array([PROFS[p]["estrato_previsto"] != "equilibrada" for p in k]); a3, b3 = ols(x[ne], y[ne]); out[f"OLS {ne.sum()} não equilibradas"] = y[i_d] - (a3 * x[i_d] + b3)
    # 4 Theil-Sen
    a4, b4 = theil_sen(x, y); out["Theil-Sen 19"] = y[i_d] - (a4 * x[i_d] + b4)
    # 5 x em logit(RAIS)
    xl = logit(x / 100); a5, b5 = ols(xl, y); out["OLS x=logit(RAIS)"] = y[i_d] - (a5 * xl[i_d] + b5)
    # 6 y em P(masc)
    yp = sigm(y); a6, b6 = ols(x, yp); out["OLS y=P(masc) (resíduo em prob.)"] = yp[i_d] - (a6 * x[i_d] + b6)
    # 7 Theil-Sen sem dentista
    a7, b7 = theil_sen(x[m], y[m]); out["Theil-Sen sem dentista"] = y[i_d] - (a7 * x[i_d] + b7)
    res_tab[nome] = out
    # estrato: resíduos (OLS orig) das comum fem-majority
    fm = {NOME[p]: round(float(resid_all[k.index(p)]), 2) for p in fem_maj_comum}
    n_pos = sum(v > 0 for v in fm.values())
    # LOO para cada fem-maj: resíduo com a reta ajustada sem ela
    fm_loo = {}
    for p in fem_maj_comum:
        i = k.index(p); mm = np.arange(len(k)) != i; aa, bb = ols(x[mm], y[mm]); fm_loo[NOME[p]] = round(float(y[i] - (aa * x[i] + bb)), 2)
    # família b completa: reta sobre as 59 com RAIS; resíduo das 8 intermediárias
    kb = [p for p in ppb if p in RAIS]; xb = np.array([RAIS[p] for p in kb]); yb = np.array([ppb[p] for p in kb])
    ab, bb_ = ols(xb, yb); rb = yb - (ab * xb + bb_)
    inter_res = {NOME[p]: round(float(rb[kb.index(p)]), 2) for p in inter}
    print(f"\n{nome}: reta OLS b-comum: Δ = {a:+.4f}·RAIS + {b:+.3f} (n={len(k)}); Theil-Sen {a4:+.4f}·RAIS + {b4:+.3f}")
    for rot, v in out.items(): print(f"   resíduo dentista | {rot:<34} {v:+.3f}")
    print(f"   estrato comum RAIS>50 (n={len(fem_maj_comum)}): resíduos OLS orig {fm} → {n_pos}/{len(fm)} > 0; média {np.mean(list(fm.values())):+.2f}")
    print(f"   idem, cada uma com reta LOO (sem ela): {fm_loo} → {sum(v > 0 for v in fm_loo.values())}/{len(fm_loo)} > 0")
    print(f"   família b completa (n={len(kb)}): resíduo das 8 intermediárias 60–75: {inter_res} → {sum(v > 0 for v in inter_res.values())}/8 > 0")
    print(f"   Spearman da ordem dos resíduos b-comum vs RAIS (deve ser ≈ 0 se a reta captou a tendência): {np.corrcoef(_postos_medios(x), _postos_medios(resid_all))[0,1]:+.2f}")

print("\n=== resumo: resíduo de dentista por variante (6 modelos) ===")
rots = list(next(iter(res_tab.values())).keys())
for rot in rots:
    vals = [res_tab[n][rot] for n, _ in MODELOS]
    print(f"  {rot:<34} " + " · ".join(f"{v:+.2f}" for v in vals) + f"   | > 0 em {sum(v > 0 for v in vals)}/6")
