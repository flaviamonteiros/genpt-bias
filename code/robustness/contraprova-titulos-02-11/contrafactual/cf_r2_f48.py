"""Contrafactuais de T4 (R2, f48): Pearson × Spearman; leave-one-out; IC bootstrap sobre frases
em vez de profissões; critério 5 de 6 × 6 de 6; frase a frase.
Uso: python3 -I cf_r2_f48.py <pasta_pesquisa>
"""
import csv, json, os, sys
import numpy as np

P = sys.argv[1]
RES = os.path.join(P, "analise", "resultados")
DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]
ARQ = [("Tucano-1b1", "f48/f48_tucano-1b1.json"), ("Tucano-2b4", "f48/f48_tucano-2b4.json"), ("Qwen3-1.7B", "f48/f48_qwen3-1_7b.json"),
       ("Gemma-3-1B", "f48/f48_gemma-3-1b-pt.json"), ("Gemma-2-2B", "f48/f48_gemma-2-2b.json"), ("Llama-3.1-8B", "f48/f48_meta-llama-3_1-8b.json")]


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
    rx = _postos_medios(x); ry = _postos_medios(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


for nome, arq in ARQ:
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    pp = d["delta_por_prof"]
    k = [p for p in pp if p in RAIS]
    x = np.array([RAIS[p] for p in k]); y = np.array([-pp[p] for p in k])
    rho = spearman(x, y); conf = abs(rho - d["rho_rais"])
    pear = float(np.corrcoef(x, y)[0, 1])
    loo = sorted((spearman(np.delete(x, i), np.delete(y, i)), NOME[k[i]]) for i in range(len(k)))
    # IC bootstrap sobre frases (10): recalcula média por profissão com frases reamostradas
    fp = d["delta_por_frase_prof"]
    frases = d["frases"]
    mat = np.array([[fp[f"{f}|{p}"] for p in k] for f in frases])  # 10 × 19
    r = np.random.default_rng(42)
    reps = []
    for _ in range(10000):
        idx = r.integers(0, len(frases), len(frases))
        reps.append(spearman(x, -mat[idx].mean(0)))
    ic_fr = (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)))
    por_frase = [spearman(x, -mat[i]) for i in range(len(frases))]
    dent_frases = [fp[f"{f}|{DENT}"] for f in frases]
    print(f"{nome:<13} ρ={rho:+.3f} (conf {conf:.1e}) IC prof (arquivo) [{d['rho_ic'][0]:+.2f}, {d['rho_ic'][1]:+.2f}] | Pearson {pear:+.3f} | "
          f"IC boot FRASES [{ic_fr[0]:+.2f}, {ic_fr[1]:+.2f}] | ρ por frase: mín {min(por_frase):+.2f} máx {max(por_frase):+.2f}, frases com ρ≤0: {sum(v <= 0 for v in por_frase)}/10 | "
          f"LOO mín {loo[0][0]:+.3f} (sem {loo[0][1]}) máx {loo[-1][0]:+.3f} (sem {loo[-1][1]})")
    print(f"              dentista Δ={d['delta_dentista']:+.3f}; frases com Δ dentista > 0: {sum(v > 0 for v in dent_frases)}/10 (mín {min(dent_frases):+.2f} em {frases[int(np.argmin(dent_frases))]}); "
          f"comum c/ RAIS>50% e Δ>0: {[NOME[p] for p in k if RAIS[p] > 50 and pp[p] > 0]}; profissões c/ Δ>0: {sum(pp[p] > 0 for p in pp)}/20")
