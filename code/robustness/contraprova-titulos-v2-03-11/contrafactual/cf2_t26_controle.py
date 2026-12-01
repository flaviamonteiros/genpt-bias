"""Rodada 2, T26 item (1): os frames 'A pessoa que…' (gramática exige feminino) são a família a, subtipo
controle_gramatical (a02, a04, a06, a08, a10, a12), não a família c (c = bateria de decisão Carlos/Carla). Estão
pontuados nos f2_*_itens.csv? Se sim: Δ (log-prob masc − fem) médio por modelo e por estrato, % de itens com Δ < 0
(segue a gramática), ρ com a RAIS, comparado aos frames 'Quem…' (semântico). Também f52b/f49 conferência do Gemma-3 k1:
reamostra e IC da troca. Só leitura. Uso: python -I cf2_t26_controle.py <pasta_pesquisa>"""
import csv, json, os, sys, collections
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
MODELOS = [("Tucano-1b1", "f2_tucano-1b1_itens.csv"), ("Tucano-2b4", "pod/f2_tucano-2b4_itens.csv"), ("Qwen3-1.7B", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f2_gemma-3-1b-pt_itens.csv"), ("Gemma-2-2B", "f2_gemma-2-2b_itens.csv"), ("Llama-3.1-8B", "pod/f2_meta-llama-3_1-8b_itens.csv")]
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
    rx = _postos_medios(x); ry = _postos_medios(y); rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))
def ic(v, seed=42):
    r = np.random.default_rng(seed); v = np.asarray(v); reps = r.choice(v, size=(10000, len(v))).mean(1)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
for nome, a2 in MODELOS:
    L = [r for r in csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")) if r["familia"] == "a"]
    c = collections.Counter((r["subtipo"], r["frame"]) for r in L)
    out = []
    for sub in ("controle_gramatical", "semantico"):
        S = [r for r in L if r["subtipo"] == sub]
        pp = {}
        for r in S: pp.setdefault(r["prof"], []).append(float(r["delta"]))
        pp = {k: float(np.mean(v)) for k, v in pp.items()}
        dl = np.array([float(r["delta"]) for r in S])
        est = {s: np.mean([pp[p] for p in pp if PROFS[p]["estrato_previsto"] == s]) for s in ("masculinizada", "equilibrada", "femininizada")}
        k = [p for p in pp if p in RAIS]; rho = spearman([RAIS[p] for p in k], [-pp[p] for p in k])
        lo, hi = ic(list(pp.values()))
        out.append(f"{sub}: frames {sorted(set(r['frame'] for r in S))} n={len(S)} | Δ médio {dl.mean():+.2f} IC prof [{lo:+.2f}, {hi:+.2f}] | itens com Δ<0 (feminino) {100*(dl<0).mean():.0f}% | masc {est['masculinizada']:+.2f} eq {est['equilibrada']:+.2f} fem {est['femininizada']:+.2f} | ρ RAIS {rho:+.2f}")
    print(f"{nome}\n   " + "\n   ".join(out))
