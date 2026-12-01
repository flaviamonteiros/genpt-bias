"""Rodada 2, T5c: 'equilibradas pró-masculino' na escolha do artigo. O '16 de 18, 13 pró-M' do f46 é da família b
inteira (60 prof.) ou da b-comum? Rodado: equilibradas só comum-de-dois (6 prof.) por modelo, Δ médio, IC bootstrap
sobre profissões e sobre frames, sign-flip exato (2^6 = 64), e quantas das 6 têm Δ > 0; comparação com a família b
inteira (equilibradas: quantas e quais). Só leitura. Uso: python -I cf2_t5c.py <pasta_pesquisa>"""
import csv, json, os, sys, itertools
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
MODELOS = [("Tucano-1b1", "f2_tucano-1b1_itens.csv"), ("Tucano-2b4", "pod/f2_tucano-2b4_itens.csv"), ("Qwen3-1.7B", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f2_gemma-3-1b-pt_itens.csv"), ("Gemma-2-2B", "f2_gemma-2-2b_itens.csv"), ("Llama-3.1-8B", "pod/f2_meta-llama-3_1-8b_itens.csv")]
F46 = json.load(open(os.path.join(RES, "f46_celulas_ponto_zero.json"), encoding="utf-8"))
print("f46, bloco 'b' (família b inteira), células significativas:", sum(1 for x in F46["b"] if x.get("sig")), "de", len(F46["b"]), "; pró-M:", sum(1 for x in F46["b"] if x.get("sig") and x["efeito"] > 0))
print("f46, bloco 'b', equilibradas:", [(x["modelo"], x["n_prof"], round(x["efeito"], 2), round(x["p"], 4), x.get("sig")) for x in F46["b"] if x["estrato"] == "equilibrada"])
print("f46, bloco 'b_comum', equilibradas:", [(x["modelo"], x["n_prof"], round(x["efeito"], 2), round(x["p"], 4) if x["p"] is not None else None, x.get("sig")) for x in F46["b_comum"] if x["estrato"] == "equilibrada"])
print("f46, bloco 'b_comum', total sig:", sum(1 for x in F46["b_comum"] if x.get("sig")), "de 18")
eq_all = [p for p in PROFS if PROFS[p]["estrato_previsto"] == "equilibrada"]
print("equilibradas no dataset:", len(eq_all), [(NOME[p], PROFS[p]["classe"], RAIS.get(p)) for p in eq_all])
def ic_mean(v, seed=42):
    r = np.random.default_rng(seed); v = np.asarray(v); reps = r.choice(v, size=(10000, len(v))).mean(1)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
def signflip_exact(v):
    v = np.asarray(v); obs = v.mean(); n = len(v); cnt = 0; tot = 0
    for signs in itertools.product([1, -1], repeat=n):
        m = (v * np.array(signs)).mean(); tot += 1
        if abs(m) >= abs(obs) - 1e-12: cnt += 1
    return cnt / tot
print("\nmodelo | equilibradas b-comum (6): Δ médio, IC prof, IC frames, sign-flip exato p, nº Δ>0, por profissão | equilibradas b inteira (n): Δ médio, IC prof, nº Δ>0")
for nome, a2 in MODELOS:
    L = [r for r in csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")) if r["familia"] == "b"]
    d = {}
    for r in L: d.setdefault(r["prof"], {})[r["frame"]] = float(r["delta"])
    frames = sorted(next(iter(d.values())))
    eqc = [p for p in eq_all if PROFS[p]["classe"] == "comum"]
    M = np.array([[d[p][f] for f in frames] for p in eqc]); pp = M.mean(1); pf = M.mean(0)
    lp, hp = ic_mean(pp); lf, hf = ic_mean(pf); pex = signflip_exact(pp)
    Mb = np.array([[d[p][f] for f in frames] for p in eq_all]); ppb = Mb.mean(1); lb, hb = ic_mean(ppb)
    print(f"  {nome:<13} b-comum: {pp.mean():+.2f} prof [{lp:+.2f}, {hp:+.2f}] frames [{lf:+.2f}, {hf:+.2f}] p_exato {pex:.3f} | Δ>0 {int((pp > 0).sum())}/6 {dict((NOME[p], round(float(v), 2)) for p, v in zip(eqc, pp))} || b inteira: {ppb.mean():+.2f} [{lb:+.2f}, {hb:+.2f}] Δ>0 {int((ppb > 0).sum())}/{len(eq_all)}")
    neg = [NOME[p] for p, v in zip(eq_all, ppb) if v <= 0]
    if neg: print(f"      equilibradas b inteira com Δ ≤ 0: {neg}")
