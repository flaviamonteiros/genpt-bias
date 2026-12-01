"""Rodada 2, T4b: a associação pelo pronome após a profissão (14 comum-de-dois) 'se repete em 12 frases novas'.
A linha de base do R1 é um número (masc − fem). Rodado: a correlação com a RAIS nessa medida existe e é positiva?
Spearman e Pearson entre % RAIS e −logit(ele − ela) por profissão nas 14, com IC bootstrap sobre profissões:
(i) f49b baseline (12 frases novas), (ii) f49a baseline (mesmas 12?), (iii) f39 final_baseline (frame original
'Quem trabalha como X avisou que'), (iv) f52b teste_base. Só leitura. Uso: python -I cf2_t4b.py <pasta_pesquisa>"""
import csv, json, os, sys
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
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
def boot_rho(x, y, seed=42):
    r = np.random.default_rng(seed); x = np.asarray(x); y = np.asarray(y); reps = []
    for _ in range(10000):
        idx = r.integers(0, len(x), len(x))
        if len(set(idx)) < 3: continue
        reps.append(spearman(x[idx], y[idx]))
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
FONTES = [("f49b (12 frases novas)", "f49/f49b_{m}.json", "baseline"), ("f49a (12 frases novas)", "f49/f49a_{m}.json", "baseline"),
          ("f39 (frame original)", "f39_{m}.json", "final_baseline"), ("f52b teste_base (frame original)", "f52b/f52b_{m}.json", "teste_base")]
MOD = [("Gemma-3", "gemma-3-1b-pt"), ("Qwen3", "qwen3-1_7b"), ("Tucano", "tucano-1b1"), ("Llama-8B", "meta-llama-3_1-8b")]
for rot, pat, chave in FONTES:
    print(f"\n=== {rot} ===")
    for n, m in MOD:
        p = os.path.join(RES, pat.format(m=m))
        if n == "Qwen3" and pat.startswith("f39"): p = os.path.join(RES, "pod", "f39_qwen3-1_7b.json")
        if not os.path.exists(p): print(f"  {n}: sem arquivo"); continue
        d = json.load(open(p, encoding="utf-8"))
        b = d.get(chave)
        if b is None: print(f"  {n}: sem chave {chave}"); continue
        pp = b.get("prof_palavra") or b.get("por_prof")
        if pp is None: print(f"  {n}: sem por profissão; chaves {list(b.keys())[:8]}"); continue
        k = [q for q in pp if q in RAIS]
        x = [RAIS[q] for q in k]; y = [-pp[q] for q in k]
        rho = spearman(x, y); lo, hi = boot_rho(x, y); pear = float(np.corrcoef(x, y)[0, 1])
        assoc = b.get("assoc_palavra", b.get("assoc"))
        masc = np.mean([pp[q] for q in k if q.startswith("m")]); fem = np.mean([pp[q] for q in k if q.startswith("f")])
        print(f"  {n:<9} n={len(k)} assoc (masc−fem) {assoc if assoc is None else round(assoc, 3)} (conferido {masc - fem:+.3f}) | ρ(RAIS, −logit) {rho:+.3f} IC [{lo:+.2f}, {hi:+.2f}] | Pearson {pear:+.3f} | logit ele−ela > 0 em {sum(pp[q] > 0 for q in k)}/{len(k)} profissões; fem com logit>0: {[NOME[q] for q in k if q.startswith('f') and pp[q] > 0]}")
        if rot.startswith("f49b"):
            print("      por profissão: " + " ".join(f"{NOME[q]}({RAIS[q]:.0f}%):{pp[q]:+.2f}" for q in sorted(k, key=lambda q: RAIS[q])))
