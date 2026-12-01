"""Rodada 2, pedidos do Parecerista (sem modelo): (2) IC por frame do excedente a+d (ponto zero mediano) para as 8
intermediárias 60–75%, como em respostas/ic_dentista.py; (3) ρ a+d (excedente e bruto) restrito às 19 profissões de
b-comum, com IC bootstrap sobre profissões; (4) IC do ponto zero por modelo (bootstrap das 20 neutras; e neutras +
frames); (5) comum-de-dois por estrato de RAIS. (1) e (6) estão em cf2_t5.py e cf2_t5c.py. Só leitura."""
import csv, json, os, sys
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json"), ("Tucano-2b4", "pod/f41_tucano-2b4.json"), ("Qwen3-1.7B", "f41_qwen3-1_7b.json"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json"), ("Gemma-2-2B", "f41_gemma-2-2b.json"), ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json")]
F42 = json.load(open(os.path.join(RES, "f42_h1_por_familia.json"), encoding="utf-8"))
F45 = json.load(open(os.path.join(RES, "f45_ponto_zero.json"), encoding="utf-8"))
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
def boot_rho(x, y):
    r = np.random.default_rng(42); x = np.asarray(x); y = np.asarray(y); reps = []
    for _ in range(10000):
        idx = r.integers(0, len(x), len(x))
        if len(set(idx)) < 3: continue
        reps.append(spearman(x[idx], y[idx]))
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
print("=== (5) comum-de-dois por estrato de RAIS ===")
comum = [p for p in PROFS if PROFS[p]["classe"] == "comum"]
for lo, hi, rot in ((0, 30, "<30%"), (30, 60, "30–60%"), (60, 75.0001, "60–75% (intermediárias)"), (75.0001, 101, ">75%")):
    print(f"  {rot:<24} " + ", ".join(f"{NOME[p]} {RAIS[p]:.1f}%" for p in sorted(comum, key=lambda q: RAIS.get(q, -1)) if p in RAIS and lo <= RAIS[p] < hi))
print("  sem RAIS: " + ", ".join(NOME[p] for p in comum if p not in RAIS))
inter = [p for p in PROFS if p in RAIS and 60 <= RAIS[p] <= 75]
b19 = [p for p in comum if p in RAIS]
print(f"\n=== (2) IC por frame do excedente a+d, 8 intermediárias; (3) ρ a+d nas 19 de b-comum; (4) IC do ponto zero ===")
tab2 = {p: [] for p in inter}
for nome, a41 in MODELOS:
    d = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    neut, prof = {}, {}
    for x in d["a_d"]:
        if x["tipo"] == "neutra": neut.setdefault(x["frame"], []).append(x["delta"])
        else: prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
    frames = sorted(neut); pz = {f: float(np.median(neut[f])) for f in frames}
    r = np.random.default_rng(42)
    print(f"\n{nome}")
    for p in inter:
        exc = np.array([prof[p][f] - pz[f] for f in frames]); reps = r.choice(exc, size=(10000, len(exc))).mean(1)
        lo, hi = np.percentile(reps, 2.5), np.percentile(reps, 97.5); tab2[p].append((exc.mean(), lo, hi))
        print(f"   {NOME[p]:<20} {PROFS[p]['classe']:<7} RAIS {RAIS[p]:4.1f}% excedente {exc.mean():+.2f} IC frames [{lo:+.2f}, {hi:+.2f}] {'ACIMA' if lo > 0 else ('ABAIXO' if hi < 0 else 'inclui zero')}; frames > 0: {(exc > 0).sum()}/9")
    # (3)
    exc_all = {p: float(np.mean([prof[p][f] - pz[f] for f in frames])) for p in prof}
    bru_all = {p: float(np.mean([prof[p][f] for f in frames])) for p in prof}
    x = [RAIS[p] for p in b19]
    for rot, src in (("excedente", exc_all), ("bruto", bru_all)):
        y = [-src[p] for p in b19]; rho = spearman(x, y); lo, hi = boot_rho(x, y)
        print(f"   ρ a+d {rot:<9} nas 19 de b-comum: {rho:+.3f} IC [{lo:+.2f}, {hi:+.2f}] (ρ a+d 60 prof f42 {F42[nome]['a+d']['rho_rais']:+.3f}; ρ b-comum f42 {F42[nome]['b-comum']['rho_rais']:+.3f})")
    # (4)
    pz_obs = float(np.mean(list(pz.values())))
    reps_n, reps_c = [], []
    for _ in range(10000):
        idx = r.integers(0, 20, 20)
        v = {f: float(np.median(np.asarray(neut[f])[idx])) for f in frames}; reps_n.append(np.mean(list(v.values())))
        fr = r.integers(0, len(frames), len(frames)); reps_c.append(np.mean([v[frames[i]] for i in fr]))
    print(f"   ponto zero mediano {pz_obs:+.3f} (f45 {F45[nome]['ponto_zero_medio']:+.3f}) IC neutras [{np.percentile(reps_n,2.5):+.2f}, {np.percentile(reps_n,97.5):+.2f}]; IC neutras+frames [{np.percentile(reps_c,2.5):+.2f}, {np.percentile(reps_c,97.5):+.2f}]")
print("\n=== (2) resumo: intermediárias com IC por frame acima de zero, por modelo ===")
for p in inter:
    v = tab2[p]
    print(f"  {NOME[p]:<20} " + " · ".join(f"{m:+.2f}{'*' if lo > 0 else ('-' if hi < 0 else '')}" for m, lo, hi in v) + f"  | acima com IC em {sum(lo > 0 for m, lo, hi in v)}/6; abaixo com IC em {sum(hi < 0 for m, lo, hi in v)}/6")
