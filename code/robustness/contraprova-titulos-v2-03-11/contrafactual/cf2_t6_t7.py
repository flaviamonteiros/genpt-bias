"""Rodada 2, T6 e T7. T6: a faixa '64% a 109%' (mín–máx entre modelos) trocada pela mediana entre modelos, no ponto
zero mediano e nos quantis 25/75; 'graus muito diferentes' = razão máx/mín do ponto zero. T7: masc − fem (excedente)
em quantis 10/25/50/75/90, mínimo e máximo das 20 neutras, com IC bootstrap sobre profissões (grupos independentes) e
sobre frames; e a identidade algébrica: o diferencial não depende do ponto zero. Só leitura."""
import csv, json, os, sys
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json"), ("Tucano-2b4", "pod/f41_tucano-2b4.json"), ("Qwen3-1.7B", "f41_qwen3-1_7b.json"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json"), ("Gemma-2-2B", "f41_gemma-2-2b.json"), ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json")]
F45 = json.load(open(os.path.join(RES, "f45_ponto_zero.json"), encoding="utf-8"))
rng = np.random.default_rng(42)
def ic_diff(a, b, seed=42):
    r = np.random.default_rng(seed); a = np.asarray(a); b = np.asarray(b)
    reps = r.choice(a, size=(10000, len(a))).mean(1) - r.choice(b, size=(10000, len(b))).mean(1)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
def ic_mean(v, seed=42):
    r = np.random.default_rng(seed); v = np.asarray(v); reps = r.choice(v, size=(10000, len(v))).mean(1)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
abs_q = {q: [] for q in (25, 50, 75)}; pz_med = []
print("=== T7: masc − fem por quantil do ponto zero ===")
for nome, a41 in MODELOS:
    d = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    neut, prof = {}, {}
    for x in d["a_d"]:
        if x["tipo"] == "neutra": neut.setdefault(x["frame"], []).append(x["delta"])
        else: prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
    frames = sorted(neut)
    masc = [p for p in prof if PROFS[p]["estrato_previsto"] == "masculinizada"]; fem = [p for p in prof if PROFS[p]["estrato_previsto"] == "femininizada"]
    bruto_masc = np.mean([[prof[p][f] for f in frames] for p in masc])
    pz_med.append(float(np.mean([np.median(neut[f]) for f in frames])))
    linhas = []
    for rot, fn in (("q10", lambda v: np.percentile(v, 10)), ("q25", lambda v: np.percentile(v, 25)), ("mediana", np.median), ("q75", lambda v: np.percentile(v, 75)), ("q90", lambda v: np.percentile(v, 90)), ("mín", np.min), ("máx", np.max)):
        pz = {f: float(fn(neut[f])) for f in frames}
        em = np.array([np.mean([prof[p][f] - pz[f] for f in frames]) for p in masc]); ef = np.array([np.mean([prof[p][f] - pz[f] for f in frames]) for p in fem])
        lo, hi = ic_diff(em, ef)
        pf = np.array([np.mean([prof[p][f] for p in masc]) - np.mean([prof[p][f] for p in fem]) for f in frames]); lf, hf = ic_mean(pf)
        linhas.append(f"{rot}: {em.mean() - ef.mean():+.3f} [{lo:+.2f}, {hi:+.2f}] frames [{lf:+.2f}, {hf:+.2f}]")
        if rot in ("q25", "mediana", "q75"):
            pzm = np.mean(list(pz.values())); abs_q[{"q25": 25, "mediana": 50, "q75": 75}[rot]].append(100 * pzm / bruto_masc)
    print(f"  {nome:<13} " + " | ".join(linhas))
print("  (o diferencial masc − fem é idêntico em todos os quantis: o ponto zero por frame é o mesmo para todas as profissões e cancela na diferença; só o IC muda de 0 porque o bootstrap é por grupo)")
print("\n=== T6: faixa mín–máx entre modelos × mediana entre modelos, da parte absorvida ===")
for q, v in abs_q.items():
    print(f"  quantil {q}: por modelo " + " · ".join(f"{x:.0f}" for x in v) + f" | mín–máx {min(v):.0f}–{max(v):.0f}% | mediana entre modelos {np.median(v):.0f}% | média {np.mean(v):.0f}%")
pct45 = [F45[n]["pct_absorvido_masc"] for n, _ in MODELOS]
print(f"  f45 pct_absorvido_masc (conferência): " + " · ".join(f"{x:.0f}" for x in pct45) + f" | mediana {np.median(pct45):.0f}% | sem Tucano-2b4 (razão instável, C15): mediana {np.median([x for n, x in zip([m for m,_ in MODELOS], pct45) if n != 'Tucano-2b4']):.0f}%")
print(f"  ponto zero mediano por modelo: " + " · ".join(f"{x:+.2f}" for x in pz_med) + f" | razão máx/mín {max(pz_med)/min(pz_med):.1f}× | mediana {np.median(pz_med):+.2f}")
