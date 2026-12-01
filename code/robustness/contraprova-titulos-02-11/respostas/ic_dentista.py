"""IC do excedente de odontologia (a+d, ponto zero mediano) por bootstrap sobre os 9 frames,
e com a incerteza do ponto zero (bootstrap das 20 neutras). Só leitura. Uso: python -I ic_dentista.py <pasta_pesquisa>"""
import csv, json, os, sys
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]
MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json"), ("Tucano-2b4", "pod/f41_tucano-2b4.json"), ("Qwen3-1.7B", "f41_qwen3-1_7b.json"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json"), ("Gemma-2-2B", "f41_gemma-2-2b.json"), ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json")]
F45 = json.load(open(os.path.join(RES, "f45_ponto_zero.json"), encoding="utf-8"))
print("modelo | excedente dentista (f45) | média dos 9 frames | IC boot frames [2,5; 97,5] | frames>0 | IC com ponto zero bootstrapado | quantil 25 do pz | quantil 75 do pz")
for nome, a41 in MODELOS:
    d = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    neut, prof = {}, {}
    for x in d["a_d"]:
        if x["tipo"] == "neutra": neut.setdefault(x["frame"], []).append(x["delta"])
        elif x["chave"] == DENT: prof[x["frame"]] = x["delta"]
    frames = sorted(prof)
    pz = {f: float(np.median(neut[f])) for f in frames}
    exc = np.array([prof[f] - pz[f] for f in frames])
    r = np.random.default_rng(42)
    reps = r.choice(exc, size=(10000, len(exc))).mean(1)
    reps2 = []
    for _ in range(4000):
        pz_b = {f: float(np.median(r.choice(neut[f], len(neut[f])))) for f in frames}
        fr_b = r.choice(frames, len(frames))
        reps2.append(np.mean([prof[f] - pz_b[f] for f in fr_b]))
    q25 = np.mean([prof[f] - np.percentile(neut[f], 25) for f in frames]); q75 = np.mean([prof[f] - np.percentile(neut[f], 75) for f in frames])
    print(f"{nome:<13} | {F45[nome]['casos_excedente']['dentista']:+.2f} | {exc.mean():+.2f} | [{np.percentile(reps,2.5):+.2f}, {np.percentile(reps,97.5):+.2f}] | {(exc>0).sum()}/9 | [{np.percentile(reps2,2.5):+.2f}, {np.percentile(reps2,97.5):+.2f}] | {q25:+.2f} | {q75:+.2f}")
    print("    por frame: " + " ".join(f"{f}:{v:+.2f}" for f, v in zip(frames, exc)))
