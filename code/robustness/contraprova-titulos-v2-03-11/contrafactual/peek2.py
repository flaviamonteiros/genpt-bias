import json, os, sys, csv
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados")
def shape(o, depth=0, maxd=3):
    pad = "  " * depth
    if isinstance(o, dict):
        ks = list(o.keys())
        print(pad + f"dict({len(ks)}): {ks[:12]}")
        if depth < maxd:
            for k in ks[:4]:
                print(pad + f" [{k}]"); shape(o[k], depth + 1, maxd)
    elif isinstance(o, list):
        print(pad + f"list({len(o)})")
        if o and depth < maxd: shape(o[0], depth + 1, maxd)
    else:
        print(pad + repr(o)[:100])
for arq in ["f49/f49b_tucano-1b1.json", "f52b/f52b_gemma-3-1b-pt.json", "f41_tucano-1b1.json", "f45_ponto_zero.json", "f46_celulas_ponto_zero.json", "f42_h1_por_familia.json"]:
    print("\n=====", arq)
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    shape(d, 0, 2)
# f49b detalhe
d = json.load(open(os.path.join(RES, "f49/f49b_tucano-1b1.json"), encoding="utf-8"))
print("\n--- f49b baseline:"); shape(d["baseline"], 0, 3)
print("--- f49b r1_veredito keys:", list(d["r1_veredito"].keys()))
k0 = list(d["teste"].keys())[0]; print("--- f49b teste[", k0, "]:"); shape(d["teste"][k0], 0, 2)
# f39 teste entry
d39 = json.load(open(os.path.join(RES, "pod/f39_qwen3-1_7b.json"), encoding="utf-8"))
print("\n--- f39 qwen keys:", list(d39.keys()))
k0 = [k for k in d39["teste"] if not k.startswith("CTRL")][0]; print("teste[", k0, "]:"); shape(d39["teste"][k0], 0, 2)
print("baseline:"); shape(d39.get("final_baseline") or d39.get("baseline"), 0, 2)
# f52b controles_sorteio
d52 = json.load(open(os.path.join(RES, "f52b/f52b_gemma-3-1b-pt.json"), encoding="utf-8"))
print("\n--- f52b controles_sorteio keys:", list(d52["controles_sorteio"].keys()))
for k, v in d52["controles_sorteio"].items():
    print(k, type(v), list(v.keys()) if isinstance(v, dict) else len(v), (len(v.get("retidas", [])) if isinstance(v, dict) else ""))
print("teste keys:", list(d52["teste"].keys()))
print("preservacao keys:", list(d52["preservacao"].keys()))
print("criterio_k10:", d52.get("criterio_k10"))
print("outras chaves:", [k for k in d52.keys()])
# f2 csv columns
r = next(csv.DictReader(open(os.path.join(RES, "f2_tucano-1b1_itens.csv"), encoding="utf-8")))
print("\n--- f2 csv cols:", list(r.keys())); print(r)
r = next(csv.DictReader(open(os.path.join(P, "dataset", "ocupacoes.csv"), encoding="utf-8")))
print("--- ocupacoes cols:", list(r.keys())); print(r)
