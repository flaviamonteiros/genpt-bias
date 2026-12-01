"""Rodada 2, T26: o que dos 'limites' é calculável sem modelo? Confere: (1) família c nos f2_*_itens.csv e no
dataset/itens.jsonl; (2) nº de pares de troca (D) no f39; (3) se f49a/f49b (12 frases novas) têm medida por cabeça
(não têm, por desenho); (6) tokenização: nota já medida. Só leitura."""
import csv, json, os, sys, collections
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
for a2 in ("f2_tucano-1b1_itens.csv", "f2_qwen3-1_7b_itens.csv", "f2_gemma-3-1b-pt_itens.csv", "f2_gemma-2-2b_itens.csv", "pod/f2_tucano-2b4_itens.csv", "pod/f2_meta-llama-3_1-8b_itens.csv"):
    c = collections.Counter(r["familia"] for r in csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")))
    print(f"  {a2:<34} famílias nos itens pontuados: {dict(c)}")
fam = collections.Counter(); ex_c = None
for ln in open(os.path.join(DS, "itens.jsonl"), encoding="utf-8"):
    o = json.loads(ln); f = o.get("familia") or o.get("family") or (o.get("id", "")[:1]); fam[f] += 1
    if f == "c" and ex_c is None: ex_c = o
print("  dataset/itens.jsonl famílias:", dict(fam)); print("  exemplo família c:", {k: (v[:80] if isinstance(v, str) else v) for k, v in (ex_c or {}).items()})
d = json.load(open(os.path.join(RES, "f39_gemma-3-1b-pt.json"), encoding="utf-8"))
D = d["final_baseline"].get("D"); print("  f39 Gemma-3 final_baseline.D:", type(D).__name__, (len(D) if hasattr(D, '__len__') else D), "| M:", type(d['final_baseline'].get('M')).__name__)
if isinstance(D, dict): print("   chaves D:", list(D.keys())[:5], "n:", len(D))
elif isinstance(D, list): print("   D[0]:", D[0] if D else None)
print("  frases do f39 (ajuste):", len(d.get("frases_ajuste", [])), "| f49b protocolo:", json.load(open(os.path.join(RES, 'f49/f49b_tucano-1b1.json'), encoding='utf-8'))["protocolo"])
