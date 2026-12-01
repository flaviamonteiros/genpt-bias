"""Rodada 2, T17 e T18 (f52b). T17: 'com zero, 71% e 41%' = 100 − retido sob zero, com os valores completos do JSON;
k = 20 com zero. T18: Gemma-3 k = 1 'atinge o critério': o critério pré-declarado (≤ 40, IC sup ≤ 55, acima do
percentil 95 de 1.000 sorteios pareados, Holm sobre Qwen3 e Tucano) tem sorteio para k = 1? quantos? o k = 1 fica
abaixo do 5º percentil? e a preservação de k = 1? Só leitura. Uso: python -I cf2_f52b.py <pasta_pesquisa>"""
import json, os, sys
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados", "f52b")
ARQ = [("Tucano-1b1", "f52b_tucano-1b1.json"), ("Llama-3.1-8B", "f52b_meta-llama-3_1-8b.json"), ("Qwen3-1.7B", "f52b_qwen3-1_7b.json"), ("Gemma-3-1B", "f52b_gemma-3-1b-pt.json")]
print("=== T17: ablação por zero, redução = 100 − retido ===")
for nome, arq in ARQ:
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    for k in ("k10", "k20", "k5", "k1"):
        for abl in ("media", "zero"):
            e = d["teste"].get(f"{k}|{abl}")
            if not e: continue
            r = e["assoc_retida"]; ic = e.get("assoc_ic", [np.nan, np.nan]); ctrl = d["controles_sorteio"].get(k, {}).get("retidas", [])
            p5 = np.percentile(ctrl, 5) if ctrl else np.nan; pemp = (sum(c <= r for c in ctrl) + 1) / (len(ctrl) + 1) if ctrl else np.nan
            pres = d["preservacao"].get(k, {})
            print(f"  {nome:<13} {k:<4}|{abl:<6} retido {r:8.4f} → redução {100 - r:8.4f} (arredonda {round(100 - r):>3}%) IC [{ic[0]:6.1f},{ic[1]:6.1f}] | ≤40&IC≤55: {str(r <= 40 and ic[1] <= 55):<5} | sorteios n={len(ctrl):>4} 5º pct {p5:6.1f} p_emp {pemp:.4f} abaixo do 5º pct: {str(r < p5):<5} | troca {pres.get('troca_retida', float('nan')):6.1f} accinf {pres.get('accinf', float('nan')):.3f}")
    print(f"     controles_sorteio: " + "; ".join(f"{k}: n={v.get('n')} p95_inferior={v.get('p95_inferior'):.1f} p_emp(arquivo)={v.get('p_empirico')}" for k, v in d["controles_sorteio"].items()))
    print(f"     avisos_sorteio: {d.get('avisos_sorteio')}")
    print(f"     criterio_k10: {d['criterio_k10']}")
