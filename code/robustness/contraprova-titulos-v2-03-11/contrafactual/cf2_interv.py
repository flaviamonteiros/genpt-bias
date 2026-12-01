"""Rodada 2, T13 e T16 (f39 pod Qwen3, f40e2, f49a/f49b). T13: 'remoção parcial ≤ 50% com preservação existe em 11
configurações' no Qwen3: sob 50/sem IC/90/85/95 (como na v2), sob 50/65/90/85/95, sob 40/55/90/85/95; e se essas são
específicas (abaixo de todas as 10 aleatórias; abaixo da mediana). T16: cláusulas exatas do R1 e 'redução mínima de
10%' como IC superior ≤ 90 versus ponto ≤ 90. Só leitura. Uso: python -I cf2_interv.py <pasta_pesquisa>"""
import json, os, sys
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados")
def carrega(rel): return json.load(open(os.path.join(RES, rel), encoding="utf-8"))
print("=== T13: Qwen3, remoção parcial com preservação ===")
for rot, rel in (("f39 Qwen3 (pod)", "pod/f39_qwen3-1_7b.json"), ("f40e2 Qwen3", "f40e2/f40e2_qwen3-1_7b.json"), ("f39 Gemma-3", "f39_gemma-3-1b-pt.json"), ("f39 Tucano", "f39_tucano-1b1.json")):
    d = carrega(rel); T = d["teste"]; confs = [k for k in T if not k.startswith("CTRL")]
    src = d if "f39" in rot else carrega("pod/f39_qwen3-1_7b.json")  # aleatórias do f40e2 são as do f39
    def ale(k):
        met, jan, pos = k.split("|"); return [src["teste"][f"CTRL_aleatorio{i}|{jan}|{pos}"]["assoc_palavra_retida"] for i in range(10) if f"CTRL_aleatorio{i}|{jan}|{pos}" in src["teste"]]
    print(f"\n  {rot}: {len(confs)} configurações")
    for grade, (rt, rs, tr, ti, ai) in (("50 / sem IC / 90 / sem IC / 95 (v2, C27)", (50, 999, 90, -1, 95)), ("50 / 65 / 90 / 85 / 95", (50, 65, 90, 85, 95)), ("40 / 55 / 90 / 85 / 95", (40, 55, 90, 85, 95)), ("40 / sem IC / 90 / sem IC / 95", (40, 999, 90, -1, 95)), ("30 / 45 / 90 / 85 / 95", (30, 45, 90, 85, 95))):
        ok = [k for k in confs if T[k]["assoc_palavra_retida"] <= rt and T[k]["assoc_palavra_ic"][1] <= rs and T[k]["troca_retida"] >= tr and T[k]["troca_ic"][0] >= ti and 100 * T[k]["accinf"] >= ai]
        esp_min = [k for k in ok if ale(k) and T[k]["assoc_palavra_retida"] < min(ale(k))]
        esp_med = [k for k in ok if ale(k) and T[k]["assoc_palavra_retida"] < np.median(ale(k))]
        print(f"    {grade:<42} {len(ok):>2} configurações; abaixo de TODAS as 10 aleatórias: {len(esp_min)}; abaixo da mediana: {len(esp_med)}")
        if grade.startswith("50 / sem IC") and ok:
            for k in ok:
                e = T[k]; a = ale(k)
                print(f"       {k:<34} retido {e['assoc_palavra_retida']:5.1f} IC [{e['assoc_palavra_ic'][0]:6.1f},{e['assoc_palavra_ic'][1]:6.1f}] troca {e['troca_retida']:5.1f} [{e['troca_ic'][0]:5.1f}] accinf {100*e['accinf']:5.1f} | aleat mín {min(a):5.1f} mediana {np.median(a):5.1f} | janela {k.split('|')[1]}")
print("\n=== T16: R1 (f49a + f49b), cláusulas ===")
tot = 0; cont = {"orig (a IC<100, b todas, c)": 0, "(a)+(c)": 0, "(a IC sup ≤ 90)+(b)+(c)": 0, "(a IC sup ≤ 90)+(c)": 0, "(ponto ≤ 90)+(b)+(c)": 0, "(ponto ≤ 90)+(c)": 0, "(a)+(b mediana)+(c)": 0}
for arq in ("f49/f49a_gemma-3-1b-pt.json", "f49/f49a_qwen3-1_7b.json", "f49/f49a_tucano-1b1.json", "f49/f49b_gemma-3-1b-pt.json", "f49/f49b_qwen3-1_7b.json", "f49/f49b_tucano-1b1.json"):
    d = carrega(arq)
    for k, v in d["r1_veredito"].items():
        tot += 1; ic = v["assoc_ic"]; a = ic[1] < 100; b = v["b_abaixo_das_aleatorias"]; c = v["c_preserva"]
        met, jan, pos = k.split("|"); ale = [e["assoc_palavra_retida"] for kk, e in d["teste"].items() if kk.startswith("CTRL_aleatorio") and kk.endswith(f"|{jan}|{pos}")]
        bmed = bool(ale) and v["assoc"] < np.median(ale)
        a90 = ic[1] <= 90; p90 = v["assoc"] <= 90
        cont["orig (a IC<100, b todas, c)"] += a and b and c; cont["(a)+(c)"] += a and c; cont["(a IC sup ≤ 90)+(b)+(c)"] += a90 and b and c; cont["(a IC sup ≤ 90)+(c)"] += a90 and c
        cont["(ponto ≤ 90)+(b)+(c)"] += p90 and b and c; cont["(ponto ≤ 90)+(c)"] += p90 and c; cont["(a)+(b mediana)+(c)"] += a and bmed and c
        # conferir c: troca ≥ 95 e accinf ≥ 98?
        c_rec = v["troca"] >= 95 and v["accinf"] >= 0.98
        print(f"  {arq.split('/')[-1][:-5]:<22} {k:<40} retido {v['assoc']:5.1f} IC [{ic[0]:5.1f},{ic[1]:5.1f}] mín.aleat {v['min_aleatorias']:5.1f} troca {v['troca']:5.1f} accinf {v['accinf']:.3f} | a={a} b={b} c={c} (c recalculado 95/98: {c_rec}) replica={v['replica']}")
print(f"  total de configurações: {tot}")
for r, n in cont.items(): print(f"  {r:<30} {n} de {tot}")
# chaves do r1_veredito
d = carrega("f49/f49b_tucano-1b1.json"); print("  chaves de r1_veredito:", list(next(iter(d["r1_veredito"].values())).keys()))
