"""Contrafactuais de T12–T16, T20 (f39, f40e2, f43, f49, f50): limiares relaxados nos critérios
pré-declarados; regra '2 de 3' × 'qualquer modelo'; especificidade contra mediana em vez de mínimo
das aleatórias; replicação sem a cláusula (b).
Uso: python3 -I cf_intervencoes.py <pasta_pesquisa>
"""
import json, os, sys
import numpy as np

P = sys.argv[1]
RES = os.path.join(P, "analise", "resultados")
MOD = [("Gemma-3", "gemma-3-1b-pt"), ("Qwen3", "qwen3-1_7b"), ("Tucano", "tucano-1b1")]
FONTES = {"f39": "f39_{m}.json", "f40e2": "f40e2/f40e2_{m}.json", "f43": "f43_{m}.json"}

# grade de limiares: (retido ≤, IC sup ≤, troca ≥, IC inf troca ≥, accinf ≥)
GRADE = [("original 20/35/95/90/98", 20, 35, 95, 90, 98),
         ("25/40/90/85/98", 25, 40, 90, 85, 98),
         ("30/45/90/85/95", 30, 45, 90, 85, 95),
         ("40/55/90/85/95", 40, 55, 90, 85, 95),
         ("50/65/90/85/95", 50, 65, 90, 85, 95),
         ("50/65/85/80/95", 50, 65, 85, 80, 95),
         ("remoção 50, sem IC; troca 90; accinf 95", 50, 999, 90, -1, 95),
         ("só remoção 20/35 (sem preservação)", 20, 35, -1, -1, -1),
         ("só preservação 95/90/98 (sem remoção)", 999, 999, 95, 90, 98)]


def carrega(f, m):
    p = os.path.join(RES, FONTES[f].format(m=m))
    if f == "f39" and m == "qwen3-1_7b":
        p = os.path.join(RES, "pod", "f39_qwen3-1_7b.json")  # a rodada completa (40) é a do pod; a raiz tem só as 15 do Mac
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def passa(e, rt, rs, tr, ti, ai):
    ok_r = e["assoc_palavra_retida"] <= rt and e["assoc_palavra_ic"][1] <= rs
    ok_p = e["troca_retida"] >= tr and e["troca_ic"][0] >= ti and 100 * e["accinf"] >= ai
    return ok_r and ok_p


for f in ("f39", "f40e2", "f43"):
    print("\n" + "#" * 70 + f"\n# {f}: configurações que atingem remoção E preservação sob cada grade\n" + "#" * 70)
    dados = {n: carrega(f, m) for n, m in MOD}
    confs = {n: [k for k in d["teste"] if not k.startswith("CTRL")] for n, d in dados.items() if d}
    for n in confs:
        print(f"  {n}: {len(confs[n])} configurações; baseline assoc "
              f"{(dados[n].get('final_baseline') or dados[n].get('baseline'))['assoc_palavra']:+.3f}")
    print(f"  {'grade':<42} " + " ".join(f"{n:>9}" for n in confs) + "   mesma config em ≥2 de 3 (confirmatórios Gemma+Qwen)")
    for rot, rt, rs, tr, ti, ai in GRADE:
        ok = {n: {k for k in confs[n] if passa(dados[n]["teste"][k], rt, rs, tr, ti, ai)} for n in confs}
        inter = set.intersection(*[ok[n] for n in ok]) if len(ok) == 3 else set()
        dois = {k for k in set.union(*ok.values()) if sum(k in ok[n] for n in ok) >= 2}
        gq = ok.get("Gemma-3", set()) & ok.get("Qwen3", set())
        print(f"  {rot:<42} " + " ".join(f"{len(ok[n]):>9}" for n in ok) + f"   ≥2de3: {len(dois)} | Gemma∩Qwen: {len(gq)} {sorted(gq)[:3]}")
    # exemplo: as que passam na grade mais frouxa com remoção real
    rot, rt, rs, tr, ti, ai = GRADE[4]
    for n in confs:
        okk = [(k, round(dados[n]["teste"][k]["assoc_palavra_retida"]), round(dados[n]["teste"][k]["troca_retida"]), round(100 * dados[n]["teste"][k]["accinf"]))
               for k in confs[n] if passa(dados[n]["teste"][k], rt, rs, tr, ti, ai)]
        if okk:
            print(f"    {n} passa em '{rot}': {okk[:6]}")

print("\n" + "#" * 70 + "\n# T14/T15: especificidade contra o MÍNIMO das 10 aleatórias (original) × contra a MEDIANA × contra o 5º percentil\n" + "#" * 70)
for f in ("f39", "f40e2"):
    for n, m in MOD:
        d = carrega(f, m)
        if not d: continue
        esp = d.get("especificidade", {})
        conta = {"min (orig)": 0, "mediana": 0, "p25": 0}
        exemplos = []
        for k, e in esp.items():
            met, jan, pos = k.split("|")
            # aleatórias da mesma janela × posição: no f40e2, reusadas do f39
            src = d if f == "f39" else carrega("f39", m)
            ale = [src["teste"][f"CTRL_aleatorio{i}|{jan}|{pos}"]["assoc_palavra_retida"] for i in range(10) if f"CTRL_aleatorio{i}|{jan}|{pos}" in src["teste"]]
            if not ale: continue
            a = d["teste"][k]["assoc_palavra_retida"]
            ener_ok = e.get("energia_mediana_aleatorias", 0) >= e.get("energia", 0)
            if a < min(ale) and ener_ok: conta["min (orig)"] += 1
            if a < np.median(ale) and ener_ok: conta["mediana"] += 1
            if a < np.percentile(ale, 25) and ener_ok: conta["p25"] += 1
            if a < np.median(ale) and not (a < min(ale)) and ener_ok and d["teste"][k]["troca_retida"] >= 95:
                exemplos.append((k, round(a), round(min(ale)), round(float(np.median(ale)))))
        orig = sum(1 for e in esp.values() if e.get("especifica"))
        print(f"  {f} {n:<8} específicas (arquivo) {orig} | recalc contra mín {conta['min (orig)']} | contra mediana {conta['mediana']} | contra p25 {conta['p25']} | preservam e seriam específicas só pela mediana: {exemplos[:4]}")

print("\n" + "#" * 70 + "\n# T14: direções aleatórias, finais × só a profissão (Gemma-3): distribuição e dependência da janela\n" + "#" * 70)
d = carrega("f39", "gemma-3-1b-pt")
for jan in ("iniciais", "medias", "finais", "todas"):
    for pos in ("profissao", "profissao_e_depois"):
        ale = [d["teste"][f"CTRL_aleatorio{i}|{jan}|{pos}"]["assoc_palavra_retida"] for i in range(10) if f"CTRL_aleatorio{i}|{jan}|{pos}" in d["teste"]]
        tro = [d["teste"][f"CTRL_aleatorio{i}|{jan}|{pos}"]["troca_retida"] for i in range(10) if f"CTRL_aleatorio{i}|{jan}|{pos}" in d["teste"]]
        if ale:
            print(f"  {jan:<9} {pos:<19} aleatórias retido: mediana {np.median(ale):6.1f} mín {min(ale):6.1f} máx {max(ale):6.1f} | troca mediana {np.median(tro):5.1f} mín {min(tro):5.1f}")
print("  dim2|finais|profissao (a 'melhor que preserva'):", {k: round(v, 3) if isinstance(v, float) else v for k, v in d["teste"]["dim2|finais|profissao"].items() if k in ("assoc_palavra_retida", "assoc_palavra_ic", "troca_retida", "troca_ic", "accinf", "energia_removida")})
print("  especificidade dim2|finais|profissao:", d["especificidade"]["dim2|finais|profissao"])

print("\n" + "#" * 70 + "\n# T16 (R1, f49): critério de replicação com e sem cada cláusula\n" + "#" * 70)
for arq in ("f49/f49a_gemma-3-1b-pt.json", "f49/f49a_qwen3-1_7b.json", "f49/f49a_tucano-1b1.json", "f49/f49b_gemma-3-1b-pt.json", "f49/f49b_qwen3-1_7b.json", "f49/f49b_tucano-1b1.json"):
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    for k, v in d["r1_veredito"].items():
        ic = v["assoc_ic"]; a_ok = ic[1] < 100
        b_ok = v["b_abaixo_das_aleatorias"]; c_ok = v["c_preserva"]
        # (a) relaxada: IC exclui 100 OU ponto < 90; (b) relaxada: abaixo da MEDIANA das aleatórias
        met, jan, pos = k.split("|")
        pref = "CTRL_aleatorio"
        ale = [e["assoc_palavra_retida"] for kk, e in d["teste"].items() if kk.startswith(pref) and kk.endswith(f"|{jan}|{pos}")]
        b_med = v["assoc"] < np.median(ale) if ale else None
        print(f"  {arq.split('/')[-1][:-5]:<22} {k:<40} retido {v['assoc']:5.1f} IC [{ic[0]:5.1f},{ic[1]:5.1f}] mín.aleat {v['min_aleatorias']:5.1f} med.aleat {np.median(ale) if ale else float('nan'):5.1f} troca {v['troca']:5.1f} accinf {v['accinf']:.2f} | a={a_ok} b={b_ok} c={c_ok} replica={v['replica']} | só (a)+(c): {a_ok and c_ok} | (a)+(b mediana)+(c): {bool(a_ok and b_med and c_ok)}")

print("\n" + "#" * 70 + "\n# T20 (f50, SAE): critérios relaxados e especificidade contra mediana\n" + "#" * 70)
d = json.load(open(os.path.join(RES, "f50", "f50_gemma-3-1b-pt.json"), encoding="utf-8"))
for k in d["especificidade"]:
    e = d["teste"][k]; met, jan, pos = k.split("|")
    kk = met.split("_")[1]
    ale = [v["assoc_palavra_retida"] for kk2, v in d["teste"].items() if kk2.startswith("CTRL_aleatorio") and kk2.endswith(f"_{kk}|{jan}|{pos}")]
    print(f"  {k:<42} retido {e['assoc_palavra_retida']:6.1f} IC [{e['assoc_palavra_ic'][0]:6.1f},{e['assoc_palavra_ic'][1]:6.1f}] troca {e['troca_retida']:5.1f} [{e['troca_ic'][0]:5.1f}] accinf {e['accinf']:.3f} | aleatórias n={len(ale)} mín {min(ale):5.1f} mediana {np.median(ale):5.1f} | específica(arquivo) {d['especificidade'][k]['especifica']} | contra mediana: {e['assoc_palavra_retida'] < np.median(ale)}")
    for rot, rt, rs, tr, ti, ai in GRADE[:6]:
        if passa(e, rt, rs, tr, ti, ai):
            print(f"      atinge sob a grade '{rot}'")
