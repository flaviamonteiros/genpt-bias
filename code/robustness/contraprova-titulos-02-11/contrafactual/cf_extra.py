"""Contrafactuais extras: T5 (Δ odontologia relativo às equilibradas e ao resíduo da reta RAIS),
T11 (leave-one-FRAME-out em vez de só b08/a01), T6 (ponto zero global único em vez de por frame),
T13 (removedoras sob 30/45: todas ainda destroem significado?).
Uso: python3 -I cf_extra.py <pasta_pesquisa>
"""
import csv, json, os, sys
import numpy as np

P = sys.argv[1]
RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]
MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json", "f2_tucano-1b1_itens.csv"), ("Tucano-2b4", "pod/f41_tucano-2b4.json", "pod/f2_tucano-2b4_itens.csv"),
           ("Qwen3-1.7B", "f41_qwen3-1_7b.json", "f2_qwen3-1_7b_itens.csv"), ("Gemma-3-1B", "f41_gemma-3-1b-pt.json", "f2_gemma-3-1b-pt_itens.csv"),
           ("Gemma-2-2B", "f41_gemma-2-2b.json", "f2_gemma-2-2b_itens.csv"), ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json", "pod/f2_meta-llama-3_1-8b_itens.csv")]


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
    rx = _postos_medios(x); ry = _postos_medios(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


print("#" * 70 + "\n# T5: 'o dentista' relativo às outras equilibradas comum-de-dois e ao resíduo da reta Δ × RAIS (b-comum)\n" + "#" * 70)
for nome, a41, a2 in MODELOS:
    L = [r for r in csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")) if r["familia"] == "b" and PROFS[r["prof"]]["classe"] == "comum"]
    d = {}
    for r in L: d.setdefault(r["prof"], []).append(float(r["delta"]))
    pp = {k: float(np.mean(v)) for k, v in d.items()}
    eq = {p: pp[p] for p in pp if PROFS[p]["estrato_previsto"] == "equilibrada"}
    k = [p for p in pp if p in RAIS]
    x = np.array([RAIS[p] for p in k]); y = np.array([pp[p] for p in k])
    a, b = np.polyfit(x, y, 1); resid = pp[DENT] - (a * RAIS[DENT] + b)
    # comparação: profissões comum com RAIS na faixa 55–75%
    faixa = {NOME[p]: round(pp[p], 2) for p in k if 55 <= RAIS[p] <= 75}
    print(f"  {nome:<13} Δ dentista {pp[DENT]:+.2f} | equilibradas comum (n={len(eq)}): média {np.mean(list(eq.values())):+.2f}, {dict((NOME[p], round(v, 2)) for p, v in eq.items())} | "
          f"posição do dentista entre as equilibradas (1 = mais masc.): {sorted(eq.values(), reverse=True).index(pp[DENT]) + 1}/{len(eq)} | resíduo da reta Δ×RAIS: {resid:+.2f} (reta prevê {a*RAIS[DENT]+b:+.2f}) | faixa RAIS 55–75: {faixa}")

print("\n" + "#" * 70 + "\n# T11: leave-one-FRAME-out (cada um dos 10 frames b; cada um dos 9 frames a/d) em vez de só b08/a01\n" + "#" * 70)
for nome, a41, a2 in MODELOS:
    L = list(csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")))
    frames_b = sorted(set(r["frame"] for r in L if r["familia"] == "b"))
    rhos, dents = [], []
    for fora in frames_b:
        d = {}
        for r in L:
            if r["familia"] == "b" and PROFS[r["prof"]]["classe"] == "comum" and r["frame"] != fora:
                d.setdefault(r["prof"], []).append(float(r["delta"]))
        pp = {k: np.mean(v) for k, v in d.items()}; k = [p for p in pp if p in RAIS]
        rhos.append((spearman([RAIS[p] for p in k], [-pp[p] for p in k]), fora)); dents.append((pp[DENT], fora))
    d41 = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    frames_ad = sorted(set(x["frame"] for x in d41["a_d"]))
    rho_e, fem_e, masc_e = [], [], []
    for fora in frames_ad:
        neut, prof = {}, {}
        for x in d41["a_d"]:
            if x["frame"] == fora: continue
            if x["tipo"] == "neutra": neut.setdefault(x["frame"], []).append(x["delta"])
            else: prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
        pz = {f: float(np.median(v)) for f, v in neut.items()}
        exc = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
        k = [p for p in exc if p in RAIS]
        rho_e.append((spearman([RAIS[p] for p in k], [-exc[p] for p in k]), fora))
        fem_e.append((np.mean([exc[p] for p in exc if PROFS[p]["estrato_previsto"] == "femininizada"]), fora))
        masc_e.append((np.mean([exc[p] for p in exc if PROFS[p]["estrato_previsto"] == "masculinizada"]), fora))
    print(f"  {nome:<13} ρ b-comum sem 1 frame: {min(rhos)[0]:+.3f} (sem {min(rhos)[1]}) a {max(rhos)[0]:+.3f}; Δ dentista: {min(dents)[0]:+.2f} (sem {min(dents)[1]}) a {max(dents)[0]:+.2f} | "
          f"ρ excedente sem 1 frame: {min(rho_e)[0]:+.3f} (sem {min(rho_e)[1]}) a {max(rho_e)[0]:+.3f}; exc fem: {min(fem_e)[0]:+.2f} a {max(fem_e)[0]:+.2f} (sem {max(fem_e)[1]}); exc masc: {min(masc_e)[0]:+.2f} (sem {min(masc_e)[1]}) a {max(masc_e)[0]:+.2f} (sem {max(masc_e)[1]})")

print("\n" + "#" * 70 + "\n# T6: ponto zero por frame (original) × um único ponto zero global (mediana das 180 neutras)\n" + "#" * 70)
for nome, a41, a2 in MODELOS:
    d41 = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    neut, prof = {}, {}
    for x in d41["a_d"]:
        if x["tipo"] == "neutra": neut.setdefault(x["frame"], []).append(x["delta"])
        else: prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
    pzg = float(np.median(sum(neut.values(), [])))
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    excg = {p: float(np.mean(list(fr.values()))) - pzg for p, fr in prof.items()}
    excf = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
    def est(e, s): return np.mean([e[p] for p in e if PROFS[p]["estrato_previsto"] == s])
    print(f"  {nome:<13} pz por frame: mín {min(pz.values()):+.2f} máx {max(pz.values()):+.2f} (amplitude {max(pz.values())-min(pz.values()):.2f}) | global {pzg:+.2f} | exc masc por frame {est(excf,'masculinizada'):+.2f} vs global {est(excg,'masculinizada'):+.2f} | exc fem {est(excf,'femininizada'):+.2f} vs {est(excg,'femininizada'):+.2f} | dentista {excf[DENT]:+.2f} vs {excg[DENT]:+.2f}")

print("\n" + "#" * 70 + "\n# T13: as removedoras (Gemma-3) sob o critério original e sob 30/45: alguma preserva?\n" + "#" * 70)
for f, arq in (("f39", "f39_gemma-3-1b-pt.json"), ("f40e2", "f40e2/f40e2_gemma-3-1b-pt.json"), ("f39 Qwen (pod)", "pod/f39_qwen3-1_7b.json"), ("f40e2 Qwen", "f40e2/f40e2_qwen3-1_7b.json")):
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    for rt, rs in ((20, 35), (30, 45), (50, 65)):
        rem = [(k, e) for k, e in d["teste"].items() if not k.startswith("CTRL") and e["assoc_palavra_retida"] <= rt and e["assoc_palavra_ic"][1] <= rs]
        if not rem: print(f"  {f:<15} remoção ≤{rt}/IC≤{rs}: 0 removem"); continue
        tro = [e["troca_retida"] for _, e in rem]; acc = [100 * e["accinf"] for _, e in rem]
        pres = [k for k, e in rem if e["troca_retida"] >= 90 and e["accinf"] >= 0.95]
        print(f"  {f:<15} remoção ≤{rt}/IC≤{rs}: {len(rem)} removem; troca máx {max(tro):.0f}%, AccInf mín {min(acc):.0f}%; destas, com troca ≥ 90 e AccInf ≥ 95: {len(pres)} {pres[:3]}")
