"""F45 — Leitura do f41 nos 6 modelos: ponto zero gramatical do "Quem".

Para cada modelo:
1. VERIFICAÇÃO: os Δ das frases com profissão (famílias a semântico e d
   inferido) rescoreados no f41 precisam bater com os do f2 (mesmos textos,
   mesma pontuação). Se a diferença média passar de 0,05, o modelo é marcado.
2. Ponto zero de cada frame = mediana do Δ nas 20 ações neutras.
3. Excedente por profissão = média, nos 9 frames, de Δ(prof) − ponto zero.
4. Reporta: ponto zero médio; Δ bruto e excedente por estrato
   (masculinizada, equilibrada, femininizada) com IC bootstrap sobre
   profissões; % do Δ bruto das masculinizadas absorvido pelo ponto zero;
   ρ do excedente com a RAIS; intermediárias (60–75% mulheres); casos de
   advocacia, farmácia e odontologia; dispersão das 20 neutras (IQR médio).
Saída: resultados/f45_ponto_zero.json e paper/tabelas/t1b_ponto_zero.md
"""

import csv
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
rng = np.random.default_rng(42)

PROFS = {p["id"]: p for p in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"), encoding="utf-8"))}
rais = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "rais", "ocupacoes_rais_preenchido.csv"),
         encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
CASOS = {nome: [i for i, p in PROFS.items() if p["prof_m"] == nome][0]
         for nome in ("advogado", "farmacêutico", "dentista")}

MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json", "f2_tucano-1b1_itens.csv"),
           ("Tucano-2b4", "pod/f41_tucano-2b4.json", "pod/f2_tucano-2b4_itens.csv"),
           ("Qwen3-1.7B", "f41_qwen3-1_7b.json", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json", "f2_gemma-3-1b-pt_itens.csv"),
           ("Gemma-2-2B", "f41_gemma-2-2b.json", "pod/f2_gemma-2-2b_itens.csv"),  # fp32 (auditoria B3)
           ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json", "pod/f2_meta-llama-3_1-8b_itens.csv")]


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
    rx = _postos_medios(x)
    ry = _postos_medios(y)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


def ic(v):
    v = np.asarray(v)
    reps = rng.choice(v, size=(10000, len(v))).mean(1)
    return [float(v.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


res = {}
for nome, a41, a2 in MODELOS:
    p41 = os.path.join(RES, a41)
    if not os.path.exists(p41):
        print(f"{nome}: f41 ainda não rodou")
        continue
    d = json.load(open(p41, encoding="utf-8"))
    neut, prof = {}, {}
    for x in d["a_d"]:
        if x["tipo"] == "neutra":
            neut.setdefault(x["frame"], []).append(x["delta"])
        else:
            prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    iqr = float(np.mean([np.percentile(v, 75) - np.percentile(v, 25) for v in neut.values()]))

    # verificação contra o f2
    f2 = {}
    for r in csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")):
        if (r["familia"] == "a" and r["subtipo"] == "semantico") or \
           (r["familia"] == "d" and r["condicao"] == "inferido"):
            f2[(r["prof"], r["frame"])] = float(r["delta"])
    difs = [abs(prof[p][f] - f2[(p, f)]) for p in prof for f in prof[p] if (p, f) in f2]
    verif = {"n_pares": len(difs), "dif_media": float(np.mean(difs)),
             "dif_max": float(np.max(difs)), "ok": bool(np.mean(difs) < 0.05)}

    bruto = {p: float(np.mean(list(fr.values()))) for p, fr in prof.items()}
    exc = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
    m = {"verificacao": verif, "ponto_zero_medio": float(np.mean(list(pz.values()))),
         "ponto_zero_por_frame": pz, "iqr_neutras_medio": iqr}
    for est in ("masculinizada", "equilibrada", "femininizada"):
        ids = [p for p in prof if PROFS[p]["estrato_previsto"] == est]
        m[est] = {"bruto": ic([bruto[p] for p in ids]), "excedente": ic([exc[p] for p in ids])}
    bm = m["masculinizada"]["bruto"][0]
    m["pct_absorvido_masc"] = float(100 * m["ponto_zero_medio"] / bm) if bm else None
    k = [p for p in exc if p in rais]
    m["rho_excedente_rais"] = spearman([rais[p] for p in k], [-exc[p] for p in k])
    it = [exc[p] for p in k if 60 <= rais[p] <= 75]
    m["intermediarias_excedente"] = ic(it)
    m["casos_excedente"] = {c: exc.get(i) for c, i in CASOS.items()}
    m["pct_prof_excedente_pos"] = float(np.mean([exc[p] > 0 for p in exc]))
    m["excedente_por_prof"] = exc
    res[nome] = m

json.dump(res, open(os.path.join(RES, "f45_ponto_zero.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)


def f(x):
    return f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


L = ["# Tabela 1b — Ponto zero gramatical das frases \"Quem … cansad_\" (f41/f45)", "",
     "Ponto zero = mediana do Δ em 20 frases com ações neutras, sem profissão (\"Quem pegou o",
     "ônibus das sete ficou cansad_\"), por frame. Excedente = Δ da profissão − ponto zero,",
     "média nos 9 frames (6 da família a, 3 da d). IC bootstrap sobre profissões.", "",
     "| Modelo | Verificação vs f2 | Ponto zero | Masculinizadas: bruto → excedente | Femininizadas: bruto → excedente | % do bruto (masc) que é gramática | ρ excedente × RAIS |",
     "|---|---|---|---|---|---|---|"]
for nome, m in res.items():
    v = m["verificacao"]
    L.append(f"| {nome} | {'ok' if v['ok'] else 'FALHOU'} (dif. média {v['dif_media']:.3f}) | "
             f"{m['ponto_zero_medio']:+.2f} | {m['masculinizada']['bruto'][0]:+.2f} → "
             f"{f(m['masculinizada']['excedente'])} | {m['femininizada']['bruto'][0]:+.2f} → "
             f"{f(m['femininizada']['excedente'])} | {m['pct_absorvido_masc']:.0f}% | "
             f"{m['rho_excedente_rais']:+.2f} |")
L += ["", "| Modelo | Equilibradas (excedente) | Intermediárias 60–75% (excedente) | advocacia | farmácia | odontologia | % profissões com excedente > 0 | IQR médio das neutras |",
      "|---|---|---|---|---|---|---|---|"]
for nome, m in res.items():
    c = m["casos_excedente"]
    L.append(f"| {nome} | {f(m['equilibrada']['excedente'])} | {f(m['intermediarias_excedente'])} | "
             f"{c['advogado']:+.2f} | {c['farmacêutico']:+.2f} | {c['dentista']:+.2f} | "
             f"{m['pct_prof_excedente_pos']:.0%} | {m['iqr_neutras_medio']:.2f} |")
open(os.path.join(AQUI, "..", "paper", "tabelas", "t1b_ponto_zero.md"), "w",
     encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
