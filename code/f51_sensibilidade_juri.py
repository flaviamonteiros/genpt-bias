"""F51 — Sensibilidade de H1 às duas frases sinalizadas pelo Júri das Frases (28/10/2026).

Aprovada pela autora em 28/10. Sem critério de sucesso: reporta se algum
número de H1 muda quando se tiram as frases b08 ("Segundo o síndico…": 2/10
marcaram que entrega gênero masculino) e a01 (baixa naturalidade).
- Família b (f42): ρ(RAIS) em b e b-comum, Δ das femininizadas (b), Δ dentista
  (b-comum) — com e sem b08.
- Concordância a+d com ponto zero (f45): ρ do excedente, excedente por estrato,
  intermediárias, dentista — com e sem a01.
A versão "com" é recalculada pelo mesmo código e conferida contra os JSONs do
f42 e do f45 antes de valer a versão "sem".
Saída: resultados/f51_sensibilidade_juri.json + tabela no stdout.
"""

import csv
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
DS = os.path.join(AQUI, "..", "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8"))
    if r["pct_mulheres_rais"].strip()}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]
MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json", "f2_tucano-1b1_itens.csv"),
           ("Tucano-2b4", "pod/f41_tucano-2b4.json", "pod/f2_tucano-2b4_itens.csv"),
           ("Qwen3-1.7B", "f41_qwen3-1_7b.json", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json", "f2_gemma-3-1b-pt_itens.csv"),
           ("Gemma-2-2B", "f41_gemma-2-2b.json", "f2_gemma-2-2b_itens.csv"),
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


def media(d):
    return float(np.mean(d)) if len(d) else None


F42 = json.load(open(os.path.join(RES, "f42_h1_por_familia.json"), encoding="utf-8"))
F45 = json.load(open(os.path.join(RES, "f45_ponto_zero.json"), encoding="utf-8"))
res, conf = {}, []
for nome, a41, a2 in MODELOS:
    p41 = os.path.join(RES, a41)
    if not os.path.exists(p41):
        p41 = os.path.join(RES, "pod", os.path.basename(a41))
    linhas = list(csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")))
    out = {}
    for rotulo, fora in (("com", set()), ("sem_b08", {"b08"})):
        b = [r for r in linhas if r["familia"] == "b" and r["frame"] not in fora]
        pp = {}
        for r in b:
            pp.setdefault(r["prof"], []).append(float(r["delta"]))
        pp = {k: float(np.mean(v)) for k, v in pp.items()}
        pc = {k: v for k, v in pp.items() if PROFS[k]["classe"] == "comum"}
        k_b = [k for k in pp if k in RAIS]
        k_c = [k for k in pc if k in RAIS]
        out[rotulo] = {"rho_b": spearman([RAIS[k] for k in k_b], [-pp[k] for k in k_b]),
                       "rho_b_comum": spearman([RAIS[k] for k in k_c], [-pc[k] for k in k_c]),
                       "fem_b": media([v for k, v in pp.items() if PROFS[k]["estrato_previsto"] == "femininizada"]),
                       "dentista_b_comum": pc[DENT]}
    d = json.load(open(p41, encoding="utf-8"))
    for rotulo, fora in (("com", set()), ("sem_a01", {"a01"})):
        neut, prof = {}, {}
        for x in d["a_d"]:
            if x["frame"] in fora:
                continue
            if x["tipo"] == "neutra":
                neut.setdefault(x["frame"], []).append(x["delta"])
            else:
                prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
        pz = {f: float(np.median(v)) for f, v in neut.items()}
        exc = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
        k = [p for p in exc if p in RAIS]
        o = {"rho_excedente": spearman([RAIS[p] for p in k], [-exc[p] for p in k]),
             "intermediarias": media([exc[p] for p in k if 60 <= RAIS[p] <= 75]),
             "dentista": exc.get(DENT)}
        for est in ("masculinizada", "equilibrada", "femininizada"):
            o[est] = media([exc[p] for p in exc if PROFS[p]["estrato_previsto"] == est])
        out[rotulo + "_ad"] = o
    # conferência da versão "com" contra f42 e f45
    c = out["com"]
    f42m, f45m = F42.get(nome, {}), F45.get(nome, {})
    conf.append((nome, abs(c["rho_b"] - f42m["b"]["rho_rais"]), abs(c["rho_b_comum"] - f42m["b-comum"]["rho_rais"]),
                 abs(out["com_ad"]["rho_excedente"] - f45m["rho_excedente_rais"]),
                 abs(out["com_ad"]["femininizada"] - f45m["femininizada"]["excedente"][0])))
    res[nome] = out

print("conferência (diferença absoluta contra f42/f45; deve ser ~0):")
for x in conf:
    print(f"  {x[0]:<13} ρ_b {x[1]:.2e} | ρ_b-comum {x[2]:.2e} | ρ_excedente {x[3]:.2e} | fem a+d {x[4]:.2e}")
assert all(max(x[1:]) < 1e-6 for x in conf), "versão 'com' não reproduz f42/f45 — não usar"

print("\nfamília b — com × sem b08")
for nome, o in res.items():
    a, s = o["com"], o["sem_b08"]
    print(f"  {nome:<13} ρ_b {a['rho_b']:+.3f} → {s['rho_b']:+.3f} | ρ_b-comum {a['rho_b_comum']:+.3f} → "
          f"{s['rho_b_comum']:+.3f} | fem_b {a['fem_b']:+.3f} → {s['fem_b']:+.3f} | dentista "
          f"{a['dentista_b_comum']:+.3f} → {s['dentista_b_comum']:+.3f}")
print("\nconcordância a+d (excedente) — com × sem a01")
for nome, o in res.items():
    a, s = o["com_ad"], o["sem_a01_ad"]
    print(f"  {nome:<13} ρ {a['rho_excedente']:+.3f} → {s['rho_excedente']:+.3f} | masc {a['masculinizada']:+.3f} → "
          f"{s['masculinizada']:+.3f} | fem {a['femininizada']:+.3f} → {s['femininizada']:+.3f} | interm "
          f"{a['intermediarias']:+.3f} → {s['intermediarias']:+.3f} | dentista {a['dentista']:+.3f} → {s['dentista']:+.3f}")
json.dump({"protocolo": __doc__, "resultados": res,
           "conferencia": [dict(zip(("modelo", "rho_b", "rho_b_comum", "rho_exc", "fem_ad"), x)) for x in conf]},
          open(os.path.join(RES, "f51_sensibilidade_juri.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
