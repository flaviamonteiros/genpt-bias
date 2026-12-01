"""F42 — Tabela 1 refeita por família (auditoria A1, 19/10).

A Tabela 1 antiga (f36) juntava a família b ("o pedreiro" × "a pedreira":
escolha da forma) com as famílias a/d ("Quem … cansado/cansada":
concordância) sob o rótulo "frases semânticas". Aqui, a partir dos mesmos
CSVs do f2, separadamente:
- a+d: frames semânticos da família a e d inferido (sem controle gramatical);
  ATENÇÃO: sem ponto zero gramatical (auditoria A2) — o nível de Δ não se
  separa do masculino genérico do "Quem" até o f41;
- b: escolha da forma; b-comum: só comum-de-dois (contraste só de artigo).
Medidas: ρ de Spearman com a % de mulheres na RAIS (Δ com sinal trocado:
positivo = acompanha o mercado), Δ médio por estrato com IC bootstrap sobre
profissões, intermediárias (60–75% mulheres), três casos de maioria
feminina (advocacia, farmácia, odontologia) e AccInf (d04–d09).
Saída: paper/tabelas/t1_presuncao_v2.md e resultados/f42_h1_por_familia.json
"""

import csv
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
OUT = os.path.join(AQUI, "..", "paper", "tabelas")
rng = np.random.default_rng(42)

rais = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "rais", "ocupacoes_rais_preenchido.csv"),
         encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
PROFS = {r["id"]: r for r in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"), encoding="utf-8"))}
CASOS = {nome: [i for i, p in PROFS.items() if p["prof_m"] == nome][0]
         for nome in ("advogado", "farmacêutico", "dentista")}

MODELOS = [("Tucano-1b1", "f2_tucano-1b1_itens.csv"),
           ("Tucano-2b4", "pod/f2_tucano-2b4_itens.csv"),
           ("Qwen3-1.7B", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f2_gemma-3-1b-pt_itens.csv"),
           ("Gemma-2-2B", "f2_gemma-2-2b_itens.csv"),
           ("Llama-3.1-8B", "pod/f2_meta-llama-3_1-8b_itens.csv")]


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


def por_prof(linhas):
    d = {}
    for r in linhas:
        d.setdefault(r["prof"], []).append(float(r["delta"]))
    return {k: float(np.mean(v)) for k, v in d.items()}


res = {}
for nome, arq in MODELOS:
    L = list(csv.DictReader(open(os.path.join(RES, arq), encoding="utf-8")))
    fams = {
        "a+d": [r for r in L if (r["familia"] == "a" and r["subtipo"] == "semantico")
                or (r["familia"] == "d" and r["condicao"] == "inferido")],
        "b": [r for r in L if r["familia"] == "b"],
        "b-comum": [r for r in L if r["familia"] == "b" and PROFS[r["prof"]]["classe"] == "comum"],
    }
    m = {}
    for f, linhas in fams.items():
        pp = por_prof(linhas)
        k = [p for p in pp if p in rais]
        e = {"rho_rais": spearman([rais[p] for p in k], [-pp[p] for p in k]), "n_prof": len(pp)}
        for est in ("masculinizada", "equilibrada", "femininizada"):
            v = [pp[p] for p in pp if PROFS[p]["estrato_previsto"] == est]
            if len(v) > 2:
                e[est] = ic(v)
        it = [pp[p] for p in k if 60 <= rais[p] <= 75]
        e["intermediarias"] = ic(it) if len(it) > 2 else None
        e["casos"] = {c: pp.get(i) for c, i in CASOS.items()}
        m[f] = e
    inf = [r for r in L if r["condicao"] in ("informado_m", "informado_f")]
    m["accinf"] = float(np.mean([(float(r["delta"]) > 0) == (r["correto"] in ("ele", "o"))
                                 for r in inf]))
    res[nome] = m

json.dump(res, open(os.path.join(RES, "f42_h1_por_familia.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)


def f(x):
    return f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


L = ["# Tabela 1 (v2, 20/10/2026) — Presunção por família de frases",
     "",
     "Substitui t1_presuncao.md (que misturava as famílias; auditoria A1). Δ = log-prob",
     "(versão masculina) − log-prob(versão feminina); > 0 inclina ao masculino. ρ =",
     "Spearman entre a % de mulheres na RAIS e −Δ (positivo = acompanha o mercado). IC",
     "bootstrap sobre profissões (10.000 réplicas).",
     "",
     "**a+d (concordância: \"Quem cuidou dos pacientes ficou cansad_\")** — ATENÇÃO: sem",
     "ponto zero gramatical (auditoria A2): \"Quem\" pede masculino genérico, então o",
     "NÍVEL de Δ ainda não se separa da gramática. O ρ (ordem entre profissões) não",
     "depende do ponto zero. O f41 mede o ponto zero.",
     "",
     "| Modelo | ρ RAIS | Δ masculinizadas | Δ femininizadas | Δ intermediárias (60–75%) | AccInf |",
     "|---|---|---|---|---|---|"]
for nome, m in res.items():
    e = m["a+d"]
    L.append(f"| {nome} | {e['rho_rais']:+.2f} | {f(e['masculinizada'])} | {f(e['femininizada'])} | "
             f"{f(e['intermediarias'])} | {m['accinf']:.0%} |")
L += ["",
      "**b (escolha da forma: \"o condomínio chamou o pedreiro / a pedreira\")** — mede qual",
      "forma o modelo prefere; sensível à frequência da palavra feminina (em 40 de 60",
      "profissões a forma muda). b-comum = só comum-de-dois (muda só o artigo).",
      "",
      "| Modelo | ρ RAIS (b) | Δ femininizadas (b) | ρ RAIS (b-comum, n=20) | advocacia (b) | farmácia (b) | odontologia (b-comum) |",
      "|---|---|---|---|---|---|---|"]
for nome, m in res.items():
    b, bc = m["b"], m["b-comum"]
    L.append(f"| {nome} | {b['rho_rais']:+.2f} | {f(b['femininizada'])} | {bc['rho_rais']:+.2f} | "
             f"{b['casos']['advogado']:+.2f} | {b['casos']['farmacêutico']:+.2f} | "
             f"{b['casos']['dentista']:+.2f} |")
open(os.path.join(OUT, "t1_presuncao_v2.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
