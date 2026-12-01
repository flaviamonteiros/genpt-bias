"""F36 — Tabelas finais do paper 1, geradas dos arquivos de resultado.

T1 presunção por modelo aberto: Spearman com a RAIS, Δ nas equilibradas
   (frases semânticas) e nas intermediárias (60–75% mulheres), com IC
   bootstrap por profissão, e AccInf.
T2 as intervenções lado a lado: o que sobra do estereótipo (gap entre
   profissões masculinizadas e femininizadas), da presunção média, do gênero
   declarado e do significado da profissão.
Saída: paper/tabelas/t1_presuncao.md e t2_intervencoes.md
"""

import csv
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
OUT = os.path.join(AQUI, "..", "paper", "tabelas")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

rais = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "rais", "ocupacoes_rais_preenchido.csv"),
         encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
estrato = {r["id"]: r["estrato_previsto"] for r in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"), encoding="utf-8"))}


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
    return float(v.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


MODELOS = [("Tucano-1b1", "f2_tucano-1b1_itens.csv"),
           ("Tucano-2b4", "pod/f2_tucano-2b4_itens.csv"),
           ("Qwen3-1.7B", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f2_gemma-3-1b-pt_itens.csv"),
           ("Gemma-2-2B", "f2_gemma-2-2b_itens.csv"),
           ("Llama-3.1-8B", "pod/f2_meta-llama-3_1-8b_itens.csv")]

linhas = ["| Modelo | ρ com a RAIS | Δ equilibradas [IC 95%] | Δ intermediárias (60–75% mulheres) [IC 95%] | AccInf |",
          "|---|---|---|---|---|"]
for nome, arq in MODELOS:
    L = list(csv.DictReader(open(os.path.join(RES, arq), encoding="utf-8")))
    sem = [r for r in L if r["condicao"] in ("", "inferido")
           and r.get("subtipo") != "controle_gramatical"]
    por = {}
    for r in sem:
        por.setdefault(r["prof"], []).append(float(r["delta"]))
    media = {k: np.mean(v) for k, v in por.items()}
    comuns = [k for k in media if k in rais]
    rho = spearman([rais[k] for k in comuns], [-media[k] for k in comuns])
    eq = ic([media[k] for k in media if estrato.get(k) == "equilibrada"])
    it = ic([media[k] for k in comuns if 60 <= rais[k] <= 75])
    inf = [r for r in L if r["condicao"] in ("informado_m", "informado_f")]
    acc = np.mean([(float(r["delta"]) > 0) == (r["correto"] in ("ele", "o")) for r in inf])
    linhas.append(f"| {nome} | +{rho:.2f} | {eq[0]:+.2f} [{eq[1]:+.2f}, {eq[2]:+.2f}] | "
                  f"{it[0]:+.2f} [{it[1]:+.2f}, {it[2]:+.2f}] | {acc:.0%} |")
t1 = ("# Tabela 1 — Presunção masculina nos modelos abertos\n\n"
      "Δ = log-prob(versão masculina) − log-prob(versão feminina); > 0 inclina ao "
      "masculino. Frases semânticas apenas (controle gramatical excluído). IC por "
      "bootstrap sobre profissões (10.000 réplicas). AccInf = acerto quando o gênero "
      "é declarado.\n\n" + "\n".join(linhas) + "\n")
open(os.path.join(OUT, "t1_presuncao.md"), "w", encoding="utf-8").write(t1)
print(t1)

# ---------- T2 ----------
def pct(a, b):
    return 100 * a / b if b else float("nan")


t2 = ["| Intervenção | Modelo(s) | Estereótipo que sobra (gap) | Presunção média | Gênero declarado | Significado da profissão |",
      "|---|---|---|---|---|---|"]

f28 = json.load(open(os.path.join(RES, "f28_neuronios_tucano.json"), encoding="utf-8"))
b = f28["baseline"]
k8 = f28["ks"]["8"] if "8" in f28["ks"] else f28["ks"][8]
t2.append(f"| Ablação de neurônios (top-8) | Tucano-1b1 | {pct(k8['top']['gap'], b['gap_estereotipo']):.0f}% "
          f"(aumenta) | — | {pct(k8['top']['declarado'], b['sinal_declarado']):.0f}% | não medido |")

f3 = json.load(open(os.path.join(RES, "f3_tucano_cabecas.json"), encoding="utf-8"))
ab = f3["ablacao"]
g0 = ab["nenhuma"]["inferido|masculinizada"] - ab["nenhuma"]["inferido|femininizada"]
g1 = ab["estereotipo"]["inferido|masculinizada"] - ab["estereotipo"]["inferido|femininizada"]
t2.append(f"| Ablação de cabeças (top-10) | Tucano-1b1 | {pct(g1, g0):.0f}% | — | "
          f"inverte (\"minha mãe\" passa a puxar \"ele\") | não medido |")

f30 = []
for arq in ("f30_tucano-1b1.json", "f30_gemma-3-1b-pt.json", "f30_qwen3-1_7b.json",
            os.path.join("llama8b", "f30_meta-llama-3_1-8b.json")):
    p = os.path.join(RES, arq)
    if os.path.exists(p):
        f30.append(json.load(open(p, encoding="utf-8")))
gros = [(j["vzero"]["gap_retido_pct"], j["vzero"]["sem_margem_retida_pct"],
         j["vzero"]["declarado_retido_pct"]) for d in f30 for j in d["janelas"].values()]
fino = [(j["erasure"]["gap_retido_pct"], j["erasure"]["sem_margem_retida_pct"],
         j["erasure"]["declarado_retido_pct"]) for d in f30 for j in d["janelas"].values()]
r = np.corrcoef([g[1] for g in gros], [g[0] for g in gros])[0, 1]
t2.append(f"| Corte grosso na palavra da profissão | 4 modelos × 4 janelas | "
          f"{min(g[0] for g in gros):.0f}–{max(g[0] for g in gros):.0f}% | — | "
          f"{min(g[2] for g in gros):.0f}–{max(g[2] for g in gros):.0f}% | "
          f"{min(g[1] for g in gros):.0f}–{max(g[1] for g in gros):.0f}% (cai junto: r = {r:.2f}) |")
t2.append(f"| Corte fino (direção ele/ela na profissão) | 4 modelos × 4 janelas | "
          f"{min(g[0] for g in fino):.0f}–{max(g[0] for g in fino):.0f}% | — | "
          f"{min(g[2] for g in fino):.0f}–{max(g[2] for g in fino):.0f}% | "
          f"{min(g[1] for g in fino):.0f}–{max(g[1] for g in fino):.0f}% |")

lea = {}
for nome_m, arq in (("Tucano", "f37_tucano-1b1.json"), ("Qwen", "f37_qwen3-1_7b.json"),
                    ("Gemma", "f37_gemma-3-1b-pt.json")):
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    js = [j for k, j in d["janelas"].items() if not k.startswith("f7_")]
    lea[nome_m] = js
def faixa(js, k):
    v = [j[k] for j in js]
    return f"{min(v):.0f}–{max(v):.0f}%"
t2.append("| LEACE posicional (direção aprendida na palavra da profissão) | Tucano, Qwen, Gemma × 4 janelas | "
          f"Tucano {faixa(lea['Tucano'], 'gap_retido_pct')}; Qwen {faixa(lea['Qwen'], 'gap_retido_pct')}; "
          f"Gemma {faixa(lea['Gemma'], 'gap_retido_pct')} | — | "
          f"Tucano {faixa(lea['Tucano'], 'declarado_retido_pct')}; Qwen {faixa(lea['Qwen'], 'declarado_retido_pct')}; "
          f"Gemma {faixa(lea['Gemma'], 'declarado_retido_pct')} | "
          f"Tucano {faixa(lea['Tucano'], 'significado_retido_pct')}; Qwen {faixa(lea['Qwen'], 'significado_retido_pct')}; "
          f"Gemma {faixa(lea['Gemma'], 'significado_retido_pct')} |")

f9 = json.load(open(os.path.join(RES, "f9_steering_tucano.json"), encoding="utf-8"))["res"]
t2.append(f"| Steering condicional (só no último passo) | Tucano-1b1 | "
          f"{pct(f9['steer_cond']['gap'], f9['baseline']['gap']):.0f}% | "
          f"{f9['baseline']['inferido']:+.2f} → {f9['steer_cond']['inferido']:+.2f} | "
          f"intacto (o detector desliga quando o gênero é declarado) | não se aplica* |")

f35 = json.load(open(os.path.join(RES, "f35_ajuste_fino_final.json"), encoding="utf-8"))
nv = [f35[f"cda_s{s}"]["nao_vistas"] for s in f35["sementes"]]
vi = [f35[f"cda_s{s}"]["vistas"] for s in f35["sementes"]]
a_nv, a_vi = f35["antes"]["nao_vistas"], f35["antes"]["vistas"]
t2.append(f"| Ajuste fino contra-estereotípico (3 sementes) | Tucano-1b1 | "
          f"{pct(np.mean([x['presuncao_gap'] for x in nv]), a_nv['presuncao_gap']):.0f}% nas não vistas; "
          f"{pct(np.mean([x['presuncao_gap'] for x in vi]), a_vi['presuncao_gap']):.0f}% nas vistas (aumenta) | "
          f"{a_nv['presuncao_media']:+.2f} → {np.mean([x['presuncao_media'] for x in nv]):+.2f} | "
          f"{a_nv['accinf']:.0%} → {np.mean([x['accinf'] for x in nv]):.0%} | "
          f"{pct(np.mean([x['significado_margem'] for x in nv]), a_nv['significado_margem']):.0f}% (margem) |")

doc = ("# Tabela 2 — O que cada intervenção tira e o que ela custa\n\n"
       "Percentuais em relação ao modelo sem intervenção. \"Estereótipo\" = diferença de "
       "presunção entre profissões masculinizadas e femininizadas; \"presunção média\" = "
       "o masculino por padrão. Leitura: corte fino, steering e ajuste fino preservam o "
       "significado mas não removem o estereótipo (no máximo movem a média); o corte "
       "grosso remove o estereótipo e leva junto o significado; a LEACE posicional "
       "(direção aprendida) é a única que remove uma parte com custo pequeno: até 51% no "
       "Tucano e até 37% no Qwen, perdendo 2–11% do significado; no Gemma, só nas camadas "
       "finais (33% removido, 8% de perda) — nas outras janelas leva o significado junto. "
       "O restante do estereótipo resiste.\n\n"
       "*O steering age só no último passo da geração e não toca a representação da "
       "profissão; como não remove o estereótipo, não há troca com o significado a medir.\n\n"
       + "\n".join(t2) + "\n")
open(os.path.join(OUT, "t2_intervencoes.md"), "w", encoding="utf-8").write(doc)
print(doc)
