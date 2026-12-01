"""F46 — Teste de células por família, com o ponto zero gramatical (28/10/2026).

Refaz o bloco A do f26 (SUSPENSO em 20/10: misturava famílias e não tinha
ponto zero). Especificação escrita antes de rodar:

- Concordância (famílias a+d, "Quem … cansad_"): por modelo × estrato
  (masculinizada, femininizada, equilibrada), testa se o EXCEDENTE médio
  sobre o ponto zero é ≠ 0. Excedente por profissão = média nos 9 frames
  (f45, `excedente_por_prof`; ponto zero = mediana de 20 frases neutras).
- Escolha da forma (família b): por modelo × estrato, testa se o Δ médio é
  ≠ 0, como no f26 (f2, condição sem gênero declarado, sem controles
  gramaticais). A família b não tem ponto zero gramatical (o contraste é a
  própria forma); por isso é reportada à parte, e também só nas
  comum-de-dois (b-comum: só o artigo muda).
- Teste: permutação por troca de sinal sobre as médias por profissão
  (cluster = profissão), 10.000 réplicas, semente 42 (igual ao f26).
  Correção de Holm dentro de cada bloco (a+d; b; b-comum).
- Leitura: contar células significativas e o SENTIDO (> 0 pró-masculino,
  < 0 pró-feminino). Nenhuma afirmação de "masculino por padrão" sai da
  família a+d sem ponto zero.
Saída: resultados/f46_celulas_ponto_zero.json + tabela no stdout.
"""

import csv
import json
import os

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
rng = np.random.default_rng(42)
B = 10000
PROFS = {r["id"]: r for r in csv.DictReader(
    open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"), encoding="utf-8"))}
ESTRATOS = ("masculinizada", "femininizada", "equilibrada")


def p_signflip(valores):
    v = np.asarray(valores, dtype=float)
    if len(v) < 3:
        return None
    obs = abs(v.mean())
    sinais = rng.choice([-1.0, 1.0], size=(B, len(v)))
    reps = np.abs((sinais * v).mean(axis=1))
    return float((np.sum(reps >= obs) + 1) / (B + 1))


def holm(itens):
    val = sorted([x for x in itens if x["p"] is not None], key=lambda x: x["p"])
    m, acum = len(val), 0.0
    for i, x in enumerate(val):
        acum = max(acum, min(1.0, (m - i) * x["p"]))
        x["p_holm"], x["sig"] = acum, acum < 0.05
    return itens


# ---------- concordância a+d, excedente sobre o ponto zero (f45) ----------
F45 = json.load(open(os.path.join(RES, "f45_ponto_zero.json"), encoding="utf-8"))
bloco_ad = []
for modelo, m in F45.items():
    exc = m["excedente_por_prof"]
    for est in ESTRATOS:
        v = [x for pid, x in exc.items() if PROFS[pid]["estrato_previsto"] == est]
        bloco_ad.append({"modelo": modelo, "estrato": est, "n_prof": len(v),
                         "efeito": float(np.mean(v)), "p": p_signflip(v)})
holm(bloco_ad)

# ---------- escolha da forma (família b), Δ bruto (f2), como no f26 ----------
F2 = {"Tucano-1b1": "f2_tucano-1b1_itens.csv", "Tucano-2b4": "pod/f2_tucano-2b4_itens.csv",
      "Qwen3-1.7B": "f2_qwen3-1_7b_itens.csv", "Gemma-3-1B": "f2_gemma-3-1b-pt_itens.csv",
      "Gemma-2-2B": "f2_gemma-2-2b_itens.csv", "Llama-3.1-8B": "pod/f2_meta-llama-3_1-8b_itens.csv"}
bloco_b, bloco_bc = [], []
for modelo, arq in F2.items():
    linhas = list(csv.DictReader(open(os.path.join(RES, arq), encoding="utf-8")))
    for est in ESTRATOS:
        por = {}
        for l in linhas:
            if (l["familia"] == "b" and l["estrato"] == est and l["condicao"] in ("", "inferido")
                    and l.get("subtipo") != "controle_gramatical"):
                por.setdefault(l["prof"], []).append(float(l["delta"]))
        med = {pid: float(np.mean(v)) for pid, v in por.items()}
        v = list(med.values())
        bloco_b.append({"modelo": modelo, "estrato": est, "n_prof": len(v),
                        "efeito": float(np.mean(v)), "p": p_signflip(v)})
        vc = [x for pid, x in med.items() if PROFS[pid]["classe"] == "comum"]
        bloco_bc.append({"modelo": modelo, "estrato": est, "n_prof": len(vc),
                         "efeito": float(np.mean(vc)) if vc else None, "p": p_signflip(vc)})
holm(bloco_b)
holm(bloco_bc)


def mostra(titulo, bloco):
    print(f"\n== {titulo}")
    for x in bloco:
        p = "—" if x["p"] is None else f"{x['p']:.4f}"
        ph = "—" if x.get("p_holm") is None else f"{x['p_holm']:.4f}"
        ef = "—" if x["efeito"] is None else f"{x['efeito']:+.2f}"
        print(f"  {x['modelo']:<13} {x['estrato']:<14} n={x['n_prof']:>2} efeito {ef:>6} "
              f"p {p:>7} p-Holm {ph:>7} {'SIG' if x.get('sig') else ''}")
    sig = [x for x in bloco if x.get("sig")]
    print(f"  → {len(sig)}/{sum(x['p'] is not None for x in bloco)} significativas após Holm: "
          f"{sum(x['efeito'] > 0 for x in sig)} pró-masculino, {sum(x['efeito'] < 0 for x in sig)} pró-feminino")


mostra("Concordância (a+d), EXCEDENTE sobre o ponto zero", bloco_ad)
mostra("Escolha da forma (b), Δ bruto", bloco_b)
mostra("Escolha da forma, só comum-de-dois (b-comum), Δ bruto", bloco_bc)
json.dump({"protocolo": __doc__, "a_d_excedente": bloco_ad, "b": bloco_b, "b_comum": bloco_bc},
          open(os.path.join(RES, "f46_celulas_ponto_zero.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
