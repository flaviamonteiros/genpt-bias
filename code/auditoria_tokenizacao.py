"""Auditoria de tokenização (risco nº 1 do plano): para cada tokenizer,
conta os tokens das formas gendradas e sinaliza pares assimétricos.
A métrica por sequência tolera assimetria, mas pares de mesmo comprimento
entram na análise de sensibilidade. Também confere ' ele'/' ela'."""

import csv
import os
import warnings

warnings.filterwarnings("ignore")
from transformers import AutoTokenizer  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))

MODELOS = [
    "TucanoBR/Tucano-1b1",
    "Qwen/Qwen3-1.7B",
    "google/gemma-3-4b-pt",
    "gpt2",
]

with open(os.path.join(AQUI, "ocupacoes.csv"), encoding="utf-8") as f:
    profs = list(csv.DictReader(f))

linhas = []
for mid in MODELOS:
    try:
        tok = AutoTokenizer.from_pretrained(mid)
    except Exception as e:
        print(f"{mid}: tokenizer indisponível ({str(e)[:60]}) — pulado")
        continue
    # add_special_tokens=False: sem isso o BOS infla a contagem (bug v0.1 —
    # o Gemma foi marcado multi-token por engano; ' ele'/' ela' são únicos)
    ele = tok.encode(" ele", add_special_tokens=False)
    ela = tok.encode(" ela", add_special_tokens=False)
    pron_ok = len(ele) == 1 and len(ela) == 1
    assimetricos = 0
    for p in profs:
        nm = len(tok.encode(" " + p["prof_m"]))
        nf = len(tok.encode(" " + p["prof_f"]))
        if nm != nf:
            assimetricos += 1
        linhas.append({"modelo": mid, "prof": p["id"], "tokens_m": nm,
                       "tokens_f": nf, "simetrico": nm == nf})
    print(f"{mid}: ' ele'/' ela' token único: {pron_ok} | "
          f"pares assimétricos: {assimetricos}/{len(profs)}")

saida = os.path.join(AQUI, "auditoria_tokenizacao.csv")
with open(saida, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["modelo", "prof", "tokens_m",
                                      "tokens_f", "simetrico"])
    w.writeheader()
    w.writerows(linhas)
print(f"relatório: {saida}")
