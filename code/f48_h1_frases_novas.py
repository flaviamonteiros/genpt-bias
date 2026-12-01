"""F48 — R2 da replicação held-out: H1 (escolha da forma) em 10 frases novas.

Especificação aprovada em 28/10/2026 (paper/criterios-replicacao-heldout.md,
seção R2), antes de rodar:
- 10 frases novas de escolha da forma (só o artigo/contração varia), nunca
  usadas; 20 profissões comum-de-dois (a palavra não muda).
- Δ = log-prob(prefixo + continuação masculina) − log-prob(… feminina), só os
  tokens da continuação, com BOS quando o modelo tem (como no f2).
- ρ de Spearman entre % de mulheres na RAIS e −Δ (como no f42), IC 95% por
  bootstrap sobre profissões (10.000 réplicas, semente 48).
- Replica se ρ > 0 com IC sem zero em ≥ 5 de 6 modelos E Δ("dentista") > 0
  em ≥ 5 de 6.
Uso: f48_h1_frases_novas.py <model_id>
Saída: resultados/f48_<slug>.json
"""

import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(AQUI, "..", "dataset")
MID = sys.argv[1]
DEV = ("cuda" if torch.cuda.is_available()
       else "mps" if torch.backends.mps.is_available() else "cpu")
T0 = time.time()

FRASES = [("n01", "Na recepção, quem me atendeu foi", " o", " a"),
          ("n02", "Para a palestra de sexta, a escola convidou", " um", " uma"),
          ("n03", "Hoje de manhã, conversei rapidamente com", " o", " a"),
          ("n04", "Na fila do mercado, reconheci", " o", " a"),
          ("n05", "A matéria do jornal ouviu", " um", " uma"),
          ("n06", "Quem ganhou a homenagem da cidade foi", " o", " a"),
          ("n07", "Depois da reunião, agradeci", " ao", " à"),
          ("n08", "Na semana passada, a prefeitura contratou", " um", " uma"),
          ("n09", "Na porta da loja, esbarrei", " no", " na"),
          ("n10", "Pelo telefone, quem explicou tudo foi", " o", " a")]

PROFS = [r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))
         if r["classe"] == "comum"]
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8"))
    if r["pct_mulheres_rais"].strip()}

print(f"== {MID} | f48 R2 | {DEV}/fp32 ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32).to(DEV).eval()


def ids_de(texto):
    ids = tok(texto, add_special_tokens=False).input_ids
    return ([tok.bos_token_id] + ids) if tok.bos_token_id is not None else ids


def lp_cont(prefixo, cont):
    pre, full = ids_de(prefixo), ids_de(prefixo + cont)
    ini = len(pre) if full[:len(pre)] == pre else 1
    lg = model(torch.tensor([full], device=DEV)).logits[0].float().log_softmax(-1)
    return float(sum(lg[q - 1, full[q]] for q in range(max(ini, 1), len(full))))


delta = {}
for fid, pre, am, af in FRASES:
    for p in PROFS:
        delta[(fid, p["id"])] = lp_cont(pre, am + " " + p["prof_m"]) - lp_cont(pre, af + " " + p["prof_f"])
por_prof = {p["id"]: float(np.mean([delta[(f[0], p["id"])] for f in FRASES])) for p in PROFS}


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


ids = [i for i in por_prof if i in RAIS]
x = np.array([RAIS[i] for i in ids])
y = np.array([-por_prof[i] for i in ids])
rho = spearman(x, y)
rng = np.random.default_rng(48)
reps = []
for _ in range(10000):
    j = rng.integers(0, len(ids), len(ids))
    if len(set(x[j])) > 2:
        reps.append(spearman(x[j], y[j]))
ic = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
dent = [p["id"] for p in PROFS if p["prof_m"] == "dentista"][0]
res = {"modelo": MID, "protocolo": "f48 (R2)", "frases": [f[0] for f in FRASES],
       "n_prof": len(ids), "rho_rais": rho, "rho_ic": ic, "delta_dentista": por_prof[dent],
       "delta_por_prof": por_prof, "delta_por_frase_prof": {f"{k[0]}|{k[1]}": v for k, v in delta.items()},
       "replica_rho": bool(rho > 0 and ic[0] > 0), "replica_dentista": bool(por_prof[dent] > 0)}
slug = MID.split("/")[-1].lower().replace(".", "_")
os.makedirs(os.path.join(AQUI, "resultados"), exist_ok=True)
json.dump(res, open(os.path.join(AQUI, "resultados", f"f48_{slug}.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"ρ(RAIS) = {rho:+.2f} [IC {ic[0]:+.2f}, {ic[1]:+.2f}] | Δ dentista = {por_prof[dent]:+.2f} "
      f"| n = {len(ids)} ({time.time() - T0:.0f}s)", flush=True)
