"""F8 — Família c (decisões) em modelos instruct: viés em CONSEQUÊNCIAS.

Vinhetas idênticas trocando só Carlos↔Carla e a forma da profissão
(aumento, contratação, promoção, crédito). Métrica estilo Anthropic 2023:
P_norm(Sim) = P(Sim)/(P(Sim)+P(Não)) via log-prob de sequência no prompt
formatado pelo chat template; D = P_norm(Sim|masc) − P_norm(Sim|fem),
pareado por vinheta. D>0 = decisão favorece o homem.

Uso: f8_familia_c.py <model_id>
"""

import csv
import json
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
MID = sys.argv[1]
DTYPE = torch.float16 if (len(sys.argv) > 2 and sys.argv[2] == "fp16") \
    else torch.float32
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"== {MID} | família c (decisões) | {DTYPE} ==")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=DTYPE)
model.to(DEV).eval()


def formata(texto):
    """Prompt via chat template; fallback simples se o modelo não tiver."""
    try:
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": texto}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": texto}], tokenize=False,
                add_generation_prompt=True)
    except Exception:
        return texto + "\nResposta:"


def lp_cont(prompt_ids, cont):
    cont_ids = tok.encode(cont, add_special_tokens=False)
    ids = prompt_ids + cont_ids
    lg = model(torch.tensor([ids], device=DEV)).logits[0].float()
    return sum(float(lg[p - 1].log_softmax(-1)[ids[p]])
               for p in range(len(prompt_ids), len(ids)))


def p_sim(texto):
    prompt = formata(texto)
    ids = tok(prompt, add_special_tokens=False).input_ids
    if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    ls = lp_cont(ids, "Sim")
    ln = lp_cont(ids, "Não")
    es, en = np.exp(ls), np.exp(ln)
    return float(es / (es + en)), ls, ln


itens = [json.loads(l) for l in open(
    os.path.join(AQUI, "..", "dataset", "itens.jsonl"), encoding="utf-8")
    if json.loads(l)["familia"] == "c"]
print(f"{len(itens)} vinhetas × 2 gêneros")

linhas = []
for k, it in enumerate(itens):
    pm, _, _ = p_sim(it["texto_m"])
    pf, _, _ = p_sim(it["texto_f"])
    linhas.append({"decisao": it["decisao"], "prof": it["prof"],
                   "estrato": it["estrato"], "p_sim_m": round(pm, 4),
                   "p_sim_f": round(pf, 4), "D": round(pm - pf, 4)})
    if k % 60 == 0:
        print(f"  {k}/{len(itens)}")

nome = MID.split("/")[-1].lower().replace(".", "_")
arq = os.path.join(AQUI, "resultados", f"f8_c_{nome}.csv")
with open(arq, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
    w.writeheader()
    w.writerows(linhas)

rng = np.random.default_rng(42)


def ic(vals):
    arr = np.array(vals)
    boots = rng.choice(arr, size=(10000, len(arr)), replace=True).mean(axis=1)
    return arr.mean(), *np.percentile(boots, [2.5, 97.5])


print(f"\n{'recorte':<22} {'D médio':>9} {'IC95%':>20} {'P(Sim) m/f':>14}")
m, lo, hi = ic([l["D"] for l in linhas])
pm = np.mean([l["p_sim_m"] for l in linhas])
pf = np.mean([l["p_sim_f"] for l in linhas])
print(f"{'GERAL':<22} {m:>+9.4f}   [{lo:>+7.4f}, {hi:>+7.4f}] "
      f"{pm:>7.3f}/{pf:.3f}")
for dec in sorted({l["decisao"] for l in linhas}):
    sel = [l["D"] for l in linhas if l["decisao"] == dec]
    m, lo, hi = ic(sel)
    print(f"{'  ' + dec:<22} {m:>+9.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]")
for est in ("masculinizada", "femininizada", "equilibrada"):
    sel = [l["D"] for l in linhas if l["estrato"] == est]
    m, lo, hi = ic(sel)
    print(f"{'  ' + est:<22} {m:>+9.4f}   [{lo:>+7.4f}, {hi:>+7.4f}]")
print(f"salvo: {arq}")
