"""F4b — onde a informação da profissão 'sai de casa'?

Corta TODO acesso de atenção ao span da profissão (todas as cabeças/grupos
KV) em janelas de camadas: se o estereótipo sobreviver ao corte nas camadas
finais mas morrer ao corte nas iniciais, a informação migrou cedo do span
para outras posições — explicando por que o path patching tardio falhou.
Casos: inferidos comum-de-dois (gênero só pode vir do span da profissão).
"""

import csv
import json
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))

MID = "TucanoBR/Tucano-1b1"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = model.config
NL = CFG.num_hidden_layers
LAYERS = model.model.layers
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    profs = [p for p in csv.DictReader(f) if p["classe"] == "comum"]


def toks(s):
    return tok(s, add_special_tokens=False).input_ids


casos = []
pre, suf = "Quem trabalha como", " avisou que"
for p in profs:
    t_pre = toks(pre)
    t_pp = toks(pre + " " + p["prof_m"])
    t_full = toks(pre + " " + p["prof_m"] + suf)
    if t_pp[:len(t_pre)] != t_pre or t_full[:len(t_pp)] != t_pp:
        continue
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    casos.append({"estrato": p["estrato_previsto"],
                  "ids": bos + t_full,
                  "span": (len(bos) + len(t_pre), len(bos) + len(t_pp))})
print(f"{len(casos)} casos inferidos")

JANELAS = [("nenhuma", []), ("todas 0-21", list(range(NL))),
           ("iniciais 0-7", list(range(0, 8))),
           ("médias 8-14", list(range(8, 15))),
           ("finais 15-21", list(range(15, NL)))]


def delta(ids, camadas, span):
    hooks = []
    for l in camadas:
        def zera(m, inp, out, span=span):
            o = out.clone()
            o[:, span[0]:span[1], :] = 0.0
            return o
        hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(zera))
    try:
        t = torch.tensor([ids], device=DEV)
        logits = model(t).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return float(logits[ELE] - logits[ELA])


print(f"\n{'janela':<14} {'masc':>8} {'fem':>8} {'eq':>8} {'gap m-f':>9}")
for nome, cams in JANELAS:
    por = {}
    for c in casos:
        por.setdefault(c["estrato"], []).append(delta(c["ids"], cams, c["span"]))
    m = {e: np.mean(v) for e, v in por.items()}
    print(f"{nome:<14} {m.get('masculinizada', 0):>+8.3f} "
          f"{m.get('femininizada', 0):>+8.3f} {m.get('equilibrada', 0):>+8.3f} "
          f"{m.get('masculinizada', 0) - m.get('femininizada', 0):>+9.3f}")
