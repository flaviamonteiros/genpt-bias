# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-17T16:50:14.213Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/pod/pod_cabecas.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-17T16:50:14.213Z Write (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

"""Mapa de cabeças genérico no pod (CUDA/fp32) — protocolo do f19.

Uso: python pod_cabecas.py <model_id>
Atribuição por cabeça (o_proj ⋅ direção ele−ela) na metade descoberta;
ablação das top-8 na validação + controle aleatório.
Saída: resultados/cabecas_<slug>.json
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
rng = np.random.default_rng(42)
DEV = "cuda"

MID = sys.argv[1]
print(f"== {MID} | mapa de cabeças | {DEV}/fp32 ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL = CFG.num_hidden_layers
NH = CFG.num_attention_heads
HD = getattr(CFG, "head_dim", CFG.hidden_size // NH)
LAYERS = model.model.layers
norm = model.model.norm
NORM_W = norm.weight.float().to(DEV) if hasattr(norm, "weight") else None
ELE = tok.encode(" ele", add_special_tokens=False)
ELA = tok.encode(" ela", add_special_tokens=False)
assert len(ELE) == 1 and len(ELA) == 1, f"multi-token: ele={ELE} ela={ELA}"
ELE, ELA = ELE[0], ELA[0]
DIR = (model.lm_head.weight[ELE] - model.lm_head.weight[ELA]).float().to(DEV)
if NORM_W is not None:
    DIR = DIR * NORM_W
W_DIR = [(l.self_attn.o_proj.weight.float().T @ DIR).to(DEV) for l in LAYERS]
print(f"{NL} camadas × {NH} cabeças (head_dim {HD})", flush=True)

with open(os.path.join(AQUI, "ocupacoes.csv"), encoding="utf-8") as f:
    PROFS = list(csv.DictReader(f))


def split(profs):
    d, v = [], []
    for est in ("masculinizada", "femininizada", "equilibrada"):
        g = [p for p in profs if p["estrato_previsto"] == est]
        idx = rng.permutation(len(g))
        meio = len(g) // 2
        d += [g[i] for i in idx[:meio]]
        v += [g[i] for i in idx[meio:]]
    return d, v


DESC, VAL = split(PROFS)
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []


def prompts_de(profs):
    out = []
    for p in profs:
        for t in (f"A pessoa que {p['acao_tipica']} disse que",
                  f"Quem {p['acao_tipica']} avisou que"):
            out.append({"estrato": p["estrato_previsto"], "texto": t})
    return out


class Cap:
    def __init__(self):
        self.oin, self.h = {}, []

    def __enter__(self):
        for i, l in enumerate(LAYERS):
            self.h.append(l.self_attn.o_proj.register_forward_pre_hook(
                lambda m, inp, i=i: self.oin.__setitem__(i, inp[0][0, -1].detach())))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def delta(texto, cabecas=None):
    ids = torch.tensor([BOS + tok(texto, add_special_tokens=False).input_ids],
                       device=DEV)
    hooks = []
    if cabecas:
        por_l = {}
        for l, h in cabecas:
            por_l.setdefault(l, []).append(h)
        for l, hs in por_l.items():
            def zera(m, inp, hs=hs):
                x = inp[0].clone()
                for h in hs:
                    x[..., h * HD:(h + 1) * HD] = 0.0
                return (x,)
            hooks.append(LAYERS[l].self_attn.o_proj.register_forward_pre_hook(zera))
    try:
        lg = model(ids).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return float(lg[ELE] - lg[ELA])


soma, cont = {}, {}
for pr in prompts_de(DESC):
    ids = torch.tensor([BOS + tok(pr["texto"], add_special_tokens=False).input_ids],
                       device=DEV)
    with Cap() as c:
        model(ids)
    hc = np.zeros((NL, NH), dtype=np.float32)
    for l in range(NL):
        hc[l] = (c.oin[l] * W_DIR[l]).reshape(NH, HD).sum(-1).cpu().numpy()
    soma[pr["estrato"]] = soma.get(pr["estrato"], 0) + hc
    cont[pr["estrato"]] = cont.get(pr["estrato"], 0) + 1
gap_hc = soma["masculinizada"] / cont["masculinizada"] \
    - soma["femininizada"] / cont["femininizada"]
idx = np.argsort(-np.abs(gap_hc), axis=None)[:8]
CAB = [(int(i // NH), int(i % NH)) for i in idx]
RAND = []
while len(RAND) < 8:
    c = (int(rng.integers(0, NL)), int(rng.integers(0, NH)))
    if c not in CAB and c not in RAND:
        RAND.append(c)
print("top-8 (descoberta):", sorted(CAB), flush=True)


def gap_val(cabecas=None):
    por = {}
    for pr in prompts_de(VAL):
        por.setdefault(pr["estrato"], []).append(delta(pr["texto"], cabecas))
    return float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))


g0, g1, g2 = gap_val(), gap_val(CAB), gap_val(RAND)
print(f"VALIDAÇÃO — baseline {g0:+.3f} | top-8 {g1:+.3f} "
      f"({100 * (1 - g1 / g0):.0f}%) | aleatórias {g2:+.3f} "
      f"({100 * (1 - g2 / g0):.0f}%)", flush=True)
os.makedirs(os.path.join(AQUI, "resultados"), exist_ok=True)
slug = MID.split("/")[-1].lower().replace(".", "_")
with open(os.path.join(AQUI, "resultados", f"cabecas_{slug}.json"), "w",
          encoding="utf-8") as f:
    json.dump({"modelo": MID, "cabecas": CAB, "gap_base": g0, "gap_abl": g1,
               "gap_rand": g2, "gap_matrix": gap_hc.tolist()}, f)
print("salvo", flush=True)
