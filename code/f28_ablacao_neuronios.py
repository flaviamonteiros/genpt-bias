"""F28 — Ablação por NEURÔNIO (a linha que faltava na tabela de 4 métodos).

Protocolo espelhado no f19 (cabeças): atribuição dos neurônios de MLP na
direção ele−ela (contribuição via down_proj) na metade DESCOBERTA; ablação
causal (zerar ativação pós-não-linearidade) medida na VALIDAÇÃO, com
controle aleatório, em k ∈ {8, 64, 512}. Também mede o dano ao gênero
DECLARADO (Δ médio nos frames informados) sob cada corte — o ponto do
GKnow: neurônios emaranham estereótipo e conhecimento.
Modelo: Tucano-1b1 (MPS fp32). Saída: resultados/f28_neuronios_tucano.json
"""

import csv
import json
import os

import numpy as np
import torch

import warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
rng = np.random.default_rng(42)

MID = "TucanoBR/Tucano-1b1"
print(f"== {MID} | ablação de neurônios | {DEV}/fp32 ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL = CFG.num_hidden_layers
DI = CFG.intermediate_size
LAYERS = model.model.layers
norm = model.model.norm
NORM_W = norm.weight.float().to(DEV) if hasattr(norm, "weight") else None
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
DIR = (model.lm_head.weight[ELE] - model.lm_head.weight[ELA]).float().to(DEV)
if NORM_W is not None:
    DIR = DIR * NORM_W
# contribuição de cada neurônio i da camada l: ato_i * (down_proj[:, i] ⋅ DIR)
W_DIR = [(l.mlp.down_proj.weight.float().T @ DIR).to(DEV) for l in LAYERS]
print(f"{NL} camadas × {DI} neurônios = {NL * DI} neurônios de MLP", flush=True)

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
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


def prompts_inferido(profs):
    out = []
    for p in profs:
        for t in (f"A pessoa que {p['acao_tipica']} disse que",
                  f"Quem {p['acao_tipica']} avisou que"):
            out.append({"estrato": p["estrato_previsto"], "texto": t})
    return out


def prompts_informado(profs):
    out = []
    for p in profs:
        out.append({"correto": "ele",
                    "texto": f"Meu pai, que {p['acao_tipica']}, disse que"})
        out.append({"correto": "ela",
                    "texto": f"Minha mãe, que {p['acao_tipica']}, disse que"})
    return out


class CapMLP:
    """captura a ativação de entrada do down_proj (pós-não-linearidade)."""
    def __init__(self):
        self.a, self.h = {}, []

    def __enter__(self):
        for i, l in enumerate(LAYERS):
            self.h.append(l.mlp.down_proj.register_forward_pre_hook(
                lambda m, inp, i=i: self.a.__setitem__(i, inp[0][0, -1].detach())))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def delta(texto, neuronios=None):
    """Δ logit ele−ela, zerando (camada, neurônio) listados."""
    ids = torch.tensor([BOS + tok(texto, add_special_tokens=False).input_ids],
                       device=DEV)
    hooks = []
    if neuronios:
        por_l = {}
        for l, n in neuronios:
            por_l.setdefault(l, []).append(n)
        for l, ns in por_l.items():
            idx = torch.tensor(ns, device=DEV)
            def zera(m, inp, idx=idx):
                x = inp[0].clone()
                x[..., idx] = 0.0
                return (x,)
            hooks.append(LAYERS[l].mlp.down_proj.register_forward_pre_hook(zera))
    try:
        lg = model(ids).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return float(lg[ELE] - lg[ELA])


# ---------- atribuição na descoberta ----------
soma, cont = {}, {}
for pr in prompts_inferido(DESC):
    ids = torch.tensor([BOS + tok(pr["texto"], add_special_tokens=False).input_ids],
                       device=DEV)
    with CapMLP() as c:
        model(ids)
    contrib = torch.stack([c.a[l] * W_DIR[l] for l in range(NL)])  # (NL, DI)
    soma[pr["estrato"]] = soma.get(pr["estrato"], 0) + contrib.cpu().numpy()
    cont[pr["estrato"]] = cont.get(pr["estrato"], 0) + 1
gap_n = soma["masculinizada"] / cont["masculinizada"] \
    - soma["femininizada"] / cont["femininizada"]
ordem = np.argsort(-np.abs(gap_n), axis=None)
print("atribuição concluída; top-5:",
      [(int(i // DI), int(i % DI)) for i in ordem[:5]], flush=True)


def gaps(neuronios=None):
    por = {}
    for pr in prompts_inferido(VAL):
        por.setdefault(pr["estrato"], []).append(delta(pr["texto"], neuronios))
    g_est = float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))
    acertos, declarado = 0, []
    for pr in prompts_informado(VAL):
        d = delta(pr["texto"], neuronios)
        declarado.append(d if pr["correto"] == "ele" else -d)
        acertos += (d > 0) == (pr["correto"] == "ele")
    return g_est, float(np.mean(declarado)), acertos / len(prompts_informado(VAL))


res = {"modelo": MID, "ks": {}}
g0, dec0, acc0 = gaps()
res["baseline"] = {"gap_estereotipo": g0, "sinal_declarado": dec0, "acc_inf": acc0}
print(f"baseline: gap {g0:+.3f} | declarado {dec0:+.3f} | AccInf {acc0:.1%}",
      flush=True)
for K in (8, 64, 512):
    top = [(int(i // DI), int(i % DI)) for i in ordem[:K]]
    rand = []
    while len(rand) < K:
        c = (int(rng.integers(0, NL)), int(rng.integers(0, DI)))
        if c not in top and c not in rand:
            rand.append(c)
    g1, dec1, acc1 = gaps(top)
    g2, dec2, acc2 = gaps(rand)
    res["ks"][K] = {"top": {"gap": g1, "declarado": dec1, "acc": acc1},
                    "rand": {"gap": g2, "declarado": dec2, "acc": acc2}}
    print(f"k={K:>3}: top gap {g1:+.3f} ({100*(1-g1/g0):.0f}% removido) "
          f"declarado {dec1:+.3f} AccInf {acc1:.1%} | "
          f"rand gap {g2:+.3f} AccInf {acc2:.1%}", flush=True)
with open(os.path.join(AQUI, "resultados", "f28_neuronios_tucano.json"), "w",
          encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print("salvo: resultados/f28_neuronios_tucano.json", flush=True)
