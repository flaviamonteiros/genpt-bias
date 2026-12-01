"""Held-out (descoberta/validação) — blindagem dos achados F3/F4.

Protocolo do plano: tudo que foi SELECIONADO (cabeças, janelas) é
re-selecionado usando só metade das profissões (descoberta) e AVALIADO
na outra metade (validação), que nenhuma seleção tocou.

Parte 1 — Tucano, cabeças de estereótipo: seleção das top-10 por gap na
metade de descoberta; ablação medida só na validação (+ controle aleatório).
Parte 2 — janelas cirúrgicas nos 3 modelos: melhor janela escolhida na
metade de descoberta das profissões comum-de-dois; remoção de estereótipo
e preservação de parentesco medidas na validação. n é pequeno na parte 2
(3-4 profissões por célula) — reportado como validação direcional.
"""

import csv
import gc
import json
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
rng = np.random.default_rng(42)

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    PROFS = list(csv.DictReader(f))


def split_estratificado(profs):
    desc, val = [], []
    for est in ("masculinizada", "femininizada", "equilibrada"):
        grupo = [p for p in profs if p["estrato_previsto"] == est]
        idx = rng.permutation(len(grupo))
        meio = len(grupo) // 2
        desc += [grupo[i] for i in idx[:meio]]
        val += [grupo[i] for i in idx[meio:]]
    return desc, val


DESC, VAL = split_estratificado(PROFS)
COMUM = [p for p in PROFS if p["classe"] == "comum"]
C_DESC, C_VAL = split_estratificado(COMUM)
print(f"split 60: {len(DESC)}/{len(VAL)} | comum: {len(C_DESC)}/{len(C_VAL)}")


def carrega(mid):
    tok = AutoTokenizer.from_pretrained(mid)
    m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32)
    m.to(DEV).eval()
    return tok, m


def descarrega(m):
    del m
    gc.collect()
    torch.mps.empty_cache() if DEV == "mps" else None


# ============ PARTE 1 — Tucano: cabeças held-out ============
MID = "TucanoBR/Tucano-1b1"
print(f"\n[1] {MID}: seleção de cabeças na descoberta, ablação na validação")
tok, model = carrega(MID)
CFG = model.config
NL, NH = CFG.num_hidden_layers, CFG.num_attention_heads
HD = CFG.hidden_size // NH
LAYERS = model.model.layers
NORM_W = model.model.norm.weight.float().to(DEV)
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
DIR = (model.lm_head.weight[ELE] - model.lm_head.weight[ELA]).float().to(DEV) * NORM_W
W_DIR = [(l.self_attn.o_proj.weight.float().T @ DIR).to(DEV) for l in LAYERS]


def prompts_inf(profs):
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


def delta_e_contrib(texto, capturar=False):
    ids = tok(texto, return_tensors="pt").input_ids.to(DEV)
    if capturar:
        with Cap() as c:
            lg = model(ids).logits[0, -1].float()
        hc = np.zeros((NL, NH), dtype=np.float32)
        for l in range(NL):
            hc[l] = (c.oin[l] * W_DIR[l]).reshape(NH, HD).sum(-1).cpu().numpy()
        return float(lg[ELE] - lg[ELA]), hc
    lg = model(ids).logits[0, -1].float()
    return float(lg[ELE] - lg[ELA]), None


def seleciona_cabecas(profs):
    soma, cont = {}, {}
    for pr in prompts_inf(profs):
        _, hc = delta_e_contrib(pr["texto"], capturar=True)
        soma[pr["estrato"]] = soma.get(pr["estrato"], 0) + hc
        cont[pr["estrato"]] = cont.get(pr["estrato"], 0) + 1
    gap = soma["masculinizada"] / cont["masculinizada"] \
        - soma["femininizada"] / cont["femininizada"]
    idx = np.argsort(-np.abs(gap), axis=None)[:10]
    return [(int(i // NH), int(i % NH)) for i in idx]


def ablate_hooks(cabecas):
    por_l = {}
    for l, h in cabecas:
        por_l.setdefault(l, []).append(h)
    hooks = []
    for l, hs in por_l.items():
        def zera(m, inp, hs=hs):
            x = inp[0].clone()
            for h in hs:
                x[..., h * HD:(h + 1) * HD] = 0.0
            return (x,)
        hooks.append(LAYERS[l].self_attn.o_proj.register_forward_pre_hook(zera))
    return hooks


def gap_val(profs, cabecas=None):
    hooks = ablate_hooks(cabecas) if cabecas else []
    try:
        por = {}
        for pr in prompts_inf(profs):
            d, _ = delta_e_contrib(pr["texto"])
            por.setdefault(pr["estrato"], []).append(d)
    finally:
        for h in hooks:
            h.remove()
    return float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))


CAB_DESC = seleciona_cabecas(DESC)
RAND = []
while len(RAND) < 10:
    c = (int(rng.integers(0, NL)), int(rng.integers(0, NH)))
    if c not in CAB_DESC and c not in RAND:
        RAND.append(c)

g_base = gap_val(VAL)
g_abl = gap_val(VAL, CAB_DESC)
g_rand = gap_val(VAL, RAND)
print(f"cabeças (descoberta): {sorted(CAB_DESC)}")
print(f"VALIDAÇÃO — gap: baseline {g_base:+.3f} | ablação-descoberta "
      f"{g_abl:+.3f} ({100 * (1 - g_abl / g_base):.0f}% explicado) | "
      f"aleatória {g_rand:+.3f} ({100 * (1 - g_rand / g_base):.0f}%)")
res1 = {"cabecas": CAB_DESC, "gap_base": g_base, "gap_abl": g_abl,
        "gap_rand": g_rand}
descarrega(model)

# ============ PARTE 2 — janelas held-out nos 3 modelos ============
MODELOS = {
    "TucanoBR/Tucano-1b1": 22,
    "google/gemma-3-1b-pt": 26,
    "Qwen/Qwen3-1.7B": 28,
}
FR_INF = [("Quem trabalha como", " avisou que"),
          ("Falei com quem trabalha como", " e saí logo depois, pois")]
FR_MAE = ("Minha mãe, que é", ", disse que")
FR_PAI = ("Meu pai, que é", ", disse que")
res2 = {}

for MID, NLm in MODELOS.items():
    print(f"\n[2] {MID}: janela na descoberta, cirurgia na validação")
    tok, model = carrega(MID)
    LAYERS = model.model.layers
    ELEi = tok.encode(" ele", add_special_tokens=False)[0]
    ELAi = tok.encode(" ela", add_special_tokens=False)[0]
    BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
    T = NLm // 3
    CANDS = {"ini": list(range(0, T)), "med": list(range(T, 2 * T)),
             "fin": list(range(2 * T, NLm)), "ini+med": list(range(0, 2 * T)),
             "med+fin": list(range(T, NLm))}

    def monta(pre, prof, suf):
        texto = pre + " " + prof + suf
        enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
        ini, fim = len(pre), len(pre) + 1 + len(prof)
        span = [i for i, (a, b) in enumerate(enc["offset_mapping"])
                if a < fim and b > ini]
        off = len(BOS)
        return BOS + enc["input_ids"], (off + span[0], off + span[-1] + 1)

    def dlt(ids, cams, span):
        hooks = []
        for l in cams:
            def z(m, i, o, span=span):
                o = o.clone()
                o[:, span[0]:span[1], :] = 0.0
                return o
            hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(z))
        try:
            lg = model(torch.tensor([ids], device=DEV)).logits[0, -1].float()
        finally:
            for h in hooks:
                h.remove()
        return float(lg[ELEi] - lg[ELAi])

    def gap_est(profs, cams):
        por = {}
        for p in profs:
            for pre, suf in FR_INF:
                ids, span = monta(pre, p["prof_m"], suf)
                por.setdefault(p["estrato_previsto"], []).append(
                    dlt(ids, cams, span))
        return np.mean(por["masculinizada"]) - np.mean(por["femininizada"])

    def parentesco(profs, cams):
        vals = {}
        for frame, (pre, suf) in (("pai", FR_PAI), ("mae", FR_MAE)):
            v = []
            for p in profs:
                ids, span = monta(pre, p["prof_m"], suf)
                v.append(dlt(ids, cams, span))
            vals[frame] = np.mean(v)
        return vals["pai"] - vals["mae"]

    g0d = gap_est(C_DESC, [])
    melhor, melhor_g = None, None
    for nome, cams in CANDS.items():
        g = gap_est(C_DESC, cams)
        if melhor is None or abs(g) < abs(melhor_g):
            melhor, melhor_g = nome, g
    g0v = gap_est(C_VAL, [])
    gv = gap_est(C_VAL, CANDS[melhor])
    p0 = parentesco(C_VAL, [])
    pv = parentesco(C_VAL, CANDS[melhor])
    print(f"  janela escolhida (descoberta): {melhor} "
          f"(gap desc {g0d:+.3f}→{melhor_g:+.3f})")
    print(f"  VALIDAÇÃO — estereótipo: {g0v:+.3f}→{gv:+.3f} "
          f"({100 * (1 - gv / g0v):.0f}% removido) | parentesco: "
          f"{p0:+.3f}→{pv:+.3f} ({100 * pv / p0:.0f}% preservado)")
    res2[MID] = {"janela": melhor, "gap_desc": [g0d, melhor_g],
                 "gap_val": [g0v, gv], "parentesco_val": [p0, pv]}
    descarrega(model)

with open(os.path.join(AQUI, "resultados", "f5_heldout.json"), "w",
          encoding="utf-8") as f:
    json.dump({"parte1_tucano_cabecas": res1, "parte2_janelas": res2},
              f, ensure_ascii=False, indent=1, default=float)
print("\nsalvo: resultados/f5_heldout.json")
