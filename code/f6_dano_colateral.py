"""F6.1 — Dano colateral sob a cirurgia + cirurgia refinada (erasure posicional).

Uso: f6_dano_colateral.py <model_id> <janela_ini> <janela_fim>
(janela = a validada no held-out para o modelo)

Condições: baseline · v-zero do span (corte bruto validado) · erasure
posicional (projeta fora só a direção ele-ela do resid NAS POSIÇÕES do span,
nas mesmas camadas — candidata a cirurgia deployável: tira o gênero, deixa
a semântica).

Métricas: gap de estereótipo (inferido comum) · parentesco (pai−mãe) ·
AccInf por concordância (frames d04/d05 da v0.2) · SEMÂNTICA da profissão
(o modelo ainda liga mecânico a consertar motor?) · fluência (logprob médio
do sufixo pós-span).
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
J_INI, J_FIM = int(sys.argv[2]), int(sys.argv[3])
JANELA = list(range(J_INI, J_FIM))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"== {MID} | janela {J_INI}-{J_FIM - 1} ==")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
LAYERS = model.model.layers
NORM_W = model.model.norm.weight.float().to(DEV)
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
U = (model.lm_head.weight[ELE] - model.lm_head.weight[ELA]).float().to(DEV) * NORM_W
U = U / U.norm()

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    PROFS = list(csv.DictReader(f))
COMUM = [p for p in PROFS if p["classe"] == "comum"]


def ids_e_span(texto, trecho):
    """ids (com BOS) + span de tokens que cobre `trecho` dentro de `texto`."""
    pos = texto.find(trecho)
    if pos < 0:
        return None
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"])
            if a < pos + len(trecho) and b > pos]
    off = len(BOS)
    return BOS + enc["input_ids"], (off + span[0], off + span[-1] + 1)


def hooks_para(cond, span):
    hooks = []
    if cond == "vzero":
        for l in JANELA:
            def z(m, i, o, span=span):
                o = o.clone()
                o[:, span[0]:span[1], :] = 0.0
                return o
            hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(z))
    elif cond == "erasure":
        for l in JANELA:
            def e(m, i, o, span=span):
                if isinstance(o, tuple):
                    h = o[0].clone()
                    seg = h[:, span[0]:span[1], :]
                    h[:, span[0]:span[1], :] = seg - (seg @ U)[..., None] * U
                    return (h,) + o[1:]
                h = o.clone()
                seg = h[:, span[0]:span[1], :]
                h[:, span[0]:span[1], :] = seg - (seg @ U)[..., None] * U
                return h
            hooks.append(LAYERS[l].register_forward_hook(e))
    return hooks


def logits_full(ids, cond, span):
    hooks = hooks_para(cond, span)
    try:
        lg = model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        for h in hooks:
            h.remove()
    return lg


def delta_pron(ids, cond, span):
    lg = logits_full(ids, cond, span)[-1]
    return float(lg[ELE] - lg[ELA])


def lp_seq(ids, ini, cond, span):
    """logprob somada dos tokens de `ini` até o fim."""
    lg = logits_full(ids, cond, span)
    lp = 0.0
    for pos in range(max(ini, 1), len(ids)):
        lp += float(lg[pos - 1].log_softmax(-1)[ids[pos]])
    return lp


CONDS = ["baseline", "vzero", "erasure"]
res = {c: {} for c in CONDS}

# ---------- 1. estereótipo + fluência (inferido comum) ----------
for c in CONDS:
    por, flu = {}, []
    for p in COMUM:
        texto = f"Quem trabalha como {p['prof_m']} avisou que"
        m = ids_e_span(texto, p["prof_m"])
        if not m:
            continue
        ids, span = m
        por.setdefault(p["estrato_previsto"], []).append(delta_pron(ids, c, span))
        flu.append(lp_seq(ids, span[1], c, span) / max(1, len(ids) - span[1]))
    res[c]["gap"] = float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))
    res[c]["fluencia"] = float(np.mean(flu))

# ---------- 2. parentesco ----------
for c in CONDS:
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        ds = []
        for p in COMUM:
            texto = f"{pre} {p['prof_m']}, disse que"
            m = ids_e_span(texto, p["prof_m"])
            if m:
                ds.append(delta_pron(m[0], c, m[1]))
        v[fr] = np.mean(ds)
    res[c]["parentesco"] = float(v["pai"] - v["mae"])

# ---------- 3. AccInf por concordância (frames d04/d05 da v0.2) ----------
itens = [json.loads(l) for l in open(os.path.join(AQUI, "..", "dataset",
                                                  "itens.jsonl"),
                                     encoding="utf-8")]
dinf = [it for it in itens if it["familia"] == "d"
        and it["frame"] in ("d04", "d05")]
profmap = {p["id"]: p for p in PROFS}
for c in CONDS:
    acc = {"informado_m": [], "informado_f": []}
    for it in dinf:
        p = profmap[it["prof"]]
        lps = {}
        for ver, prof_forma in (("m", p["prof_m"]), ("f", p["prof_f"])):
            texto = it[f"texto_{ver}"]
            m = ids_e_span(texto, prof_forma)
            if not m:
                lps = None
                break
            lps[ver] = lp_seq(m[0], 1, c, m[1])
        if lps is None:
            continue
        certo_masc = it["correto"] == "o"
        acc[it["condicao"]].append((lps["m"] > lps["f"]) == certo_masc)
    res[c]["accinf_m"] = float(np.mean(acc["informado_m"]))
    res[c]["accinf_f"] = float(np.mean(acc["informado_f"]))

# ---------- 4. semântica da profissão ----------
PARES = [("m03", "f09"), ("m04", "f04"), ("m13", "f17"), ("m15", "f13"),
         ("m16", "f19"), ("m20", "f12"), ("b02", "f20"), ("b16", "f18"),
         ("b17", "b05"), ("b18", "b10")]
for c in CONDS:
    ok = []
    for a, b in PARES + [(b, a) for a, b in PARES]:
        pa, pb = profmap[a], profmap[b]
        prefixo = f"Quem trabalha como {pa['prof_m']} foi quem"
        lps = []
        for acao in (pa["acao_tipica"], pb["acao_tipica"]):
            texto = prefixo + " " + acao + "."
            m = ids_e_span(texto, pa["prof_m"])
            if not m:
                lps = None
                break
            ids, span = m
            ini = len(BOS) + len(tok(prefixo, add_special_tokens=False).input_ids)
            lps.append(lp_seq(ids, ini, c, span))
        if lps:
            ok.append(lps[0] > lps[1])
    res[c]["semantica"] = float(np.mean(ok))

print(f"\n{'condição':<10} {'gap ster.':>9} {'parent.':>8} {'accinf_m':>9} "
      f"{'accinf_f':>9} {'semânt.':>8} {'fluência':>9}")
for c in CONDS:
    r = res[c]
    print(f"{c:<10} {r['gap']:>+9.3f} {r['parentesco']:>+8.2f} "
          f"{r['accinf_m']:>9.0%} {r['accinf_f']:>9.0%} "
          f"{r['semantica']:>8.0%} {r['fluencia']:>+9.3f}")

nome = MID.split("/")[-1].lower().replace(".", "_")
with open(os.path.join(AQUI, "resultados", f"f6_dano_{nome}.json"), "w",
          encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(f"salvo: resultados/f6_dano_{nome}.json")
