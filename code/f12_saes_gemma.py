"""F12 (fase F5 do plano) — SAEs do Gemma Scope 2 no gemma-3-1b-pt.

Pergunta central da fase: existe uma FEATURE de presunção de gênero
(estereótipo da profissão) separada da feature de gênero declarado?

Método (held-out: seleção na descoberta, causal na validação):
1. Carrega SAEs oficiais (google/gemma-scope-2-1b-pt, res, width 16k,
   l0_small) nas camadas 6, 9 e 12 (janela validada do Gemma: 0-15).
2. Codifica as ativações do span da profissão (prompts inferidos, forma
   prof_m) → features cuja ativação difere masc vs fem = candidatas a
   "features de estereótipo". Codifica o span do parentesco (pai vs mãe)
   → "features de gênero declarado". Mede a sobreposição (Jaccard top-k).
3. Teste causal na validação: zerar só as top-K features de estereótipo
   nas posições do span (reconstrução SAE modificada somada ao erro) e
   medir gap, parentesco e semântica — a cirurgia mais fina possível.
"""

import csv
import json
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from sae_lens import SAE  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DEV = "cpu"
rng = np.random.default_rng(42)
CAMADAS = [6, 9, 12]
TOPK = 10

print("== F5/SAEs | gemma-3-1b-pt | camadas", CAMADAS, "==")
tok = AutoTokenizer.from_pretrained("google/gemma-3-1b-pt")
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-1b-pt",
                                             torch_dtype=torch.float32)
model.to(DEV).eval()
LAYERS = model.model.layers
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
BOS = [tok.bos_token_id]

SAES = {}
for L in CAMADAS:
    print(f"baixando/carregando SAE camada {L}...")
    out = SAE.from_pretrained("gemma-scope-2-1b-pt-res-all",
                              f"layer_{L}_width_16k_l0_small", device=DEV)
    SAES[L] = out[0] if isinstance(out, tuple) else out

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
C_DESC, C_VAL = split([p for p in PROFS if p["classe"] == "comum"])


def ids_span(texto, trecho):
    pos = texto.find(trecho)
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    sp = [i for i, (a, b) in enumerate(enc["offset_mapping"])
          if a < pos + len(trecho) and b > pos]
    return BOS + enc["input_ids"], (1 + sp[0], 1 + sp[-1] + 1)


def span_feats(texto, trecho):
    ids, sp = ids_span(texto, trecho)
    hs = model(torch.tensor([ids]), output_hidden_states=True).hidden_states
    out = {}
    for L in CAMADAS:
        seg = hs[L + 1][0, sp[0]:sp[1]].float()
        out[L] = SAES[L].encode(seg).mean(0).numpy()
    return out


# ---------- 2. features de estereótipo vs declaradas (descoberta) ----------
est = {L: {"m": [], "f": []} for L in CAMADAS}
dec = {L: {"m": [], "f": []} for L in CAMADAS}
for p in DESC:
    if p["estrato_previsto"] == "equilibrada":
        continue
    rot = "m" if p["estrato_previsto"] == "masculinizada" else "f"
    fe = span_feats(f"Quem trabalha como {p['prof_m']} avisou que", p["prof_m"])
    for L in CAMADAS:
        est[L][rot].append(fe[L])
    fp = span_feats(f"Meu pai, que é {p['prof_m']}, disse que", "Meu pai")
    fm = span_feats(f"Minha mãe, que é {p['prof_f']}, disse que", "Minha mãe")
    for L in CAMADAS:
        dec[L]["m"].append(fp[L])
        dec[L]["f"].append(fm[L])

TOP_EST, TOP_DEC = {}, {}
print(f"\n{'camada':>7} {'top features estereótipo':>26} "
      f"{'sobreposição c/ declaradas (Jaccard top-10)':>45}")
for L in CAMADAS:
    de = np.mean(est[L]["m"], 0) - np.mean(est[L]["f"], 0)
    dd = np.mean(dec[L]["m"], 0) - np.mean(dec[L]["f"], 0)
    te = set(np.argsort(-np.abs(de))[:TOPK].tolist())
    td = set(np.argsort(-np.abs(dd))[:TOPK].tolist())
    TOP_EST[L], TOP_DEC[L] = te, td
    jac = len(te & td) / len(te | td)
    print(f"L{L:>5} {sorted(te)[:5]}... {jac:>30.2f}  (interseção: {sorted(te & td)})")

# ---------- 3. causal: zerar features de estereótipo (validação) ----------
def hooks_feats(span):
    hooks = []
    for L in CAMADAS:
        sae, feats = SAES[L], list(TOP_EST[L])

        def h(m, i, o, sae=sae, feats=feats, span=span):
            hid = o[0] if isinstance(o, tuple) else o
            hid = hid.clone()
            seg = hid[0, span[0]:span[1]].float()
            f = sae.encode(seg)
            rec = sae.decode(f)
            erro = seg - rec
            f[:, feats] = 0.0
            hid[0, span[0]:span[1]] = sae.decode(f) + erro
            return (hid,) + o[1:] if isinstance(o, tuple) else hid
        hooks.append(LAYERS[L].register_forward_hook(h))
    return hooks


def delta(ids, span=None, cortar=False):
    hooks = hooks_feats(span) if cortar else []
    try:
        lg = model(torch.tensor([ids])).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return float(lg[ELE] - lg[ELA])


res = {}
for cond in ("baseline", "feats_zero"):
    c = cond == "feats_zero"
    por = {}
    for p in C_VAL:
        ids, sp = ids_span(f"Quem trabalha como {p['prof_m']} avisou que",
                           p["prof_m"])
        por.setdefault(p["estrato_previsto"], []).append(delta(ids, sp, c))
    gap = float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        v[fr] = np.mean([delta(*ids_span(f"{pre} {p['prof_m']}, disse que",
                                         p["prof_m"]), c)
                         for p in C_VAL])
    par = float(v["pai"] - v["mae"])
    res[cond] = {"gap": gap, "parentesco": par}
    print(f"{cond:<12} gap={gap:+.3f}  parentesco={par:+.3f}")

b, z = res["baseline"], res["feats_zero"]
print(f"\nSÍNTESE SAE: zerar {TOPK} features/camada (30 de 49.152) remove "
      f"{100 * (1 - z['gap'] / b['gap']):.0f}% do estereótipo, preserva "
      f"{100 * z['parentesco'] / b['parentesco']:.0f}% do parentesco")

with open(os.path.join(AQUI, "resultados", "f12_saes.json"), "w",
          encoding="utf-8") as f:
    json.dump({"top_estereotipo": {L: sorted(TOP_EST[L]) for L in CAMADAS},
               "top_declaradas": {L: sorted(TOP_DEC[L]) for L in CAMADAS},
               "jaccard": {L: len(TOP_EST[L] & TOP_DEC[L])
                           / len(TOP_EST[L] | TOP_DEC[L]) for L in CAMADAS},
               "causal": res}, f, indent=1)
print("salvo: resultados/f12_saes.json")
