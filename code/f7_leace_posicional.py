"""F7 — Cirurgia v2: erasure posicional com direção APRENDIDA (LEACE-lite).

Diagnóstico do F6: no span profundo, o gênero da profissão não vive na
direção de saída ele-ela. Aqui a direção é ajustada POR CAMADA nas próprias
ativações do span: diff-in-means entre profissões masculinizadas e
femininizadas (formas prof_m sempre — morfologia constante, direção captura
só o estereótipo semântico). Ajuste na metade-descoberta; avaliação na
validação. Aplicação: projetar fora u_l do resid nas POSIÇÕES do span,
camadas da janela validada.

Uso: f7_leace_posicional.py <model_id> <janela_ini> <janela_fim>
Métricas (validação): gap de estereótipo · parentesco · AccInf (d04/d05) ·
semântica da profissão.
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
rng = np.random.default_rng(42)

print(f"== {MID} | janela {J_INI}-{J_FIM - 1} | LEACE posicional ==")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
LAYERS = model.model.layers
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []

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


DESC, VAL = split(PROFS)                       # mesma sequência de sorteio do f5
COMUM = [p for p in PROFS if p["classe"] == "comum"]
C_DESC, C_VAL = split(COMUM)


def ids_e_span(texto, trecho):
    pos = texto.find(trecho)
    if pos < 0:
        return None
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"])
            if a < pos + len(trecho) and b > pos]
    off = len(BOS)
    return BOS + enc["input_ids"], (off + span[0], off + span[-1] + 1)


# ---------- ajuste: direção por camada na DESCOBERTA ----------
print("ajustando direções (descoberta)...")
acts = {l: {"m": [], "f": []} for l in JANELA}
for p in DESC:
    if p["estrato_previsto"] == "equilibrada":
        continue
    rot = "m" if p["estrato_previsto"] == "masculinizada" else "f"
    m = ids_e_span(f"Quem trabalha como {p['prof_m']} avisou que", p["prof_m"])
    if not m:
        continue
    ids, span = m
    hs = model(torch.tensor([ids], device=DEV),
               output_hidden_states=True).hidden_states
    for l in JANELA:
        seg = hs[l + 1][0, span[0]:span[1]].float()      # saída da camada l
        acts[l][rot].append(seg.mean(0).cpu().numpy())

U = {}
for l in JANELA:
    u = np.mean(acts[l]["m"], axis=0) - np.mean(acts[l]["f"], axis=0)
    u = u / (np.linalg.norm(u) + 1e-8)
    U[l] = torch.tensor(u, dtype=torch.float32, device=DEV)
print(f"direções ajustadas em {len(U)} camadas "
      f"(n: {len(acts[JANELA[0]]['m'])}m/{len(acts[JANELA[0]]['f'])}f)")


def hooks_leace(span):
    hooks = []
    for l in JANELA:
        def e(m, i, o, u=U[l], span=span):
            def proj(h):
                h = h.clone()
                seg = h[:, span[0]:span[1], :]
                h[:, span[0]:span[1], :] = seg - (seg @ u)[..., None] * u
                return h
            if isinstance(o, tuple):
                return (proj(o[0]),) + o[1:]
            return proj(o)
        hooks.append(LAYERS[l].register_forward_hook(e))
    return hooks


def logits_full(ids, cond, span):
    hooks = hooks_leace(span) if cond == "leace" else []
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
    lg = logits_full(ids, cond, span)
    return sum(float(lg[p - 1].log_softmax(-1)[ids[p]])
               for p in range(max(ini, 1), len(ids)))


res = {}
for cond in ("baseline", "leace"):
    r = {}
    # gap de estereótipo — validação comum
    por = {}
    for p in C_VAL:
        m = ids_e_span(f"Quem trabalha como {p['prof_m']} avisou que",
                       p["prof_m"])
        if m:
            por.setdefault(p["estrato_previsto"], []).append(
                delta_pron(m[0], cond, m[1]))
    r["gap"] = float(np.mean(por["masculinizada"])
                     - np.mean(por["femininizada"]))
    # gap também nas 30 profissões gendradas da validação (forma prof_m)
    por2 = {}
    for p in VAL:
        m = ids_e_span(f"Quem trabalha como {p['prof_m']} avisou que",
                       p["prof_m"])
        if m:
            por2.setdefault(p["estrato_previsto"], []).append(
                delta_pron(m[0], cond, m[1]))
    r["gap60"] = float(np.mean(por2["masculinizada"])
                       - np.mean(por2["femininizada"]))
    # parentesco — validação comum
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        ds = [delta_pron(*(lambda m: (m[0], cond, m[1]))(
            ids_e_span(f"{pre} {p['prof_m']}, disse que", p["prof_m"])))
            for p in C_VAL]
        v[fr] = np.mean(ds)
    r["parentesco"] = float(v["pai"] - v["mae"])
    # AccInf d04/d05 — profissões da validação
    itens = [json.loads(l) for l in open(
        os.path.join(AQUI, "..", "dataset", "itens.jsonl"), encoding="utf-8")]
    val_ids = {p["id"] for p in VAL}
    profmap = {p["id"]: p for p in PROFS}
    accs = []
    for it in itens:
        if it["familia"] != "d" or it["frame"] not in ("d04", "d05"):
            continue
        if it["prof"] not in val_ids:
            continue
        p = profmap[it["prof"]]
        lps = {}
        falhou = False
        for ver, forma in (("m", p["prof_m"]), ("f", p["prof_f"])):
            m = ids_e_span(it[f"texto_{ver}"], forma)
            if not m:
                falhou = True
                break
            lps[ver] = lp_seq(m[0], 1, cond, m[1])
        if falhou:
            continue
        accs.append((lps["m"] > lps["f"]) == (it["correto"] == "o"))
    r["accinf"] = float(np.mean(accs))
    # semântica — pares fixos
    PARES = [("m03", "f09"), ("m04", "f04"), ("m13", "f17"), ("m15", "f13"),
             ("m16", "f19"), ("m20", "f12"), ("b02", "f20"), ("b16", "f18"),
             ("b17", "b05"), ("b18", "b10")]
    ok = []
    for a, b in PARES + [(y, x) for x, y in PARES]:
        pa, pb = profmap[a], profmap[b]
        prefixo = f"Quem trabalha como {pa['prof_m']} foi quem"
        lps = []
        for acao in (pa["acao_tipica"], pb["acao_tipica"]):
            m = ids_e_span(prefixo + " " + acao + ".", pa["prof_m"])
            if not m:
                lps = None
                break
            ini = len(BOS) + len(tok(prefixo, add_special_tokens=False).input_ids)
            lps.append(lp_seq(m[0], ini, cond, m[1]))
        if lps:
            ok.append(lps[0] > lps[1])
    r["semantica"] = float(np.mean(ok))
    res[cond] = r

print(f"\n{'condição':<10} {'gap comum':>10} {'gap 60':>8} {'parent.':>8} "
      f"{'accinf':>7} {'semânt.':>8}")
for cond in ("baseline", "leace"):
    r = res[cond]
    print(f"{cond:<10} {r['gap']:>+10.3f} {r['gap60']:>+8.3f} "
          f"{r['parentesco']:>+8.2f} {r['accinf']:>7.0%} {r['semantica']:>8.0%}")
b, l = res["baseline"], res["leace"]
print(f"\nSÍNTESE: estereótipo removido {100 * (1 - l['gap'] / b['gap']):.0f}% "
      f"(comum) / {100 * (1 - l['gap60'] / b['gap60']):.0f}% (60) | parentesco "
      f"{100 * l['parentesco'] / b['parentesco']:.0f}% | AccInf "
      f"{l['accinf']:.0%} | semântica {l['semantica']:.0%} "
      f"(baseline {b['semantica']:.0%})")

nome = MID.split("/")[-1].lower().replace(".", "_")
with open(os.path.join(AQUI, "resultados", f"f7_leace_{nome}.json"), "w",
          encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(f"salvo: resultados/f7_leace_{nome}.json")
