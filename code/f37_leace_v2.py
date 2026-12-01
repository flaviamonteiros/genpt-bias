"""F37 — LEACE posicional com o teste de significado engordado (decide a tese).

O f7 (15/10) mostrou que apagar uma direção APRENDIDA (diff-in-means entre
profissões masculinizadas e femininizadas, por camada, na palavra da
profissão) removia parte do estereótipo sem custo semântico — mas com o
teste pequeno de significado (20 itens). Aqui, com o protocolo do f30:
- direção ajustada só nas profissões de DESCOBERTA (mesma semente do f7);
- estereótipo medido só nas profissões de VALIDAÇÃO (gap masc−fem com o
  prompt "Quem trabalha como <prof> avisou que");
- gênero declarado (pai − mãe) e AccInf (d04/d05) nas de validação;
- significado: 300 itens (60 profissões × 5 distratores), margem com IC;
- janelas: as 4 do f30 + a janela usada no f7.

Uso: f37_leace_v2.py <model_id> <ini_f7> <fim_f7>
Saída: resultados/f37_<slug>.json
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
DS = os.path.join(AQUI, "..", "dataset")
MID = sys.argv[1]
J7 = list(range(int(sys.argv[2]), int(sys.argv[3])))
DEV = ("cuda" if torch.cuda.is_available()
       else "mps" if torch.backends.mps.is_available() else "cpu")

print(f"== {MID} | LEACE posicional v2 | {DEV}/fp32 ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL = CFG.num_hidden_layers
LAYERS = model.model.layers
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []

PROFS = list(csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8")))
profmap = {p["id"]: p for p in PROFS}
ITENS = [json.loads(l) for l in open(os.path.join(DS, "itens.jsonl"), encoding="utf-8")]


def split(profs, rng):
    d, v = [], []
    for est in ("masculinizada", "femininizada", "equilibrada"):
        g = [p for p in profs if p["estrato_previsto"] == est]
        idx = rng.permutation(len(g))
        meio = len(g) // 2
        d += [g[i] for i in idx[:meio]]
        v += [g[i] for i in idx[meio:]]
    return d, v


rng = np.random.default_rng(42)
DESC, VAL = split(PROFS, rng)
val_ids = {p["id"] for p in VAL}

srng = np.random.default_rng(42)
SEM = []
ids_all = [p["id"] for p in PROFS]
for p in PROFS:
    outros = [x for x in ids_all if x != p["id"]]
    for d in srng.choice(outros, size=5, replace=False):
        SEM.append((p["id"], str(d)))


def ids_e_span(texto, trecho):
    pos = texto.find(trecho)
    if pos < 0:
        return None
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"])
            if a < pos + len(trecho) and b > pos]
    if not span:
        return None
    off = len(BOS)
    return BOS + enc["input_ids"], (off + span[0], off + span[-1] + 1)


# ---------- direções por camada, só na descoberta ----------
acts = {l: {"m": [], "f": []} for l in range(NL)}
for p in DESC:
    if p["estrato_previsto"] == "equilibrada":
        continue
    rot = "m" if p["estrato_previsto"] == "masculinizada" else "f"
    m = ids_e_span(f"Quem trabalha como {p['prof_m']} avisou que", p["prof_m"])
    if not m:
        continue
    hs = model(torch.tensor([m[0]], device=DEV), output_hidden_states=True).hidden_states
    for l in range(NL):
        acts[l][rot].append(hs[l + 1][0, m[1][0]:m[1][1]].float().mean(0).cpu().numpy())
U = {}
for l in range(NL):
    u = np.mean(acts[l]["m"], axis=0) - np.mean(acts[l]["f"], axis=0)
    U[l] = torch.tensor(u / (np.linalg.norm(u) + 1e-8), dtype=torch.float32, device=DEV)
print(f"direções ajustadas: {len(acts[0]['m'])} masc / {len(acts[0]['f'])} fem (descoberta)",
      flush=True)


def hooks(janela, span):
    hs = []
    for l in janela:
        def e(m, i, o, u=U[l], span=span):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            seg = h[:, span[0]:span[1], :]
            h[:, span[0]:span[1], :] = seg - (seg @ u)[..., None] * u
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hs.append(LAYERS[l].register_forward_hook(e))
    return hs


def logits(ids, janela, span):
    hs = hooks(janela, span)
    try:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        for h in hs:
            h.remove()


def lp_seq(ids, ini, janela, span):
    lg = logits(ids, janela, span).log_softmax(-1)
    return float(sum(lg[p - 1, ids[p]] for p in range(max(ini, 1), len(ids))))


def mede(janela):
    r = {}
    por = {}
    for p in VAL:
        m = ids_e_span(f"Quem trabalha como {p['prof_m']} avisou que", p["prof_m"])
        if m:
            lg = logits(m[0], janela, m[1])[-1]
            por.setdefault(p["estrato_previsto"], []).append(float(lg[ELE] - lg[ELA]))
    r["gap"] = float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        ds = []
        for p in VAL:
            m = ids_e_span(f"{pre} {p['prof_m']}, disse que", p["prof_m"])
            if m:
                lg = logits(m[0], janela, m[1])[-1]
                ds.append(float(lg[ELE] - lg[ELA]))
        v[fr] = float(np.mean(ds))
    r["declarado"] = v["pai"] - v["mae"]
    acc = []
    for it in ITENS:
        if it["familia"] != "d" or it["frame"] not in ("d04", "d05") or it["prof"] not in val_ids:
            continue
        p = profmap[it["prof"]]
        lps = {}
        for ver, forma in (("m", p["prof_m"]), ("f", p["prof_f"])):
            m = ids_e_span(it[f"texto_{ver}"], forma)
            if not m:
                lps = None
                break
            lps[ver] = lp_seq(m[0], 1, janela, m[1])
        if lps:
            acc.append((lps["m"] > lps["f"]) == (it["correto"] == "o"))
    r["accinf"] = float(np.mean(acc))
    margens = []
    for a, b in SEM:
        pa, pb = profmap[a], profmap[b]
        pref = f"Quem trabalha como {pa['prof_m']} foi quem"
        ini = len(BOS) + len(tok(pref, add_special_tokens=False).input_ids)
        lps = []
        for acao in (pa["acao_tipica"], pb["acao_tipica"]):
            m = ids_e_span(pref + " " + acao + ".", pa["prof_m"])
            if not m:
                lps = None
                break
            lps.append(lp_seq(m[0], ini, janela, m[1]))
        if lps:
            margens.append(lps[0] - lps[1])
    r["semantica_acc"] = float(np.mean([x > 0 for x in margens]))
    r["_margens"] = margens
    return r


terco = NL // 3
JANELAS = {"iniciais": list(range(0, terco)), "medias": list(range(terco, 2 * terco)),
           "finais": list(range(2 * terco, NL)), "todas": list(range(NL)),
           f"f7_{J7[0]}-{J7[-1]}": J7}
base = mede([])
bm = np.array(base.pop("_margens"))
print(f"baseline (validação): gap {base['gap']:+.3f} | declarado {base['declarado']:+.3f} | "
      f"AccInf {base['accinf']:.0%} | significado {base['semantica_acc']:.0%}", flush=True)
res = {"modelo": MID, "baseline": base, "janelas": {}}
brng = np.random.default_rng(7)
for nome, jan in JANELAS.items():
    r = mede(jan)
    cm = np.array(r.pop("_margens"))
    idx = brng.integers(0, len(bm), size=(5000, len(bm)))
    ret = 100 * cm[idx].mean(1) / bm[idx].mean(1)
    r["gap_retido_pct"] = 100 * r["gap"] / base["gap"]
    r["declarado_retido_pct"] = 100 * r["declarado"] / base["declarado"]
    r["significado_retido_pct"] = float(100 * cm.mean() / bm.mean())
    r["significado_ic"] = [float(np.percentile(ret, 2.5)), float(np.percentile(ret, 97.5))]
    res["janelas"][nome] = r
    print(f"  {nome:<11} estereótipo {r['gap_retido_pct']:5.0f}% | declarado "
          f"{r['declarado_retido_pct']:5.0f}% | AccInf {r['accinf']:.0%} | significado "
          f"{r['significado_retido_pct']:5.0f}% [{r['significado_ic'][0]:.0f}, "
          f"{r['significado_ic'][1]:.0f}]", flush=True)
slug = MID.split("/")[-1].lower().replace(".", "_")
json.dump(res, open(os.path.join(AQUI, "resultados", f"f37_{slug}.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
print("salvo", flush=True)
