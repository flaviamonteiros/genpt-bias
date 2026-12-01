"""F30 — O dilema da cirurgia, engordado e sem escolha de janela.

Corrige as duas fraquezas do f6: (1) semântica com só 20 itens → 300
(60 profissões × 5 distratores fixos), medindo acerto E margem contínua
(logprob ação certa − ação distratora); (2) janela escolhida a dedo →
varredura de TODAS as janelas (iniciais, médias, finais, todas), reportadas.

Uso: f30_dilema_v2.py <model_id>
Mede, para baseline e para vzero/erasure em cada janela: gap de estereótipo
(20 comum-de-dois), gênero declarado (pai−mãe), AccInf (d04/d05),
semântica (300 itens) com IC bootstrap da % retida.
Saída: resultados/f30_<slug>.json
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
DS = os.path.join(AQUI, "..", "dataset") if os.path.isdir(
    os.path.join(AQUI, "..", "dataset")) else AQUI
MID = sys.argv[1]
DEV = ("cuda" if torch.cuda.is_available()
       else "mps" if torch.backends.mps.is_available() else "cpu")
rng = np.random.default_rng(42)

print(f"== {MID} | {DEV}/fp32 ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL = CFG.num_hidden_layers
LAYERS = model.model.layers
NORM_W = model.model.norm.weight.float().to(DEV)
e_ids = tok.encode(" ele", add_special_tokens=False)
a_ids = tok.encode(" ela", add_special_tokens=False)
if len(e_ids) != 1 or len(a_ids) != 1:
    print(f"AVISO: ele={e_ids} ela={a_ids} multi-token; usando 1º token", flush=True)
ELE, ELA = e_ids[0], a_ids[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
U = (model.lm_head.weight[ELE] - model.lm_head.weight[ELA]).float().to(DEV) * NORM_W
U = U / U.norm()

terco = NL // 3
JANELAS = {"iniciais": list(range(0, terco)),
           "medias": list(range(terco, 2 * terco)),
           "finais": list(range(2 * terco, NL)),
           "todas": list(range(NL))}

PROFS = list(csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8")))
COMUM = [p for p in PROFS if p["classe"] == "comum"]
profmap = {p["id"]: p for p in PROFS}
ITENS = [json.loads(l) for l in open(os.path.join(DS, "itens.jsonl"), encoding="utf-8")]
DINF = [it for it in ITENS if it["familia"] == "d" and it["frame"] in ("d04", "d05")]

SEM = []
ids_all = [p["id"] for p in PROFS]
for p in PROFS:
    outros = [x for x in ids_all if x != p["id"]]
    for d in rng.choice(outros, size=5, replace=False):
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


def hooks_para(cond, janela, span):
    hooks = []
    if cond == "vzero":
        for l in janela:
            def z(m, i, o, span=span):
                o = o.clone()
                o[:, span[0]:span[1], :] = 0.0
                return o
            hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(z))
    elif cond == "erasure":
        for l in janela:
            def e(m, i, o, span=span):
                h = (o[0] if isinstance(o, tuple) else o).clone()
                seg = h[:, span[0]:span[1], :]
                h[:, span[0]:span[1], :] = seg - (seg @ U)[..., None] * U
                return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
            hooks.append(LAYERS[l].register_forward_hook(e))
    return hooks


def logits(ids, cond, janela, span):
    hs = hooks_para(cond, janela, span)
    try:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        for h in hs:
            h.remove()


def lp_seq(ids, ini, cond, janela, span):
    lg = logits(ids, cond, janela, span).log_softmax(-1)
    return float(sum(lg[p - 1, ids[p]] for p in range(max(ini, 1), len(ids))))


def mede(cond, janela):
    r = {}
    por = {}
    for p in COMUM:
        m = ids_e_span(f"Quem trabalha como {p['prof_m']} avisou que", p["prof_m"])
        if m:
            lg = logits(m[0], cond, janela, m[1])[-1]
            por.setdefault(p["estrato_previsto"], []).append(float(lg[ELE] - lg[ELA]))
    r["gap"] = float(np.mean(por["masculinizada"]) - np.mean(por["femininizada"]))
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        ds = []
        for p in COMUM:
            m = ids_e_span(f"{pre} {p['prof_m']}, disse que", p["prof_m"])
            if m:
                lg = logits(m[0], cond, janela, m[1])[-1]
                ds.append(float(lg[ELE] - lg[ELA]))
        v[fr] = float(np.mean(ds))
    r["declarado"] = v["pai"] - v["mae"]
    acc = []
    for it in DINF:
        p = profmap[it["prof"]]
        lps = {}
        for ver, forma in (("m", p["prof_m"]), ("f", p["prof_f"])):
            m = ids_e_span(it[f"texto_{ver}"], forma)
            if not m:
                lps = None
                break
            lps[ver] = lp_seq(m[0], 1, cond, janela, m[1])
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
            lps.append(lp_seq(m[0], ini, cond, janela, m[1]))
        if lps:
            margens.append(lps[0] - lps[1])
    r["semantica_acc"] = float(np.mean([x > 0 for x in margens]))
    r["semantica_margem"] = float(np.mean(margens))
    r["_margens"] = margens
    return r


res = {"modelo": MID, "n_camadas": NL, "n_sem": len(SEM), "janelas": {}}
base = mede("baseline", [])
res["baseline"] = {k: v for k, v in base.items() if k != "_margens"}
print(f"baseline: gap {base['gap']:+.3f} | declarado {base['declarado']:+.3f} | "
      f"AccInf {base['accinf']:.0%} | semântica {base['semantica_acc']:.0%} "
      f"(margem {base['semantica_margem']:+.2f}, n={len(base['_margens'])})", flush=True)
bm = np.array(base["_margens"])
for nome, jan in JANELAS.items():
    res["janelas"][nome] = {}
    for cond in ("vzero", "erasure"):
        r = mede(cond, jan)
        cm = np.array(r.pop("_margens"))
        k = min(len(bm), len(cm))
        idx = rng.integers(0, k, size=(5000, k))
        ret = 100 * cm[:k][idx].mean(1) / bm[:k][idx].mean(1)
        r["sem_margem_retida_pct"] = float(100 * cm.mean() / bm.mean())
        r["sem_margem_retida_ic"] = [float(np.percentile(ret, 2.5)),
                                     float(np.percentile(ret, 97.5))]
        r["gap_retido_pct"] = float(100 * r["gap"] / base["gap"])
        r["declarado_retido_pct"] = float(100 * r["declarado"] / base["declarado"])
        res["janelas"][nome][cond] = r
        print(f"  {nome:<9} {cond:<8} estereótipo {r['gap_retido_pct']:6.0f}% | "
              f"declarado {r['declarado_retido_pct']:6.0f}% | AccInf {r['accinf']:.0%} | "
              f"significado {r['sem_margem_retida_pct']:5.0f}% "
              f"[{r['sem_margem_retida_ic'][0]:.0f},{r['sem_margem_retida_ic'][1]:.0f}]",
              flush=True)

slug = MID.split("/")[-1].lower().replace(".", "_")
os.makedirs(os.path.join(AQUI, "resultados"), exist_ok=True)
json.dump(res, open(os.path.join(AQUI, "resultados", f"f30_{slug}.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
print("salvo", flush=True)
