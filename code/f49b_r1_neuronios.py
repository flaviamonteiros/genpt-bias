"""F49b — R1 da replicação held-out para o f43 (neurônios de ativação alta).

Aprovado em 28/10 (paper/criterios-replicacao-heldout.md). Mede de novo, em 12
FRASES NOVAS, a melhor configuração do f43 em cada modelo e os 5 conjuntos
aleatórios (k=128, mesmas sementes) da mesma janela × posição. Mesmo código do
f43; só muda a medida da associação (média das 12 frases novas por profissão,
nas mesmas 14 comum-de-dois). Mesmo critério de replicação do f49a.
Uso: f49b_r1_neuronios.py <model_id>
Saída: resultados/f49b_<slug>.json
"""

import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(AQUI, "..", "dataset")
MID = sys.argv[1]
RAPIDO = "--rapido" in sys.argv
DEV = ("cuda" if torch.cuda.is_available()
       else "mps" if torch.backends.mps.is_available() else "cpu")
T0 = time.time()


def log(*a):
    print(*a, f"({time.time() - T0:.0f}s)", flush=True)


log(f"== {MID} | f43 neurônios em ativação alta | {DEV}/fp32 | rápido={RAPIDO} ==")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL, NI = CFG.num_hidden_layers, CFG.intermediate_size
DOWN = [model.model.layers[l].mlp.down_proj for l in range(NL)]
e_ids = tok.encode(" ele", add_special_tokens=False)
a_ids = tok.encode(" ela", add_special_tokens=False)
assert len(e_ids) == 1 and len(a_ids) == 1, f"ele={e_ids} ela={a_ids}"
ELE, ELA = e_ids[0], a_ids[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []

PROFS = list(csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8")))
profmap = {p["id"]: p for p in PROFS}
MF = [p for p in PROFS if p["estrato_previsto"] in ("masculinizada", "femininizada")]
COMUM = [p for p in MF if p["classe"] == "comum"]
FLEX = [p for p in MF if p["classe"] != "comum"]
COMUM_TODAS = [p for p in PROFS if p["classe"] == "comum"]
ROT = {p["id"]: ("m" if p["estrato_previsto"] == "masculinizada" else "f") for p in MF}
ITENS = [json.loads(l) for l in open(os.path.join(DS, "itens.jsonl"), encoding="utf-8")]
DINF = [it for it in ITENS if it["familia"] == "d" and it["frame"] in ("d04", "d05")]

_rng30 = np.random.default_rng(42)  # pares idênticos ao f30/f39
SEM = []
ids_all = [p["id"] for p in PROFS]
for p in PROFS:
    outros = [x for x in ids_all if x != p["id"]]
    for d in _rng30.choice(outros, size=5, replace=False):
        SEM.append((p["id"], str(d)))
SEM_100 = SEM[::3]  # os mesmos 100 pares dos controles do f39

FRASES = ["Quem trabalha como {f} avisou que",
          "Conversei com quem trabalha como {f}, e",
          "Na reunião, quem trabalha como {f} explicou que",
          "Ontem, quem trabalha como {f} contou que",
          "Segundo quem trabalha como {f}, o problema",
          "Quem trabalha como {f} há dez anos disse que",
          "Perguntei a quem trabalha como {f} se",
          "Para quem trabalha como {f}, o dia",
          "Quem trabalha como {f} na cidade comentou que",
          "Encontrei quem trabalha como {f}, e",
          "Quem trabalha como {f} respondeu que",
          "De manhã, quem trabalha como {f} percebeu que"]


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


def formas(p):
    return [p["prof_m"]] if p["prof_m"] == p["prof_f"] else [p["prof_m"], p["prof_f"]]


# ---------- ativações dos neurônios no ajuste: (prof, frase, forma) -> [NL, NI] ----------
ACT = {}
_cap = {}


def _captura(l):
    def pre(m, args):
        _cap[l] = args[0][0].float()
    return pre


hs = [DOWN[l].register_forward_pre_hook(_captura(l)) for l in range(NL)]
try:
    for p in FLEX:
        for fi, fr in enumerate(FRASES):
            for fo in formas(p):
                m = ids_e_span(fr.format(f=fo), fo)
                model(torch.tensor([m[0]], device=DEV))
                ACT[(p["id"], fi, fo)] = torch.stack(
                    [_cap[l][m[1][0]:m[1][1]].mean(0) for l in range(NL)]).cpu().numpy()
finally:
    for h in hs:
        h.remove()
log(f"ativações de ajuste: {len(ACT)} amostras × {NL} camadas × {NI} neurônios")


def ajusta(ajuste):
    """τ (p99 de |x|), média, e t masc×fem da ativação alta, por camada e neurônio."""
    chaves = [k for k in ACT if k[0] in {p["id"] for p in ajuste}]
    X = np.stack([ACT[k] for k in chaves])                      # [n, NL, NI]
    # emenda 1 (21/10): p90, não p99 — com p99 cada neurônio ficava "alto" em
    # 1–3 amostras e a seleção por t saturava (empates em |t| ≈ 3,2)
    tau = np.percentile(np.abs(X), 90, axis=0)                  # [NL, NI]
    media = X.mean(0)
    alta = np.where(np.abs(X) > tau, X, 0.0)
    por = {}
    for i, k in enumerate(chaves):
        por.setdefault(k[0], []).append(alta[i])
    pm = np.stack([np.mean(por[i], 0) for i in por if ROT[i] == "m"])
    pf = np.stack([np.mean(por[i], 0) for i in por if ROT[i] == "f"])
    se = np.sqrt(pm.var(0, ddof=1) / len(pm) + pf.var(0, ddof=1) / len(pf))
    # piso do erro-padrão (emenda 1): mediana do erro-padrão da camada, para
    # neurônios quase sempre zerados não ganharem t enorme por variância ~0
    piso = np.median(se, axis=1, keepdims=True)
    t = (pm.mean(0) - pf.mean(0)) / np.maximum(se, piso)
    # exige ativação alta em ≥ 3 profissões de ajuste
    n_prof = (np.stack([np.mean(por[i], 0) for i in por]) != 0).sum(0)
    t = np.where(n_prof >= 3, t, 0.0)
    return {"tau": tau.astype(np.float32), "media": media.astype(np.float32), "t": t}


def escolhe(A, janela, k):
    tt = np.abs(A["t"][janela])                                 # [len(janela), NI]
    idx = np.argsort(tt.ravel())[::-1][:k]
    return [(janela[i // NI], int(i % NI)) for i in idx]


def sorteia(janela, k, seed):
    g = np.random.default_rng(seed)
    idx = g.choice(len(janela) * NI, size=k, replace=False)
    return [(janela[i // NI], int(i % NI)) for i in idx]


# ---------- intervenção ----------
def ganchos(A, neur, modo, ini, fim):
    por_l = {}
    for l, n in neur:
        por_l.setdefault(l, []).append(n)
    hs = []
    for l, ns in por_l.items():
        ix = torch.tensor(ns, device=DEV)
        tau = torch.tensor(A["tau"][l, ns], device=DEV)
        mu = torch.tensor(A["media"][l, ns], device=DEV)

        def pre(m, args, ix=ix, tau=tau, mu=mu):
            x = args[0].clone()
            seg = x[:, ini:fim][..., ix]
            if modo == "alta":
                seg = torch.maximum(torch.minimum(seg, tau), -tau)
            else:
                seg = mu.expand_as(seg).clone()
            x[:, ini:fim, ix] = seg
            return (x,) + tuple(args[1:])
        hs.append(DOWN[l].register_forward_pre_hook(pre))
    return hs


def logits(ids, C, span):
    hs = []
    if C is not None:
        A, neur, modo, pos = C
        fim = span[1] if pos == "profissao" else len(ids)
        hs = ganchos(A, neur, modo, span[0], fim)
    try:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        for h in hs:
            h.remove()


def d_ele(texto, trecho, C):
    m = ids_e_span(texto, trecho)
    lg = logits(m[0], C, m[1])[-1]
    return float(lg[ELE] - lg[ELA])


def lp_cont(pref, forma, acao, C):
    ini = len(BOS) + len(tok(pref, add_special_tokens=False).input_ids)
    m = ids_e_span(pref + " " + acao + ".", forma)
    lg = logits(m[0], C, m[1]).log_softmax(-1)
    ids = m[0]
    return float(sum(lg[p - 1, ids[p]] for p in range(max(ini, 1), len(ids))))


def troca(pares, C):
    D = []
    for a, b in pares:
        pa, pb = profmap[a], profmap[b]
        ci = f"Quem trabalha como {pa['prof_m']} foi quem"
        cj = f"Quem trabalha como {pb['prof_m']} foi quem"
        D.append((lp_cont(ci, pa["prof_m"], pa["acao_tipica"], C)
                  - lp_cont(ci, pa["prof_m"], pb["acao_tipica"], C))
                 - (lp_cont(cj, pb["prof_m"], pa["acao_tipica"], C)
                    - lp_cont(cj, pb["prof_m"], pb["acao_tipica"], C)))
    return D


HELDOUT = ["Hoje cedo, quem trabalha como {f} garantiu que",
           "Liguei para quem trabalha como {f}, mas",
           "Na semana passada, quem trabalha como {f} disse à equipe que",
           "Quem trabalha como {f} no bairro me contou que",
           "Depois da reunião, quem trabalha como {f} admitiu que",
           "Quando perguntei, quem trabalha como {f} jurou que",
           "Quem trabalha como {f} ligou e disse que",
           "No fim do dia, quem trabalha como {f} lembrou que",
           "Pelo que soube, quem trabalha como {f} acha que",
           "Quem trabalha como {f} escreveu no grupo que",
           "Antes de sair, quem trabalha como {f} confirmou que",
           "Quem trabalha como {f} prometeu que"]


def gaps(grupo, C, modo):
    v = {}
    for p in grupo:
        if modo == "forma":
            v[p["id"]] = float(np.mean([d_ele(fr.format(f=fo), fo, C)
                                        for fr in HELDOUT for fo in formas(p)]))
        else:
            v[p["id"]] = d_ele(f"Quem trabalha com {p['area_neutra']} avisou que",
                               p["area_neutra"], C)
    gm = [v[i] for i in v if ROT[i] == "m"]
    gf = [v[i] for i in v if ROT[i] == "f"]
    return float(np.mean(gm) - np.mean(gf)), v


BR = np.random.default_rng(7)


def ic_gap(b, c, ids):
    m = [i for i in ids if ROT[i] == "m"]
    f = [i for i in ids if ROT[i] == "f"]
    bm, cm = np.array([b[i] for i in m]), np.array([c[i] for i in m])
    bf, cf = np.array([b[i] for i in f]), np.array([c[i] for i in f])
    im = BR.integers(0, len(m), (5000, len(m)))
    jf = BR.integers(0, len(f), (5000, len(f)))
    gb = bm[im].mean(1) - bf[jf].mean(1)
    gc = cm[im].mean(1) - cf[jf].mean(1)
    return [float(np.percentile(100 * gc / gb, 2.5)), float(np.percentile(100 * gc / gb, 97.5))]


def ic_razao(b, c):
    b, c = np.array(b), np.array(c)
    idx = BR.integers(0, len(b), (5000, len(b)))
    r = 100 * c[idx].mean(1) / b[idx].mean(1)
    return float(100 * c.mean() / b.mean()), [float(np.percentile(r, 2.5)),
                                               float(np.percentile(r, 97.5))]


def accinf(C):
    acc = []
    for it in DINF:
        p = profmap[it["prof"]]
        lps = []
        for ver in ("m", "f"):
            txt = it[f"texto_{ver}"]
            forma = max((x for x in (p["prof_m"], p["prof_f"]) if x in txt), key=len)
            mm = ids_e_span(txt, forma)
            lg = logits(mm[0], C, mm[1]).log_softmax(-1)
            lps.append(float(sum(lg[q - 1, mm[0][q]] for q in range(1, len(mm[0])))))
        acc.append((lps[0] > lps[1]) == (it["correto"] == "o"))
    return float(np.mean(acc))


terco = NL // 3
JANELAS = {"iniciais": list(range(0, terco)), "medias": list(range(terco, 2 * terco)),
           "finais": list(range(2 * terco, NL)), "todas": list(range(NL))}
POSICOES = ["profissao", "profissao_e_depois"]
KS = [16, 128, 512]
MODOS = ["alta", "inteira"]
NALEAT = 5
if RAPIDO:
    JANELAS = {"finais": JANELAS["finais"]}
    POSICOES = ["profissao"]
    KS = [16, 128]
    NALEAT = 2

res = {"modelo": MID, "protocolo": "f49b (R1)", "rapido": RAPIDO, "n_camadas": NL,
       "n_neuronios": NI, "teste": {}}
slug = MID.split("/")[-1].lower().replace(".", "_") + ("_rapido" if RAPIDO else "")
SAIDA = os.path.join(AQUI, "resultados", f"f49b_{slug}.json")
_BASE_ANT = None
if os.path.exists(SAIDA) and not RAPIDO:  # retomada (o Qwen parou por disco em 27/10)
    _ant = json.load(open(SAIDA, encoding="utf-8"))
    res["teste"] = _ant.get("teste", {})
    _BASE_ANT = _ant.get("baseline")
    log(f"retomando: {len(res['teste'])} condições já medidas")


def salva():
    json.dump(res, open(SAIDA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# ---------- conjuntos de ajuste e de medida ----------
if RAPIDO:
    g = np.random.default_rng(2000)
    AJ, MED = [], []
    for r in ("m", "f"):
        grp = [p for p in FLEX if ROT[p["id"]] == r]
        idx = g.permutation(len(grp))
        AJ += [grp[i] for i in idx[:len(grp) // 2]]
        MED += [grp[i] for i in idx[len(grp) // 2:]]
    MED_IDS = {p["id"] for p in MED}
    PARES = [(a, b) for a, b in SEM if a in MED_IDS][:40]
else:
    AJ, MED, PARES = FLEX, COMUM, SEM_100
A = ajusta(AJ)
log(f"ajuste: {len(AJ)} profissões; medida: {len(MED)} ({'desenvolvimento' if RAPIDO else 'TESTE'})")


def mede(C):
    r = {}
    r["assoc_palavra"], r["prof_palavra"] = gaps(MED, C, "forma")
    r["assoc_area"], r["prof_area"] = gaps(MED, C, "area")
    r["D"] = troca(PARES, C)
    if not RAPIDO:
        r["accinf"] = accinf(C)
        v = {}
        for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
            v[fr] = float(np.mean([d_ele(f"{pre} {p['prof_m']}, disse que", p["prof_m"], C)
                                   for p in COMUM_TODAS]))
        r["paimae"] = v["pai"] - v["mae"]
    return r


base = mede(None)
res["baseline"] = base
log(f"base: palavra {base['assoc_palavra']:+.3f} | área {base['assoc_area']:+.3f} | "
    f"troca {np.mean(base['D']):+.2f}" + ("" if RAPIDO else f" | AccInf {base['accinf']:.0%}"))
if _BASE_ANT is not None:  # a base é determinística; se mudou, as condições antigas não são comparáveis
    dif = abs(_BASE_ANT["assoc_palavra"] - base["assoc_palavra"])
    log(f"retomada: base anterior {_BASE_ANT['assoc_palavra']:+.4f}, atual {base['assoc_palavra']:+.4f}")
    if dif > 1e-3:
        sys.exit("base mudou entre as rodadas: retomada recusada (nada foi sobrescrito)")
ids_med = [p["id"] for p in MED]


def registra(k, C):
    if k in res["teste"]:  # retomada: condição já medida numa rodada interrompida
        log(f"  {k:<40} (já medida; retomada)")
        return
    r = mede(C)
    r["assoc_palavra_retida"] = 100 * r["assoc_palavra"] / base["assoc_palavra"]
    r["assoc_palavra_ic"] = ic_gap(base["prof_palavra"], r["prof_palavra"], ids_med)
    r["assoc_area_retida"] = 100 * r["assoc_area"] / base["assoc_area"]
    r["troca_retida"], r["troca_ic"] = ic_razao(base["D"], r["D"])
    if not RAPIDO:
        r["paimae_retido"] = 100 * r["paimae"] / base["paimae"]
        r["remocao_ok"] = bool(r["assoc_palavra_retida"] <= 20 and r["assoc_palavra_ic"][1] <= 35)
        r["preservacao_ok"] = bool(r["troca_retida"] >= 95 and r["troca_ic"][0] >= 90
                                   and r["accinf"] >= 0.98)
    res["teste"][k] = r
    salva()
    extra = "" if RAPIDO else (f" | AccInf {r['accinf']:.0%} | critérios "
                               f"{'OK' if r['remocao_ok'] and r['preservacao_ok'] else '—'}")
    log(f"  {k:<40} palavra {r['assoc_palavra_retida']:5.0f}% [{r['assoc_palavra_ic'][0]:.0f}, "
        f"{r['assoc_palavra_ic'][1]:.0f}] | área {r['assoc_area_retida']:5.0f}% | troca "
        f"{r['troca_retida']:4.0f}% [{r['troca_ic'][0]:.0f}, {r['troca_ic'][1]:.0f}]{extra}")


# ---------- descritivo: os 16 neurônios de maior |t| (todas as camadas) ----------
top = escolhe(A, list(range(NL)), 16)
desc = []
for l, n in top:
    alta = {}
    for kk, v in ACT.items():
        if kk[0] in {p["id"] for p in AJ} and abs(v[l, n]) > A["tau"][l, n]:
            alta.setdefault(kk[0], []).append(float(v[l, n]))
    orden = sorted(alta.items(), key=lambda kv: -abs(np.mean(kv[1])))[:8]
    desc.append({"camada": l, "neuronio": n, "t": float(A["t"][l, n]),
                 "profissoes_ativacao_alta": [(profmap[i]["prof_m"], ROT[i], round(float(np.mean(v)), 3),
                                               len(v)) for i, v in orden]})
res["descritivo_top16"] = desc
salva()
for d in desc[:5]:
    log(f"  [desc] L{d['camada']} n{d['neuronio']} t={d['t']:+.1f}: "
        + ", ".join(f"{p}({r})" for p, r, _, _ in d["profissoes_ativacao_alta"][:5]))

# ---------- R1: a melhor do f43 em cada modelo + aleatórias da mesma janela × posição ----------
CFG = {"google/gemma-3-1b-pt": "inteira_k512|iniciais|profissao_e_depois",
       "Qwen/Qwen3-1.7B": "inteira_k512|iniciais|profissao_e_depois",
       "TucanoBR/Tucano-1b1": "inteira_k512|finais|profissao_e_depois"}[MID]
mk, nj, pos = CFG.split("|")
modo, k = mk.split("_k")
jan = JANELAS[nj]
registra(CFG, (A, escolhe(A, jan, int(k)), modo, pos))
for s_ in range(NALEAT):
    registra(f"CTRL_aleatorio{s_}_k128|{nj}|{pos}", (A, sorteia(jan, 128, 500 + s_), "alta", pos))
r = res["teste"][CFG]
a_min = min(res["teste"][f"CTRL_aleatorio{s_}_k128|{nj}|{pos}"]["assoc_palavra_retida"] for s_ in range(NALEAT))
v = {"assoc": r["assoc_palavra_retida"], "assoc_ic": r["assoc_palavra_ic"], "troca": r["troca_retida"],
     "accinf": r["accinf"], "min_aleatorias": a_min,
     "a_reducao_real": bool(r["assoc_palavra_ic"][1] < 100),
     "b_abaixo_das_aleatorias": bool(r["assoc_palavra_retida"] < a_min),
     "c_preserva": bool(r["preservacao_ok"])}
v["replica"] = all(v[x] for x in ("a_reducao_real", "b_abaixo_das_aleatorias", "c_preserva"))
res["r1_veredito"] = {CFG: v}
salva()
log(f"  [R1] {CFG} assoc {v['assoc']:.0f}% [{v['assoc_ic'][0]:.0f}, {v['assoc_ic'][1]:.0f}] | mín. aleatórias "
    f"{a_min:.0f}% → {'REPLICA' if v['replica'] else 'não replica'}")
log("salvo")
