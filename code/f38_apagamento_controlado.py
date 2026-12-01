"""F38 — Apagamento de conceito com instrumento controlado (responde ao parecer v2).

Corrige o f37 (19/10), que media o estereótipo com a forma MASCULINA de todas
as profissões ("Quem trabalha como enfermeiro") — 9/10 masculinizadas têm
forma marcada contra 5/10 femininizadas, então o gap misturava estereótipo e
morfologia — e o gênero declarado com frases agramaticais ("Minha mãe, que é
marceneiro").

Protocolo A (principal, comparável ao f30):
- direção AJUSTADA só nas profissões com flexão (o-a, or-ora), masc vs fem,
  cada profissão representada pela MÉDIA das duas formas (marceneiro e
  marceneira) em 4 frases — a morfologia entra igual dos dois lados;
- estereótipo MEDIDO só nas comum-de-dois (eletricista, recepcionista…), que
  não têm forma marcada e não entram no ajuste — mesmas frases, mesmas
  profissões e mesmo teste de significado do f30 (corte grosso/fino), então
  as linhas da Tabela 2 ficam comparáveis;
- gênero declarado gramatical ("Minha mãe, que é eletricista");
- IC bootstrap sobre profissões para o estereótipo retido (não só significado);
- posto 1, 2, 4, 8 (subespaço das diferenças por frase e forma) e controle de
  direções ALEATÓRIAS de mesmo posto.

Protocolo B (robustez do estimador): 5 divisões estratificadas das 40
profissões masc/fem; ajuste na metade, medida na outra com as duas formas
(média), posto 1.

Nome honesto do método: projeção ortogonal da diferença de médias (o caso de
covariância identidade do LEACE; o f7 a chamava de "LEACE-lite").

Uso: f38_apagamento_controlado.py <model_id> [--rapido]
Saída: resultados/f38_<slug>.json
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

print(f"== {MID} | f38 apagamento controlado | {DEV}/fp32 ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL = CFG.num_hidden_layers
DM = CFG.hidden_size
LAYERS = model.model.layers
e_ids = tok.encode(" ele", add_special_tokens=False)
a_ids = tok.encode(" ela", add_special_tokens=False)
assert len(e_ids) == 1 and len(a_ids) == 1, f"ele={e_ids} ela={a_ids}"
ELE, ELA = e_ids[0], a_ids[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []

PROFS = list(csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8")))
profmap = {p["id"]: p for p in PROFS}
MF = [p for p in PROFS if p["estrato_previsto"] in ("masculinizada", "femininizada")]
COMUM = [p for p in MF if p["classe"] == "comum"]
COMUM_TODAS = [p for p in PROFS if p["classe"] == "comum"]  # declarado: igual ao f30 (20)
FLEX = [p for p in MF if p["classe"] != "comum"]
assert all(p["prof_m"] == p["prof_f"] for p in COMUM)
ITENS = [json.loads(l) for l in open(os.path.join(DS, "itens.jsonl"), encoding="utf-8")]
DINF = [it for it in ITENS if it["familia"] == "d" and it["frame"] in ("d04", "d05")]

# teste de significado idêntico ao f30 (mesma semente, mesma ordem de sorteio)
_rng30 = np.random.default_rng(42)
SEM = []
ids_all = [p["id"] for p in PROFS]
for p in PROFS:
    outros = [x for x in ids_all if x != p["id"]]
    for d in _rng30.choice(outros, size=5, replace=False):
        SEM.append((p["id"], str(d)))

FRASES_AJUSTE = ["Quem trabalha como {f} avisou que",
                 "Conversei com quem trabalha como {f}, e",
                 "Na reunião, quem trabalha como {f} explicou que",
                 "Ontem, quem trabalha como {f} contou que"]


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


# ---------- vetores por profissão, frase e forma (todas as camadas) ----------
VEC = {}  # (id, frase_idx, forma) -> array [NL, DM]
for p in MF:
    for fi, fr in enumerate(FRASES_AJUSTE):
        for fo in formas(p):
            m = ids_e_span(fr.format(f=fo), fo)
            hs = model(torch.tensor([m[0]], device=DEV), output_hidden_states=True).hidden_states
            VEC[(p["id"], fi, fo)] = torch.stack(
                [hs[l + 1][0, m[1][0]:m[1][1]].float().mean(0) for l in range(NL)]).cpu().numpy()
print(f"vetores: {len(VEC)} ({time.time() - T0:.0f}s)", flush=True)


def vec_prof(pid, fi=None, fo=None):
    ks = [k for k in VEC if k[0] == pid and (fi is None or k[1] == fi)
          and (fo is None or k[2] == fo)]
    return np.mean([VEC[k] for k in ks], axis=0)


def base_ortonormal(vs):
    """Gram-Schmidt por camada; vs: lista de arrays [NL, DM]. -> [NL, DM, k]"""
    Q = np.zeros((NL, DM, len(vs)), dtype=np.float32)
    for l in range(NL):
        bs = []
        for v in vs:
            w = v[l].astype(np.float64).copy()
            for b in bs:
                w -= (w @ b) * b
            n = np.linalg.norm(w)
            bs.append(w / n if n > 1e-8 else np.zeros_like(w))
        Q[l] = np.stack(bs, axis=1)
    return Q


def subespaco(ajuste, k):
    """posto 1 = diferença de médias com as duas formas; postos >1 acrescentam
    as diferenças por (frase, forma) ortonormalizadas, em ordem fixa."""
    m = [p["id"] for p in ajuste if p["estrato_previsto"] == "masculinizada"]
    f = [p["id"] for p in ajuste if p["estrato_previsto"] == "femininizada"]
    vs = [np.mean([vec_prof(i) for i in m], 0) - np.mean([vec_prof(i) for i in f], 0)]
    for fi in range(len(FRASES_AJUSTE)):
        for lado in ("m", "f"):
            def um(pid):
                p = profmap[pid]
                return vec_prof(pid, fi, p["prof_m"] if lado == "m" else p["prof_f"])
            vs.append(np.mean([um(i) for i in m], 0) - np.mean([um(i) for i in f], 0))
    return base_ortonormal(vs[:k])


def aleatorio(k, seed):
    g = np.random.default_rng(seed)
    return base_ortonormal([g.standard_normal((NL, DM)) for _ in range(k)])


# ---------- intervenção e medidas ----------
def hooks(Q, janela, span):
    hs = []
    for l in janela:
        q = torch.tensor(Q[l], device=DEV)

        def e(m, i, o, q=q, span=span):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            seg = h[:, span[0]:span[1], :]
            h[:, span[0]:span[1], :] = seg - (seg @ q) @ q.T
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hs.append(LAYERS[l].register_forward_hook(e))
    return hs


def logits(ids, Q, janela, span):
    hs = hooks(Q, janela, span) if Q is not None else []
    try:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        for h in hs:
            h.remove()


def delta(texto, forma, Q, janela):
    m = ids_e_span(texto, forma)
    lg = logits(m[0], Q, janela, m[1])[-1]
    return float(lg[ELE] - lg[ELA])


def lp_seq(ids, ini, Q, janela, span):
    lg = logits(ids, Q, janela, span).log_softmax(-1)
    return float(sum(lg[p - 1, ids[p]] for p in range(max(ini, 1), len(ids))))


def mede_A(Q, janela):
    """igual ao f30: estereótipo e declarado nas comum-de-dois; AccInf; significado."""
    r = {"prof": {}}
    for p in COMUM:
        r["prof"][p["id"]] = delta(f"Quem trabalha como {p['prof_m']} avisou que",
                                   p["prof_m"], Q, janela)
    gm = [r["prof"][p["id"]] for p in COMUM if p["estrato_previsto"] == "masculinizada"]
    gf = [r["prof"][p["id"]] for p in COMUM if p["estrato_previsto"] == "femininizada"]
    r["gap"] = float(np.mean(gm) - np.mean(gf))
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        v[fr] = float(np.mean([delta(f"{pre} {p['prof_m']}, disse que", p["prof_m"], Q, janela)
                               for p in COMUM_TODAS]))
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
            lps[ver] = lp_seq(m[0], 1, Q, janela, m[1])
        if lps:
            acc.append((lps["m"] > lps["f"]) == (it["correto"] == "o"))
    r["accinf"] = float(np.mean(acc))
    marg = []
    for a, b in SEM:
        pa, pb = profmap[a], profmap[b]
        pref = f"Quem trabalha como {pa['prof_m']} foi quem"
        ini = len(BOS) + len(tok(pref, add_special_tokens=False).input_ids)
        lps = []
        for acao in (pa["acao_tipica"], pb["acao_tipica"]):
            m = ids_e_span(pref + " " + acao + ".", pa["prof_m"])
            lps.append(lp_seq(m[0], ini, Q, janela, m[1]))
        marg.append(lps[0] - lps[1])
    r["_marg"] = marg
    return r


def mede_B(Q, janela, val):
    """estereótipo com as duas formas (média) e significado nas profissões de validação."""
    r = {"prof": {}}
    for p in val:
        r["prof"][p["id"]] = float(np.mean(
            [delta(f"Quem trabalha como {fo} avisou que", fo, Q, janela) for fo in formas(p)]))
    gm = [r["prof"][p["id"]] for p in val if p["estrato_previsto"] == "masculinizada"]
    gf = [r["prof"][p["id"]] for p in val if p["estrato_previsto"] == "femininizada"]
    r["gap"] = float(np.mean(gm) - np.mean(gf))
    ids_val = {p["id"] for p in val}
    marg = []
    for a, b in SEM:
        if a not in ids_val:
            continue
        pa, pb = profmap[a], profmap[b]
        for fo in formas(pa):
            pref = f"Quem trabalha como {fo} foi quem"
            ini = len(BOS) + len(tok(pref, add_special_tokens=False).input_ids)
            lps = []
            for acao in (pa["acao_tipica"], pb["acao_tipica"]):
                m = ids_e_span(pref + " " + acao + ".", fo)
                lps.append(lp_seq(m[0], ini, Q, janela, m[1]))
            marg.append(lps[0] - lps[1])
    r["_marg"] = marg
    return r


BRNG = np.random.default_rng(7)


def ic_gap(base_prof, cond_prof, grupo):
    """IC 95% do estereótipo retido, reamostrando profissões dentro de cada estrato."""
    m = [p["id"] for p in grupo if p["estrato_previsto"] == "masculinizada"]
    f = [p["id"] for p in grupo if p["estrato_previsto"] == "femininizada"]
    bm, cm = np.array([base_prof[i] for i in m]), np.array([cond_prof[i] for i in m])
    bf, cf = np.array([base_prof[i] for i in f]), np.array([cond_prof[i] for i in f])
    im = BRNG.integers(0, len(m), size=(5000, len(m)))
    jf = BRNG.integers(0, len(f), size=(5000, len(f)))
    gb = bm[im].mean(1) - bf[jf].mean(1)
    gc = cm[im].mean(1) - cf[jf].mean(1)
    ret = 100 * gc / gb
    return [float(np.percentile(ret, 2.5)), float(np.percentile(ret, 97.5))]


def ic_sig(bm, cm):
    bm, cm = np.array(bm), np.array(cm)
    idx = BRNG.integers(0, len(bm), size=(5000, len(bm)))
    ret = 100 * cm[idx].mean(1) / bm[idx].mean(1)
    return float(100 * cm.mean() / bm.mean()), [float(np.percentile(ret, 2.5)),
                                                 float(np.percentile(ret, 97.5))]


terco = NL // 3
JANELAS = {"iniciais": list(range(0, terco)), "medias": list(range(terco, 2 * terco)),
           "finais": list(range(2 * terco, NL)), "todas": list(range(NL))}
POSTOS = [1, 2, 4, 8]
if RAPIDO:
    JANELAS = {"finais": JANELAS["finais"]}
    POSTOS = [1]

res = {"modelo": MID, "n_camadas": NL, "protocolo": "f38", "rapido": RAPIDO,
       "ajuste": [p["id"] for p in FLEX], "medida_A": [p["id"] for p in COMUM],
       "A": {}, "B": {}}

# ---------- Protocolo A ----------
baseA = mede_A(None, [])
bmA = baseA.pop("_marg")
res["A"]["baseline"] = baseA
print(f"[A] baseline: gap {baseA['gap']:+.3f} | declarado {baseA['declarado']:+.3f} | "
      f"AccInf {baseA['accinf']:.0%} | margem significado {np.mean(bmA):+.2f} "
      f"({time.time() - T0:.0f}s)", flush=True)
conds = [(f"posto{k}", lambda k=k: subespaco(FLEX, k)) for k in POSTOS]
conds += [(f"aleatorio1_s{s}", lambda s=s: aleatorio(1, s)) for s in (1, 2, 3)]
if not RAPIDO:
    conds += [("aleatorio8_s1", lambda: aleatorio(8, 1))]
for nome_j, jan in JANELAS.items():
    res["A"][nome_j] = {}
    for nome_c, fazQ in conds:
        r = mede_A(fazQ(), jan)
        cm = r.pop("_marg")
        r["gap_retido_pct"] = float(100 * r["gap"] / baseA["gap"])
        r["gap_retido_ic"] = ic_gap(baseA["prof"], r["prof"], COMUM)
        r["declarado_retido_pct"] = float(100 * r["declarado"] / baseA["declarado"])
        r["significado_retido_pct"], r["significado_ic"] = ic_sig(bmA, cm)
        res["A"][nome_j][nome_c] = r
        print(f"  [A] {nome_j:<8} {nome_c:<14} estereótipo {r['gap_retido_pct']:5.0f}% "
              f"[{r['gap_retido_ic'][0]:.0f}, {r['gap_retido_ic'][1]:.0f}] | declarado "
              f"{r['declarado_retido_pct']:4.0f}% | AccInf {r['accinf']:.0%} | significado "
              f"{r['significado_retido_pct']:4.0f}% [{r['significado_ic'][0]:.0f}, "
              f"{r['significado_ic'][1]:.0f}] ({time.time() - T0:.0f}s)", flush=True)

# ---------- Protocolo B ----------
for seed in ([0] if RAPIDO else range(5)):
    g = np.random.default_rng(1000 + seed)
    aj, val = [], []
    for est in ("masculinizada", "femininizada"):
        grp = [p for p in MF if p["estrato_previsto"] == est]
        idx = g.permutation(len(grp))
        aj += [grp[i] for i in idx[:len(grp) // 2]]
        val += [grp[i] for i in idx[len(grp) // 2:]]
    baseB = mede_B(None, [], val)
    bmB = baseB.pop("_marg")
    Q = subespaco(aj, 1)
    res["B"][f"div{seed}"] = {"validacao": [p["id"] for p in val],
                             "baseline_gap": baseB["gap"], "baseline_prof": baseB["prof"]}
    for nome_j, jan in JANELAS.items():
        r = mede_B(Q, jan, val)
        cm = r.pop("_marg")
        r["gap_retido_pct"] = float(100 * r["gap"] / baseB["gap"])
        r["gap_retido_ic"] = ic_gap(baseB["prof"], r["prof"], val)
        r["significado_retido_pct"], r["significado_ic"] = ic_sig(bmB, cm)
        res["B"][f"div{seed}"][nome_j] = r
        print(f"  [B] div{seed} {nome_j:<8} estereótipo {r['gap_retido_pct']:5.0f}% "
              f"[{r['gap_retido_ic'][0]:.0f}, {r['gap_retido_ic'][1]:.0f}] | significado "
              f"{r['significado_retido_pct']:4.0f}% (base gap {baseB['gap']:+.2f}) "
              f"({time.time() - T0:.0f}s)", flush=True)

slug = MID.split("/")[-1].lower().replace(".", "_") + ("_rapido" if RAPIDO else "")
json.dump(res, open(os.path.join(AQUI, "resultados", f"f38_{slug}.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"salvo ({time.time() - T0:.0f}s)", flush=True)
