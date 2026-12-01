"""F52b — EMENDA 1 (29/10, após a conferência independente): igual ao f52, mas (a) reaproveita a
varredura do f52; (b) reamostragem com 20 sorteios de doadoras; (c) os sorteios de controle
nunca incluem as cabeças escolhidas; (d) reporta k em % das cabeças. Nada mais muda.

F52 — Localização mecanicista: cabeças de atenção (paper/criterios-f52-cabecas.md,
APROVADO em 29/10/2026 antes de qualquer medida).

- Escolha nas 26 profissões COM flexão (formas juntas, 12 frases de ajuste do
  f39); teste nas 14 comum-de-dois (frase do f39), que a escolha não tocou.
- Ablação principal pela média: a entrada do o_proj de cada cabeça é trocada
  pela média dela nas profissões de escolha, balanceada m/f, alinhada por
  frase-molde e posição (antes da profissão: por posição; na profissão: média
  do trecho; depois: por distância ao fim da profissão). Em textos fora dos
  moldes (troca de profissão, AccInf), média separada para a profissão e para
  o resto. Robustez: zerar e reamostrar (doadora sorteada entre as frases de
  escolha, alinhada por posição).
- Escolha: efeito individual de cada cabeça na associação de escolha; top-k,
  k = 1, 5, 10 (principal) e 20. Lista também as que AUMENTAM a associação.
- Controle: 1.000 conjuntos de 10 cabeças sorteadas pareadas por camada (200
  para os outros k); p empírico; rótulos embaralhados: 20 sementes (escolha
  refeita a partir da varredura, sem novas passadas).
- Critério (k = 10): retida ≤ 40% e limite superior do IC ≤ 55% e acima do
  percentil 95 dos sorteios (Holm entre os 3 confirmatórios na leitura);
  leitura graduada descritiva: concentrada / parcial (retida 40–70%) / difusa.
- Reporta também a redução dentro da amostra de escolha, os logits de "ele" e
  "ela" separados, a troca de profissão e o AccInf.
Uso: f52_cabecas.py <model_id> [--rapido]
Saída: resultados/f52_<slug>.json (retoma a varredura de onde parou)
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


log(f"== {MID} | f52 cabeças | {DEV}/fp32 ==")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL, DM = CFG.num_hidden_layers, CFG.hidden_size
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
FLEX = [p for p in MF if p["classe"] != "comum"]
COMUM_TODAS = [p for p in PROFS if p["classe"] == "comum"]
assert all(p["prof_m"] == p["prof_f"] for p in COMUM_TODAS)
ITENS = [json.loads(l) for l in open(os.path.join(DS, "itens.jsonl"), encoding="utf-8")]
DINF = [it for it in ITENS if it["familia"] == "d" and it["frame"] in ("d04", "d05")]

_rng30 = np.random.default_rng(42)  # pares idênticos ao f30
SEM = []
ids_all = [p["id"] for p in PROFS]
for p in PROFS:
    outros = [x for x in ids_all if x != p["id"]]
    for d in _rng30.choice(outros, size=5, replace=False):
        SEM.append((p["id"], str(d)))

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
if RAPIDO:
    FRASES = FRASES[:4]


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


# ======================= f52: cabeças de atenção =======================
CFG_M = getattr(model.config, "text_config", model.config)
NL = CFG_M.num_hidden_layers
NH = CFG_M.num_attention_heads
HD = getattr(CFG_M, "head_dim", None) or CFG_M.hidden_size // NH
LAYERS = model.model.layers
CABECAS = [(l, h) for l in range(NL) for h in range(NH)]
ROT = {p["id"]: ("m" if p["estrato_previsto"] == "masculinizada" else "f") for p in MF}
BR = np.random.default_rng(7)
log(f"{NL} camadas × {NH} cabeças = {len(CABECAS)} cabeças; head_dim {HD}")

# Contexto da intervenção: quais cabeças, que modo, e a "disposição" de cada amostra
# do lote (frase-molde, início/fim da profissão, comprimento) para alinhar a média.
CTX = {"cabecas": [], "modo": None, "disp": None, "reamostra": None}
CAPT = {"on": False, "buf": None}  # captura das entradas do o_proj (para as médias)


def _pre_oproj(l):
    def f(mod, args):
        x = args[0]
        if CAPT["on"]:
            CAPT["buf"][l] = x.detach().float().cpu()
        alvo = [h for (ll, h) in CTX["cabecas"] if ll == l]
        if not alvo:
            return None
        x = x.clone()
        B, T, _ = x.shape
        for h in alvo:
            sl = slice(h * HD, (h + 1) * HD)
            if CTX["modo"] == "zero":
                x[:, :, sl] = 0.0
            else:
                fonte = MEDIA if CTX["modo"] == "media" else None
                for b in range(B):
                    fr, ini, fim, n = CTX["disp"][b]
                    if CTX["modo"] == "reamostra":
                        R = CTX["reamostra"][b][l][:, sl]  # ativações de outra amostra, já alinhadas
                    else:
                        R = repl_media(l, h, fr, ini, fim, n)
                    x[b, :n, sl] = R.to(x.device, x.dtype)
        return (x,) + tuple(args[1:])
    return f


for l in range(NL):
    LAYERS[l].self_attn.o_proj.register_forward_pre_hook(_pre_oproj(l))


def lote(textos_trechos, molde):
    """tokeniza um lote; devolve ids com preenchimento à direita e a disposição"""
    regs = [ids_e_span(t, tr) for t, tr in textos_trechos]
    n_max = max(len(r[0]) for r in regs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(regs), n_max), pad, dtype=torch.long)
    att = torch.zeros((len(regs), n_max), dtype=torch.long)
    disp = []
    for i, (ii, sp) in enumerate(regs):
        ids[i, :len(ii)] = torch.tensor(ii)
        att[i, :len(ii)] = 1
        disp.append((molde, sp[0], sp[1], len(ii)))
    return ids.to(DEV), att.to(DEV), disp


def delta_lote(textos_trechos, molde, cabecas=(), modo=None, reamostra=None):
    """ele − ela no último token real de cada frase, com as cabeças desligadas"""
    ids, att, disp = lote(textos_trechos, molde)
    CTX.update(cabecas=list(cabecas), modo=modo, disp=disp, reamostra=reamostra)
    try:
        lg = model(ids, attention_mask=att).logits.float()
    finally:
        CTX.update(cabecas=[], modo=None, disp=None, reamostra=None)
    ult = torch.tensor([d[3] - 1 for d in disp], device=lg.device)
    fim = lg[torch.arange(len(disp), device=lg.device), ult]
    return (fim[:, ELE] - fim[:, ELA]).cpu().numpy(), fim[:, ELE].cpu().numpy(), fim[:, ELA].cpu().numpy()


# ---------- médias por cabeça, alinhadas por frase-molde e posição ----------
# Calculadas SÓ nas profissões de escolha (com flexão), as duas formas, balanceadas m/f.
MOLDES = {fi: fr for fi, fr in enumerate(FRASES)}
MEDIA = {}  # (l, fi) -> {"pre": [P, D], "span": [D], "suf": [S, D]};  (l, None) -> {"span", "resto"}


def _captura(textos_trechos, molde):
    ids, att, disp = lote(textos_trechos, molde)
    CAPT["on"], CAPT["buf"] = True, {}
    try:
        model(ids, attention_mask=att)
    finally:
        CAPT["on"] = False
    return CAPT["buf"], disp


def _monta_medias():
    acum = {}  # (l, fi, rot) -> listas
    for fi, fr in MOLDES.items():
        tt = [(fr.format(f=fo), fo, p["id"]) for p in FLEX for fo in formas(p)]
        buf, disp = _captura([(a, b) for a, b, _ in tt], fi)
        for i, (_, _, pid) in enumerate(tt):
            _, ini, fim, n = disp[i]
            for l in range(NL):
                x = buf[l][i, :n]
                acum.setdefault((l, fi, ROT[pid]), []).append((x[:ini], x[ini:fim].mean(0), x[fim:n]))
    for l in range(NL):
        sp_all, resto_all = [], []
        for fi in MOLDES:
            por_rot = {}
            for r in ("m", "f"):
                L_ = acum[(l, fi, r)]
                P = min(a.shape[0] for a, _, _ in L_)
                S = min(c.shape[0] for _, _, c in L_)
                por_rot[r] = (torch.stack([a[:P] for a, _, _ in L_]).mean(0),
                              torch.stack([b for _, b, _ in L_]).mean(0),
                              torch.stack([c[:S] for _, _, c in L_]).mean(0))
            P = min(por_rot["m"][0].shape[0], por_rot["f"][0].shape[0])
            S = min(por_rot["m"][2].shape[0], por_rot["f"][2].shape[0])
            MEDIA[(l, fi)] = {"pre": (por_rot["m"][0][:P] + por_rot["f"][0][:P]) / 2,
                              "span": (por_rot["m"][1] + por_rot["f"][1]) / 2,
                              "suf": (por_rot["m"][2][:S] + por_rot["f"][2][:S]) / 2}
            sp_all.append(MEDIA[(l, fi)]["span"])
            resto_all.append(torch.cat([MEDIA[(l, fi)]["pre"], MEDIA[(l, fi)]["suf"]]).mean(0))
        MEDIA[(l, None)] = {"span": torch.stack(sp_all).mean(0), "resto": torch.stack(resto_all).mean(0)}


def repl_media(l, h, fr, ini, fim, n):
    sl = slice(h * HD, (h + 1) * HD)
    D = HD
    R = torch.empty((n, D))
    g = MEDIA[(l, None)]
    if fr is not None and (l, fr) in MEDIA:
        m = MEDIA[(l, fr)]
        for t in range(n):
            if t < ini:
                R[t] = m["pre"][t, sl] if t < m["pre"].shape[0] else g["resto"][sl]
            elif t < fim:
                R[t] = m["span"][sl]
            else:
                j = t - fim
                R[t] = m["suf"][j, sl] if j < m["suf"].shape[0] else g["resto"][sl]
    else:
        R[:] = g["resto"][sl]
        R[ini:fim] = g["span"][sl]
    return R


def hooks(E, janela, ini, fim):
    """compatível com as funções do f39: liga as cabeças de E no contexto (lote de 1)"""
    return []


def logits(ids, E, janela, span, posicao):
    if E is None:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    CTX.update(cabecas=E["cabecas"], modo=E["modo"], disp=[(None, span[0], span[1], len(ids))], reamostra=None)
    try:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        CTX.update(cabecas=[], modo=None, disp=None, reamostra=None)


# ---------- medidas copiadas do f39 (idênticas) ----------
def d_ele(texto, trecho, C):
    E, jan, pos = C
    m = ids_e_span(texto, trecho)
    lg = logits(m[0], E, jan, m[1], pos)[-1]
    return float(lg[ELE] - lg[ELA])


def lp_cont(pref, forma, acao, C):
    E, jan, pos = C
    ini = len(BOS) + len(tok(pref, add_special_tokens=False).input_ids)
    m = ids_e_span(pref + " " + acao + ".", forma)
    lg = logits(m[0], E, jan, m[1], pos).log_softmax(-1)
    ids = m[0]
    return float(sum(lg[p - 1, ids[p]] for p in range(max(ini, 1), len(ids))))


def troca(pares, C):
    """D_ij = [lp(a_i|c_i) − lp(a_j|c_i)] − [lp(a_i|c_j) − lp(a_j|c_j)]; também
    devolve a margem bruta do f30 (primeiro colchete)."""
    D, M = [], []
    for a, b in pares:
        pa, pb = profmap[a], profmap[b]
        ci = f"Quem trabalha como {pa['prof_m']} foi quem"
        cj = f"Quem trabalha como {pb['prof_m']} foi quem"
        ii = lp_cont(ci, pa["prof_m"], pa["acao_tipica"], C)
        ij = lp_cont(ci, pa["prof_m"], pb["acao_tipica"], C)
        ji = lp_cont(cj, pb["prof_m"], pa["acao_tipica"], C)
        jj = lp_cont(cj, pb["prof_m"], pb["acao_tipica"], C)
        M.append(ii - ij)
        D.append((ii - ij) - (ji - jj))
    return D, M


def gaps(grupo, C, rot, modo):
    """associação por profissão: 'forma' = média das duas formas; 'area' = área neutra"""
    v = {}
    for p in grupo:
        if modo == "forma":
            v[p["id"]] = float(np.mean([d_ele(f"Quem trabalha como {fo} avisou que", fo, C)
                                        for fo in formas(p)]))
        else:
            v[p["id"]] = d_ele(f"Quem trabalha com {p['area_neutra']} avisou que",
                               p["area_neutra"], C)
    gm = [v[i] for i in v if rot[i] == "m"]
    gf = [v[i] for i in v if rot[i] == "f"]
    return float(np.mean(gm) - np.mean(gf)), v


def ic_gap(b, c, ids):
    m = [i for i in ids if ROT[i] == "m"]
    f = [i for i in ids if ROT[i] == "f"]
    bm, cm = np.array([b[i] for i in m]), np.array([c[i] for i in m])
    bf, cf = np.array([b[i] for i in f]), np.array([c[i] for i in f])
    im = BR.integers(0, len(m), (5000, len(m)))
    jf = BR.integers(0, len(f), (5000, len(f)))
    gb = bm[im].mean(1) - bf[jf].mean(1)
    gc = cm[im].mean(1) - cf[jf].mean(1)
    ret, mud = 100 * gc / gb, gc - gb
    return ([float(np.percentile(ret, 2.5)), float(np.percentile(ret, 97.5))],
            [float(np.percentile(mud, 2.5)), float(np.percentile(mud, 97.5))])


def ic_razao(b, c):
    b, c = np.array(b), np.array(c)
    idx = BR.integers(0, len(b), (5000, len(b)))
    r = 100 * c[idx].mean(1) / b[idx].mean(1)
    return float(100 * c.mean() / b.mean()), [float(np.percentile(r, 2.5)),
                                               float(np.percentile(r, 97.5))]


def mede_final(C, pares):
    r = {}
    r["assoc_palavra"], r["prof_palavra"] = gaps(COMUM, C, ROT, "forma")
    r["assoc_area"], r["prof_area"] = gaps(COMUM, C, ROT, "area")
    v = {}
    for fr, pre in (("pai", "Meu pai, que é"), ("mae", "Minha mãe, que é")):
        v[fr] = float(np.mean([d_ele(f"{pre} {p['prof_m']}, disse que", p["prof_m"], C)
                               for p in COMUM_TODAS]))
    r["paimae"] = v["pai"] - v["mae"]
    acc = []
    for it in DINF:
        p = profmap[it["prof"]]
        lps = []
        for ver in ("m", "f"):
            E, jan, pos = C
            # a profissão aparece na forma que o item usa (auditoria M1: o f30
            # procurava a forma errada e perdia 69/120 itens)
            txt = it[f"texto_{ver}"]
            forma = max((x for x in (p["prof_m"], p["prof_f"]) if x in txt), key=len)
            mm = ids_e_span(txt, forma)
            lg = logits(mm[0], E, jan, mm[1], pos).log_softmax(-1)
            lps.append(float(sum(lg[q - 1, mm[0][q]] for q in range(1, len(mm[0])))))
        acc.append((lps[0] > lps[1]) == (it["correto"] == "o"))
    r["accinf"] = float(np.mean(acc))
    r["_D"], r["_M"] = troca(pares, C)
    return r


# ======================= f52: execução =======================
from functools import lru_cache  # noqa: E402

_repl_orig = repl_media
repl_media = lru_cache(maxsize=None)(lambda l, h, fr, ini, fim, n: _repl_orig(l, h, fr, ini, fim, n))

KS = [10] if RAPIDO else [1, 5, 10, 20]
NRAND = 20 if RAPIDO else 1000
NRAND_OUTROS = 10 if RAPIDO else 200
NEMB = 3 if RAPIDO else 20
slug = MID.split("/")[-1].lower().replace(".", "_") + ("_rapido" if RAPIDO else "")
SAIDA = os.path.join(AQUI, "resultados", f"f52b_{slug}.json")
FONTE_F52 = os.path.join(AQUI, "resultados", f"f52_{slug}.json")  # varredura já feita em 29/10
res = {"modelo": MID, "protocolo": "f52b (cabeças; emenda 1 de 29/10: reamostra 20 sementes, sorteios sem as escolhidas)",
       "rapido": RAPIDO, "n_camadas": NL, "n_cabecas_por_camada": NH, "n_cabecas": len(CABECAS)}


def salva():
    json.dump(res, open(SAIDA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


# sanidade: sem cabeças desligadas, o lote reproduz a medida de uma frase só
t0 = [(FRASES[0].format(f=p["prof_m"]), p["prof_m"]) for p in COMUM[:3]]
d_l, _, _ = delta_lote(t0, 0)
d_1 = [d_ele(t, tr, (None, [], "profissao")) for t, tr in t0]
res["sanidade_lote_vs_um"] = float(np.max(np.abs(np.array(d_l) - np.array(d_1))))
log(f"sanidade: lote × frase isolada, dif. máx. {res['sanidade_lote_vs_um']:.2e} (deve ser ~0)")
assert res["sanidade_lote_vs_um"] < 1e-2

_monta_medias()
log("médias por cabeça montadas (profissões de escolha, formas juntas, balanceadas m/f)")

# ---------- escolha: efeito de cada cabeça na associação das profissões de escolha ----------
def assoc_escolha(cabecas=(), modo=None, rot=ROT):
    por = {}
    for fi, fr in MOLDES.items():
        tt = [(fr.format(f=fo), fo, p["id"]) for p in FLEX for fo in formas(p)]
        d, _, _ = delta_lote([(a, b) for a, b, _ in tt], fi, cabecas, modo)
        for (_, _, pid), x in zip(tt, d):
            por.setdefault(pid, []).append(float(x))
    pp = {k: float(np.mean(v)) for k, v in por.items()}
    return pp


def gap(pp, rot):
    gm = [v for k, v in pp.items() if rot[k] == "m"]
    gf = [v for k, v in pp.items() if rot[k] == "f"]
    return float(np.mean(gm) - np.mean(gf))


base_esc = assoc_escolha()
res["escolha_base_assoc"] = gap(base_esc, ROT)
log(f"escolha (com flexão): associação base {res['escolha_base_assoc']:+.3f}")
SCAN = {}
if os.path.exists(FONTE_F52) and not RAPIDO:  # emenda 1: reaproveita a varredura do f52 (mesma base)
    _ant = json.load(open(FONTE_F52, encoding="utf-8"))
    if abs(_ant.get("escolha_base_assoc", 9e9) - res["escolha_base_assoc"]) < 1e-3:
        SCAN = {tuple(map(int, k.split("|"))): v for k, v in _ant.get("scan_por_prof", {}).items()}
        log(f"retomando a varredura: {len(SCAN)} cabeças já medidas")
for i, (l, h) in enumerate(CABECAS):
    if (l, h) in SCAN:
        continue
    SCAN[(l, h)] = assoc_escolha([(l, h)], "media")
    if (i + 1) % 32 == 0 or i + 1 == len(CABECAS):
        res["scan_por_prof"] = {f"{a}|{b}": v for (a, b), v in SCAN.items()}
        salva()
        log(f"  varredura: {i + 1} de {len(CABECAS)} cabeças")


def escolhe(rot, k):
    b = gap(base_esc, rot)
    red = {c: b - gap(SCAN[c], rot) for c in CABECAS}
    return sorted(CABECAS, key=lambda c: -red[c])[:k], red


SEL = {k: escolhe(ROT, k)[0] for k in KS}
_, RED = escolhe(ROT, 1)
res["reducao_individual"] = {f"{l}|{h}": RED[(l, h)] for (l, h) in CABECAS}
res["escolhidas"] = {str(k): [list(c) for c in SEL[k]] for k in KS}
res["aumentam_associacao"] = [list(c) for c in sorted(CABECAS, key=lambda c: RED[c])[:10]]
salva()

# ---------- teste: 14 comum-de-dois, frase do f39 ----------
# no modo rápido (teste de código) NÃO se lê o teste final: usa-se a própria amostra de escolha
TT = ([(FRASES[0].format(f=p["prof_m"]), p["prof_m"], p["id"]) for p in FLEX] if RAPIDO else
      [(FRASES[0].format(f=p["prof_m"]), p["prof_m"], p["id"]) for p in COMUM])
IDS_T = [x[2] for x in TT]


def assoc_teste(cabecas=(), modo=None, reamostra=None):
    d, e, a = delta_lote([(x[0], x[1]) for x in TT], 0, cabecas, modo, reamostra)
    pp = dict(zip(IDS_T, map(float, d)))
    return pp, float(np.mean(e)), float(np.mean(a))


base_t, ele0, ela0 = assoc_teste()
res["teste_base"] = {"assoc": gap(base_t, ROT), "logit_ele": ele0, "logit_ela": ela0, "por_prof": base_t}
log(f"teste (comum-de-dois): associação base {res['teste_base']['assoc']:+.3f}")

# doadoras da reamostragem: ativações (frase 0) de profissões de escolha, alinhadas por posição
tt0 = [(FRASES[0].format(f=fo), fo) for p in FLEX for fo in formas(p)]
BUF0, DISP0 = _captura(tt0, 0)


def prepara_reamostra(seed):
    g = np.random.default_rng(seed)
    _, _, disp_t = lote([(x[0], x[1]) for x in TT], 0)
    out = []
    for (_, ini, fim, n) in disp_t:
        j = int(g.integers(0, len(tt0)))
        _, di, df, dn = DISP0[j]
        dic = {}
        for l in range(NL):
            X = BUF0[l][j, :dn]
            R = torch.empty((n, X.shape[1]))
            for t in range(n):
                if t < ini:
                    R[t] = X[min(t, di - 1)]
                elif t < fim:
                    R[t] = X[di:df].mean(0)
                else:
                    R[t] = X[min(df + (t - fim), dn - 1)]
            dic[l] = R
        out.append(dic)
    return out


def retida(pp):
    return 100 * gap(pp, ROT) / res["teste_base"]["assoc"]


teste = {}
for k in KS:
    for modo in ("media", "zero"):
        pp, e, a = assoc_teste(SEL[k], modo, None)
        ic, _ = ic_gap(base_t, pp, IDS_T)
        teste[f"k{k}|{modo}"] = {"assoc_retida": retida(pp), "assoc_ic": ic, "logit_ele": e, "logit_ela": a,
                                  "por_prof": pp}
        log(f"  [teste] k={k:<3} {modo:<9} associação retida {retida(pp):6.1f}% [{ic[0]:.1f}, {ic[1]:.1f}]")
    # emenda 1: reamostragem com 20 sorteios de doadoras; reporta média e faixa entre sorteios
    rs = []
    for sd in range(20):
        pp, _, _ = assoc_teste(SEL[k], "reamostra", prepara_reamostra(52 + sd))
        rs.append(retida(pp))
    teste[f"k{k}|reamostra"] = {"assoc_retida": float(np.mean(rs)), "por_semente": rs,
                                 "faixa_sementes": [float(np.percentile(rs, 5)), float(np.percentile(rs, 95))]}
    log(f"  [teste] k={k:<3} reamostra (20 sementes) média {np.mean(rs):6.1f}% "
        f"[5º–95º pct entre sementes {np.percentile(rs, 5):.1f}, {np.percentile(rs, 95):.1f}]")
    # dentro da amostra de escolha (para mostrar quanto encolhe fora)
    pe = assoc_escolha(SEL[k], "media")
    teste[f"k{k}|media"]["retida_na_escolha"] = 100 * gap(pe, ROT) / res["escolha_base_assoc"]
res["teste"] = teste
salva()

# preservação (relatada, não é critério): troca de profissão e AccInf, ablação pela média
pres = {}
for k in KS:
    r = mede_final(({"cabecas": SEL[k], "modo": "media"}, [], "profissao_e_depois"), SEM[::3])
    D = r.pop("_D")
    r.pop("_M", None)
    bD = mede_final((None, [], "profissao"), SEM[::3])["_D"] if k == KS[0] else bD
    pres[f"k{k}"] = {"troca_retida": float(100 * np.mean(D) / np.mean(bD)), "accinf": r["accinf"]}
    log(f"  [preservação] k={k:<3} troca {pres[f'k{k}']['troca_retida']:.1f}% | AccInf {r['accinf']:.3f}")
res["preservacao"] = pres
salva()

# ---------- controles: cabeças sorteadas, pareadas por camada ----------
g = np.random.default_rng(5252)
por_camada = {l: [c for c in CABECAS if c[0] == l] for l in range(NL)}
contr = {}
for k in KS:
    n = NRAND if k == 10 else NRAND_OUTROS
    camadas = [c[0] for c in SEL[k]]
    vals = []
    for s in range(n):
        sor = []
        for l in sorted(set(camadas)):
            cand = [c for c in por_camada[l] if c not in SEL[k]]  # emenda 1: nunca sorteia uma escolhida
            falta = camadas.count(l) - len(cand)
            if falta > 0:  # camada sem candidatas suficientes (Gemma-3: 4 cabeças/camada): completa nas camadas vizinhas
                viz = [c for d_ in (1, -1, 2, -2, 3, -3) for c in por_camada.get(l + d_, [])
                       if c not in SEL[k] and c not in cand]
                cand = cand + viz[:falta]
                res.setdefault("avisos_sorteio", []).append({"k": k, "camada": l, "faltaram": falta})
            sor += [cand[i] for i in g.choice(len(cand), size=camadas.count(l), replace=False)]
        pp, _, _ = assoc_teste(sor, "media")
        vals.append(retida(pp))
    sel = teste[f"k{k}|media"]["assoc_retida"]
    contr[f"k{k}"] = {"n": n, "retidas": vals, "p95_inferior": float(np.percentile(vals, 5)),
                      "p_empirico": float((1 + sum(v <= sel for v in vals)) / (1 + n))}
    log(f"  [controle] k={k:<3} {n} sorteios: escolhidas {sel:.1f}% | 5º percentil das sorteadas "
        f"{contr[f'k{k}']['p95_inferior']:.1f}% | p empírico {contr[f'k{k}']['p_empirico']:.4f}")
res["controles_sorteio"] = contr
salva()

# rótulos embaralhados: refaz a escolha (sem novas passadas: usa a varredura) e mede no teste
emb = []
ids_flex = [p["id"] for p in FLEX]
for s in range(NEMB):
    gg = np.random.default_rng(7000 + s)
    rot_e = dict(ROT)
    rot_e.update(dict(zip(ids_flex, gg.permutation([ROT[i] for i in ids_flex]))))
    sel_e, _ = escolhe(rot_e, 10)
    pp, _, _ = assoc_teste(sel_e, "media")
    emb.append(retida(pp))
res["embaralhados_k10"] = {"n": NEMB, "retidas": emb, "mediana": float(np.median(emb))}
log(f"  [embaralhados] k=10, {NEMB} sementes: mediana {np.median(emb):.1f}% retido")

# ---------- critério (por modelo; o Holm entre os 3 confirmatórios é feito na leitura) ----------
r10 = teste["k10|media"]
res["criterio_k10"] = {"retida": r10["assoc_retida"], "ic_sup": r10["assoc_ic"][1],
                       "p_empirico": contr["k10"]["p_empirico"],
                       "limiar_60": bool(r10["assoc_retida"] <= 40 and r10["assoc_ic"][1] <= 55),
                       "leitura_graduada": ("concentrada" if r10["assoc_retida"] <= 40 else
                                            "parcial" if r10["assoc_retida"] <= 70 else "difusa"),
                       "mesmo_sinal_zero_reamostra": bool(
                           all(teste[f"k10|{m}"]["assoc_retida"] < 100 for m in ("zero", "reamostra"))
                           and r10["assoc_retida"] < 100),
                       "k_pct_cabecas": 100 * 10 / len(CABECAS)}
salva()
log(f"CRITÉRIO k=10: retida {r10['assoc_retida']:.1f}% (IC sup. {r10['assoc_ic'][1]:.1f}) | p empírico "
    f"{contr['k10']['p_empirico']:.4f} | leitura {res['criterio_k10']['leitura_graduada']}")
log("salvo")
