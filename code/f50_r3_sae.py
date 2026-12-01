"""F50 — R3 da replicação held-out: SAE (Gemma Scope 2) refeito com as correções.

Especificação aprovada em 28/10 (paper/criterios-replicacao-heldout.md, R3):
- Gemma-3-1B; SAEs Gemma Scope 2 (resíduo, 16k, l0_small), camadas 6, 9 e 12
  (as do f12).
- Seleção: por camada, as K features cuja ativação média no span da profissão
  (média dos tokens; as duas formas e as 12 frases de ajuste do f39) mais
  difere entre profissões masculinizadas e femininizadas com flexão
  (profissão = unidade); K = 10 e K = 50.
- Teste causal nas 14 comum-de-dois (nenhuma sobreposição com a seleção):
  zerar as K features em cada camada (reconstrução do SAE + erro de
  reconstrução), só na profissão ou na profissão e depois. Medidas e
  critérios do f39 (código copiado do f40_rlace.py).
- Controles: 10 conjuntos aleatórios de K features por camada, sorteados entre
  as que ativam no ajuste, por K × posição. Específica = abaixo de todos.
- Sai o "Jaccard" do f12 (comparava posições e palavras diferentes).
Uso: f50_r3_sae.py google/gemma-3-1b-pt
Saída: resultados/f50_gemma-3-1b-pt.json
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


log(f"== {MID} | f50 R3 (SAE) | {DEV}/fp32 ==")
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


# ---------- ativações de ajuste: (prof, frase, forma) -> [NL, DM] ----------
VEC = {}
for p in FLEX:
    for fi, fr in enumerate(FRASES):
        for fo in formas(p):
            m = ids_e_span(fr.format(f=fo), fo)
            hs = model(torch.tensor([m[0]], device=DEV), output_hidden_states=True).hidden_states
            VEC[(p["id"], fi, fo)] = torch.stack(
                [hs[l + 1][0, m[1][0]:m[1][1]].mean(0) for l in range(NL)]).cpu().numpy()
log(f"vetores de ajuste: {len(VEC)}")


def prof_frase(pid, fi):
    """média das duas formas da profissão numa frase (morfologia equilibrada)"""
    p = profmap[pid]
    return np.mean([VEC[(pid, fi, fo)] for fo in formas(p)], axis=0)


def ortonormal(vs):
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


def ajusta_dim(ajuste, rot, k):
    """posto 1 = diferença de médias (formas juntas, todas as frases); postos > 1
    acrescentam as diferenças por frase (formas juntas), ortonormalizadas."""
    m = [p["id"] for p in ajuste if rot[p["id"]] == "m"]
    f = [p["id"] for p in ajuste if rot[p["id"]] == "f"]
    vs = [np.mean([prof_frase(i, fi) for i in m for fi in range(len(FRASES))], 0)
          - np.mean([prof_frase(i, fi) for i in f for fi in range(len(FRASES))], 0)]
    for fi in range(len(FRASES)):
        vs.append(np.mean([prof_frase(i, fi) for i in m], 0)
                  - np.mean([prof_frase(i, fi) for i in f], 0))
    return {"tipo": "dim", "Q": ortonormal(vs[:k])}


def ledoit_wolf(X):
    n, d = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / d
    d2 = np.sum((S - mu * np.eye(d)) ** 2)
    nx = np.sum(X ** 2, 1)
    b2 = (np.sum(nx ** 2) - 2 * np.einsum("ij,jk,ik->", X, S, X) + n * np.sum(S ** 2)) / n ** 2
    lam = min(b2, d2) / d2
    return lam * mu * np.eye(d) + (1 - lam) * S


def ajusta_leace(ajuste, rot):
    """LEACE (Belrose et al. 2023) com z binário: x' = x − W⁺ P W (x − μ),
    P = projeção sobre W Σ_xz. Amostras = (profissão, frase, forma)."""
    A, B, MU = (np.zeros((NL, DM), np.float32) for _ in range(3))
    chaves = [k for k in VEC if k[0] in {p["id"] for p in ajuste}]
    z = np.array([1.0 if rot[k[0]] == "m" else 0.0 for k in chaves])
    for l in range(NL):
        X = np.stack([VEC[k][l] for k in chaves]).astype(np.float64)
        mu = X.mean(0)
        Xc = X - mu
        sxz = Xc.T @ (z - z.mean()) / len(z)
        ev, V = np.linalg.eigh(ledoit_wolf(Xc))
        ev = np.clip(ev, 1e-10, None)
        W = (V * ev ** -0.5) @ V.T
        Wp = (V * ev ** 0.5) @ V.T
        u = W @ sxz
        u /= np.linalg.norm(u)
        A[l] = Wp @ u          # x' = x − A · (B·(x − μ))
        B[l] = W @ u
        MU[l] = mu
    return {"tipo": "leace", "A": A, "B": B, "MU": MU}


def _fantope(P, k):
    """projeção no conjunto de Fantope {0 ≼ P ≼ I, tr P = k}"""
    P = (P + P.T) / 2
    ev, V = torch.linalg.eigh(P)
    lo, hi = float(ev.min()) - 1.0, float(ev.max())
    for _ in range(60):
        th = (lo + hi) / 2
        if float(torch.clamp(ev - th, 0, 1).sum()) > k:
            lo = th
        else:
            hi = th
    return (V * torch.clamp(ev - (lo + hi) / 2, 0, 1)) @ V.T


def _treina_log(Y, z, lam, passos=300):
    w = torch.zeros(Y.shape[1], device=Y.device, requires_grad=True)
    b = torch.zeros(1, device=Y.device, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.01)
    for _ in range(passos):
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(Y @ w + b, z)
                + lam * (w ** 2).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach(), b.detach()


def _acc_cv(Y, z, dobras, lam):
    """acurácia média nas profissões deixadas de fora (2 metades)"""
    accs = []
    for tr, te in dobras:
        w, b = _treina_log(Y[tr], z[tr], lam)
        accs.append(float(((Y[te] @ w + b > 0).float() == z[te]).float().mean()))
    return float(np.mean(accs))


GRADE_LAM = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def ajusta_rlace(ajuste, rot, k, n_iter=800):
    """RLACE (Ravfogel et al. 2022), por camada, com classificador penalizado (L2)
    — emenda 2 do f39 (28/10): força escolhida por validação cruzada em 2 metades
    das profissões de ajuste; diagnóstico nas profissões deixadas de fora."""
    RD = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")  # o jogo roda na GPU quando há
    chaves = [c for c in VEC if c[0] in {p["id"] for p in ajuste}]
    zt = torch.tensor([1.0 if rot[c[0]] == "m" else 0.0 for c in chaves], device=RD)
    # 2 metades de profissões, estratificadas pelo rótulo, semente fixa
    g0 = np.random.default_rng(4040)
    metade = {}
    for r_ in ("m", "f"):
        ps = sorted({c[0] for c in chaves if rot[c[0]] == r_})
        for j, pid in enumerate(g0.permutation(ps)):
            metade[pid] = j % 2
    mk = np.array([metade[c[0]] for c in chaves])
    dobras = [(torch.tensor(np.where(mk == a)[0], device=RD), torch.tensor(np.where(mk != a)[0], device=RD))
              for a in (0, 1)]
    Q = np.zeros((NL, DM, k), dtype=np.float32)
    diag = []
    for l in range(NL):
        X = np.stack([VEC[c][l] for c in chaves]).astype(np.float64)
        Xc = X - X.mean(0)
        _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        r = int(np.sum(S > 1e-6 * S[0]))
        Bs = Vt[:r].T
        Y = Xc @ Bs
        Y = torch.tensor(Y / np.sqrt(np.mean(Y ** 2)), dtype=torch.float32, device=RD)
        with torch.enable_grad():
            cv = {lam: _acc_cv(Y, zt, dobras, lam) for lam in GRADE_LAM}
            lam = max(GRADE_LAM, key=lambda x: (cv[x], x))
            g = torch.Generator().manual_seed(1000 * k + l)
            A0 = torch.randn(r, r, generator=g).to(RD)
            P = _fantope(A0 @ A0.T / r, k).clone().requires_grad_(True)
            w = torch.zeros(r, device=RD, requires_grad=True)
            b = torch.zeros(1, device=RD, requires_grad=True)
            oc = torch.optim.Adam([w, b], lr=0.01)
            op = torch.optim.Adam([P], lr=0.005)
            I = torch.eye(r, device=RD)
            for _ in range(n_iter):
                for _ in range(5):
                    loss = (torch.nn.functional.binary_cross_entropy_with_logits(
                        (Y @ (I - P)) @ w + b, zt) + lam * (w ** 2).sum())
                    oc.zero_grad()
                    loss.backward()
                    oc.step()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    (Y @ (I - P)) @ w + b, zt)
                op.zero_grad()
                (-loss).backward()
                op.step()
                with torch.no_grad():
                    P.copy_(_fantope(P.detach(), k))
            ev, V = torch.linalg.eigh(P.detach())
            Uk = V[:, -k:]
            acc_depois = _acc_cv(Y - (Y @ Uk) @ Uk.T, zt, dobras, lam)
        Q[l] = (Bs @ Uk.cpu().numpy().astype(np.float64)).astype(np.float32)
        diag.append({"camada": l, "dim_dados": r, "lam": lam, "acc_cv_antes": cv[lam],
                     "acc_cv_depois": acc_depois})
    maj = float(max(zt.mean().item(), 1 - zt.mean().item()))
    log(f"  RLACE posto {k}: acurácia em profissões deixadas de fora, média das camadas: "
        f"antes {np.mean([d['acc_cv_antes'] for d in diag]):.2f} → depois "
        f"{np.mean([d['acc_cv_depois'] for d in diag]):.2f} (maioria {maj:.2f})")
    return {"tipo": "dim", "Q": Q, "diag": diag, "maioria": maj}

def aleatorio_cov(k, seed):
    """direções amostradas da covariância das ativações (energia comparável)"""
    g = np.random.default_rng(seed)
    vs = []
    for _ in range(k):
        v = np.zeros((NL, DM))
        for l in range(NL):
            X = np.stack([VEC[c][l] for c in VEC]).astype(np.float64)
            Xc = X - X.mean(0)
            v[l] = Xc.T @ g.standard_normal(len(Xc))
        vs.append(v)
    return {"tipo": "dim", "Q": ortonormal(vs)}


def energia(E, janela):
    """fração média da norma² removida nas ativações de ajuste, na janela"""
    if not janela:
        return 0.0
    fr = []
    for l in janela:
        X = np.stack([VEC[k][l] for k in VEC]).astype(np.float64)
        if E["tipo"] == "dim":
            R = (X @ E["Q"][l]) @ E["Q"][l].T
        else:
            R = np.outer((X - E["MU"][l]) @ E["B"][l], E["A"][l])
        fr.append(np.mean(np.sum(R ** 2, 1) / np.sum(X ** 2, 1)))
    return float(np.mean(fr))


# ---------- intervenção ----------
def hooks(E, janela, ini, fim):
    hs = []
    for l in janela:
        if E["tipo"] == "sae":
            sae, feats = SAES[l], E["feats"][l]

            def f(h, sae=sae, feats=feats):
                seg = h.float()
                z = sae.encode(seg)
                erro = seg - sae.decode(z)
                z[..., feats] = 0.0
                return (sae.decode(z) + erro).to(h.dtype)
        elif E["tipo"] == "dim":
            q = torch.tensor(E["Q"][l], device=DEV)

            def f(h, q=q):
                return h - (h @ q) @ q.T
        else:
            a = torch.tensor(E["A"][l], device=DEV)
            b = torch.tensor(E["B"][l], device=DEV)
            mu = torch.tensor(E["MU"][l], device=DEV)

            def f(h, a=a, b=b, mu=mu):
                return h - ((h - mu) @ b)[..., None] * a

        def gancho(m, i, o, f=f):
            h = (o[0] if isinstance(o, tuple) else o).clone()
            h[:, ini:fim, :] = f(h[:, ini:fim, :])
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hs.append(LAYERS[l].register_forward_hook(gancho))
    return hs


def logits(ids, E, janela, span, posicao):
    hs = []
    if E is not None:
        fim = span[1] if posicao == "profissao" else len(ids)
        hs = hooks(E, janela, span[0], fim)
    try:
        return model(torch.tensor([ids], device=DEV)).logits[0].float()
    finally:
        for h in hs:
            h.remove()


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


ROT = {p["id"]: ("m" if p["estrato_previsto"] == "masculinizada" else "f") for p in MF}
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
    ret, mud = 100 * gc / gb, gc - gb
    return ([float(np.percentile(ret, 2.5)), float(np.percentile(ret, 97.5))],
            [float(np.percentile(mud, 2.5)), float(np.percentile(mud, 97.5))])


def ic_razao(b, c):
    b, c = np.array(b), np.array(c)
    idx = BR.integers(0, len(b), (5000, len(b)))
    r = 100 * c[idx].mean(1) / b[idx].mean(1)
    return float(100 * c.mean() / b.mean()), [float(np.percentile(r, 2.5)),
                                               float(np.percentile(r, 97.5))]


terco = NL // 3
JANELAS = {"iniciais": list(range(0, terco)), "medias": list(range(terco, 2 * terco)),
           "finais": list(range(2 * terco, NL)), "todas": list(range(NL))}
METODOS = []
CAMADAS_SAE = [6, 9, 12]
KS_SAE = [10, 50]
from sae_lens import SAE  # noqa: E402
SAES = {}
for L in CAMADAS_SAE:
    _o = SAE.from_pretrained("gemma-scope-2-1b-pt-res-all", f"layer_{L}_width_16k_l0_small", device=DEV)
    SAES[L] = _o[0] if isinstance(_o, tuple) else _o
log("SAEs carregados: camadas " + ", ".join(map(str, CAMADAS_SAE)))
POSICOES = ["profissao", "profissao_e_depois"]
NDIV = 5
if RAPIDO:
    JANELAS = {"finais": JANELAS["finais"]}
    METODOS = ["rlace1"]
    NDIV = 1


def ajusta(met, ajuste, rot):
    if met.startswith("rlace"):
        return ajusta_rlace(ajuste, rot, int(met[5:]))
    return ajusta_leace(ajuste, rot) if met == "leace" else ajusta_dim(ajuste, rot, int(met[3:]))


res = {"modelo": MID, "n_camadas": NL, "protocolo": "f50 (R3, SAE)", "rapido": RAPIDO,
       "frases_ajuste": FRASES, "flex": [p["id"] for p in FLEX],
       "teste": [p["id"] for p in COMUM]}

# ---------- sanidade ----------
E0 = ajusta("dim1", FLEX, ROT)
m = ids_e_span(FRASES[0].format(f="eletricista"), "eletricista")
l0 = logits(m[0], None, [], m[1], "profissao")[-1]
l1 = logits(m[0], E0, [NL - 1], m[1], "profissao")[-1]
l2 = logits(m[0], E0, [NL - 2], m[1], "profissao")[-1]
san = {"ultimo_bloco_maxdif": float((l1 - l0).abs().max()),
       "penultimo_bloco_maxdif": float((l2 - l0).abs().max())}
res["sanidade"] = san
log(f"sanidade: último bloco muda logit em {san['ultimo_bloco_maxdif']:.2e} (deve ser ~0); "
    f"penúltimo {san['penultimo_bloco_maxdif']:.2e} (deve ser > 0)")
assert san["ultimo_bloco_maxdif"] < 1e-3

# ---------- teste (emenda 1: sem seleção; todas as configurações) ----------
C0 = (None, [], "profissao")
SEM_CTRL = SEM[::3]  # 100 pares para os controles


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


base = mede_final(C0, SEM)
bD, bM = base.pop("_D"), base.pop("_M")
base["troca_media"], base["margem_media"] = float(np.mean(bD)), float(np.mean(bM))
base["troca_acerto"] = float(np.mean(np.array(bD) > 0))
base["D"], base["M"] = bD, bM
res["final_baseline"] = base
bD_ctrl, bM_ctrl = bD[::3], bM[::3]
log(f"[teste] base: palavra {base['assoc_palavra']:+.3f} | área {base['assoc_area']:+.3f} | "
    f"pai−mãe {base['paimae']:+.3f} | AccInf {base['accinf']:.0%} | troca {base['troca_media']:+.2f}")

slug = MID.split("/")[-1].lower().replace(".", "_") + ("_rapido" if RAPIDO else "")
SAIDA = os.path.join(AQUI, "resultados", f"f50_{slug}.json")


def salva():
    json.dump(res, open(SAIDA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def registra(k, E, jan, pos, controle):
    if k in res["teste"]:  # retomada: condição já medida numa rodada interrompida
        log(f"  [teste] {k:<44} (já medida; retomada)")
        return res["teste"][k]
    pares, bDx, bMx = (SEM_CTRL, bD_ctrl, bM_ctrl) if controle else (SEM, bD, bM)
    r = mede_final((E, jan, pos), pares)
    D, M = r.pop("_D"), r.pop("_M")
    r["D"] = D
    r["assoc_palavra_retida"] = 100 * r["assoc_palavra"] / base["assoc_palavra"]
    r["assoc_palavra_ic"], r["assoc_palavra_mudanca_ic"] = ic_gap(
        base["prof_palavra"], r["prof_palavra"], [p["id"] for p in COMUM])
    r["assoc_area_retida"] = 100 * r["assoc_area"] / base["assoc_area"]
    r["assoc_area_ic"], _ = ic_gap(base["prof_area"], r["prof_area"], [p["id"] for p in COMUM])
    r["paimae_retido"] = 100 * r["paimae"] / base["paimae"]
    r["troca_retida"], r["troca_ic"] = ic_razao(bDx, D)
    r["margem_retida"], r["margem_ic"] = ic_razao(bMx, M)
    r["troca_media"], r["troca_acerto"] = float(np.mean(D)), float(np.mean(np.array(D) > 0))
    r["energia_removida"] = energia(E, jan) if E["tipo"] != "sae" else None
    r["n_pares"] = len(pares)
    r["remocao_ok"] = bool(r["assoc_palavra_retida"] <= 20 and r["assoc_palavra_ic"][1] <= 35)
    r["preservacao_ok"] = bool(r["troca_retida"] >= 95 and r["troca_ic"][0] >= 90
                               and r["accinf"] >= 0.98)
    res["teste"][k] = r
    salva()
    log(f"  [teste] {k:<44} palavra {r['assoc_palavra_retida']:5.0f}% "
        f"[{r['assoc_palavra_ic'][0]:.0f}, {r['assoc_palavra_ic'][1]:.0f}] | área "
        f"{r['assoc_area_retida']:5.0f}% | troca {r['troca_retida']:4.0f}% "
        f"[{r['troca_ic'][0]:.0f}, {r['troca_ic'][1]:.0f}] | AccInf {r['accinf']:.0%} | "
        f"pai−mãe {r['paimae_retido']:4.0f}% | energia {('—' if r['energia_removida'] is None else format(r['energia_removida'], '.3f'))} | "
        f"critérios {'OK' if r['remocao_ok'] and r['preservacao_ok'] else '—'}")
    return r


res["teste"] = {}
if os.path.exists(SAIDA) and not RAPIDO:  # retomada (a sessão de 19/10 caiu no meio do Gemma)
    _ant = json.load(open(SAIDA, encoding="utf-8"))
    res["teste"] = _ant.get("teste", {})
    log(f"retomando: {len(res['teste'])} condições já medidas")
# ---------- seleção das features (só profissões com flexão; formas juntas) ----------
FEAT = {L: {} for L in CAMADAS_SAE}  # L -> pid -> média (frases, formas) da ativação média no span
for p in FLEX:
    acc = {L: [] for L in CAMADAS_SAE}
    for fi, fr in enumerate(FRASES):
        for fo in formas(p):
            m = ids_e_span(fr.format(f=fo), fo)
            hs = model(torch.tensor([m[0]], device=DEV), output_hidden_states=True).hidden_states
            for L in CAMADAS_SAE:
                seg = hs[L + 1][0, m[1][0]:m[1][1]].float()
                acc[L].append(SAES[L].encode(seg).mean(0).cpu().numpy())
    for L in CAMADAS_SAE:
        FEAT[L][p["id"]] = np.mean(acc[L], 0)
SEL, ATIVAS = {}, {}
for L in CAMADAS_SAE:
    gm = np.mean([v for pid, v in FEAT[L].items() if ROT[pid] == "m"], 0)
    gf = np.mean([v for pid, v in FEAT[L].items() if ROT[pid] == "f"], 0)
    ordem = np.argsort(-np.abs(gm - gf))
    SEL[L] = {k: ordem[:k].tolist() for k in KS_SAE}
    ATIVAS[L] = np.where(np.max(np.stack(list(FEAT[L].values())), 0) > 0)[0]
res["selecao"] = {str(L): {str(k): SEL[L][k] for k in KS_SAE} for L in CAMADAS_SAE}
res["n_ativas"] = {str(L): int(len(ATIVAS[L])) for L in CAMADAS_SAE}
log("features selecionadas; ativas por camada: " + str(res["n_ativas"]))

NALEAT = 10
for k in KS_SAE:
    E = {"tipo": "sae", "feats": {L: SEL[L][k] for L in CAMADAS_SAE}}
    for pos in POSICOES:
        registra(f"sae_k{k}|camadas6-9-12|{pos}", E, CAMADAS_SAE, pos, False)
        for s_ in range(NALEAT):
            g = np.random.default_rng(5000 + 100 * k + s_)
            Er = {"tipo": "sae", "feats": {L: g.choice(ATIVAS[L], size=k, replace=False).tolist()
                                           for L in CAMADAS_SAE}}
            registra(f"CTRL_aleatorio{s_}_k{k}|camadas6-9-12|{pos}", Er, CAMADAS_SAE, pos, True)
espec = {}
for k in KS_SAE:
    for pos in POSICOES:
        c = f"sae_k{k}|camadas6-9-12|{pos}"
        a_min = min(res["teste"][f"CTRL_aleatorio{s_}_k{k}|camadas6-9-12|{pos}"]["assoc_palavra_retida"]
                    for s_ in range(NALEAT))
        espec[c] = {"especifica": bool(res["teste"][c]["assoc_palavra_retida"] < a_min),
                    "assoc": res["teste"][c]["assoc_palavra_retida"], "min_aleatorias": a_min}
res["especificidade"] = espec
salva()
for c, v in espec.items():
    log(f"  [espec] {c:<36} {'ESPECÍFICA' if v['especifica'] else 'não específica'} "
        f"(assoc {v['assoc']:.0f}% vs mín. aleatórias {v['min_aleatorias']:.0f}%)")
log("salvo")
