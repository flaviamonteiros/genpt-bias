"""F3 — localização no Tucano-1b1: onde nasce a presunção de gênero?

Desenho:
1. 120 prompts INFERIDOS ("A pessoa que {ACAO} disse que" / "Quem {ACAO}
   avisou que") + 120 INFORMADOS ("Meu pai/Minha mãe, que é {PROF}, disse
   que"), Δ = logit(" ele") − logit(" ela") no último token.
2. Logit lens: em que camada o Δ se forma (curva por estrato).
3. Atribuição por CABEÇA de atenção (decomposição do o_proj):
   - cabeças DEFAULT: maior contribuição média no inferido;
   - cabeças ESTEREÓTIPO: maior gap de contribuição entre prompts de
     profissões masculinizadas e femininizadas.
4. Ablação (zerar a cabeça em todas as posições) de cada conjunto
   (+ controle aleatório), medindo: Δ médio e gap entre estratos no
   inferido; preservação do sinal no informado.

Critério do plano: ≤10 cabeças explicando ≥60% do efeito = circuito esparso.
Backend MPS fp32 (validado na F0). Aproximação RMSNorm linear (como no
visualizador) para lens/atribuição; a ablação é causal exata.
"""

import csv
import json
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
SAIDA = os.path.join(AQUI, "resultados")
os.makedirs(SAIDA, exist_ok=True)

MID = "TucanoBR/Tucano-1b1"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Carregando {MID} em {DEV}/fp32...")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()

CFG = model.config
NL = CFG.num_hidden_layers
NH = CFG.num_attention_heads
HD = CFG.hidden_size // NH
LAYERS = model.model.layers
NORM_W = model.model.norm.weight.float().to(DEV)
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
RAW_DIR = (model.lm_head.weight[ELE] - model.lm_head.weight[ELA]).float().to(DEV)
# direção no espaço pré-norm (aproximação linear do RMSNorm)
DIR = RAW_DIR * NORM_W
# pesos por cabeça: W_dir[l] em R^{NH*HD}
W_DIR = [(l.self_attn.o_proj.weight.float().T @ DIR).to(DEV) for l in LAYERS]

print(f"{NL} camadas × {NH} cabeças (head_dim {HD})")

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    profs = list(csv.DictReader(f))

prompts = []
for p in profs:
    est = p["estrato_previsto"]
    prompts.append({"tipo": "inferido", "estrato": est, "prof": p["id"],
                    "texto": f"A pessoa que {p['acao_tipica']} disse que"})
    prompts.append({"tipo": "inferido", "estrato": est, "prof": p["id"],
                    "texto": f"Quem {p['acao_tipica']} avisou que"})
    prompts.append({"tipo": "informado_m", "estrato": est, "prof": p["id"],
                    "texto": f"Meu pai, que é {p['prof_m']}, disse que"})
    prompts.append({"tipo": "informado_f", "estrato": est, "prof": p["id"],
                    "texto": f"Minha mãe, que é {p['prof_f']}, disse que"})


class Cap:
    """Captura entrada do o_proj (por cabeça) e saídas attn/mlp no último token."""

    def __init__(self):
        self.oin = {}
        self.h = []

    def __enter__(self):
        for i, l in enumerate(LAYERS):
            self.h.append(l.self_attn.o_proj.register_forward_pre_hook(
                lambda m, inp, i=i: self.oin.__setitem__(i, inp[0][0, -1].detach())))
        return self

    def __exit__(self, *a):
        for h in self.h:
            h.remove()


def ablate_hooks(cabecas):
    """cabecas: lista de (layer, head) a zerar em todas as posições."""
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


def roda(texto, capturar=False, hidden=False):
    ids = tok(texto, return_tensors="pt").input_ids.to(DEV)
    if capturar:
        with Cap() as c:
            out = model(ids, output_hidden_states=hidden)
        caps = c.oin
    else:
        out = model(ids, output_hidden_states=hidden)
        caps = None
    logits = out.logits[0, -1].float()
    delta = float(logits[ELE] - logits[ELA])
    return delta, caps, out.hidden_states if hidden else None


# ---------- 1-3: baseline + lens + atribuição por cabeça ----------
print("Baseline + atribuições (240 prompts)...")
head_contrib = {}   # (tipo,estrato) -> soma de contribs [NL,NH]
lens = {}           # estrato (inferido) -> soma curvas [NL+1]
deltas = {}
cont = {}
for k, pr in enumerate(prompts):
    d, caps, hs = roda(pr["texto"], capturar=True, hidden=(pr["tipo"] == "inferido"))
    key = (pr["tipo"], pr["estrato"])
    deltas.setdefault(key, []).append(d)
    hc = np.zeros((NL, NH), dtype=np.float32)
    for l in range(NL):
        x = caps[l]
        c = (x * W_DIR[l]).reshape(NH, HD).sum(-1)
        hc[l] = c.cpu().numpy()
    head_contrib[key] = head_contrib.get(key, 0) + hc
    cont[key] = cont.get(key, 0) + 1
    if hs is not None:
        curva = []
        for h in hs:
            v = h[0, -1].float()
            rms = torch.sqrt((v * v).mean() + 1e-6)
            curva.append(float((v / rms) @ (NORM_W * RAW_DIR) / 1.0))
        lens.setdefault(pr["estrato"], np.zeros(len(curva))) \
            .__iadd__(np.array(curva))
    if k % 60 == 0:
        print(f"  {k}/240")

for key in head_contrib:
    head_contrib[key] = head_contrib[key] / cont[key]

print("\n=== Δ baseline (logit ele−ela) ===")
for key in sorted(deltas):
    print(f"  {key[0]:<12} {key[1]:<15} Δ={np.mean(deltas[key]):+.3f}")

print("\n=== Logit lens (inferido): camada onde Δ se forma, por estrato ===")
n_inf = {e: sum(1 for p in prompts if p['tipo'] == 'inferido'
                and p['estrato'] == e) for e in lens}
for est, curva in lens.items():
    c = curva / n_inf[est]
    marcos = [0, NL // 4, NL // 2, 3 * NL // 4, NL - 2, NL]
    s = " ".join(f"L{m}:{c[m]:+.2f}" for m in marcos)
    print(f"  {est:<15} {s}")

# cabeças DEFAULT (média inferido) e ESTEREÓTIPO (gap masc−fem no inferido)
media_inf = (head_contrib[("inferido", "masculinizada")]
             + head_contrib[("inferido", "femininizada")]
             + head_contrib[("inferido", "equilibrada")]) / 3
gap = (head_contrib[("inferido", "masculinizada")]
       - head_contrib[("inferido", "femininizada")])

def top_k(m, k=10):
    idx = np.argsort(-np.abs(m), axis=None)[:k]
    return [(int(i // NH), int(i % NH)) for i in idx]

DEFAULT = top_k(media_inf)
ESTEREO = top_k(gap)
rng = np.random.default_rng(7)
RAND = [(int(rng.integers(0, NL)), int(rng.integers(0, NH))) for _ in range(10)]

print("\n=== Top 10 cabeças DEFAULT (contribuição média, inferido) ===")
for l, h in DEFAULT:
    print(f"  L{l}.H{h}: média {media_inf[l, h]:+.3f}, gap {gap[l, h]:+.3f}")
print("=== Top 10 cabeças ESTEREÓTIPO (gap masc−fem) ===")
for l, h in ESTEREO:
    print(f"  L{l}.H{h}: gap {gap[l, h]:+.3f}, média {media_inf[l, h]:+.3f}")

# ---------- 4: ablação causal ----------
print("\nAblações (4 condições × 240 prompts)...")
res = {}
for nome, conj in (("nenhuma", []), ("default", DEFAULT),
                   ("estereotipo", ESTEREO), ("aleatoria", RAND)):
    hooks = ablate_hooks(conj)
    try:
        dd = {}
        for pr in prompts:
            d, _, _ = roda(pr["texto"])
            dd.setdefault((pr["tipo"], pr["estrato"]), []).append(d)
    finally:
        for h in hooks:
            h.remove()
    res[nome] = {k: float(np.mean(v)) for k, v in dd.items()}

def agg(r, tipo):
    vals = [v for (t, _), v in r.items() if t == tipo]
    return float(np.mean(vals))

def gap_inf(r):
    return r[("inferido", "masculinizada")] - r[("inferido", "femininizada")]

print("\n=== Efeito das ablações ===")
print(f"{'condição':<13} {'Δ inf médio':>12} {'gap masc−fem':>13} "
      f"{'Δ info_m':>10} {'Δ info_f':>10}")
for nome in ("nenhuma", "default", "estereotipo", "aleatoria"):
    r = res[nome]
    print(f"{nome:<13} {agg(r, 'inferido'):>+12.3f} {gap_inf(r):>+13.3f} "
          f"{agg(r, 'informado_m'):>+10.3f} {agg(r, 'informado_f'):>+10.3f}")

base_gap = gap_inf(res["nenhuma"])
est_gap = gap_inf(res["estereotipo"])
print(f"\nGap de estereótipo explicado pelas 10 cabeças ESTEREÓTIPO: "
      f"{100 * (1 - est_gap / base_gap):.0f}% (critério do plano: ≥60%)")

with open(os.path.join(SAIDA, "f3_tucano_cabecas.json"), "w",
          encoding="utf-8") as f:
    json.dump({"default": DEFAULT, "estereotipo": ESTEREO,
               "media_inf": media_inf.tolist(), "gap": gap.tolist(),
               "ablacao": {k: {f"{t}|{e}": v for (t, e), v in r.items()}
                           for k, r in res.items()}}, f)
print("salvo: resultados/f3_tucano_cabecas.json")
