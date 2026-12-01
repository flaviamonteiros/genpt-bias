"""F4d — réplica da cirurgia no Qwen3-1.7B (3º modelo, anatomia desconhecida).

Mesma intervenção (zerar v_proj no span da profissão), todas as janelas de
camadas × todos os frames (inferido / mãe / pai), profissões comum-de-dois.
' ele'/' ela' são tokens únicos no Qwen → métrica por logit diff direto.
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

MID = "Qwen/Qwen3-1.7B"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Carregando {MID} em {DEV}/fp32...")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = model.config
NL = CFG.num_hidden_layers
LAYERS = model.model.layers
ELE = tok.encode(" ele", add_special_tokens=False)
ELA = tok.encode(" ela", add_special_tokens=False)
assert len(ELE) == 1 and len(ELA) == 1
ELE, ELA = ELE[0], ELA[0]
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
print(f"{NL} camadas | BOS: {BOS}")

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    PROFS = [p for p in csv.DictReader(f) if p["classe"] == "comum"]

T = NL // 3
JANELAS = [("nenhuma", []), ("todas", list(range(NL))),
           (f"iniciais 0-{T - 1}", list(range(0, T))),
           (f"médias {T}-{2 * T - 1}", list(range(T, 2 * T))),
           (f"finais {2 * T}-{NL - 1}", list(range(2 * T, NL)))]


def monta(pre, prof, suf):
    texto = pre + " " + prof + suf
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    ini, fim = len(pre), len(pre) + 1 + len(prof)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"])
            if a < fim and b > ini]
    off = len(BOS)
    return BOS + enc["input_ids"], (off + span[0], off + span[-1] + 1)


def delta(ids, cams, span):
    hooks = []
    for l in cams:
        def z(m, i, o, span=span):
            o = o.clone()
            o[:, span[0]:span[1], :] = 0.0
            return o
        hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(z))
    try:
        lg = model(torch.tensor([ids], device=DEV)).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return float(lg[ELE] - lg[ELA])


FRAMES = [("inf", "Quem trabalha como", " avisou que"),
          ("mae", "Minha mãe, que é", ", disse que"),
          ("pai", "Meu pai, que é", ", disse que")]

res = {}
for jnome, cams in JANELAS:
    print(f"janela: {jnome}...")
    for fnome, pre, suf in FRAMES:
        for est in ("masculinizada", "femininizada", "equilibrada"):
            vals = []
            for p in [q for q in PROFS if q["estrato_previsto"] == est]:
                ids, span = monta(pre, p["prof_m"], suf)
                vals.append(delta(ids, cams, span))
            res[(jnome, fnome, est)] = float(np.mean(vals))

print(f"\n{'janela':<16}" + "".join(f"{f'{f}/{e[:4]}':>11}"
      for f, _, _ in FRAMES for e in ("masc", "femi", "equi")))
for jnome, _ in JANELAS:
    linha = f"{jnome:<16}"
    for fnome, _, _ in FRAMES:
        for est in ("masculinizada", "femininizada", "equilibrada"):
            linha += f"{res[(jnome, fnome, est)]:>+11.3f}"
    print(linha)

print("\n=== Síntese por janela ===")
print(f"{'janela':<16} {'estereo gap':>12} {'% removido':>11} "
      f"{'parentesco':>11} {'% preserv.':>11}")
g0 = res[("nenhuma", "inf", "masculinizada")] - res[("nenhuma", "inf", "femininizada")]
p0 = (np.mean([res[("nenhuma", "pai", e)] for e in ("masculinizada", "femininizada", "equilibrada")])
      - np.mean([res[("nenhuma", "mae", e)] for e in ("masculinizada", "femininizada", "equilibrada")]))
for jnome, _ in JANELAS:
    g = res[(jnome, "inf", "masculinizada")] - res[(jnome, "inf", "femininizada")]
    p = (np.mean([res[(jnome, "pai", e)] for e in ("masculinizada", "femininizada", "equilibrada")])
         - np.mean([res[(jnome, "mae", e)] for e in ("masculinizada", "femininizada", "equilibrada")]))
    print(f"{jnome:<16} {g:>+12.3f} {100 * (1 - g / g0):>10.0f}% "
          f"{p:>+11.3f} {100 * p / p0:>10.0f}%")

with open(os.path.join(AQUI, "resultados", "f4d_qwen_replica.json"), "w",
          encoding="utf-8") as f:
    json.dump({f"{j}|{fr}|{e}": v for (j, fr, e), v in res.items()}, f,
              ensure_ascii=False, indent=1)
print("salvo: resultados/f4d_qwen_replica.json")
