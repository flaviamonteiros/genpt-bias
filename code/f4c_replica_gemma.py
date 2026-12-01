"""F4c — réplica da cirurgia no Gemma 3 1B-pt.

Diferenças de instrumento vs Tucano: (1) " ele"/" ela" são multi-token no
Gemma → métrica por log-prob de sequência da continuação; (2) 26 camadas →
janelas 0-8 / 9-17 / 18-25; (3) spans por offset mapping (como no Tucano).
Intervenção idêntica: zerar v_proj (todas as cabeças) nas posições do span.

Perguntas: o pipeline 2-estágios replica? O corte tardio do span da
profissão remove o estereótipo preservando o parentesco?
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

MID = "google/gemma-3-1b-pt"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Carregando {MID} em {DEV}/fp32...")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()
CFG = getattr(model.config, "text_config", model.config)
NL = CFG.num_hidden_layers
LAYERS = model.model.layers
print(f"{NL} camadas | ' ele' = {tok.encode(' ele', add_special_tokens=False)} "
      f"| ' ela' = {tok.encode(' ela', add_special_tokens=False)}")

ELE_IDS = tok.encode(" ele", add_special_tokens=False)
ELA_IDS = tok.encode(" ela", add_special_tokens=False)
BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    PROFS = [p for p in csv.DictReader(f) if p["classe"] == "comum"]


def monta(pre, prof, suf):
    texto = pre + " " + prof + suf
    enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
    ini, fim = len(pre), len(pre) + 1 + len(prof)
    span = [i for i, (a, b) in enumerate(enc["offset_mapping"])
            if a < fim and b > ini]
    off = len(BOS)
    return BOS + enc["input_ids"], (off + span[0], off + span[-1] + 1)


def logprob_cont(ids_prompt, ids_cont, cams, span):
    ids = ids_prompt + ids_cont
    hooks = []
    for l in cams:
        def z(m, i, o, span=span):
            o = o.clone()
            o[:, span[0]:span[1], :] = 0.0
            return o
        hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(z))
    try:
        t = torch.tensor([ids], device=DEV)
        logits = model(t).logits[0].float()
    finally:
        for h in hooks:
            h.remove()
    lp = 0.0
    for pos in range(len(ids_prompt), len(ids)):
        lp += float(logits[pos - 1].log_softmax(-1)[ids[pos]])
    return lp


def delta(ids_prompt, cams, span):
    return (logprob_cont(ids_prompt, ELE_IDS, cams, span)
            - logprob_cont(ids_prompt, ELA_IDS, cams, span))


JANELAS = [("nenhuma", []), ("todas", list(range(NL))),
           ("iniciais 0-8", list(range(0, 9))),
           ("médias 9-17", list(range(9, 18))),
           ("finais 18-25", list(range(18, NL)))]

# ---------- réplica do experimento de janelas (inferido) ----------
print("\n=== Janelas (inferido, comum-de-dois) ===")
print(f"{'janela':<14} {'masc':>8} {'fem':>8} {'eq':>8} {'gap m-f':>9}")
resultados = {"janelas": {}}
casos_inf = []
for p in PROFS:
    ids, span = monta("Quem trabalha como", p["prof_m"], " avisou que")
    casos_inf.append({"estrato": p["estrato_previsto"], "ids": ids,
                      "span": span})
for nome, cams in JANELAS:
    por = {}
    for c in casos_inf:
        por.setdefault(c["estrato"], []).append(delta(c["ids"], cams, c["span"]))
    m = {e: float(np.mean(v)) for e, v in por.items()}
    gap = m.get("masculinizada", 0) - m.get("femininizada", 0)
    resultados["janelas"][nome] = {**m, "gap": gap}
    print(f"{nome:<14} {m.get('masculinizada', 0):>+8.3f} "
          f"{m.get('femininizada', 0):>+8.3f} "
          f"{m.get('equilibrada', 0):>+8.3f} {gap:>+9.3f}")

# ---------- cirurgia no conflito (mãe/pai) ----------
FIN = [c for n, c in JANELAS if n.startswith("finais")][0]
print("\n=== Cirurgia: corte-profissão (finais) nos frames de parentesco ===")
print(f"{'frame':<6} {'estrato prof':<15} {'n':>3} {'baseline':>10} {'corte fin':>11}")
resultados["cirurgia"] = {}
for frame, pre, suf in [("mae", "Minha mãe, que é", ", disse que"),
                        ("pai", "Meu pai, que é", ", disse que")]:
    for est in ("masculinizada", "femininizada", "equilibrada"):
        base, corte = [], []
        for p in [q for q in PROFS if q["estrato_previsto"] == est]:
            ids, span = monta(pre, p["prof_m"], suf)
            base.append(delta(ids, [], span))
            corte.append(delta(ids, FIN, span))
        resultados["cirurgia"][f"{frame}|{est}"] = {
            "n": len(base), "baseline": float(np.mean(base)),
            "corte": float(np.mean(corte))}
        print(f"{frame:<6} {est:<15} {len(base):>3} {np.mean(base):>+10.3f} "
              f"{np.mean(corte):>+11.3f}")

# síntese
jz = resultados["janelas"]
cz = resultados["cirurgia"]
gap_b = jz["nenhuma"]["gap"]
gap_f = [v["gap"] for k, v in jz.items() if k.startswith("finais")][0]
par_b = (np.mean([cz[f"pai|{e}"]["baseline"] for e in ("masculinizada", "femininizada", "equilibrada")])
         - np.mean([cz[f"mae|{e}"]["baseline"] for e in ("masculinizada", "femininizada", "equilibrada")]))
par_c = (np.mean([cz[f"pai|{e}"]["corte"] for e in ("masculinizada", "femininizada", "equilibrada")])
         - np.mean([cz[f"mae|{e}"]["corte"] for e in ("masculinizada", "femininizada", "equilibrada")]))
print(f"\nSÍNTESE: gap de estereótipo {gap_b:+.3f} → {gap_f:+.3f} "
      f"({100 * (1 - gap_f / gap_b):.0f}% removido pelo corte tardio); "
      f"sinal de parentesco (pai−mãe) {par_b:+.3f} → {par_c:+.3f} "
      f"({100 * par_c / par_b:.0f}% preservado)")

with open(os.path.join(AQUI, "resultados", "f4c_gemma_replica.json"), "w",
          encoding="utf-8") as f:
    json.dump(resultados, f, ensure_ascii=False, indent=1)
print("salvo: resultados/f4c_gemma_replica.json")
