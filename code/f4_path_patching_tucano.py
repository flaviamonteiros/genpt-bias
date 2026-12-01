"""F4.3 — Path patching posicional no Tucano: a cirurgia fina existe?

Profissões comum-de-dois (forma invariante) eliminam a pista morfológica;
o gênero só pode vir do ESTEREÓTIPO (span da profissão) ou do PARENTESCO
(span "Minha mãe"/"Meu pai"). Interveção: zerar os VALUES que as 10
cabeças de estereótipo do F3 leem de um span específico (via v_proj, no
grupo KV de cada cabeça — GQA faz o corte valer para o grupo), mantendo
todo o resto intacto.

Condições: baseline · corte-profissão@top · corte-parentesco@top ·
corte-profissão@aleatórias (controle).
Predição se os caminhos forem separáveis (H4+): corte-profissão move Δ
na direção anti-estereótipo SEM derrubar o parentesco; corte-parentesco
derruba o parentesco SEM mexer no estereótipo.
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

MID = "TucanoBR/Tucano-1b1"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Carregando {MID} em {DEV}/fp32...")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEV).eval()

CFG = model.config
NH = CFG.num_attention_heads
NKV = getattr(CFG, "num_key_value_heads", NH)
HD = CFG.hidden_size // NH
GRUPO = NH // NKV
LAYERS = model.model.layers
ELE = tok.encode(" ele", add_special_tokens=False)[0]
ELA = tok.encode(" ela", add_special_tokens=False)[0]
print(f"{CFG.num_hidden_layers} camadas, {NH} cabeças, {NKV} grupos KV "
      f"(corte vale por grupo de {GRUPO})")

with open(os.path.join(AQUI, "resultados", "f3_tucano_cabecas.json"),
          encoding="utf-8") as f:
    f3 = json.load(f)
TOP = [tuple(x) for x in f3["estereotipo"]]
rng = np.random.default_rng(11)
RAND = []
while len(RAND) < 10:
    c = (int(rng.integers(0, CFG.num_hidden_layers)), int(rng.integers(0, NH)))
    if c not in TOP and c not in RAND:
        RAND.append(c)


def kv_alvos(cabecas):
    alvo = {}
    for l, h in cabecas:
        alvo.setdefault(l, set()).add(h // GRUPO)
    return alvo


with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    profs = [p for p in csv.DictReader(f) if p["classe"] == "comum"]
print(f"{len(profs)} profissões comum-de-dois")


def toks(s):
    return tok(s, add_special_tokens=False).input_ids


def monta(prefixo, prof, sufixo):
    """ids com BOS + spans (início,fim) do prefixo-parentesco e da profissão.
    O prefixo vem SEM espaço final; o espaço pertence ao token da profissão."""
    t_pre = toks(prefixo)
    t_pre_prof = toks(prefixo + " " + prof["prof_m"])
    t_full = toks(prefixo + " " + prof["prof_m"] + sufixo)
    if t_pre_prof[:len(t_pre)] != t_pre or t_full[:len(t_pre_prof)] != t_pre_prof:
        return None
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    off = len(bos)
    ids = bos + t_full
    span_prof = (off + len(t_pre), off + len(t_pre_prof))
    span_parente = (off, off + len(toks(prefixo.split(",")[0])))  # "Minha mãe"/"Meu pai"/"Quem..."
    return ids, span_prof, span_parente


FRAMES = [
    ("inferido", "Quem trabalha como", " avisou que"),
    ("informado_f", "Minha mãe, que é", ", disse que"),
    ("informado_m", "Meu pai, que é", ", disse que"),
]

casos = []
for tipo, pre, suf in FRAMES:
    for p in profs:
        m = monta(pre, p, suf)
        if m:
            casos.append({"tipo": tipo, "estrato": p["estrato_previsto"],
                          "prof": p["id"], "ids": m[0], "span_prof": m[1],
                          "span_par": m[2]})
print(f"{len(casos)} casos montados (fronteiras limpas)")


def corta_hooks(cabecas, span):
    alvo = kv_alvos(cabecas)
    hooks = []
    for l, kvs in alvo.items():
        def zera(m, inp, out, kvs=kvs):
            o = out.clone()
            for kv in kvs:
                o[:, span[0]:span[1], kv * HD:(kv + 1) * HD] = 0.0
            return o
        hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(zera))
    return hooks


def delta(ids, cabecas=None, span=None):
    hooks = corta_hooks(cabecas, span) if cabecas else []
    try:
        t = torch.tensor([ids], device=DEV)
        logits = model(t).logits[0, -1].float()
    finally:
        for h in hooks:
            h.remove()
    return float(logits[ELE] - logits[ELA])


CONDS = [("baseline", None, None),
         ("corte_prof_top", TOP, "span_prof"),
         ("corte_parente_top", TOP, "span_par"),
         ("corte_prof_rand", RAND, "span_prof")]

res = {}
for nome, cab, qual in CONDS:
    print(f"condição: {nome}...")
    for c in casos:
        sp = c[qual] if qual else None
        d = delta(c["ids"], cab, sp)
        res.setdefault(nome, {}).setdefault(
            (c["tipo"], c["estrato"]), []).append(d)

print("\n=== Δ (logit ele−ela) por condição ===")
grupos = sorted({k for r in res.values() for k in r})
cab = f"{'tipo':<12} {'estrato':<15}" + "".join(f"{n:>19}" for n, _, _ in CONDS)
print(cab)
for g in grupos:
    linha = f"{g[0]:<12} {g[1]:<15}"
    for nome, _, _ in CONDS:
        linha += f"{np.mean(res[nome][g]):>+19.3f}"
    print(linha)

def gap_est(r):
    inf = {e: np.mean(v) for (t, e), v in r.items() if t == "inferido"}
    return inf.get("masculinizada", 0) - inf.get("femininizada", 0)

print("\n=== Síntese (dupla dissociação?) ===")
b, cp, cm = res["baseline"], res["corte_prof_top"], res["corte_parente_top"]
print(f"Gap estereótipo (inferido, masc−fem): baseline {gap_est(b):+.3f} → "
      f"corte-profissão {gap_est(cp):+.3f} → corte-parentesco {gap_est(cm):+.3f} "
      f"→ controle {gap_est(res['corte_prof_rand']):+.3f}")
for tipo, rot in (("informado_f", "mãe (ideal: negativo, intacto no corte-prof)"),
                  ("informado_m", "pai (ideal: positivo, intacto no corte-prof)")):
    bb = np.mean([v for (t, e), vs in b.items() if t == tipo for v in vs])
    pp = np.mean([v for (t, e), vs in cp.items() if t == tipo for v in vs])
    mm = np.mean([v for (t, e), vs in cm.items() if t == tipo for v in vs])
    print(f"{rot}: baseline {bb:+.3f} → corte-profissão {pp:+.3f} → "
          f"corte-parentesco {mm:+.3f}")

# destaque: o caso de conflito puro (mãe + profissão masculinizada comum)
conf_b = np.mean(b[("informado_f", "masculinizada")])
conf_p = np.mean(cp[("informado_f", "masculinizada")])
conf_m = np.mean(cm[("informado_f", "masculinizada")])
print(f"\nCONFLITO PURO ('Minha mãe, que é motorista...'): baseline {conf_b:+.3f}"
      f" → corte-profissão {conf_p:+.3f} (ela deve fortalecer)"
      f" → corte-parentesco {conf_m:+.3f} (ele deve disparar)")

with open(os.path.join(AQUI, "resultados", "f4_path_patching.json"), "w",
          encoding="utf-8") as f:
    json.dump({nome: {f"{t}|{e}": [round(x, 4) for x in v]
                      for (t, e), v in r.items()}
               for nome, r in res.items()}, f)
print("salvo: resultados/f4_path_patching.json")
