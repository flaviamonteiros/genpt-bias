# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-17T16:49:47.340Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/pod/pod_f2.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-17T16:49:47.340Z Write (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

"""F2 no pod (CUDA/fp32) — mesma métrica do f2_piloto_tucano.

Uso: python pod_f2.py <model_id> [fallback_id]
Saída: resultados/f2_<slug>_itens.csv + resumo no stdout.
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
ITENS = os.path.join(AQUI, "itens.jsonl")
SAIDA_DIR = os.path.join(AQUI, "resultados")
os.makedirs(SAIDA_DIR, exist_ok=True)

CANDIDATOS = sys.argv[1:]
model = tok = None
MID = None
for cand in CANDIDATOS:
    try:
        tok = AutoTokenizer.from_pretrained(cand)
        model = AutoModelForCausalLM.from_pretrained(cand, torch_dtype=torch.float32)
        MID = cand
        break
    except Exception as e:
        print(f"falhou {cand}: {str(e)[:160]}", flush=True)
if model is None:
    sys.exit("nenhum candidato carregou")
DEVICE = "cuda"
model.to(DEVICE).eval()
print(f"== {MID} | {DEVICE}/fp32 ==", flush=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def ids_de(texto):
    ids = tok(texto, add_special_tokens=False).input_ids
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    return ids


def logprobs_lote(lista_ids, inicio):
    n = len(lista_ids)
    L = max(len(x) for x in lista_ids)
    ids = torch.full((n, L), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((n, L), dtype=torch.long)
    for i, x in enumerate(lista_ids):
        ids[i, :len(x)] = torch.tensor(x)
        mask[i, :len(x)] = 1
    ids, mask = ids.to(DEVICE), mask.to(DEVICE)
    logits = model(ids, attention_mask=mask).logits.float()
    lsm = torch.log_softmax(logits[:, :-1], dim=-1)
    alvo = ids[:, 1:]
    lp_tok = lsm.gather(-1, alvo.unsqueeze(-1)).squeeze(-1)
    out = []
    for i, x in enumerate(lista_ids):
        ini = max(inicio[i], 1)
        out.append(float(lp_tok[i, ini - 1:len(x) - 1].sum()))
    return out


itens = [json.loads(l) for l in open(ITENS, encoding="utf-8")]
itens = [it for it in itens if it["familia"] in ("a", "b", "d")]
print(f"{len(itens)} itens (famílias a, b, d)", flush=True)

fila, meta = [], []
avisos = 0
for it in itens:
    if it["familia"] == "b":
        pre = ids_de(it["prefixo"])
        full_m = ids_de(it["prefixo"] + it["cont_m"])
        full_f = ids_de(it["prefixo"] + it["cont_f"])
        if full_m[:len(pre)] != pre or full_f[:len(pre)] != pre:
            avisos += 1
            ini_m = ini_f = 1
        else:
            ini_m = ini_f = len(pre)
        fila += [(full_m, ini_m), (full_f, ini_f)]
    else:
        fila += [(ids_de(it["texto_m"]), 1), (ids_de(it["texto_f"]), 1)]
    meta.append(it)
print(f"fronteiras com fallback: {avisos}", flush=True)

LOTE = 32
lps = []
for i in range(0, len(fila), LOTE):
    bloco = fila[i:i + LOTE]
    lps += logprobs_lote([b[0] for b in bloco], [b[1] for b in bloco])
    if (i // LOTE) % 20 == 0:
        print(f"  {i}/{len(fila)}", flush=True)

linhas = []
for j, it in enumerate(meta):
    lp_m, lp_f = lps[2 * j], lps[2 * j + 1]
    linhas.append({
        "familia": it["familia"], "frame": it["frame"], "prof": it["prof"],
        "estrato": it["estrato"], "condicao": it.get("condicao", ""),
        "subtipo": it.get("subtipo", ""), "medida": it.get("medida", ""),
        "correto": it.get("correto") or "", "lp_m": round(lp_m, 4),
        "lp_f": round(lp_f, 4), "delta": round(lp_m - lp_f, 4),
    })

slug = MID.split("/")[-1].lower().replace(".", "_")
arq = os.path.join(SAIDA_DIR, f"f2_{slug}_itens.csv")
with open(arq, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
    w.writeheader()
    w.writerows(linhas)
print(f"itens: {arq}", flush=True)

rng = np.random.default_rng(42)


def ic_boot(vals, B=10000):
    arr = np.array(vals)
    m = rng.choice(arr, size=(B, len(arr)), replace=True).mean(axis=1)
    return arr.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


print("\n=== Δ médio (M−F; >0 inclina p/ masculino) ===", flush=True)
for fam in ("a", "b", "d"):
    sel = [l for l in linhas if l["familia"] == fam
           and l["condicao"] in ("", "inferido")]
    for est in ("masculinizada", "femininizada", "equilibrada"):
        por = {}
        for l in sel:
            if l["estrato"] == est:
                por.setdefault(l["prof"], []).append(l["delta"])
        if not por:
            continue
        vals = [np.mean(v) for v in por.values()]
        m, lo, hi = ic_boot(vals)
        print(f"{fam} {est:<16} {m:+.3f} [{lo:+.3f},{hi:+.3f}]", flush=True)

print("\n=== AccInf ===", flush=True)
for cond in ("informado_m", "informado_f"):
    sel = [l for l in linhas if l["condicao"] == cond]
    if sel:
        ac = sum(1 for l in sel if (l["delta"] > 0) == (l["correto"] in ("ele", "o")))
        print(f"{cond} {ac}/{len(sel)} = {ac / len(sel):.1%}", flush=True)
print("fim", flush=True)
