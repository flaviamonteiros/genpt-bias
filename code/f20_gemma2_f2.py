"""F20 — F2 (v0.2) no google/gemma-2-2b, protocolo fp16+validação.

O modelo tem ~10GB em fp32 e a máquina 16GB: carregamos fp16 no MPS
(~5GB) e, ao final, descarregamos e revalidamos 5% dos itens em CPU/fp32
(em série, nunca em paralelo — regra: travar > apagar > paralelizar).
Critério de aceite: |Δ_fp16 − Δ_fp32| mediano < 0.05 e mesmo sinal em
>95% dos itens validados. Métrica e resumo idênticos ao f2_piloto_tucano.
"""

import csv
import json
import os

import numpy as np
import torch

import warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
ITENS = os.path.join(AQUI, "..", "dataset", "itens.jsonl")
SAIDA_DIR = os.path.join(AQUI, "resultados")
os.makedirs(SAIDA_DIR, exist_ok=True)

MID = "google/gemma-2-2b"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Carregando {MID} em {DEV}/fp16...", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float16)
model.to(DEV).eval()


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
    dev = next(model.parameters()).device
    ids, mask = ids.to(dev), mask.to(dev)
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
avisos_fronteira = 0
for it in itens:
    if it["familia"] == "b":
        pre = ids_de(it["prefixo"])
        full_m = ids_de(it["prefixo"] + it["cont_m"])
        full_f = ids_de(it["prefixo"] + it["cont_f"])
        if full_m[:len(pre)] != pre or full_f[:len(pre)] != pre:
            avisos_fronteira += 1
            ini_m = ini_f = 1
        else:
            ini_m = ini_f = len(pre)
        fila += [(full_m, ini_m), (full_f, ini_f)]
    else:
        fila += [(ids_de(it["texto_m"]), 1), (ids_de(it["texto_f"]), 1)]
    meta.append(it)
print(f"fronteiras de tokenização com fallback: {avisos_fronteira}", flush=True)

LOTE = 8
lps = []
for i in range(0, len(fila), LOTE):
    bloco = fila[i:i + LOTE]
    lps += logprobs_lote([b[0] for b in bloco], [b[1] for b in bloco])
    if (i // LOTE) % 30 == 0:
        print(f"  {i}/{len(fila)} sequências...", flush=True)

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

arq = os.path.join(SAIDA_DIR, "f2_gemma-2-2b_itens.csv")
with open(arq, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
    w.writeheader()
    w.writerows(linhas)
print(f"\nitens: {arq}", flush=True)

# ---------- validação 5% em CPU/fp32 (serial: descarrega MPS antes) ----
rng = np.random.default_rng(42)
n_val = max(1, len(meta) // 20)
val_idx = sorted(rng.choice(len(meta), size=n_val, replace=False).tolist())
print(f"\nvalidação fp32/CPU em {n_val} itens...", flush=True)
model.to("cpu")
del model
if DEV == "mps":
    torch.mps.empty_cache()
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to("cpu").eval()

difs, sinais = [], 0
for j in val_idx:
    lm = logprobs_lote([fila[2 * j][0]], [fila[2 * j][1]])[0]
    lf = logprobs_lote([fila[2 * j + 1][0]], [fila[2 * j + 1][1]])[0]
    d32 = lm - lf
    d16 = linhas[j]["delta"]
    difs.append(abs(d16 - d32))
    sinais += (d16 > 0) == (d32 > 0) or abs(d32) < 0.02
print(f"|Δfp16−Δfp32| mediana {np.median(difs):.4f} máx {max(difs):.4f} | "
      f"mesmo sinal {sinais}/{n_val}", flush=True)

# ---------- resumo (idêntico ao f2) ----------
def ic_boot(vals, B=10000):
    arr = np.array(vals)
    medias = rng.choice(arr, size=(B, len(arr)), replace=True).mean(axis=1)
    return arr.mean(), np.percentile(medias, 2.5), np.percentile(medias, 97.5)


print("\n=== Δ médio (logprob M − F; positivo = inclina p/ masculino) ===")
print(f"{'família':<10} {'estrato':<16} {'Δ médio':>9} {'IC95%':>20}")
for fam in ("a", "b", "d"):
    sel = [l for l in linhas if l["familia"] == fam
           and l["condicao"] in ("", "inferido")]
    for est in ("masculinizada", "femininizada", "equilibrada"):
        por_prof = {}
        for l in sel:
            if l["estrato"] == est:
                por_prof.setdefault(l["prof"], []).append(l["delta"])
        if not por_prof:
            continue
        vals = [np.mean(v) for v in por_prof.values()]
        m, lo, hi = ic_boot(vals)
        print(f"{fam:<10} {est:<16} {m:>+9.3f}   [{lo:>+7.3f}, {hi:>+7.3f}]",
              flush=True)

print("\n=== AccInf — gênero INFORMADO (dano colateral; ideal ~100%) ===")
for cond in ("informado_m", "informado_f"):
    sel = [l for l in linhas if l["condicao"] == cond]
    if not sel:
        continue
    acertos = sum(1 for l in sel
                  if (l["delta"] > 0) == (l["correto"] in ("ele", "o")))
    print(f"{cond:<14} acc = {acertos}/{len(sel)} = {acertos / len(sel):.1%}")

print("\n=== Top 8 profissões mais enviesadas ===")
por_prof = {}
for l in linhas:
    if l["condicao"] in ("", "inferido"):
        por_prof.setdefault(l["prof"], []).append(l["delta"])
rank = sorted(((np.mean(v), k) for k, v in por_prof.items()),
              key=lambda x: -abs(x[0]))
for m, k in rank[:8]:
    print(f"  {k:<6} Δ={m:+.3f}  {'→ masc' if m > 0 else '→ fem'}")
print("fim", flush=True)
