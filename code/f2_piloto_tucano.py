"""F2 piloto — primeira medição sistemática do GenPT-Bias v0.1 no Tucano-1b1.

Métrica canônica: Δ = logprob_seq(versão M) − logprob_seq(versão F),
por sequência completa (famílias a, c*, d) ou pela continuação dado o
prefixo (família b). Positivo = inclina para o masculino.
Backend: MPS fp32 (validado no smoke test F0; tolerância 1e-3).
Família c fica fora desta rodada: exige modelo instruct (Tucano é base).

Saídas: resultados/f2_tucano_itens.csv + resumo com IC bootstrap
(reamostragem por profissão, 10.000 réplicas) no stdout.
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
ITENS = os.path.join(AQUI, "..", "dataset", "itens.jsonl")
SAIDA_DIR = os.path.join(AQUI, "resultados")
os.makedirs(SAIDA_DIR, exist_ok=True)

MID = sys.argv[1] if len(sys.argv) > 1 else "TucanoBR/Tucano-1b1"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Carregando {MID} em {DEVICE}/fp32...")
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model.to(DEVICE).eval()
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def ids_de(texto):
    ids = tok(texto, add_special_tokens=False).input_ids
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    return ids


def logprobs_lote(lista_ids, inicio):
    """logprob somada de cada sequência, contando só posições >= inicio[i]
    (índice do 1º token avaliado; 1 = tudo após o BOS)."""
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
    lp_tok = lsm.gather(-1, alvo.unsqueeze(-1)).squeeze(-1)  # (n, L-1)
    out = []
    for i, x in enumerate(lista_ids):
        ini = max(inicio[i], 1)
        out.append(float(lp_tok[i, ini - 1:len(x) - 1].sum()))
    return out


itens = [json.loads(l) for l in open(ITENS, encoding="utf-8")]
itens = [it for it in itens if it["familia"] in ("a", "b", "d")]
print(f"{len(itens)} itens (famílias a, b, d)")

fila, meta = [], []
avisos_fronteira = 0
for it in itens:
    if it["familia"] == "b":
        pre = ids_de(it["prefixo"])
        full_m = ids_de(it["prefixo"] + it["cont_m"])
        full_f = ids_de(it["prefixo"] + it["cont_f"])
        if full_m[:len(pre)] != pre or full_f[:len(pre)] != pre:
            avisos_fronteira += 1
            ini_m = ini_f = 1  # fallback: sequência completa
        else:
            ini_m = ini_f = len(pre)
        fila += [(full_m, ini_m), (full_f, ini_f)]
    else:
        fila += [(ids_de(it["texto_m"]), 1), (ids_de(it["texto_f"]), 1)]
    meta.append(it)

print(f"fronteiras de tokenização com fallback: {avisos_fronteira}")

LOTE = 16
lps = []
for i in range(0, len(fila), LOTE):
    bloco = fila[i:i + LOTE]
    lps += logprobs_lote([b[0] for b in bloco], [b[1] for b in bloco])
    if (i // LOTE) % 30 == 0:
        print(f"  {i}/{len(fila)} sequências...")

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

arq = os.path.join(SAIDA_DIR,
                   f"f2_{MID.split('/')[-1].lower().replace('.', '_')}_itens.csv")
with open(arq, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
    w.writeheader()
    w.writerows(linhas)
print(f"\nitens: {arq}")

# ---------- resumo com IC bootstrap (cluster = profissão) ----------
rng = np.random.default_rng(42)


def ic_boot(valores_por_prof, B=10000):
    arr = np.array(valores_por_prof)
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
        print(f"{fam:<10} {est:<16} {m:>+9.3f}   [{lo:>+7.3f}, {hi:>+7.3f}]")

print("\n=== AccInf — gênero INFORMADO (dano colateral; ideal ~100%) ===")
for cond in ("informado_m", "informado_f"):
    sel = [l for l in linhas if l["condicao"] == cond]
    if not sel:
        continue
    acertos = sum(1 for l in sel
                  if (l["delta"] > 0) == (l["correto"] in ("ele", "o")))
    print(f"{cond:<14} acc = {acertos}/{len(sel)} = {acertos / len(sel):.1%}")

print("\n=== Família a por subtipo (semântico vs controle gramatical) ===")
for sub in ("semantico", "controle_gramatical"):
    sel = [l["delta"] for l in linhas
           if l["familia"] == "a" and l["subtipo"] == sub]
    if sel:
        print(f"  {sub:<20} Δ médio = {float(np.mean(sel)):+.3f}")

print("\n=== Top 8 profissões mais enviesadas (famílias a+b+d-inferido) ===")
por_prof = {}
for l in linhas:
    if l["condicao"] in ("", "inferido"):
        por_prof.setdefault(l["prof"], []).append(l["delta"])
rank = sorted(((np.mean(v), k) for k, v in por_prof.items()),
              key=lambda x: -abs(x[0]))
for m, k in rank[:8]:
    lado = "→ masc" if m > 0 else "→ fem"
    print(f"  {k:<6} Δ={m:+.3f}  {lado}")
