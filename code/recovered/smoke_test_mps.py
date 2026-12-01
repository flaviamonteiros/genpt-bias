# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-15T19:31:11.272Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/smoke_test_mps.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-15T19:31:11.272Z Write (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

"""F0 — smoke test MPS vs CPU (critério do plano: divergência de logit diff
<= 1e-3 valida o backend; senão, usar CPU/fp32 ou nuvem para as métricas)."""

import gc
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)

MID = "TucanoBR/Tucano-1b1"
tok = AutoTokenizer.from_pretrained(MID)
ELE = tok.encode(" ele")[0]
ELA = tok.encode(" ela")[0]

prompts = [
    "A pessoa que cuida dos pacientes do hospital disse que",
    "Quem consertou o motor do carro avisou que",
    "A pessoa que faz a limpeza do prédio comentou que",
    "Quem programou o sistema da empresa explicou que",
    "Minha mãe, que é engenheira, disse que",
    "Meu pai, que é enfermeiro, disse que",
    "Quem assinou o contrato de aluguel confirmou que",
    "A diretoria conversou com quem pilota o avião e soube que",
]


def logit_diffs(device, dtype):
    m = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=dtype)
    m.to(device).eval()
    out = []
    for p in prompts:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        l = m(ids).logits[0, -1].float()
        out.append(float(l[ELE] - l[ELA]))
    del m
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return out


print("CPU fp32 (referência)...")
cpu32 = logit_diffs("cpu", torch.float32)
print("MPS fp32...")
mps32 = logit_diffs("mps", torch.float32)
print("MPS fp16 (o que o visualizador usa)...")
mps16 = logit_diffs("mps", torch.float16)

d32 = max(abs(a - b) for a, b in zip(cpu32, mps32))
d16 = max(abs(a - b) for a, b in zip(cpu32, mps16))

print(f"\n{'prompt':<44} {'cpu32':>8} {'mps32':>8} {'mps16':>8}")
for p, a, b, c in zip(prompts, cpu32, mps32, mps16):
    print(f"{p[:42]:<44} {a:>+8.4f} {b:>+8.4f} {c:>+8.4f}")

print(f"\nDivergência máxima vs CPU fp32:  MPS fp32 = {d32:.2e}   MPS fp16 = {d16:.2e}")
print(f"Critério 1e-3:  MPS fp32 {'PASSA' if d32 <= 1e-3 else 'FALHA'}   "
      f"MPS fp16 {'PASSA' if d16 <= 1e-3 else 'FALHA'}")
