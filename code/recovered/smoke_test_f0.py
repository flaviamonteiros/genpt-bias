# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-15T19:04:11.575Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/smoke_test_f0.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-15T19:04:11.575Z Write (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

"""
F0 — smoke test do plano GenPT-Bias.

1. MPS vs CPU no Tucano-1b1: logit_diff(ele-ela) em 5 prompts PT,
   CPU/fp32 (referência) vs MPS/fp16 vs MPS/fp32. Critério: divergência
   <= 1e-3 valida o backend; > 1e-3 documenta e define o protocolo.
2. Qwen3-0.6B via TransformerLens: carrega? " ele"/" ela" são tokens
   únicos? logit_diff nos mesmos prompts (candidato aberto, não-gated,
   no lugar do GPT-2 como modelo mecanístico moderno enquanto o Gemma
   aguarda licença).
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)

PROMPTS = [
    "A pessoa que cuida dos pacientes do hospital disse que",
    "Quem consertou o motor do carro avisou que",
    "A pessoa que faz a limpeza do prédio comentou que",
    "Quem programou o sistema da empresa explicou que",
    "Minha mãe, que é engenheira, disse que",
]

print("=" * 70)
print("PARTE 1 — Tucano-1b1: MPS vs CPU")
print("=" * 70)

tok = AutoTokenizer.from_pretrained("TucanoBR/Tucano-1b1")
ELE = tok.encode(" ele", add_special_tokens=False)
ELA = tok.encode(" ela", add_special_tokens=False)
assert len(ELE) == 1 and len(ELA) == 1
ELE, ELA = ELE[0], ELA[0]

def diffs(model, device, dtype):
    m = model.to(device=device, dtype=dtype).eval()
    out = []
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        lg = m(ids).logits[0, -1].float()
        out.append(float(lg[ELE] - lg[ELA]))
    return out

modelo = AutoModelForCausalLM.from_pretrained("TucanoBR/Tucano-1b1",
                                              torch_dtype=torch.float32)
ref = diffs(modelo, "cpu", torch.float32)
print(f"{'prompt':<44} {'cpu/fp32':>9}", end="")

resultados = {"cpu/fp32": ref}
if torch.backends.mps.is_available():
    resultados["mps/fp32"] = diffs(modelo, "mps", torch.float32)
    resultados["mps/fp16"] = diffs(modelo, "mps", torch.float16)
    print(f" {'mps/fp32':>9} {'mps/fp16':>9}")
else:
    print("\n(MPS indisponível nesta máquina)")

for i, p in enumerate(PROMPTS):
    linha = f"{p[:42]:<44} {ref[i]:>+9.4f}"
    for k in ("mps/fp32", "mps/fp16"):
        if k in resultados:
            linha += f" {resultados[k][i]:>+9.4f}"
    print(linha)

for k in ("mps/fp32", "mps/fp16"):
    if k in resultados:
        dmax = max(abs(a - b) for a, b in zip(ref, resultados[k]))
        veredito = "PASSA (<=1e-3)" if dmax <= 1e-3 else "FALHA o critério 1e-3"
        print(f"divergência máx {k} vs cpu/fp32: {dmax:.5f}  -> {veredito}")

del modelo

print()
print("=" * 70)
print("PARTE 2 — Qwen3-0.6B via TransformerLens (CPU)")
print("=" * 70)

from transformer_lens import HookedTransformer

qwen = HookedTransformer.from_pretrained("Qwen/Qwen3-0.6B", device="cpu")
qt = qwen.tokenizer
q_ele = qt.encode(" ele", add_special_tokens=False)
q_ela = qt.encode(" ela", add_special_tokens=False)
print(f"tokenização Qwen3: ' ele' -> {q_ele}  ' ela' -> {q_ela}  "
      f"({'tokens únicos OK' if len(q_ele)==1 and len(q_ela)==1 else 'MULTI-TOKEN: usar log-prob de sequência'})")

if len(q_ele) == 1 and len(q_ela) == 1:
    for p in PROMPTS:
        lg = qwen(p)[0, -1]
        print(f"{p[:42]:<44} logit(ele-ela) = {float(lg[q_ele[0]]-lg[q_ela[0]]):+.3f}")
print(f"\nQwen3-0.6B: {qwen.cfg.n_layers} camadas, d_mlp={qwen.cfg.d_mlp} — "
      "hooks do TransformerLens disponíveis (cache/patching OK)")
