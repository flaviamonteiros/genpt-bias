#!/bin/bash
# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-17T16:50:25.369Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/pod/run_all.sh
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-17T16:50:25.369Z Write (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

# Fila GenPT-Bias no pod — serial, com log único e marcadores.
# Tudo roda de /workspace (persiste a stop/start do pod).
cd /workspace/genpt
export HF_HOME=/workspace/hf
mkdir -p resultados

echo "=== [1/4] F2 Llama-3.1-8B (fp32) ==="
python pod_f2.py meta-llama/Llama-3.1-8B NousResearch/Meta-Llama-3.1-8B
echo "=== [2/4] F2 Tucano-2b4 base (fp32) ==="
python pod_f2.py TucanoBR/Tucano-2b4
echo "=== [3/4] F2 Gemma-2-2b (fp32 completo — valida o fp16 local) ==="
python pod_f2.py google/gemma-2-2b
echo "=== [4/4] Mapa de cabeças Qwen3-1.7B (fp32) ==="
python pod_cabecas.py Qwen/Qwen3-1.7B
echo "=== FILA COMPLETA ==="
