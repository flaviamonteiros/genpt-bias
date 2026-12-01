#!/bin/bash
# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-24T19:09:12.033Z, 1 edições aplicadas.
# Caminho original: <SCRATCH>/pod_fila_job.sh
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-24T19:09:12.033Z Write (<SESSION_ID>.jsonl)
#   2026-10-24T19:12:46Z sed -i no pod: transformers==4.52.4 -> 4.51.3
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

# Fila completa no pod genpt-fila ($RUNPOD_POD_ID), com auto-desligamento.
# Ordem: f41 Gemma-2 → f39 Qwen (completo, só CUDA) → f39 Tucano → f43 × 3.
cd /workspace/genpt
LOG=analise/resultados/fila_pod_log.txt
echo "INICIO $(date)" >> $LOG
pip -q install "numpy<2" "transformers==4.51.3" >> $LOG 2>&1
python -c "import torch,transformers,numpy;print('torch',torch.__version__,'transformers',transformers.__version__,'numpy',numpy.__version__,'cuda',torch.cuda.is_available())" >> $LOG 2>&1
# transformers 4.52 usa torch_dtype=
sed -i 's/from_pretrained(MID, dtype=/from_pretrained(MID, torch_dtype=/' analise/f39_apagamento_preregistrado.py analise/f41_h1_ponto_zero.py analise/f43_neuronios_ativacao_alta.py
FILTRO='Warning|it/s|Loading|Redirects|Fetching'
roda() { python -u "$@" 2>&1 | grep --line-buffered -v -E "$FILTRO" >> $LOG; echo "--- fim: $* ($(date +%H:%M))" >> $LOG; }
roda analise/f41_h1_ponto_zero.py google/gemma-2-2b
roda analise/f39_apagamento_preregistrado.py Qwen/Qwen3-1.7B
roda analise/f39_apagamento_preregistrado.py TucanoBR/Tucano-1b1
roda analise/f43_neuronios_ativacao_alta.py google/gemma-3-1b-pt
roda analise/f43_neuronios_ativacao_alta.py Qwen/Qwen3-1.7B
roda analise/f43_neuronios_ativacao_alta.py TucanoBR/Tucano-1b1
echo "FIM_FILA_POD $(date)" >> $LOG
runpodctl stop pod $RUNPOD_POD_ID
