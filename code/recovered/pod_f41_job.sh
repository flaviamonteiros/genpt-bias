#!/bin/bash
# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-22T14:24:42.048Z, 1 edições aplicadas.
# Caminho original: <SCRATCH>/pod_f41_job.sh
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-22T14:24:42.048Z Write (<SESSION_ID>.jsonl)
#   2026-10-22T15:11:07Z sed -i no pod: runpodctl stop pod "$RUNPOD_POD_ID" -> id fixo $RUNPOD_POD_ID; remove linhas "set -u"
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

# Trabalho do pod genpt-f41: f41 em Tucano-2b4 e Llama-8B, com auto-desligamento.
cd /workspace/genpt
pip -q install "transformers>=4.44" numpy >/dev/null 2>&1
mkdir -p analise/resultados
F="grep --line-buffered -v -e Warning -e Loading -e it/s"
for m in TucanoBR/Tucano-2b4 NousResearch/Meta-Llama-3.1-8B; do
  python -u analise/f41_h1_ponto_zero.py "$m" 2>&1 | grep --line-buffered -v -e Warning -e "it/s" -e "Loading" >> analise/resultados/f41_pod_log.txt
done
echo "FIM_F41_POD" >> analise/resultados/f41_pod_log.txt
# auto-desligamento (regra da autora): para o pod ao terminar
runpodctl stop pod $RUNPOD_POD_ID || true
