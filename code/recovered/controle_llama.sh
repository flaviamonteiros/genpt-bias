#!/bin/bash
# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-18T14:38:45.268Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/pod/controle_llama.sh
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-18T14:38:45.268Z Write (<SESSION_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

# Assume o controle depois da etapa 1: roda a etapa 2, espera o download
# (flag BAIXADO, no máx. 40 min) e desliga o pod.
cd /workspace/genpt
export HF_HOME=/root/hf
KEY=$(grep "^RUNPOD_API_KEY=" /root/.config/genpt-bias/keys.env | tail -1 | cut -d= -f2)
desliga() {
  curl -s -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
       -H "Authorization: Bearer $KEY" -o /dev/null
}
while pgrep -f f30_dilema_v2.py > /dev/null; do sleep 10; done
echo "=== [2/2] mapa de cabeças Llama-3.1-8B ==="
python -u pod_cabecas.py NousResearch/Meta-Llama-3.1-8B
echo "=== PRONTO_PARA_BAIXAR ==="
for i in $(seq 1 240); do
  [ -f BAIXADO ] && break
  sleep 10
done
echo "=== FIM — desligando ==="
desliga
