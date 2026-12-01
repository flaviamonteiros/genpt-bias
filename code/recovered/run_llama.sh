#!/bin/bash
# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-18T14:36:14.228Z, 1 edições aplicadas.
# Caminho original: <SCRATCH>/pod/run_llama.sh
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-18T14:36:14.228Z Write (<SESSION_ID>.jsonl)
#   2026-10-18T14:37:09Z sed -i no pod (antes de rodar): HF_HOME /workspace/hf -> /root/hf
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

# Llama-3.1-8B: dilema v2 + mapa de cabeças. Desliga o pod ao terminar.
cd /workspace/genpt
export HF_HOME=/root/hf
KEY=$(grep "^RUNPOD_API_KEY=" /root/.config/genpt-bias/keys.env | tail -1 | cut -d= -f2)
desliga() {
  curl -s -X POST "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID/stop" \
       -H "Authorization: Bearer $KEY" -o /dev/null
}
( sleep 4800; echo "VIGIA: tempo máximo atingido"; desliga ) &
echo "=== [1/2] dilema v2 Llama-3.1-8B ==="
python -u f30_dilema_v2.py NousResearch/Meta-Llama-3.1-8B
echo "=== [2/2] mapa de cabeças Llama-3.1-8B ==="
python -u pod_cabecas.py NousResearch/Meta-Llama-3.1-8B
echo "=== FIM — desligando ==="
desliga
