#!/bin/zsh
# Fila local de 26/10 (com a autora na máquina): o que o pod não fez.
# 1) f39 Tucano-1b1 (no pod falhou: transformers 4.51 corta " ele" em 2 tokens; no Mac, 1);
# 2) f43 nos 3 modelos (no pod não rodou: o arquivo não tinha sido enviado).
# Guarda de disco: com menos de 2 GB livres, PARA (não apaga nada) e avisa no log.
cd "$(dirname "$0")"
F="grep --line-buffered -v -e Warning -e Loading -e Redirects"
LOG=resultados/fila_local_2026-10-26_log.txt
disco_ok() {
  local livre=$(df -g / | tail -1 | awk '{print $4}')
  if (( livre < 2 )); then echo "PARADO_DISCO: só ${livre} GB livres $(date)" >> $LOG; return 1; fi
}
rodar() {  # script modelo log
  disco_ok || exit 1
  echo "== início $1 $2 $(date +%H:%M)" >> $LOG
  ~/.venvs/genpt-bias/bin/python -u $1 $2 2>&1 | eval $F >> $3
  echo "-- fim $1 $2 (código ${pipestatus[1]}) $(date +%H:%M)" >> $LOG
}
rodar f39_apagamento_preregistrado.py TucanoBR/Tucano-1b1 resultados/f39_log.txt
for m in google/gemma-3-1b-pt Qwen/Qwen3-1.7B TucanoBR/Tucano-1b1; do
  rodar f43_neuronios_ativacao_alta.py $m resultados/f43_log.txt
done
echo "FIM_FILA_LOCAL $(date)" >> $LOG
