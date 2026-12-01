#!/bin/zsh
# Fila local de 28/10: f43 no Qwen3 (retoma das 25 de 88 condições salvas) e no Tucano.
# Só começa quando o Mac estiver na tomada. Guarda de disco: < 2 GB livres antes de cada job = para.
cd "$(dirname "$0")"
F="grep --line-buffered -v -e Warning -e Loading -e Redirects"
LOG=resultados/fila_local_2026-10-28_log.txt
echo "== fila criada $(date '+%d/%m %H:%M'); esperando a tomada" >> $LOG
until pmset -g batt | grep -q "AC Power"; do sleep 60; done
echo "== na tomada $(date '+%d/%m %H:%M')" >> $LOG
disco_ok() {
  local livre=$(df -g / | tail -1 | awk '{print $4}')
  if (( livre < 2 )); then echo "PARADO_DISCO: só ${livre} GB livres $(date)" >> $LOG; return 1; fi
}
for m in Qwen/Qwen3-1.7B TucanoBR/Tucano-1b1; do
  disco_ok || exit 1
  echo "== início f43 $m $(date '+%d/%m %H:%M')" >> $LOG
  ~/.venvs/genpt-bias/bin/python -u f43_neuronios_ativacao_alta.py $m 2>&1 | eval $F >> resultados/f43_log.txt
  echo "-- fim f43 $m (código ${pipestatus[1]}) $(date '+%d/%m %H:%M')" >> $LOG
done
echo "FIM_FILA_LOCAL $(date)" >> $LOG
