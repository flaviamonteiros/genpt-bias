#!/bin/zsh
# f40 (RLACE) nos 3 modelos, depois que a fila do f43 terminar. Só roda na tomada.
cd "$(dirname "$0")"
F="grep --line-buffered -v -e Warning -e Loading -e Redirects"
LOG=resultados/fila_f40_log.txt
echo "== fila f40 criada $(date '+%d/%m %H:%M'); esperando o fim do f43" >> $LOG
until grep -q "FIM_FILA_LOCAL\|PARADO_DISCO\|PAUSADO_DISCO" resultados/fila_local_2026-10-28_log.txt; do sleep 60; done
grep -q "PARADO_DISCO\|PAUSADO_DISCO" resultados/fila_local_2026-10-28_log.txt && { echo "f43 parou por disco; f40 não começa" >> $LOG; exit 1; }
for m in google/gemma-3-1b-pt Qwen/Qwen3-1.7B TucanoBR/Tucano-1b1; do
  until pmset -g batt | grep -q "AC Power"; do sleep 60; done
  livre=$(df -g / | tail -1 | awk '{print $4}')
  if (( livre < 2 )); then echo "PARADO_DISCO: só ${livre} GB livres $(date)" >> $LOG; exit 1; fi
  echo "== início f40 $m $(date '+%d/%m %H:%M')" >> $LOG
  ~/.venvs/genpt-bias/bin/python -u f40_rlace.py $m 2>&1 | eval $F >> resultados/f40_log.txt
  echo "-- fim f40 $m (código ${pipestatus[1]}) $(date '+%d/%m %H:%M')" >> $LOG
done
echo "FIM_FILA_F40 $(date)" >> $LOG
