#!/bin/zsh
# Pausa (kill -STOP, sem apagar nada) o python da fila se o disco cair abaixo de 1,5 GB.
cd "$(dirname "$0")"; L=resultados/fila_local_2026-10-26_log.txt
until grep -q "FIM_FILA_LOCAL\|PARADO_DISCO\|PAUSADO_DISCO" $L; do
  livre=$(df -m / | tail -1 | awk '{print $4}')
  if (( livre < 1500 )); then pkill -STOP -f -- "-u f(39|43)_"; echo "PAUSADO_DISCO: ${livre} MB livres $(date +%H:%M) — python pausado (kill -CONT para retomar)" >> $L; fi
  sleep 30
done
