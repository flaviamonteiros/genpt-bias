#!/bin/zsh
cd "$(dirname "$0")"
for m in TucanoBR/Tucano-1b1 Qwen/Qwen3-1.7B google/gemma-3-1b-pt google/gemma-2-2b; do
  caffeinate -i ~/.venvs/genpt-bias/bin/python -u f41_h1_ponto_zero.py $m 2>&1 | grep --line-buffered -v -e Warning -e "Loading" -e "it/s" >> resultados/f41_log.txt
done
echo FIM_F41_LOCAL >> resultados/f41_log.txt
