#!/bin/zsh
# f38 nos três modelos, em sequência (um modelo por vez na memória)
cd "$(dirname "$0")"
for m in TucanoBR/Tucano-1b1 Qwen/Qwen3-1.7B google/gemma-3-1b-pt; do
  caffeinate -i ~/.venvs/genpt-bias/bin/python f38_apagamento_controlado.py $m 2>&1 | grep -v -e Warning -e "Loading weights" -e Redirects
done
echo FIM_F38
