#!/bin/zsh
# f39 nos três modelos, em sequência (um modelo por vez na memória)
cd "$(dirname "$0")"
for m in google/gemma-3-1b-pt Qwen/Qwen3-1.7B TucanoBR/Tucano-1b1; do
  caffeinate -i ~/.venvs/genpt-bias/bin/python -u f39_apagamento_preregistrado.py $m 2>&1 | grep --line-buffered -v -e Warning -e "Loading weights" -e Redirects
done
echo FIM_F39
