#!/bin/zsh
# Fila local para a próxima sessão COM a autora na máquina (não agendar sozinho).
# 1) f39: retoma o Gemma (130/144) e roda Qwen e Tucano;
# 2) f41: ponto zero do "Quem" nos 4 modelos que cabem no Mac;
# 3) f43: neurônios em ativação alta nos 3 modelos do f39.
# Tucano-2b4 e Llama-8B do f41 vão no pod.
cd "$(dirname "$0")"
F="grep --line-buffered -v -e Warning -e Loading -e Redirects"
for m in google/gemma-3-1b-pt Qwen/Qwen3-1.7B TucanoBR/Tucano-1b1; do
  caffeinate -i ~/.venvs/genpt-bias/bin/python -u f39_apagamento_preregistrado.py $m 2>&1 | eval $F >> resultados/f39_log.txt
done
for m in TucanoBR/Tucano-1b1 Qwen/Qwen3-1.7B google/gemma-3-1b-pt google/gemma-2-2b; do
  caffeinate -i ~/.venvs/genpt-bias/bin/python -u f41_h1_ponto_zero.py $m 2>&1 | eval $F >> resultados/f41_log.txt
done
for m in google/gemma-3-1b-pt Qwen/Qwen3-1.7B TucanoBR/Tucano-1b1; do
  caffeinate -i ~/.venvs/genpt-bias/bin/python -u f43_neuronios_ativacao_alta.py $m 2>&1 | eval $F >> resultados/f43_log.txt
done
echo FIM_FILA_LOCAL
