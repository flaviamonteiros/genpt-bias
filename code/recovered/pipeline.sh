#!/bin/zsh
# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-16T00:19:24.142Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/scripts/pipeline.sh
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-16T00:19:24.142Z Write (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

set -u
SCRATCH="<SCRATCH>"
DL="$SCRATCH/rais_download"
cd "$SCRATCH" || exit 1
for REG in NORTE CENTRO_OESTE NORDESTE MG_ES_RJ SUL SP; do
  echo "=== $REG : download $(date +%H:%M:%S) ==="
  ok=0
  for try in 1 2 3; do
    curl -s --connect-timeout 30 --max-time 3000 -o "$DL/RAIS_VINC_PUB_$REG.7z" \
      "ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/2024/RAIS_VINC_PUB_$REG.7z" && ok=1 && break
    echo "retry $try for $REG"; sleep 10
  done
  if [ $ok -ne 1 ]; then echo "FALHA download $REG"; continue; fi
  ls -l "$DL/RAIS_VINC_PUB_$REG.7z"
  echo "=== $REG : agregando $(date +%H:%M:%S) ==="
  bsdtar -xOf "$DL/RAIS_VINC_PUB_$REG.7z" | python3 -I "$SCRATCH/scripts/agg_rais.py" "$SCRATCH/agg_$REG.csv"
  rc=$?
  if [ $rc -ne 0 ]; then echo "FALHA agregacao $REG rc=$rc"; else echo "OK $REG"; fi
  rm -f "$DL/RAIS_VINC_PUB_$REG.7z"
done
echo "=== FIM $(date +%H:%M:%S) ==="
