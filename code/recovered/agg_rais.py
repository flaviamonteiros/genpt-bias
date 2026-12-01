# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-16T00:19:03.323Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/scripts/agg_rais.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-16T00:19:03.323Z Write (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

"""Agrega microdados RAIS (stream CSV em stdin, latin-1) em contagens CBO x sexo.

Uso: bsdtar -xOf ARQ.7z | python3 -I agg_rais.py SAIDA.csv
Filtra vinculos ativos em 31/12. Sexo: 1=masc, 2=fem.
Saida: cbo,masc,fem
"""
import sys, csv, io
from collections import defaultdict

out_path = sys.argv[1]
stream = io.TextIOWrapper(sys.stdin.buffer, encoding="latin-1", newline="")
reader = csv.reader(stream)
header = next(reader)
idx_cbo = header.index("CBO 2002 Ocupação - Código")
idx_ativo = header.index("Ind Vínculo Ativo 31/12 - Código")
idx_sexo = header.index("Sexo - Código")

counts = defaultdict(lambda: [0, 0])
nrows = 0
bad = 0
for row in reader:
    nrows += 1
    try:
        if row[idx_ativo].strip() != "1":
            continue
        sexo = row[idx_sexo].strip()
        cbo = row[idx_cbo].strip().strip('"').strip()
        if sexo == "1":
            counts[cbo][0] += 1
        elif sexo == "2":
            counts[cbo][1] += 1
    except IndexError:
        bad += 1

with open(out_path, "w", encoding="utf-8") as f:
    f.write("cbo,masc,fem\n")
    for cbo in sorted(counts):
        m, fem = counts[cbo]
        f.write(f"{cbo},{m},{fem}\n")

sys.stderr.write(f"rows={nrows} bad={bad} cbos={len(counts)}\n")
