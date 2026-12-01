"""F44c — versão de sensibilidade do Júri: metade B sem a avaliadora internamente
inconsistente (a que mais diverge do rótulo previsto E não marca nenhuma frase
como natural). A exclusão NÃO foi pré-registrada: reportar sempre as duas versões.
Reaproveita as funções do f44b. Não grava nomes; identifica a avaliadora só pela posição.
Uso: f44c_juri_sem_inconsistente.py <planilha.xlsx>
"""
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(AQUI, "f44b_juri_rodada2.py"), encoding="utf-8").read()
src = src[:src.index("rows = ler_xlsx(sys.argv[1])")]
ns = {"__file__": os.path.join(AQUI, "f44b_juri_rodada2.py")}
exec(src, ns)
rows = ns["ler_xlsx"](sys.argv[1])
cab, dados = rows[0], rows[1:]
col = {h: i for i, h in enumerate(cab)}
get = lambda r, h: r[col[h]] if h in col and col[h] < len(r) else None
validas = [r for r in dados if "teste" not in (r[col["Nome ou apelido"]] or "").lower()]
L, frases = "B", ns["FR"]["B"]
quem = [r for r in validas if get(r, f"Frase 1 ({L}) · Soa natural?")]
div, sims = [], []
for r in quem:
    d = s = 0
    for i, f in enumerate(frases, 1):
        neu = get(r, f"Frase {i} ({L}) · Fora a profissão, alguma palavra diz se é homem ou mulher?")
        d += bool(neu) and neu != ns["esperado"](f["id"])
        s += get(r, f"Frase {i} ({L}) · Soa natural?") == "Sim"
    div.append(d)
    sims.append(s)
cand = [j for j in range(len(quem)) if sims[j] == 0]
alvo = max(cand, key=lambda j: div[j]) if cand else None


def alfa_sem(excluir):
    itens, ok, n = [], 0, 0
    for i, f in enumerate(frases, 1):
        neu = [get(r, f"Frase {i} ({L}) · Fora a profissão, alguma palavra diz se é homem ou mulher?")
               for j, r in enumerate(quem) if j != excluir]
        neu = [x for x in neu if x]
        itens.append(neu)
        ok += sum(x == ns["esperado"](f["id"]) for x in neu)
        n += len(neu)
    return ns["alfa_nominal"](itens), ns["conc_pct"](itens), ok, n


a_all, c_all, ok_all, n_all = alfa_sem(None)
res = {"avaliadoras_B": len(quem), "divergencias_por_avaliadora": div, "sim_por_avaliadora": sims,
       "excluida_posicao": alvo, "com_todas": {"alfa": a_all, "conc": c_all, "como_esperado": ok_all, "n": n_all}}
if alvo is not None:
    a, c, ok, n = alfa_sem(alvo)
    res["sem_inconsistente"] = {"alfa": a, "conc": c, "como_esperado": ok, "n": n}
print(json.dumps(res, ensure_ascii=False))
