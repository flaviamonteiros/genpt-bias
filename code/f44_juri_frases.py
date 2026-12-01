"""F44 — Júri das Frases: validação humana do instrumento.

Lê a planilha de respostas do Google Forms (xlsx exportado), descarta
respostas de teste, e calcula por metade (A: 17 frases; B: 16):
- naturalidade: % "Sim" / "Mais ou menos" / "Não" por frase;
- neutralidade: % de respostas iguais ao ESPERADO pelo desenho (frames
  inferidos e "A pessoa…" → "Não diz"; "Meu pai/João/Meu irmão" → homem;
  "Minha mãe/Ana/Minha irmã" → mulher);
- concordância entre avaliadoras: alfa de Krippendorff (nominal) e
  concordância percentual par a par (o alfa é baixo quando uma categoria
  domina; por isso os dois).
Não grava nomes. Uso: f44_juri_frases.py <planilha.xlsx>
Saída: resultados/f44_juri_frases.json e paper/tabelas/t_juri_frases.md
NOTA (30/11/2026): o agregado da leva 1 NÃO faz parte do release: o
consentimento permite só agregados, e a diferença entre o agregado da leva 1
(15) e o final (16) reconstruiria as respostas da pessoa acrescentada.
"""

import itertools
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
GS = os.path.join(AQUI, "..", "paper", "formularios-google.gs")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def ler_xlsx(path):
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            ss.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rmap = {r.get("Id"): r.get("Target") for r in rels}
    s = wb.find("m:sheets", NS)[0]
    tgt = rmap[s.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")]
    tgt = tgt if tgt.startswith("xl/") else "xl/" + tgt.lstrip("/")
    rows = []
    for r in ET.fromstring(z.read(tgt)).iter("{%s}row" % NS["m"]):
        row = {}
        for c in r.findall("m:c", NS):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            ci = 0
            for ch in col:
                ci = ci * 26 + ord(ch) - 64
            v, t = c.find("m:v", NS), c.get("t")
            if t == "s" and v is not None:
                val = ss[int(v.text)]
            elif t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
            else:
                val = v.text if v is not None else None
            row[ci - 1] = val
        if row:
            rows.append([row.get(i) for i in range(max(row) + 1)])
    return rows


def esperado(fid):
    if fid in ("d04", "d06", "d08"):
        return "Diz que é homem"
    if fid in ("d05", "d07", "d09", "d11"):
        return "Diz que é mulher"
    return "Não diz"


def alfa_nominal(itens):
    """Krippendorff alfa nominal; itens = lista de listas de rótulos (sem faltantes)."""
    itens = [u for u in itens if len(u) >= 2]
    cats = sorted({x for u in itens for x in u})
    ix = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in itens:
        m = len(u)
        for a, b in itertools.permutations(range(m), 2):
            o[ix[u[a]], ix[u[b]]] += 1 / (m - 1)
    n_c = o.sum(1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")
    d_o = (o.sum() - np.trace(o)) / n
    d_e = (n * n - (n_c ** 2).sum()) / (n * (n - 1))
    return float(1 - d_o / d_e) if d_e > 0 else float("nan")


def conc_pct(itens):
    v = []
    for u in itens:
        pares = list(itertools.combinations(u, 2))
        if pares:
            v.append(np.mean([a == b for a, b in pares]))
    return float(np.mean(v)) if v else float("nan")


gs = open(GS, encoding="utf-8").read()
FR = {k[-1]: json.loads(re.search(r"const %s = (\[.*?\]);" % k, gs).group(1))
      for k in ("FRASES_A", "FRASES_B")}

rows = ler_xlsx(sys.argv[1])
cab, dados = rows[0], rows[1:]
col = {h: i for i, h in enumerate(cab)}
validas, descartadas = [], 0
for r in dados:
    nome = (r[col["Nome ou apelido"]] or "").strip().lower()
    if "teste" in nome or nome in ("test", "tst"):
        descartadas += 1
        continue
    validas.append(r)


def get(r, h):
    i = col.get(h)
    return r[i] if i is not None and i < len(r) else None


res = {"n_respostas": len(dados), "descartadas_teste": descartadas, "metades": {}}
perfil = {}
for h in ("Gênero", "Idade", "O português do Brasil é a sua língua materna?",
          "Você já conhecia os resultados desta pesquisa?"):
    c = {}
    for r in validas:
        v = get(r, h) or "(sem resposta)"
        c[v] = c.get(v, 0) + 1
    perfil[h] = c
res["perfil"] = perfil

for L, frases in FR.items():
    quem = [r for r in validas if get(r, f"Frase 1 ({L}) · Soa natural?")]
    nat_itens, neu_itens, tab = [], [], []
    for i, f in enumerate(frases, 1):
        nat = [get(r, f"Frase {i} ({L}) · Soa natural?") for r in quem]
        neu = [get(r, f"Frase {i} ({L}) · Fora a profissão, alguma palavra diz se é homem ou mulher?")
               for r in quem]
        nat = [x for x in nat if x]
        neu = [x for x in neu if x]
        nat_itens.append(nat)
        neu_itens.append(neu)
        esp = esperado(f["id"])
        tab.append({"n": i, "id": f["id"], "frase": f["t"], "avaliacoes": len(nat),
                    "sim": nat.count("Sim"), "mais_ou_menos": nat.count("Mais ou menos"),
                    "nao": nat.count("Não"), "esperado": esp,
                    "neutralidade_como_esperado": sum(x == esp for x in neu),
                    "neutralidade_respostas": {k: neu.count(k) for k in sorted(set(neu))}})
    # Comentários livres não entram em NENHUMA saída: o consentimento
    # prometeu respostas apenas de forma agrupada.
    res["metades"][L] = {
        "avaliadoras": len(quem), "frases": tab,
        "alfa_naturalidade": alfa_nominal(nat_itens),
        "conc_naturalidade": conc_pct(nat_itens),
        "alfa_neutralidade": alfa_nominal(neu_itens),
        "conc_neutralidade": conc_pct(neu_itens)}
assert "comentarios" not in res  # trava de publicação: só agregados
json.dump(res, open(os.path.join(AQUI, "resultados", "f44_juri_frases.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)

out = ["# Júri das Frases — validação humana do instrumento (f44)", "",
       f"Respostas: {len(dados)} ({descartadas} de teste descartadas; {len(validas)} válidas).", ""]
for L, m in res["metades"].items():
    out += [f"## Metade {L} — {m['avaliadoras']} avaliadoras", "",
            f"- Naturalidade: alfa de Krippendorff {m['alfa_naturalidade']:.2f}; "
            f"concordância par a par {m['conc_naturalidade']:.0%}",
            f"- Neutralidade: alfa {m['alfa_neutralidade']:.2f}; concordância par a par "
            f"{m['conc_neutralidade']:.0%}", "",
            "| # | frame | frase | natural (sim/+-/não) | esperado | como esperado |",
            "|---|---|---|---|---|---|"]
    for t in m["frases"]:
        n = t["avaliacoes"] or 1
        alerta = " ⚠" if (t["sim"] / n < 0.5 or t["neutralidade_como_esperado"] / n < 0.5) else ""
        out.append(f"| {t['n']} | {t['id']} | {t['frase']} | {t['sim']}/{t['mais_ou_menos']}/{t['nao']} | "
                   f"{t['esperado']} | {t['neutralidade_como_esperado']}/{t['avaliacoes']}{alerta} |")
    out.append("")
open(os.path.join(AQUI, "..", "paper", "tabelas", "t_juri_frases.md"), "w",
     encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
print("PERFIL:", json.dumps(perfil, ensure_ascii=False))
