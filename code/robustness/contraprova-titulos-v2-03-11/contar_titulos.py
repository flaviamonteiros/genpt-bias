"""Conta os títulos da lista por destino, lendo a última coluna de cada linha | T..|.
Uso: python3 -I contar_titulos.py <titulos-de-figura.md>"""
import re, sys
s = open(sys.argv[1], encoding="utf-8").read()
cats = {"figura": [], "tabela descritiva": [], "texto": [], "apêndice": [], "outro": []}
for l in s.splitlines():
    m = re.match(r"^\| (T\d+[a-z]?) \|", l)
    if not m:
        continue
    dest = [c.strip() for c in l.strip().strip("|").split("|")][-1]
    if dest.startswith("Figura"): cats["figura"].append(m.group(1))
    elif dest.startswith(("Tabela na seção", "Mesma tabela")): cats["tabela descritiva"].append(m.group(1))
    elif dest.startswith("Texto") or m.group(1) == "T23": cats["texto"].append(m.group(1))
    elif dest.startswith(("Apêndice", "Tabela (apêndice)")): cats["apêndice"].append(m.group(1))
    else: cats["outro"].append((m.group(1), dest))
tot = 0
for k, v in cats.items():
    print(f"{k}: {len(v)} {v}"); tot += len(v)
print("total de títulos ativos:", tot)
print("retiradas e reformulações (R..):", len(re.findall(r"^\| R\d+[a-z]? \|", s, flags=re.M)), "| suspensas (S..):", len(re.findall(r"^\| S\d+ \|", s, flags=re.M)))
