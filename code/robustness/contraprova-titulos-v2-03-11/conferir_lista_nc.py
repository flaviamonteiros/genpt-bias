"""Confere se cada número decimal (com vírgula) da lista de títulos aparece em numeros-congelados.md.
Uso: python3 -I conferir_lista_nc.py <titulos-de-figura.md> <numeros-congelados.md>"""
import re, sys
lista = open(sys.argv[1], encoding="utf-8").read()
nc = open(sys.argv[2], encoding="utf-8").read()
norm = lambda t: t.replace("−", "-").replace("+", "")
ncn = norm(nc)
corpo = lista.split("## A. O instrumento", 1)[1]
falta = {}
for linha in corpo.splitlines():
    m = re.match(r"^\| ((?:T|R|S)\d+[a-z]?) \|", linha)
    if not m:
        continue
    for num in re.findall(r"[−+-]?\d+,\d+", linha):
        n = norm(num)
        if n not in ncn and n.lstrip("-") not in ncn:
            falta.setdefault(m.group(1), []).append(num)
for k, v in falta.items():
    print(k, sorted(set(v)))
print("linhas com número decimal ausente de NC:", len(falta))
