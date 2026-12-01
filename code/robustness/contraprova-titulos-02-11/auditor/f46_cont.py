import json, sys
d = json.load(open(sys.argv[1]))
for bloco in ("a_d_excedente", "b", "b_comum"):
    rows = d[bloco]
    sig = [r for r in rows if r["sig"]]
    pm = [r for r in sig if r["efeito"] > 0]
    pf = [r for r in sig if r["efeito"] < 0]
    print(bloco, "n=", len(rows), "sig=", len(sig), "pro-masc=", len(pm), "pro-fem=", len(pf))
    for r in sig:
        print("   ", r["modelo"], r["estrato"], round(r["efeito"],3), "p_holm=%.4f" % r["p_holm"])
    print("  nao sig mas p<0.05:", [(r["modelo"], r["estrato"], round(r["efeito"],3), round(r["p"],4)) for r in rows if not r["sig"] and r["p"] < 0.05])
print([k for k in d if k not in ("protocolo","a_d_excedente","b","b_comum")])
for k in d:
    if k not in ("protocolo","a_d_excedente","b","b_comum"):
        print(k, json.dumps(d[k], ensure_ascii=False)[:800])
