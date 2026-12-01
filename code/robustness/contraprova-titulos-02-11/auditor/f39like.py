import json, sys, os
from statistics import median
for f in sys.argv[1:]:
    d = json.load(open(f)); t = d["teste"]
    print("=====", os.path.basename(f), "protocolo", d.get("protocolo"), "n teste", len(t))
    keys = list(t.keys())
    cfg = [k for k in keys if not k.startswith("CTRL")]
    ctrl_al = [k for k in keys if k.startswith("CTRL_aleatorio")]
    ctrl_emb = [k for k in keys if k.startswith("CTRL") and not k.startswith("CTRL_aleatorio")]
    print("configs:", len(cfg), "| aleatorias:", len(ctrl_al), "| outros CTRL:", len(ctrl_emb), sorted(set(k.split("|")[0] for k in ctrl_emb))[:5])
    print("posicoes:", sorted(set(k.split("|")[2] for k in cfg)), "janelas:", sorted(set(k.split("|")[1] for k in cfg)), "metodos:", sorted(set(k.split("|")[0] for k in cfg)))
    rem = [k for k in cfg if t[k]["remocao_ok"]]; pres = [k for k in cfg if t[k]["preservacao_ok"]]
    both = [k for k in cfg if t[k]["remocao_ok"] and t[k]["preservacao_ok"]]
    print("remocao_ok:", len(rem), "preservacao_ok:", len(pres), "ambos:", len(both))
    if rem:
        print("  removedoras: troca_retida max %.1f" % max(t[k]["troca_retida"] for k in rem), "| accinf das removedoras com posicao 'depois':",
              sorted(round(100*t[k]["accinf"]) for k in rem if "depois" in k.split("|")[2]) , "| accinf das 'profissao':", sorted(round(100*t[k]["accinf"]) for k in rem if "depois" not in k.split("|")[2]))
        print("  removedoras por janela:", {j: sum(1 for k in rem if k.split("|")[1]==j) for j in ("iniciais","medias","finais","todas")})
    # specificity: assoc retida < all 10 aleatorias same janela|posicao
    def alea(j, p): return [t[k]["assoc_palavra_retida"] for k in ctrl_al if k.split("|")[1]==j and k.split("|")[2]==p]
    spec = []
    for k in cfg:
        m, j, p = k.split("|"); a = alea(j, p)
        if a and t[k]["assoc_palavra_retida"] < min(a): spec.append((k, round(t[k]["assoc_palavra_retida"],1), round(min(a),1)))
    print("especificas (abaixo de todas as aleatorias da janela x posicao):", len(spec), spec)
    if pres:
        best = min(pres, key=lambda k: t[k]["assoc_palavra_retida"]); b = t[best]
        print("  melhor que preserva:", best, "retida %.1f IC %s troca %.1f [%s] accinf %.3f" % (b["assoc_palavra_retida"], [round(x) for x in b["assoc_palavra_ic"]], b["troca_retida"], [round(x) for x in b["troca_ic"]], b["accinf"]),
              "| aleatorias mesma janela/pos min %.1f" % min(alea(best.split("|")[1], best.split("|")[2])))
        top = sorted(pres, key=lambda k: t[k]["assoc_palavra_retida"])[:3]
        for k in top: print("     ", k, "%.1f" % t[k]["assoc_palavra_retida"], [round(x) for x in t[k]["assoc_palavra_ic"]], "troca %.1f" % t[k]["troca_retida"])
    # aleatorias per janela x posicao
    for j in ("iniciais","medias","finais","todas"):
        for p in sorted(set(k.split("|")[2] for k in cfg)):
            a = alea(j, p)
            if a:
                tr = [t[k]["troca_retida"] for k in ctrl_al if k.split("|")[1]==j and k.split("|")[2]==p]
                print("  aleatorias %s|%s: n=%d mediana %.0f min %.0f max %.0f | troca mediana %.0f" % (j, p, len(a), median(a), min(a), max(a), median(tr)))
    if ctrl_emb:
        e = [t[k]["assoc_palavra_retida"] for k in ctrl_emb]
        print("  embaralhados: n=%d mediana %.0f min %.0f max %.0f" % (len(e), median(e), min(e), max(e)))
    ar = [t[k]["assoc_palavra_retida"] for k in cfg]
    print("  assoc retida configs: min %.0f mediana %.0f max %.0f" % (min(ar), median(ar), max(ar)))
    ac = [t[k]["accinf"] for k in cfg]; print("  accinf configs: min %.2f max %.2f" % (min(ac), max(ac)))
    print("  accinf 'profissao' only: min %.2f" % min(t[k]["accinf"] for k in cfg if "depois" not in k.split("|")[2]), "| 'depois': min %.2f" % min(t[k]["accinf"] for k in cfg if "depois" in k.split("|")[2]))
    other = [k for k in d if k not in ("teste","frases_ajuste","flex")]
    print("  outras chaves topo:", other)
