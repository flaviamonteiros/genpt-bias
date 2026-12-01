import json, sys
d = json.load(open(sys.argv[1]))
for m, v in d["metades"].items():
    fr = v["frases"]
    print("metade", m, "avaliadoras", v["avaliadoras"], "n frases", len(fr), "chaves de frase:", list(fr[0].keys()))
    tot = sum(f["avaliacoes"] for f in fr); sim = sum(f["sim"] for f in fr)
    neu = sum(f.get("neutralidade_como_esperado", 0) for f in fr)
    print("  avaliacoes total", tot, "sim", sim, "%.1f%%" % (100*sim/tot), "neutralidade_esperada", neu, "%.1f%%" % (100*neu/tot))
    print("  alfa_neut %.3f alfa_nat %.3f" % (v["alfa_neutralidade"], v["alfa_naturalidade"]))
    for f in fr:
        print("   ", f["id"], "sim", f["sim"], "/", f["avaliacoes"], "| esperado:", f["esperado"], "| neut_ok:", f.get("neutralidade_como_esperado"), {k: f[k] for k in f if k not in ("n","id","frase","avaliacoes","sim","mais_ou_menos","nao","esperado","neutralidade_como_esperado")})
