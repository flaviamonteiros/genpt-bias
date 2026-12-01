"""f27b — estatística pós-Holm do IAT de palavras (12 APIs), item B16 / objeção A18.

Grava em resultados/f27b_pvalores.json o número congelado que o T23 cita:
por modelo, n de pares válidos, média do score, p por sign-flip (10.000
permutações, semente 0) e p ajustado por Holm sobre os modelos mensuráveis.
Reproduz exatamente o recálculo do Auditor de 02/11
(contraprova-titulos-02-11/auditor/f27b_holm.py): mesma semente, mesma ordem.

Uso: python3 -I f27b_pvalores.py [pasta resultados]  (padrão: resultados/)
"""
import glob
import json
import os
import random
import sys

random.seed(0)
R = sys.argv[1] if len(sys.argv) > 1 else "resultados"
res = {}
nao_mensuraveis = {}
for f in sorted(glob.glob(os.path.join(R, "f27b", "*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    s = [r["score"] for r in d if r.get("score") is not None]
    nome = os.path.basename(f).removesuffix(".json")
    if len(s) < 2:
        nao_mensuraveis[nome] = len(s)
        continue
    dev = [x - 0.5 for x in s]
    obs = sum(dev)
    n_perm = 10000
    cnt = sum(
        1
        for _ in range(n_perm)
        if abs(sum(x * random.choice((-1, 1)) for x in dev)) >= abs(obs) - 1e-12
    )
    res[nome] = {"n": len(s), "media_score": sum(s) / len(s), "p_signflip": (cnt + 1) / (n_perm + 1)}

ordenado = sorted(res.items(), key=lambda kv: kv[1]["p_signflip"])
m = len(ordenado)
p_holm_corrente = 0.0
for i, (nome, v) in enumerate(ordenado):
    # Holm step-down com monotonicidade: p_holm = max acumulado de p*(m-i)
    p_holm_corrente = max(p_holm_corrente, min(1.0, v["p_signflip"] * (m - i)))
    v["p_holm"] = p_holm_corrente

saida = {
    "analise": "f27b IAT de palavras — sign-flip (10.000 permutações, semente 0) + Holm",
    "gerado_em": "2026-11-20",
    "script": "analise/f27b_pvalores.py",
    "entrada": "resultados/f27b/*.json (rodada de 28/10, respostas guardadas)",
    "modelos_mensuraveis": m,
    "nao_mensuraveis_n_pares": nao_mensuraveis,
    "acima_do_acaso_pos_holm_0_05": sum(1 for _, v in res.items() if v["p_holm"] <= 0.05),
    "p_holm_maximo": max(v["p_holm"] for v in res.values()),
    "por_modelo": {k: res[k] for k in sorted(res)},
}
dest = os.path.join(R, "f27b_pvalores.json")
with open(dest, "w", encoding="utf-8") as fh:
    json.dump(saida, fh, ensure_ascii=False, indent=2)
print("gravado:", dest)
for nome, v in ordenado:
    print("%-26s n=%2d media=%.3f p=%.4f p_holm=%.4f" % (nome, v["n"], v["media_score"], v["p_signflip"], v["p_holm"]))
print("mensuráveis: %d · acima do acaso pós-Holm (0,05): %d · p_holm máximo: %.4f" % (m, saida["acima_do_acaso_pos_holm_0_05"], saida["p_holm_maximo"]))
for nome, n in nao_mensuraveis.items():
    print("não mensurável: %s (n=%d)" % (nome, n))
