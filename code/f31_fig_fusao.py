"""F31 — Fig 5: a fusão estereótipo × significado (f30, todas as janelas).

Cada ponto = um corte (vzero) numa janela de um modelo: x = % do
significado da profissão que sobra; y = % do estereótipo que sobra.
Pontos sobre a diagonal = os dois caem juntos (fusão). Os pontos do corte
fino (erasure) se acumulam em (100, 100): não tira nada.
Paleta: slots categóricos 1–4 da paleta de referência validada.
"""

import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
FIG = os.path.join(AQUI, "..", "paper", "figuras")
CORES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARC = ["o", "s", "^", "D"]
ROT = {"tucano-1b1": "Tucano-1b1", "gemma-3-1b-pt": "Gemma-3-1B",
       "qwen3-1_7b": "Qwen3-1.7B", "meta-llama-3_1-8b": "Llama-3.1-8B"}
JAN = {"iniciais": "ini", "medias": "méd", "finais": "fin", "todas": "todas"}

plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e8e4db", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.bbox": "tight",
                     "savefig.dpi": 300})

arqs = sorted(glob.glob(os.path.join(RES, "f30_*.json")) +
              glob.glob(os.path.join(RES, "llama8b", "f30_*.json")))
fig, ax = plt.subplots(figsize=(5.8, 5.2))
ax.plot([-10, 118], [-10, 118], color="#bbb3a4", lw=1, ls="--", zorder=1)
ax.text(104, 110, "estereótipo e significado\ncaem juntos", fontsize=7.5,
        color="#847b6e", ha="right")
todos = []
for i, arq in enumerate(arqs):
    d = json.load(open(arq, encoding="utf-8"))
    slug = os.path.basename(arq)[4:-5]
    xs, ys, xf, yf = [], [], [], []
    for jn, r in d["janelas"].items():
        v = r["vzero"]
        x, y = v["sem_margem_retida_pct"], v["gap_retido_pct"]
        xs.append(x)
        ys.append(y)
        todos.append((x, y))
        ax.annotate(JAN.get(jn, jn), (x, y), textcoords="offset points",
                    xytext=(5, -3), fontsize=6.5, color="#5d564c")
        e = r["erasure"]
        xf.append(e["sem_margem_retida_pct"])
        yf.append(e["gap_retido_pct"])
    ax.scatter(xs, ys, s=46, color=CORES[i % 4], marker=MARC[i % 4],
               edgecolors="white", linewidths=1.2, zorder=3,
               label=ROT.get(slug, slug))
    ax.scatter(xf, yf, s=46, facecolors="none", edgecolors=CORES[i % 4],
               marker=MARC[i % 4], linewidths=1.3, zorder=3)
LEA = {"tucano-1b1": "f37_tucano-1b1.json", "gemma-3-1b-pt": "f37_gemma-3-1b-pt.json",
       "qwen3-1_7b": "f37_qwen3-1_7b.json"}
for i, arq in enumerate(arqs):
    slug = os.path.basename(arq)[4:-5]
    if slug not in LEA:
        continue
    d = json.load(open(os.path.join(RES, LEA[slug]), encoding="utf-8"))
    xl = [j["significado_retido_pct"] for k, j in d["janelas"].items() if not k.startswith("f7_")]
    yl = [j["gap_retido_pct"] for k, j in d["janelas"].items() if not k.startswith("f7_")]
    ax.scatter(xl, yl, s=70, color=CORES[i % 4], marker=MARC[i % 4], alpha=0.35,
               edgecolors="#211c16", linewidths=1.4, zorder=4)
ax.scatter([], [], s=70, color="#847b6e", alpha=0.35, edgecolors="#211c16",
           linewidths=1.4, label="direção aprendida (LEACE)")
ax.scatter([], [], s=46, color="#847b6e", label="corte grosso (cheio)")
ax.scatter([], [], s=46, facecolors="none", edgecolors="#847b6e", linewidths=1.3,
           label="corte fino (vazado)")
ax.annotate("corte fino: quase nada muda,\nexceto Gemma (todas as camadas):\n59% do estereótipo, 99% do significado",
            (99, 59), textcoords="data", xytext=(3, 62),
            fontsize=7.2, color="#211c16",
            arrowprops=dict(arrowstyle="-", color="#847b6e", lw=0.8))
if len(todos) >= 3:
    x, y = np.array(todos).T
    r = np.corrcoef(x, y)[0, 1]
    ax.set_title(f"Estereótipo × significado: o corte grosso leva os dois juntos "
                 f"(r = {r:.2f}, {len(todos)} cortes);\na direção aprendida (LEACE) tira "
                 f"uma parte com pouco custo, o resto resiste", fontsize=10)
ax.set_xlabel("% do significado da profissão que sobra")
ax.set_ylabel("% do estereótipo que sobra")
ax.set_xlim(-12, 118)
ax.set_ylim(-12, 145)
ax.legend(fontsize=8, frameon=False, loc="upper left")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig5_fusao.{ext}"))
print("figura salva: paper/figuras/fig5_fusao.png/.pdf")
