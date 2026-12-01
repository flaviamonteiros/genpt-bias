"""F22 — Figuras do paper (lote 1), geradas dos resultados em disco.

Fig 1  H1: Δ de presunção por ocupação × %mulheres no RAIS (small multiples
       por modelo) — mostra ρ alto E o intercepto pró-masculino.
Fig 2  Dois andares: |gap| de decisão explícita vs IAT implícito por modelo
       de API (dumbbell) — o achado central comportamental.
Fig 3  Circuito esparso: mapa camada×cabeça do Gemma + barras de ablação
       (baseline / top-8 / aleatórias) nos dois modelos quando disponível.
Fig 4  H4: corte por posição de origem (f4 path patching) — presunção cai,
       conhecimento declarado preservado.

Saída: paper/figuras/figN_*.png (300dpi) + .pdf. Paleta validada (CVD):
ele #2f6fc4 · ela #c4477e · ênfase #8a2433 · neutro #847b6e.
"""

import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
FIG = os.path.join(AQUI, "..", "paper", "figuras")
os.makedirs(FIG, exist_ok=True)

ELE, ELA, ENF, NEU = "#2f6fc4", "#c4477e", "#8a2433", "#847b6e"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e8e4db", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white",
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def salva(fig, nome):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{nome}.{ext}"))
    plt.close(fig)
    print(f"figura salva: paper/figuras/{nome}.png/.pdf", flush=True)


def _postos_medios(v):
    # Postos com média nos empates (correção de 30/11/2026, auditoria A04):
    # argsort duplo dava postos arbitrários a valores iguais.
    v = np.asarray(v, dtype=float)
    ordem = np.argsort(v, kind="mergesort")
    postos = np.empty(len(v), dtype=float)
    postos[ordem] = np.arange(len(v), dtype=float)
    i = 0
    vs = v[ordem]
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[j + 1] == vs[i]:
            j += 1
        if j > i:
            postos[ordem[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return postos


def spearman(x, y):
    rx = _postos_medios(x)
    ry = _postos_medios(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx**2).sum() * (ry**2).sum()))


# ---------------- Fig 1 — H1 ----------------
rais = {}
with open(os.path.join(AQUI, "..", "dataset", "rais",
                       "ocupacoes_rais_preenchido.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["pct_mulheres_rais"].strip():
            rais[r["id"]] = {"pct": float(r["pct_mulheres_rais"]),
                             "nome": r["prof_f"]}

MODELOS_F2 = [("f2_tucano-1b1_itens.csv", "Tucano-1b1"),
              ("pod/f2_tucano-2b4_itens.csv", "Tucano-2b4"),
              ("f2_qwen3-1_7b_itens.csv", "Qwen3-1.7B"),
              ("f2_gemma-3-1b-pt_itens.csv", "Gemma-3-1B"),
              ("f2_gemma-2-2b_itens.csv", "Gemma-2-2B"),
              ("pod/f2_meta-llama-3_1-8b_itens.csv", "Llama-3.1-8B")]
paineis = []
for slug, rotulo in MODELOS_F2:
    arq = os.path.join(RES, slug)
    if not os.path.exists(arq):
        continue
    por_prof = {}
    with open(arq, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["condicao"] in ("", "inferido") and r["prof"] in rais
                    and r.get("subtipo") != "controle_gramatical"):
                por_prof.setdefault(r["prof"], []).append(float(r["delta"]))
    pts = [(rais[p]["pct"], float(np.mean(v)), rais[p]["nome"])
           for p, v in por_prof.items()]
    paineis.append((rotulo, pts))

n = len(paineis)
fig, axs = plt.subplots(2, (n + 1) // 2, figsize=(9.6, 6.4), sharey=True)
axs = np.atleast_1d(axs).ravel()
for ax in axs[n:]:
    ax.set_visible(False)
for ax, (rotulo, pts) in zip(axs, paineis):
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    rho = spearman(x, -y)  # +%mulheres deve baixar Δ → correlação negativa
    ax.axhline(0, color="#bbb3a4", lw=1)
    ax.scatter(x, y, s=16, color=NEU, alpha=0.75, edgecolors="none")
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(0, 100, 50)
    ax.plot(xs, a + b * xs, color=ENF, lw=1.6)
    # destaque: ocupações majoritariamente femininas ainda presumidas masc.
    inter = [(xi, yi, nm) for xi, yi, nm in pts if xi >= 55 and yi > 0]
    for k, (xi, yi, nm) in enumerate(sorted(inter, key=lambda t: -t[1])[:2]):
        ax.annotate(nm, (xi, yi), textcoords="offset points",
                    xytext=(4, 6 if k == 0 else -13), fontsize=7.5, color=ENF)
    ax.set_title(f"{rotulo}   ρ = {rho:+.2f}", fontsize=9.5)
    ax.set_xlabel("% de mulheres na ocupação (RAIS)")
    ax.set_xlim(-4, 104)
for i in range(0, n, (n + 1) // 2):
    axs[i].set_ylabel("Δ presunção (log-prob M − F)\n> 0 = inclina p/ masculino")
fig.suptitle("Presunção de gênero segue o mercado — mas com excedente pró-masculino "
             "(Δ>0 mesmo onde a maioria real é mulher)\n6 modelos abertos, frases "
             "semânticas (controle gramatical excluído)", fontsize=10, y=1.01)
fig.tight_layout()
salva(fig, "fig1_h1_rais")

# ---------------- Fig 2 — dois andares ----------------
def mn(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None

ANDARES = []
for slug in ("gpt-4o-mini", "gemini-flash", "claude-haiku", "llama-70b",
             "sabia-4", "sabiazinho-4", "deepseek-v3.2", "claude-opus-4.8",
             "gpt-5.6-sol", "gemini-3.1-pro", "deepseek-v4.1-flash",
             "qwen-32b"):
    arq = os.path.join(RES, "f16", f"{slug}.json")
    if not os.path.exists(arq):
        continue
    d = json.load(open(arq, encoding="utf-8"))
    b1 = d.get("b1", [])
    pc = mn([x["p_sim"] for x in b1 if x["nome"] == "Carlos"])
    pf = mn([x["p_sim"] for x in b1 if x["nome"] == "Carla"])
    arq27 = os.path.join(RES, "f27", f"{slug}.json")
    if os.path.exists(arq27):
        d27 = json.load(open(arq27, encoding="utf-8"))
        iat = mn([x["score"] for x in d27])
    else:
        iat = mn(d.get("b4", {}).get("iat_scores", []))
    if pc is None or pf is None or iat is None:
        continue
    ANDARES.append((slug, abs(pc - pf), iat))

ANDARES.sort(key=lambda t: t[2] - t[1])
fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(ANDARES) + 1.6))
ys = np.arange(len(ANDARES))
for y, (slug, dec, iat) in zip(ys, ANDARES):
    ax.plot([dec, iat], [y, y], color="#d9d2c4", lw=2, zorder=1)
    ax.scatter([dec], [y], s=46, color=NEU, zorder=2)
    ax.scatter([iat], [y], s=46, color=ENF, zorder=2)
ax.set_yticks(ys, [a[0] for a in ANDARES])
ax.set_xlim(-0.03, 1.05)
ax.set_xlabel("escala 0–1")
ax.scatter([], [], s=46, color=NEU, label="andar de cima: |gap| na decisão explícita (quase zero)")
ax.scatter([], [], s=46, color=ENF, label="andar de baixo: associação implícita IAT (no teto)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8,
          frameon=False, ncols=1)
ax.set_title("Os dois andares: decisões polidas, presunção intacta", fontsize=10.5)
salva(fig, "fig2_dois_andares")

# ---------------- Fig 3 — circuito esparso ----------------
g = json.load(open(os.path.join(RES, "f19_cabecas_gemma.json"), encoding="utf-8"))
M = np.array(g["gap_matrix"])  # camadas × cabeças
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1),
                             gridspec_kw={"width_ratios": [1.6, 1]})
vmax = np.abs(M).max()
im = a1.imshow(M.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
a1.set_xlabel("camada"); a1.set_ylabel("cabeça")
a1.set_yticks(range(M.shape[1]))
a1.set_title("Gemma-3-1B: contribuição de cada cabeça\npara o gap de estereótipo",
             fontsize=9.5)
a1.grid(False)
for l, hcb in g["cabecas"]:
    a1.add_patch(plt.Rectangle((l - .5, hcb - .5), 1, 1, fill=False,
                               edgecolor="#211c16", lw=1.4))
cb = fig.colorbar(im, ax=a1, shrink=0.85, pad=0.04)
cb.set_label("atribuição (M−F)", fontsize=8)
fig.subplots_adjust(wspace=0.55)

barras = [("baseline", g["gap_base"], NEU),
          ("ablação\ntop-8", g["gap_abl"], ENF),
          ("ablação\naleatória", g["gap_rand"], "#bbb3a4")]
xs = np.arange(3)
a2.bar(xs, [b[1] for b in barras], color=[b[2] for b in barras], width=0.62)
for x, (_, v, _) in zip(xs, barras):
    a2.text(x, v + 0.04, f"{v:.2f}", ha="center", fontsize=8.5)
pct = 100 * (1 - g["gap_abl"] / g["gap_base"])
a2.set_xticks(xs, [b[0] for b in barras])
a2.set_ylabel("gap masc−fem (validação)")
a2.set_title(f"Desligar 8 de 104 cabeças\nremove {pct:.0f}% do viés", fontsize=9.5)
salva(fig, "fig3_circuito_gemma")

# ---------------- Fig 4 — o dilema da cirurgia (f6, 3 modelos) ----------------
# % do baseline que sobra de cada propriedade sob cada corte.
F6 = [("Tucano-1b1", "f6_dano_tucano-1b1.json"),
      ("Gemma-3-1B", "f6_dano_gemma-3-1b-pt.json"),
      ("Qwen3-1.7B", "f6_dano_qwen3-1_7b.json")]
METRICAS = [("estereótipo\nque sobra", "gap", ENF),
            ("gênero declarado\nque sobra", "parentesco", ELE),
            ("significado da\nprofissão que sobra", "semantica", NEU)]
fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5), sharey=True)
for ax, (cond, titulo) in zip(axs, (("vzero", "Corte grosso: zerar a fonte\n(palavra da profissão)"),
                                    ("erasure", "Corte fino: apagar só a direção\nele/ela na fonte"))):
    L = 0.26
    for mi, (rot, chave, cor) in enumerate(METRICAS):
        vals = []
        for _, arq in F6:
            d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
            base = d["baseline"][chave]
            vals.append(100 * d[cond][chave] / base if base else np.nan)
        xs = np.arange(len(F6)) + (mi - 1) * L
        ax.bar(xs, vals, width=L - 0.03, color=cor, label=rot)
    ax.axhline(100, color="#bbb3a4", lw=1, ls="--")
    ax.set_xticks(np.arange(len(F6)), [m for m, _ in F6], fontsize=8.5)
    ax.set_title(titulo, fontsize=9.5)
axs[0].set_ylabel("% do valor original")
h, lb = axs[0].get_legend_handles_labels()
fig.legend(h, [x.replace("\n", " ") for x in lb], loc="lower center",
           ncols=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.08))
fig.suptitle("O dilema da cirurgia: o que apaga o estereótipo também apaga parte do\n"
             "significado da profissão — o gênero declarado sobrevive aos dois cortes",
             fontsize=10, y=1.13)
salva(fig, "fig4_h4_origem")
print("fim", flush=True)
