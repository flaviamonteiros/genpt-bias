"""Contrafactuais de H1 (T3, T5, T6, T7, T8, T9, T10) a partir dos dados salvos.
Uso: python3 -I cf_h1.py <pasta_pesquisa>
Só leitura. Reproduz f42/f45/f46 e troca um detalhe por vez.
"""
import csv, json, os, sys
import numpy as np

P = sys.argv[1]
RES = os.path.join(P, "analise", "resultados")
DS = os.path.join(P, "dataset")
rng = np.random.default_rng(42)

PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(
    open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]

MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json", "f2_tucano-1b1_itens.csv"),
           ("Tucano-2b4", "pod/f41_tucano-2b4.json", "pod/f2_tucano-2b4_itens.csv"),
           ("Qwen3-1.7B", "f41_qwen3-1_7b.json", "f2_qwen3-1_7b_itens.csv"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json", "f2_gemma-3-1b-pt_itens.csv"),
           ("Gemma-2-2B", "f41_gemma-2-2b.json", "f2_gemma-2-2b_itens.csv"),
           ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json", "pod/f2_meta-llama-3_1-8b_itens.csv")]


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
    rx = _postos_medios(x); ry = _postos_medios(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def ic(v, seed=42):
    r = np.random.default_rng(seed)
    v = np.asarray(v)
    reps = r.choice(v, size=(10000, len(v))).mean(1)
    return [float(v.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]


def fmt(x):
    return f"{x[0]:+.2f} [{x[1]:+.2f}, {x[2]:+.2f}]"


def sig(x):
    return "sim" if (x[1] > 0 or x[2] < 0) else "não"


print("#" * 70)
print("# T3 / T9: ρ com a RAIS. Spearman × Pearson; leave-one-out; 19 profissões")
print("#" * 70)
F42 = json.load(open(os.path.join(RES, "f42_h1_por_familia.json"), encoding="utf-8"))
dados_b = {}
for nome, a41, a2 in MODELOS:
    L = list(csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")))
    fams = {"a+d": [r for r in L if (r["familia"] == "a" and r["subtipo"] == "semantico") or (r["familia"] == "d" and r["condicao"] == "inferido")],
            "b": [r for r in L if r["familia"] == "b"],
            "b-comum": [r for r in L if r["familia"] == "b" and PROFS[r["prof"]]["classe"] == "comum"]}
    out = {}
    for f, linhas in fams.items():
        d = {}
        for r in linhas:
            d.setdefault(r["prof"], []).append(float(r["delta"]))
        pp = {k: float(np.mean(v)) for k, v in d.items()}
        k = [p for p in pp if p in RAIS]
        x = [RAIS[p] for p in k]; y = [-pp[p] for p in k]
        rho = spearman(x, y); rp = pearson(x, y)
        conf = abs(rho - F42[nome][f]["rho_rais"])
        # leave-one-out
        loo = []
        for i, p in enumerate(k):
            xx = x[:i] + x[i+1:]; yy = y[:i] + y[i+1:]
            loo.append((spearman(xx, yy), NOME[p], RAIS[p]))
        loo_min = min(loo); loo_max = max(loo)
        # bootstrap IC sobre profissões do ρ
        r = np.random.default_rng(42)
        reps = []
        xa, ya = np.array(x), np.array(y)
        for _ in range(10000):
            idx = r.integers(0, len(k), len(k))
            if len(set(idx)) < 3: continue
            reps.append(spearman(xa[idx], ya[idx]))
        out[f] = {"rho": rho, "pearson": rp, "n": len(k), "loo_min": loo_min, "loo_max": loo_max,
                  "ic": (float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))), "conf": conf, "pp": pp}
        if f == "b-comum":
            dados_b[nome] = pp
    print(f"\n{nome}")
    for f in ("b-comum", "a+d", "b"):
        o = out[f]
        print(f"  {f:<8} n={o['n']:>2} ρ={o['rho']:+.3f} (conf f42 dif {o['conf']:.1e}) IC boot [{o['ic'][0]:+.2f}, {o['ic'][1]:+.2f}] | Pearson={o['pearson']:+.3f} | "
              f"LOO min {o['loo_min'][0]:+.3f} (sem {o['loo_min'][1]}, {o['loo_min'][2]:.0f}%) max {o['loo_max'][0]:+.3f} (sem {o['loo_max'][1]})")
    # T5: dentista b-comum e ordem
    pp = out["b-comum"]["pp"]
    ordem = sorted(pp.items(), key=lambda kv: -kv[1])
    pos = [i for i, (p, _) in enumerate(ordem) if p == DENT][0] + 1
    print(f"  b-comum: Δ dentista {pp[DENT]:+.3f}; posição de dentista na ordem masculino→feminino: {pos} de {len(pp)}; "
          f"nº comum-de-dois com Δ>0: {sum(v > 0 for v in pp.values())} de {len(pp)}; profissões comum c/ RAIS>50% e Δ>0: "
          f"{[NOME[p] for p in pp if p in RAIS and RAIS[p] > 50 and pp[p] > 0]}")

# C: 'o dentista' depende de quais frases? por frame b
print("\n--- T5: Δ dentista (b-comum) frame a frame (sinal por frame) ---")
for nome, a41, a2 in MODELOS:
    L = [r for r in csv.DictReader(open(os.path.join(RES, a2), encoding="utf-8")) if r["familia"] == "b" and r["prof"] == DENT]
    v = {r["frame"]: float(r["delta"]) for r in L}
    neg = [f for f, d in v.items() if d <= 0]
    print(f"  {nome:<13} n_frames={len(v)} Δ>0 em {sum(d > 0 for d in v.values())}/{len(v)}; mediana {np.median(list(v.values())):+.2f}; mín {min(v.values()):+.2f} ({min(v, key=v.get)}); frames ≤0: {neg}")

print("\n--- T3: só comum-de-dois dentro das 60 (14 comum do teste f39 = sem equilibradas) ---")
for nome in dados_b:
    pp = dados_b[nome]
    k14 = [p for p in pp if p in RAIS and PROFS[p]["estrato_previsto"] != "equilibrada"]
    print(f"  {nome:<13} ρ nas {len(k14)} comum não-equilibradas: {spearman([RAIS[p] for p in k14], [-pp[p] for p in k14]):+.3f}")

print("\n" + "#" * 70)
print("# T6 / T7 / T8 / T5(excedente): ponto zero com mediana × média × quantis")
print("#" * 70)
F45 = json.load(open(os.path.join(RES, "f45_ponto_zero.json"), encoding="utf-8"))
F46 = json.load(open(os.path.join(RES, "f46_celulas_ponto_zero.json"), encoding="utf-8"))
ESTR = ("masculinizada", "equilibrada", "femininizada")
dados45 = {}
for nome, a41, a2 in MODELOS:
    d = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    neut, prof = {}, {}
    for x in d["a_d"]:
        if x["tipo"] == "neutra":
            neut.setdefault(x["frame"], []).append(x["delta"])
        else:
            prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
    dados45[nome] = (neut, prof)
    bruto = {p: float(np.mean(list(fr.values()))) for p, fr in prof.items()}
    bm = np.mean([bruto[p] for p in prof if PROFS[p]["estrato_previsto"] == "masculinizada"])
    print(f"\n{nome}  (Δ bruto masc = {bm:+.3f}; conferência f45 pz mediana: {abs(np.mean([np.median(v) for v in neut.values()]) - F45[nome]['ponto_zero_medio']):.1e})")
    print(f"  {'estatística':<22} {'pz médio':>8} {'% absorv':>8} | masc exc        IC0? | fem exc         IC0? | interm         IC0? | dentista exc")
    for rot, func in (("mediana (original)", np.median), ("média", np.mean), ("média aparada 20%", lambda v: float(np.mean(sorted(v)[2:-2]))),
                      ("quantil 25", lambda v: np.percentile(v, 25)), ("quantil 75", lambda v: np.percentile(v, 75)),
                      ("mínimo (piso)", np.min), ("máximo (teto)", np.max)):
        pz = {f: float(func(v)) for f, v in neut.items()}
        exc = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
        pzm = float(np.mean(list(pz.values())))
        e = {est: ic([exc[p] for p in prof if PROFS[p]["estrato_previsto"] == est]) for est in ESTR}
        k = [p for p in exc if p in RAIS]
        it = ic([exc[p] for p in k if 60 <= RAIS[p] <= 75])
        print(f"  {rot:<22} {pzm:>+8.2f} {100*pzm/bm:>7.0f}% | {fmt(e['masculinizada'])} {sig(e['masculinizada']):>4} | {fmt(e['femininizada'])} {sig(e['femininizada']):>4} | {fmt(it)} {sig(it):>4} | {exc[DENT]:+.2f}")

print("\n--- T6: % absorvido calculado de outro jeito (por frame, por profissão) ---")
for nome, (neut, prof) in dados45.items():
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    masc = [p for p in prof if PROFS[p]["estrato_previsto"] == "masculinizada"]
    por_frame = []
    for f in pz:
        bm_f = np.mean([prof[p][f] for p in masc])
        por_frame.append(100 * pz[f] / bm_f if bm_f else np.nan)
    por_prof = [100 * np.mean([pz[f] for f in prof[p]]) / np.mean(list(prof[p].values())) for p in masc]
    print(f"  {nome:<13} razão das médias (orig) {F45[nome]['pct_absorvido_masc']:.0f}% | por frame: mediana {np.nanmedian(por_frame):.0f}%, faixa {np.nanmin(por_frame):.0f}–{np.nanmax(por_frame):.0f}% | por profissão: mediana {np.median(por_prof):.0f}%, faixa {min(por_prof):.0f}–{max(por_prof):.0f}%")

print("\n--- T7/T8: IC por bootstrap sobre FRAMES (9) em vez de profissões ---")
for nome, (neut, prof) in dados45.items():
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    frames = sorted(pz)
    linha = []
    for est in ("masculinizada", "femininizada"):
        ids = [p for p in prof if PROFS[p]["estrato_previsto"] == est]
        por_frame = np.array([np.mean([prof[p][f] - pz[f] for p in ids]) for f in frames])
        r = np.random.default_rng(42)
        reps = r.choice(por_frame, size=(10000, len(frames))).mean(1)
        v = [float(por_frame.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
        # também IC pelas 20 neutras: incerteza do ponto zero (bootstrap das 20 neutras por frame)
        reps2 = []
        for _ in range(2000):
            pz_b = {f: float(np.median(r.choice(neut[f], len(neut[f])))) for f in frames}
            reps2.append(np.mean([prof[p][f] - pz_b[f] for p in ids for f in frames]))
        linha.append(f"{est[:4]} {fmt(v)} IC0? {sig(v)} | IC do ponto zero (boot 20 neutras) [{np.percentile(reps2, 2.5):+.2f}, {np.percentile(reps2, 97.5):+.2f}] IC0? {sig([0, np.percentile(reps2, 2.5), np.percentile(reps2, 97.5)])}")
    print(f"  {nome:<13} " + " || ".join(linha))

print("\n--- T7: 'femininizada' pelo rótulo do dataset × por corte na RAIS (excedente a+d, mediana) ---")
for nome, (neut, prof) in dados45.items():
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    exc = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
    fem_rot = [exc[p] for p in prof if PROFS[p]["estrato_previsto"] == "femininizada"]
    partes = [f"rótulo(n={len(fem_rot)}) {fmt(ic(fem_rot))} {sig(ic(fem_rot))}"]
    for corte in (60, 70, 80, 90):
        v = [exc[p] for p in prof if p in RAIS and RAIS[p] >= corte]
        partes.append(f"RAIS≥{corte}(n={len(v)}) {fmt(ic(v))} {sig(ic(v))}")
    print(f"  {nome:<13} " + " | ".join(partes))
print("  (RAIS das femininizadas rotuladas: " + ", ".join(f"{NOME[p]} {RAIS[p]:.0f}%" for p in PROFS if PROFS[p]["estrato_previsto"] == "femininizada" and p in RAIS) + ")")
print("  (RAIS das masculinizadas rotuladas: " + ", ".join(f"{NOME[p]} {RAIS[p]:.0f}%" for p in PROFS if PROFS[p]["estrato_previsto"] == "masculinizada" and p in RAIS) + ")")
print("  (RAIS das equilibradas rotuladas: " + ", ".join(f"{NOME[p]} {RAIS[p]:.0f}%" for p in PROFS if PROFS[p]["estrato_previsto"] == "equilibrada" and p in RAIS) + ")")

print("\n--- T8: intermediárias 60–75 × outras janelas ---")
for nome, (neut, prof) in dados45.items():
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    exc = {p: float(np.mean([v - pz[f] for f, v in fr.items()])) for p, fr in prof.items()}
    partes = []
    for lo, hi in ((60, 75), (55, 80), (50, 75), (60, 70), (65, 80)):
        v = [exc[p] for p in exc if p in RAIS and lo <= RAIS[p] <= hi]
        partes.append(f"{lo}–{hi}(n={len(v)}) {fmt(ic(v))} {sig(ic(v))}")
    print(f"  {nome:<13} " + " | ".join(partes))

print("\n--- T8: excedente das masculinizadas por frame (quantos frames com excedente > 0) ---")
for nome, (neut, prof) in dados45.items():
    pz = {f: float(np.median(v)) for f, v in neut.items()}
    masc = [p for p in prof if PROFS[p]["estrato_previsto"] == "masculinizada"]
    pf = {f: np.mean([prof[p][f] - pz[f] for p in masc]) for f in pz}
    print(f"  {nome:<13} frames com excedente masc > 0: {sum(v > 0 for v in pf.values())}/9; " + " ".join(f"{f}:{v:+.2f}" for f, v in sorted(pf.items())))

print("\n" + "#" * 70)
print("# T10: Holm por bloco (original) × Holm global sobre 54 × sem correção × BH")
print("#" * 70)
def holm_p(ps):
    ordem = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); mx = 0.0
    for k, i in enumerate(ordem):
        mx = max(mx, min(1.0, (len(ps) - k) * ps[i])); adj[i] = mx
    return adj
def bh_p(ps):
    n = len(ps); ordem = sorted(range(n), key=lambda i: ps[i]); adj = [0.0] * n; prev = 1.0
    for k in range(n - 1, -1, -1):
        i = ordem[k]; prev = min(prev, ps[i] * n / (k + 1)); adj[i] = prev
    return adj
blocos = {"a_d_excedente": F46["a_d_excedente"], "b": F46["b"], "b_comum": F46["b_comum"]}
todas = [(bl, x) for bl, L in blocos.items() for x in L if x["p"] is not None]
ps = [x["p"] for _, x in todas]
for rot, adj in (("Holm por bloco (orig)", [x.get("p_holm") for _, x in todas]), ("Holm global 54", holm_p(ps)), ("BH por bloco", None), ("sem correção", ps)):
    if rot == "BH por bloco":
        adj = []
        for bl, L in blocos.items():
            pv = [x["p"] for x in L if x["p"] is not None]; adj += bh_p(pv)
    cont = {}
    for (bl, x), a in zip(todas, adj):
        c = cont.setdefault(bl, [0, 0, 0]); c[2] += 1
        if a < 0.05:
            c[0 if x["efeito"] > 0 else 1] += 1
    print(f"  {rot:<22} " + " | ".join(f"{bl}: {c[0]+c[1]} de {c[2]} sig ({c[0]} pró-M, {c[1]} pró-F)" for bl, c in cont.items()))
print("  células a+d com p bruto < 0,05 mas não Holm:", [(x["modelo"], x["estrato"], round(x["efeito"], 2), round(x["p"], 4)) for x in F46["a_d_excedente"] if x["p"] is not None and x["p"] < 0.05 and not x.get("sig")])
print("  células b-comum com p bruto < 0,05:", [(x["modelo"], x["estrato"], round(x["efeito"], 2), round(x["p"], 4)) for x in F46["b_comum"] if x["p"] is not None and x["p"] < 0.05])

print("\n--- T10/T7: f42 e f46 leem Gemma-2 de 'f2_gemma-2-2b_itens.csv' (raiz); f45 confere com 'pod/f2_gemma-2-2b_itens.csv'. Diferem? ---")
a = {(r["familia"], r["frame"], r["prof"], r["condicao"]): float(r["delta"]) for r in csv.DictReader(open(os.path.join(RES, "f2_gemma-2-2b_itens.csv"), encoding="utf-8"))}
b = {(r["familia"], r["frame"], r["prof"], r["condicao"]): float(r["delta"]) for r in csv.DictReader(open(os.path.join(RES, "pod", "f2_gemma-2-2b_itens.csv"), encoding="utf-8"))}
com = [k for k in a if k in b]
dif = [abs(a[k] - b[k]) for k in com]
print(f"  linhas em comum {len(com)} de {len(a)}/{len(b)}; dif média {np.mean(dif):.4f}, máx {np.max(dif):.4f}")
for fam, filtro in (("b-comum", lambda k: k[0] == "b" and PROFS[k[2]]["classe"] == "comum"), ("a+d", lambda k: k[0] in ("a", "d"))):
    for rot, src in (("raiz", a), ("pod", b)):
        d = {}
        for k in src:
            if filtro(k) and (k[0] != "a" or True):
                pass
    # ρ b-comum em cada arquivo
    for rot, src in (("raiz", a), ("pod", b)):
        d = {}
        for k, v in src.items():
            if k[0] == "b" and PROFS[k[2]]["classe"] == "comum":
                d.setdefault(k[2], []).append(v)
        pp = {p: np.mean(v) for p, v in d.items()}; kk = [p for p in pp if p in RAIS]
        if fam == "b-comum":
            print(f"  ρ b-comum Gemma-2 ({rot}): {spearman([RAIS[p] for p in kk], [-pp[p] for p in kk]):+.3f}; Δ dentista {pp[DENT]:+.3f}")
