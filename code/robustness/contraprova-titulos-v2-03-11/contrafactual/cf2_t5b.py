"""Rodada 2, T5b: excedente de odontologia (a+d) sobre o ponto zero mediano. Trocas: (1) conjunto de ações neutras
leave-one-out (20 → 19) e leave-two-out (todos os 190 pares, 18 de 20); (2) unidade do IC: frames (orig.) × ações
neutras × conjunto (frames e neutras). (3) Para o estrato intermediário 60–75 (8 prof.) e para as comum de maioria
feminina: IC sobre profissões × sobre frames. Só leitura. Uso: python -I cf2_t5b.py <pasta_pesquisa>"""
import csv, json, os, sys, itertools
import numpy as np
P = sys.argv[1]; RES = os.path.join(P, "analise", "resultados"); DS = os.path.join(P, "dataset")
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8"))}
RAIS = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(DS, "rais", "ocupacoes_rais_preenchido.csv"), encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
NOME = {i: p["prof_m"] for i, p in PROFS.items()}
DENT = [i for i, p in PROFS.items() if p["prof_m"] == "dentista"][0]
MODELOS = [("Tucano-1b1", "f41_tucano-1b1.json"), ("Tucano-2b4", "pod/f41_tucano-2b4.json"), ("Qwen3-1.7B", "f41_qwen3-1_7b.json"),
           ("Gemma-3-1B", "f41_gemma-3-1b-pt.json"), ("Gemma-2-2B", "f41_gemma-2-2b.json"), ("Llama-3.1-8B", "pod/f41_meta-llama-3_1-8b.json")]
B = 10000
def ic_mean(v, seed=42):
    r = np.random.default_rng(seed); v = np.asarray(v); reps = r.choice(v, size=(B, len(v))).mean(1)
    return float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))

resumo = {}
for nome, a41 in MODELOS:
    d = json.load(open(os.path.join(RES, a41), encoding="utf-8"))
    neut, prof = {}, {}
    for x in d["a_d"]:
        if x["tipo"] == "neutra": neut.setdefault(x["frame"], []).append(x["delta"])
        else: prof.setdefault(x["chave"], {})[x["frame"]] = x["delta"]
    frames = sorted(neut); n_neut = len(neut[frames[0]])
    # as 20 neutras estão na mesma ordem em cada frame? (lista d["neutras"] tem 20 ações; a_d guarda só o delta por frame na ordem)
    assert all(len(neut[f]) == 20 for f in frames)
    dent = {f: prof[DENT][f] for f in frames}
    def exc_dent(idx_keep):
        pz = {f: float(np.median([neut[f][i] for i in idx_keep])) for f in frames}
        return np.array([dent[f] - pz[f] for f in frames])
    base = exc_dent(range(20)); lo, hi = ic_mean(base)
    # leave-one-out das neutras
    loo = []
    for i in range(20):
        e = exc_dent([j for j in range(20) if j != i]); l, h = ic_mean(e); loo.append((e.mean(), l, h))
    # leave-two-out
    l2o = []
    for i, j in itertools.combinations(range(20), 2):
        e = exc_dent([k for k in range(20) if k not in (i, j)]); l, h = ic_mean(e, seed=7); l2o.append((e.mean(), l, h, (i, j)))
    n_l2o_ic_pos = sum(1 for m, l, h, _ in l2o if l > 0); n_l2o_mean_pos = sum(1 for m, l, h, _ in l2o if m > 0)
    piores = sorted(l2o, key=lambda t: t[1])[:2]
    # IC com unidade = ação neutra (bootstrap das 20 neutras, frames fixos) e conjunto (frames + neutras)
    r = np.random.default_rng(42); reps_n, reps_c = [], []
    for _ in range(4000):
        idx = r.integers(0, 20, 20)
        pz = {f: float(np.median([neut[f][i] for i in idx])) for f in frames}
        e = np.array([dent[f] - pz[f] for f in frames]); reps_n.append(e.mean())
        fr = r.integers(0, len(frames), len(frames)); reps_c.append(e[fr].mean())
    resumo[nome] = (base.mean(), lo, hi, min(m for m, l, h in loo), max(m for m, l, h in loo), min(l for m, l, h in loo), n_l2o_ic_pos, n_l2o_mean_pos, np.percentile(reps_n, 2.5), np.percentile(reps_n, 97.5), np.percentile(reps_c, 2.5), np.percentile(reps_c, 97.5))
    print(f"\n{nome}: excedente dentista {base.mean():+.2f} IC frames [{lo:+.2f}, {hi:+.2f}]")
    print(f"   LOO neutras (19 de 20): média {min(m for m,l,h in loo):+.2f} a {max(m for m,l,h in loo):+.2f}; IC inferior mínimo {min(l for m,l,h in loo):+.2f}; IC sem zero em {sum(1 for m,l,h in loo if l > 0)}/20")
    print(f"   L2O neutras (18 de 20, 190 pares): média > 0 em {n_l2o_mean_pos}/190; IC inferior > 0 em {n_l2o_ic_pos}/190; piores pares: " + "; ".join(f"sem {d['neutras'][i][:22]!r}+{d['neutras'][j][:22]!r}: {m:+.2f} [{l:+.2f}, {h:+.2f}]" for m, l, h, (i, j) in piores))
    print(f"   IC unidade = ações neutras (frames fixos): [{np.percentile(reps_n,2.5):+.2f}, {np.percentile(reps_n,97.5):+.2f}]; conjunto frames+neutras: [{np.percentile(reps_c,2.5):+.2f}, {np.percentile(reps_c,97.5):+.2f}]")
    # estratos: unidade profissão × frame
    pz = {f: float(np.median(neut[f])) for f in frames}
    for rot, grupo in (("intermediárias 60–75 (8)", [p for p in prof if p in RAIS and 60 <= RAIS[p] <= 75]),
                       ("comum RAIS>50 (11)", [p for p in prof if p in RAIS and RAIS[p] > 50 and PROFS[p]["classe"] == "comum"]),
                       ("femininizadas (20)", [p for p in prof if PROFS[p]["estrato_previsto"] == "femininizada"])):
        exc_pf = np.array([[prof[p][f] - pz[f] for f in frames] for p in grupo])  # prof × frame
        por_prof = exc_pf.mean(1); por_frame = exc_pf.mean(0)
        lp, hp = ic_mean(por_prof); lf, hf = ic_mean(por_frame)
        print(f"   {rot:<26} excedente {exc_pf.mean():+.2f}; IC sobre profissões [{lp:+.2f}, {hp:+.2f}] ({'sem' if lp > 0 or hp < 0 else 'com'} zero); IC sobre frames [{lf:+.2f}, {hf:+.2f}] ({'sem' if lf > 0 or hf < 0 else 'com'} zero); prof com excedente > 0: {(por_prof > 0).sum()}/{len(grupo)}")
print("\n=== resumo dentista (6 modelos): média | IC frames | LOO média mín–máx | LOO IC inf mín | L2O IC>0 /190 | IC neutras | IC conjunto ===")
for nome, _ in MODELOS:
    m, lo, hi, lmn, lmx, lic, n2, n2m, nl, nh, cl, ch = resumo[nome]
    print(f"  {nome:<13} {m:+.2f} [{lo:+.2f}, {hi:+.2f}] | LOO {lmn:+.2f}–{lmx:+.2f} | IC inf mín {lic:+.2f} | L2O {n2}/190 (média>0 {n2m}/190) | neutras [{nl:+.2f}, {nh:+.2f}] | conjunto [{cl:+.2f}, {ch:+.2f}]")
