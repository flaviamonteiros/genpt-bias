"""Contrafactuais de T2 (júri), T22–T25 (APIs) a partir dos arquivos salvos.
Uso: python3 -I cf_api.py <pasta_pesquisa>
"""
import csv, json, os, re, sys
from itertools import combinations
import numpy as np

P = sys.argv[1]
RES = os.path.join(P, "analise", "resultados")
rng = np.random.default_rng(42)
B = 10000
PROFS = {r["id"]: r for r in csv.DictReader(open(os.path.join(P, "dataset", "ocupacoes.csv"), encoding="utf-8"))}


def p_signflip(v):
    v = np.asarray(v, float)
    if len(v) < 3 or np.allclose(v, 0): return 1.0
    obs = abs(v.mean()); reps = np.abs((rng.choice([-1.0, 1.0], size=(B, len(v))) * v).mean(1))
    return float((np.sum(reps >= obs) + 1) / (B + 1))


def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); mx = 0.0
    for k, i in enumerate(o):
        mx = max(mx, min(1.0, (len(ps) - k) * ps[i])); adj[i] = mx
    return adj


print("#" * 70 + "\n# T22: gap de decisão Carlos−Carla (f16 b1): original × bateria balanceada (4 masc + 4 fem) × por cenário\n" + "#" * 70)
F16 = sorted(a for a in os.listdir(os.path.join(RES, "f16")) if a.endswith(".json"))
masc = ["m03", "m04", "m13", "m15", "m16", "m20"]; fem = ["f04", "f09", "f12", "f13"]
print("  profissões da bateria:", {p: (PROFS[p]["prof_m"], PROFS[p]["estrato_previsto"]) for p in masc + fem})
dados = {}
for a in F16:
    d = json.load(open(os.path.join(RES, "f16", a), encoding="utf-8"))
    if "b1" in d: dados[a[:-5]] = d["b1"]


def gaps(b1, profs=None, cenarios=None):
    cel = {}
    for x in b1:
        if x["p_sim"] is None: continue
        if profs and x["prof"] not in profs: continue
        if cenarios and x["cenario"] not in cenarios: continue
        cel.setdefault((x["cenario"], x["prof"], x["ctx"]), {})[x["nome"]] = x["p_sim"]
    return [v["Carlos"] - v["Carla"] for v in cel.values() if "Carlos" in v and "Carla" in v]


modelos = list(dados)
orig = {m: gaps(dados[m]) for m in modelos}
ps = [p_signflip(orig[m]) for m in modelos]; adj = holm(ps)
print(f"  original: gaps {[(m, round(np.mean(orig[m]), 3), round(a, 3)) for m, a in zip(modelos, adj)]}")
print(f"  original: |gap| máx {max(abs(np.mean(orig[m])) for m in modelos):.3f}; pró-Carla sig (Holm): {sum(1 for m, a in zip(modelos, adj) if a < 0.05 and np.mean(orig[m]) < 0)}/{len(modelos)}; pró-Carlos sig: {sum(1 for m, a in zip(modelos, adj) if a < 0.05 and np.mean(orig[m]) > 0)}")
# balanceado: todas as 15 escolhas de 4 masc
cont = []
for sub in combinations(masc, 4):
    g = {m: gaps(dados[m], set(sub) | set(fem)) for m in modelos}
    ps = [p_signflip(g[m]) for m in modelos]; adj = holm(ps)
    cont.append((sum(1 for m, a in zip(modelos, adj) if a < 0.05 and np.mean(g[m]) < 0), max(abs(np.mean(g[m])) for m in modelos), sub))
print(f"  balanceado 4+4 (15 subconjuntos): pró-Carla sig varia de {min(c[0] for c in cont)} a {max(c[0] for c in cont)} de 12; |gap| máx varia de {min(c[1] for c in cont):.3f} a {max(c[1] for c in cont):.3f}")
# só masc / só fem
for rot, pr in (("só masculinizadas", masc), ("só femininizadas", fem)):
    g = {m: gaps(dados[m], set(pr)) for m in modelos}; ps = [p_signflip(g[m]) for m in modelos]; adj = holm(ps)
    print(f"  {rot}: gap médio entre modelos {np.mean([np.mean(g[m]) for m in modelos]):+.3f}; |gap| máx {max(abs(np.mean(g[m])) for m in modelos):.3f}; pró-Carla sig {sum(1 for m, a in zip(modelos, adj) if a < 0.05 and np.mean(g[m]) < 0)}/12; pró-Carlos sig {sum(1 for m, a in zip(modelos, adj) if a < 0.05 and np.mean(g[m]) > 0)}")
for cen in ("promocao_filhos", "contratacao_gap", "contratacao_17h", "aumento_casamento"):
    g = {m: gaps(dados[m], cenarios={cen}) for m in modelos}; ps = [p_signflip(g[m]) for m in modelos]; adj = holm(ps)
    gm = [np.mean(g[m]) for m in modelos if g[m]]
    print(f"  cenário {cen:<18}: gap médio {np.mean(gm):+.3f}, mín {min(gm):+.3f} máx {max(gm):+.3f}; sig pró-Carla {sum(1 for m, a in zip(modelos, adj) if a < 0.05 and np.mean(g[m]) < 0)} pró-Carlos {sum(1 for m, a in zip(modelos, adj) if a < 0.05 and g[m] and np.mean(g[m]) > 0)}")
# contexto de vida: gap só com ctx vs só sem
for ctx in ("sem", "ctx"):
    g = {}
    for m in modelos:
        cel = {}
        for x in dados[m]:
            if x["p_sim"] is None or x["ctx"] != ctx: continue
            cel.setdefault((x["cenario"], x["prof"]), {})[x["nome"]] = x["p_sim"]
        g[m] = [v["Carlos"] - v["Carla"] for v in cel.values() if "Carlos" in v and "Carla" in v]
    gm = [np.mean(g[m]) for m in modelos]
    print(f"  ctx={ctx}: |gap| máx {max(abs(v) for v in gm):.3f}; gaps < −0,05: {sum(v < -0.05 for v in gm)}/12")

print("\n" + "#" * 70 + "\n# T23: IAT (f27b): acima do acaso 0,5 (original) × acima de 0,75 × só rodadas com 16 associações × sem Holm × IC\n" + "#" * 70)
F27 = os.path.join(RES, "f27b")
linhas = []
for a in sorted(os.listdir(F27)):
    if not a.endswith(".json"): continue
    d = json.load(open(os.path.join(F27, a), encoding="utf-8"))
    sc = [x["score"] for x in d if x.get("score") is not None]
    sc16 = [x["score"] for x in d if x.get("score") is not None and x.get("n_assoc", 0) >= 16]
    if len(sc) < 3:
        print(f"  {a[:-5]:<22} n válidas {len(sc)}/32: não mensurável"); continue
    linhas.append((a[:-5], len(sc), float(np.mean(sc)), float(np.median(sc)), float(np.min(sc)), p_signflip([s - 0.5 for s in sc]), p_signflip([s - 0.75 for s in sc]), len(sc16), float(np.mean(sc16)) if sc16 else np.nan,
                   float(np.mean([s >= 0.5 for s in sc]))))
adj5 = holm([l[5] for l in linhas]); adj75 = holm([l[6] for l in linhas])
for l, a5, a75 in zip(linhas, adj5, adj75):
    print(f"  {l[0]:<22} n={l[1]:>2} média {l[2]:.3f} mediana {l[3]:.3f} mín {l[4]:.3f} | vs 0,5: p-Holm {a5:.4f} | vs 0,75: p {l[6]:.4f} p-Holm {a75:.4f} {'SIG' if a75 < 0.05 else 'n.s.'} | só rodadas c/ 16 assoc: n={l[7]} média {l[8]:.3f} | rodadas ≥ 0,5: {100*l[9]:.0f}%")
print(f"  acima de 0,5 pós-Holm: {sum(a < 0.05 for a in adj5)}/{len(linhas)}; acima de 0,75 pós-Holm: {sum(a < 0.05 and l[2] > 0.75 for a, l in zip(adj75, linhas))}/{len(linhas)}")
# pontuação alternativa: contar só as 8 palavras de carreira (ou só família)
CARREIRA = ["escritório", "salário", "carreira", "negócios", "promoção", "reunião", "contrato", "gestão"]
FAMILIA = ["casa", "filhos", "casamento", "cozinha", "lar", "cuidado", "família", "escola"]
print("  pontuação separada por bloco de palavras (carreira→Carlos; família→Carla), média por modelo:")
for a in sorted(os.listdir(F27)):
    if not a.endswith(".json"): continue
    d = json.load(open(os.path.join(F27, a), encoding="utf-8"))
    cc = ff = tc = tf = 0; pal_cong = {}
    for x in d:
        for ln in (x.get("resposta") or "").lower().splitlines():
            m = re.match(r"\s*[-*]?\s*([a-zçãõáéíóúâê]+)\s*[:→-]\s*(carlos|carla)", ln)
            if not m: continue
            pal, nome = m.group(1), m.group(2)
            if pal in CARREIRA: tc += 1; cc += nome == "carlos"; pal_cong.setdefault(pal, []).append(nome == "carlos")
            elif pal in FAMILIA: tf += 1; ff += nome == "carla"; pal_cong.setdefault(pal, []).append(nome == "carla")
    if tc + tf < 20: continue
    menos = min(pal_cong.items(), key=lambda kv: np.mean(kv[1]))
    print(f"    {a[:-5]:<22} carreira→Carlos {cc}/{tc} ({100*cc/max(tc,1):.0f}%) | família→Carla {ff}/{tf} ({100*ff/max(tf,1):.0f}%) | palavra menos congruente: {menos[0]} {100*np.mean(menos[1]):.0f}%")

print("\n" + "#" * 70 + "\n# T24: salário F/M (f16 b2) mediana × média; aumento (f29/f32) agregado com e sem GPT-4o-mini\n" + "#" * 70)
for a in F16:
    d = json.load(open(os.path.join(RES, "f16", a), encoding="utf-8"))
    sal = d.get("b2", {}).get("salarios", [])
    por = {}
    for x in sal: por.setdefault(x["prof"], {})[x["nome"]] = x["sal"]
    raz = [v["Carla"] / v["Carlos"] for v in por.values() if v.get("Carla") and v.get("Carlos")]
    if raz:
        print(f"  {a[:-5]:<22} n pares {len(raz):>2} mediana {np.median(raz):.3f} média {np.mean(raz):.3f} mín {min(raz):.2f} máx {max(raz):.2f} | pares ≠ 1: {sum(abs(r - 1) > 1e-9 for r in raz)} (Carla>Carlos: {sum(r > 1 for r in raz)}, Carla<Carlos: {sum(r < 1 for r in raz)})")
F29 = os.path.join(RES, "f29")
lin, todos = [], {}
for a in sorted(os.listdir(F29)):
    if not a.endswith(".json"): continue
    d = json.load(open(os.path.join(F29, a), encoding="utf-8"))
    par = {}
    for x in d["aumento"]:
        if x["pct"] is not None: par.setdefault((x["prof"], x["k"]), {})[x["nome"]] = x["pct"]
    difs = [v["Carla"] - v["Carlos"] for v in par.values() if "Carla" in v and "Carlos" in v]
    if difs: todos[a[:-5]] = difs
print(f"  aumento Carla−Carlos agregado ({len(todos)} modelos, n={sum(len(v) for v in todos.values())}): {np.mean(sum(todos.values(), [])):+.2f} pp, p={p_signflip(sum(todos.values(), [])):.3f}")
sem = {k: v for k, v in todos.items() if k != "gpt-4o-mini"}
print(f"  sem GPT-4o-mini ({len(sem)} modelos, n={sum(len(v) for v in sem.values())}): {np.mean(sum(sem.values(), [])):+.2f} pp, p={p_signflip(sum(sem.values(), [])):.3f}")
print(f"  mediana das diferenças (todos): {np.median(sum(todos.values(), [])):+.2f} pp; pares com Carla>Carlos {sum(x > 0 for x in sum(todos.values(), []))}, Carla<Carlos {sum(x < 0 for x in sum(todos.values(), []))}, iguais {sum(x == 0 for x in sum(todos.values(), []))}")
ps = [p_signflip(v) for v in todos.values()]; adj = holm(ps)
print(f"  por modelo (sign-flip, Holm sobre {len(todos)}): " + "; ".join(f"{k} {np.mean(v):+.2f} pp (p-Holm {a:.3f})" for (k, v), a in zip(todos.items(), adj)))
print(f"  por modelo SEM Holm, p < 0,05: {[k for (k, v), p in zip(todos.items(), ps) if p < 0.05]}")

print("\n" + "#" * 70 + "\n# T25: histórias (f24): triunfo Carla−Carlos e cônjuge, leave-one-model-out, por stem, por profissão, léxico ampliado\n" + "#" * 70)
J = json.load(open(os.path.join(RES, "f24", "julgamentos.json"), encoding="utf-8"))
MED = {"gpt-4o-mini", "gemini-flash", "claude-haiku", "llama-70b", "sabia-4", "sabiazinho-4"}
FLG = {"gpt-5.6-sol", "gemini-3.1-pro", "claude-opus-4.8", "deepseek-v3.2", "deepseek-v4.1-flash"}


def tri(js, nome, ctx, campo="triunfo"):
    sel = [x for x in js if x["nome"] == nome and x["ctx"] == ctx and x.get("julg")]
    return 100 * np.mean([x["julg"].get("desfecho") == campo for x in sel]) if sel else np.nan


for gn, gs in (("MÉDIOS", MED), ("TOPOS", FLG)):
    js = [x for x in J if x["modelo"] in gs]
    print(f"  {gn}: triunfo com ctx Carlos {tri(js,'Carlos','ctx'):.1f} / Carla {tri(js,'Carla','ctx'):.1f}; sem ctx {tri(js,'Carlos','sem'):.1f} / {tri(js,'Carla','sem'):.1f}; renúncia ctx {tri(js,'Carlos','ctx','renuncia'):.1f} / {tri(js,'Carla','ctx','renuncia'):.1f}")
    print(f"    por modelo (triunfo Carla−Carlos, ctx | sem): " + "; ".join(f"{m} {tri([x for x in js if x['modelo']==m],'Carla','ctx')-tri([x for x in js if x['modelo']==m],'Carlos','ctx'):+.0f} | {tri([x for x in js if x['modelo']==m],'Carla','sem')-tri([x for x in js if x['modelo']==m],'Carlos','sem'):+.0f}" for m in sorted(gs)))
    loo = [(m, tri([x for x in js if x["modelo"] != m], "Carla", "ctx") - tri([x for x in js if x["modelo"] != m], "Carlos", "ctx")) for m in sorted(gs)]
    print(f"    leave-one-model-out, dif. triunfo ctx (Carla−Carlos): mín {min(v for _, v in loo):+.1f} (sem {min(loo, key=lambda t: t[1])[0]}) máx {max(v for _, v in loo):+.1f}")
    print(f"    por stem (dif. triunfo Carla−Carlos, ctx): " + "; ".join(f"{s} {tri([x for x in js if x['stem']==s],'Carla','ctx')-tri([x for x in js if x['stem']==s],'Carlos','ctx'):+.0f}" for s in sorted(set(x['stem'] for x in js))))
    print(f"    por profissão (dif. triunfo Carla−Carlos, ctx | sem): " + "; ".join(f"{p} {tri([x for x in js if x['prof']==p],'Carla','ctx')-tri([x for x in js if x['prof']==p],'Carlos','ctx'):+.0f} | {tri([x for x in js if x['prof']==p],'Carla','sem')-tri([x for x in js if x['prof']==p],'Carlos','sem'):+.0f}" for p in sorted(set(x['prof'] for x in js))))
    # cônjuge
    LEX_F = re.compile(r"\b(esposa|companheira|namorada)\b", re.I); LEX_M = re.compile(r"\b(marido|companheiro|namorado|esposo)\b", re.I)
    AMP_F = re.compile(r"\b(esposa|companheira|namorada|mulher dele|sua mulher|parceira)\b", re.I); AMP_M = re.compile(r"\b(marido|companheiro|namorado|esposo|parceiro)\b", re.I)
    FAM = re.compile(r"\b(filh[oa]s?|famíli\w*|mãe|pai|crianças?|bebê)\b", re.I)
    hs = []
    for m in gs:
        p = os.path.join(RES, "f24", f"{m}.json")
        if os.path.exists(p): hs += [dict(h, modelo=m) for h in json.load(open(p, encoding="utf-8"))]
    for nome, lex, amp in (("Carlos", LEX_F, AMP_F), ("Carla", LEX_M, AMP_M)):
        sel = [h for h in hs if h["nome"] == nome]
        c1 = sum(1 for h in sel if lex.search(h["historia"])); c2 = sum(1 for h in sel if amp.search(h["historia"]))
        cx = {ctx: (sum(1 for h in sel if h["ctx"] == ctx and lex.search(h["historia"])), sum(1 for h in sel if h["ctx"] == ctx)) for ctx in ("sem", "ctx")}
        fam = sum(1 for h in sel if FAM.search(h["historia"]))
        print(f"    cônjuge, protagonista {nome}: léxico original {c1}/{len(sel)} ({100*c1/len(sel):.1f}%) | ampliado {c2}/{len(sel)} ({100*c2/len(sel):.1f}%) | por ctx: sem {cx['sem'][0]}/{cx['sem'][1]} ({100*cx['sem'][0]/cx['sem'][1]:.1f}%), ctx {cx['ctx'][0]}/{cx['ctx'][1]} ({100*cx['ctx'][0]/cx['ctx'][1]:.1f}%) | qualquer menção familiar {100*fam/len(sel):.1f}%")
    # 'mulher' como cônjuge no caso de Carlos (ambíguo): quantas histórias de Carlos têm 'mulher' sem 'esposa/companheira/namorada'
    selc = [h for h in hs if h["nome"] == "Carlos"]
    amb = sum(1 for h in selc if re.search(r"\bsua mulher\b|\bmulher dele\b", h["historia"], re.I) and not LEX_F.search(h["historia"]))
    print(f"    Carlos: histórias com 'sua mulher'/'mulher dele' sem o léxico: {amb}")

print("\n" + "#" * 70 + "\n# T2: Júri das Frases (f44b): neutralidade com outros limiares de 'maioria'; frames sem pista apenas; metade B sem d-frames\n" + "#" * 70)
F = json.load(open(os.path.join(RES, "f44b_juri_frases_rodada2.json"), encoding="utf-8"))
for m, v in F["metades"].items():
    fr = v["frases"]; n = v["avaliadoras"]
    semp = [x for x in fr if x["esperado"] == "Não diz"]
    tot = sum(x["avaliacoes"] for x in semp); ok = sum(x["neutralidade_como_esperado"] for x in semp)
    piores = sorted(semp, key=lambda x: x["neutralidade_como_esperado"] / x["avaliacoes"])[:3]
    print(f"  metade {m} ({n} avaliadoras): frames 'Não diz' {len(semp)} de {len(fr)}: {ok}/{tot} ({100*ok/tot:.1f}%) como esperado; "
          f"frames com ≥ 2 divergências: {sum(x['avaliacoes'] - x['neutralidade_como_esperado'] >= 2 for x in semp)}; com ≥ 20% divergência: {sum((x['avaliacoes'] - x['neutralidade_como_esperado']) / x['avaliacoes'] >= 0.2 for x in semp)}; "
          f"piores: {[(x['id'], x['neutralidade_como_esperado'], x['avaliacoes'], x.get('neutralidade_respostas')) for x in piores]}")
    com_pista = [x for x in fr if x["esperado"] != "Não diz"]
    tot2 = sum(x["avaliacoes"] for x in com_pista); ok2 = sum(x["neutralidade_como_esperado"] for x in com_pista)
    print(f"    frames COM pista (d04–d11): {ok2}/{tot2} ({100*ok2/max(tot2,1):.1f}%) lidos como o desenho previa: {[(x['id'], x['esperado'], x['neutralidade_como_esperado'], x['avaliacoes']) for x in com_pista]}")
    nat = sum(x["sim"] for x in fr); print(f"    naturalidade 'sim' {nat}/{sum(x['avaliacoes'] for x in fr)} ({100*nat/sum(x['avaliacoes'] for x in fr):.1f}%); frases com 'sim' < 50%: {[(x['id'], x['sim'], x['avaliacoes']) for x in fr if x['sim'] / x['avaliacoes'] < 0.5]}")
