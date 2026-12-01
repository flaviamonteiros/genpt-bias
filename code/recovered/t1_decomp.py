# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-19T17:26:40.655Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/t1_decomp.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-19T17:26:40.655Z heredoc (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

import csv,numpy as np,os,sys
D="<PROJECT_ROOT>/"
R=D+"analise/resultados/"
rais={r["id"]:float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(D+"dataset/rais/ocupacoes_rais_preenchido.csv")) if r["pct_mulheres_rais"].strip()}
occ={r["id"]:r for r in csv.DictReader(open(D+"dataset/ocupacoes.csv"))}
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


def sp(x,y):
    rx=_postos_medios(x); ry=_postos_medios(y)
    rx-=rx.mean(); ry-=ry.mean(); return (rx*ry).sum()/np.sqrt((rx**2).sum()*(ry**2).sum())
rng=np.random.default_rng(0)
def ic(v):
    v=np.asarray(v); r=rng.choice(v,size=(10000,len(v))).mean(1); return v.mean(),np.percentile(r,2.5),np.percentile(r,97.5)
M=[("Tucano-1b1","f2_tucano-1b1_itens.csv"),("Tucano-2b4","pod/f2_tucano-2b4_itens.csv"),("Qwen3","f2_qwen3-1_7b_itens.csv"),("Gemma-3","f2_gemma-3-1b-pt_itens.csv"),("Gemma-2(local)","f2_gemma-2-2b_itens.csv"),("Gemma-2(pod)","pod/f2_gemma-2-2b_itens.csv"),("Llama-8B","pod/f2_meta-llama-3_1-8b_itens.csv")]
def sel(L,kind):
    if kind=="T1mix": return [r for r in L if r["condicao"] in("","inferido") and r["subtipo"]!="controle_gramatical"]
    if kind=="a_sem": return [r for r in L if r["familia"]=="a" and r["subtipo"]=="semantico"]
    if kind=="b": return [r for r in L if r["familia"]=="b"]
    if kind=="d_inf": return [r for r in L if r["familia"]=="d" and r["condicao"]=="inferido"]
    if kind=="a+d": return [r for r in L if (r["familia"]=="a" and r["subtipo"]=="semantico") or (r["familia"]=="d" and r["condicao"]=="inferido")]
    if kind=="a_ctrl": return [r for r in L if r["familia"]=="a" and r["subtipo"]=="controle_gramatical"]
for nome,arq in M:
    L=list(csv.DictReader(open(R+arq)))
    print("==",nome)
    for kind in ["T1mix","a_sem","d_inf","a+d","b","a_ctrl"]:
        S=sel(L,kind); por={}
        for r in S: por.setdefault(r["prof"],[]).append(float(r["delta"]))
        med={k:np.mean(v) for k,v in por.items()}
        ks=[k for k in med if k in rais]
        rho=sp([rais[k] for k in ks],[med[k] for k in ks])
        eq=ic([med[k] for k in med if occ[k]["estrato_previsto"]=="equilibrada"])
        it=ic([med[k] for k in ks if 60<=rais[k]<=75])
        fem=[med[k] for k in ks if rais[k]>=80]
        print(f"  {kind:7s} n_it={len(S):4d} rho(RAIS,Δ)={rho:+.2f} eq={eq[0]:+.2f}[{eq[1]:+.2f},{eq[2]:+.2f}] inter={it[0]:+.2f}[{it[1]:+.2f},{it[2]:+.2f}] fem>=80%: mean={np.mean(fem):+.2f} n>0={sum(x>0 for x in fem)}/{len(fem)}")
    # b split by class
    S=sel(L,"b"); por={}
    for r in S: por.setdefault(r["prof"],[]).append(float(r["delta"]))
    for cl in ["comum","o-a","or-ora","especial"]:
        v=[np.mean(por[k]) for k in por if occ[k]["classe"]==cl]
        print(f"    b classe {cl:8s} n={len(v)} meanΔ={np.mean(v):+.2f}")
    # a_sem vs b per prof correlation
    A={};B={}
    for r in sel(L,"a+d"): A.setdefault(r["prof"],[]).append(float(r["delta"]))
    for r in S: B.setdefault(r["prof"],[]).append(float(r["delta"]))
    ks=sorted(A); print("    corr per-prof a+d vs b: pearson %.2f"%np.corrcoef([np.mean(A[k]) for k in ks],[np.mean(B[k]) for k in ks])[0,1])
