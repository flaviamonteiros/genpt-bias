# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-19T17:36:36.370Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/splits.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-19T17:36:36.370Z heredoc (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

import csv,json,numpy as np
D="<PROJECT_ROOT>/dataset/"
PROFS=list(csv.DictReader(open(D+"ocupacoes.csv")))
ITENS=[json.loads(l) for l in open(D+"itens.jsonl")]
def split(profs,rng):
    d,v=[],[]
    for est in ("masculinizada","femininizada","equilibrada"):
        g=[p for p in profs if p["estrato_previsto"]==est]
        idx=rng.permutation(len(g)); meio=len(g)//2
        d+=[g[i] for i in idx[:meio]]; v+=[g[i] for i in idx[meio:]]
    return d,v
rng=np.random.default_rng(42)
DESC,VAL=split(PROFS,rng)
COMUM=[p for p in PROFS if p["classe"]=="comum"]
C_DESC,C_VAL=split(COMUM,rng)
dids={p["id"] for p in DESC}
print("DESC",sorted(dids)); print("VAL",sorted(p["id"] for p in VAL))
print("C_VAL",[ (p["id"],p["prof_m"]) for p in C_VAL],"  in DESC:",[p["id"] for p in C_VAL if p["id"] in dids])
print("C_VAL masc/fem:",sum(p["estrato_previsto"]=="masculinizada" for p in C_VAL),sum(p["estrato_previsto"]=="femininizada" for p in C_VAL))
# class composition
for nm,S in [("DESC",DESC),("VAL",VAL)]:
    for est in ["masculinizada","femininizada"]:
        g=[p for p in S if p["estrato_previsto"]==est]
        print(nm,est,{c:sum(p["classe"]==c for p in g) for c in ["comum","o-a","or-ora","especial"]})
# AccInf subset in f30 (all profs) and f37 (VAL)
def ok(it,p):
    for ver,forma in (("m",p["prof_m"]),("f",p["prof_f"])):
        if it[f"texto_{ver}"].find(forma)<0: return False
    return True
pm={p["id"]:p for p in PROFS}
for nm,ids in [("f30(todas)",set(pm)),("f37/f7(VAL)",{p["id"] for p in VAL})]:
    tot=0;kept=0;bycls={}
    for it in ITENS:
        if it["familia"]=="d" and it["frame"] in ("d04","d05") and it["prof"] in ids:
            tot+=1; k=ok(it,pm[it["prof"]]); kept+=k
            key=(it["frame"],pm[it["prof"]]["classe"]); bycls.setdefault(key,[0,0]); bycls[key][0]+=1; bycls[key][1]+=k
    print(nm,"AccInf itens usados",kept,"de",tot, {k:f"{v[1]}/{v[0]}" for k,v in sorted(bycls.items())})
# f37 declared: agrammatical count
print("f37 mãe agramatical em VAL:",sum(p["prof_m"]!=p["prof_f"] for p in VAL),"de",len(VAL))
# f9 VAL same? (fresh rng 42, first split) yes. f35 TESTE same.
