import json, sys, glob, os
from statistics import mean, pstdev
def pearson(a,b):
    ma, mb = mean(a), mean(b); sa, sb = pstdev(a), pstdev(b)
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/(len(a)*sa*sb)
def rank(v):
    s = sorted(range(len(v)), key=lambda i: v[i]); r=[0]*len(v)
    for k,i in enumerate(s): r[i]=k
    return r
for f in sorted(glob.glob(os.path.join(sys.argv[1], "f52b_*.json"))):
    d = json.load(open(f))
    base = d["teste_base"]["por_prof"]; k10 = d["teste"]["k10|media"]
    profs = list(base.keys()); a=[base[p] for p in profs]; b=[k10["por_prof"][p] for p in profs]
    print(os.path.basename(f), "retida %.1f" % k10["assoc_retida"], "IC", [round(x,1) for x in k10["assoc_ic"]],
          "pearson antes×depois %.2f" % pearson(a,b), "spearman %.2f" % pearson(rank(a),rank(b)),
          "sd antes %.2f depois %.2f" % (pstdev(a), pstdev(b)), "chaves teste:", list(k10.keys()))
    print("   chaves topo:", [k for k in d if k not in ("reducao_individual",)])
    for k in d:
        if k.startswith("preserv") or k.startswith("controle") or k.startswith("embaral"):
            print("   ", k, json.dumps(d[k], ensure_ascii=False)[:500])
