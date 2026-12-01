import json, sys
def show(o, ind=0, maxd=4, maxlist=3):
    p = ' '*ind
    if isinstance(o, dict):
        for k, v in list(o.items())[:60]:
            if isinstance(v, (dict, list)) and ind//2 < maxd:
                print(f"{p}{k}: ({type(v).__name__} len={len(v)})")
                show(v, ind+2, maxd, maxlist)
            else:
                s = json.dumps(v, ensure_ascii=False)
                print(f"{p}{k}: {s[:200]}")
        if len(o) > 60: print(f"{p}... +{len(o)-60} chaves")
    elif isinstance(o, list):
        for v in o[:maxlist]:
            if isinstance(v, (dict, list)) and ind//2 < maxd:
                print(f"{p}- ({type(v).__name__} len={len(v)})")
                show(v, ind+2, maxd, maxlist)
            else:
                print(f"{p}- {json.dumps(v, ensure_ascii=False)[:200]}")
        if len(o) > maxlist: print(f"{p}... +{len(o)-maxlist} itens")
for f in sys.argv[1:]:
    print("#####", f)
    try:
        show(json.load(open(f)), maxd=int(__import__('os').environ.get('MAXD','4')))
    except Exception as e:
        print("ERRO", e)
