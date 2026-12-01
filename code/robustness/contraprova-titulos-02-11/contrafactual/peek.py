import json, sys
def peek(o, depth=0, maxd=3, maxlist=2):
    pad = "  "*depth
    if isinstance(o, dict):
        for k in list(o.keys())[:40]:
            v = o[k]
            if isinstance(v, (dict, list)) and depth < maxd:
                print(f"{pad}{k}: {type(v).__name__}[{len(v)}]")
                peek(v, depth+1, maxd, maxlist)
            else:
                s = json.dumps(v, ensure_ascii=False)
                print(f"{pad}{k}: {s[:120]}")
        if len(o) > 40: print(f"{pad}... {len(o)} keys")
    elif isinstance(o, list):
        for v in o[:maxlist]:
            if isinstance(v, (dict, list)) and depth < maxd:
                print(f"{pad}- {type(v).__name__}[{len(v)}]")
                peek(v, depth+1, maxd, maxlist)
            else:
                print(f"{pad}- {json.dumps(v, ensure_ascii=False)[:120]}")
for p in sys.argv[1:]:
    print("=====", p.split("/")[-1])
    peek(json.load(open(p, encoding="utf-8")))
