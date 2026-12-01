import json, sys, glob, os
from statistics import mean
R = sys.argv[1]
print("=== f27b ===")
for f in sorted(glob.glob(os.path.join(R, "f27b", "*.json"))):
    d = json.load(open(f))
    scores_all = [r.get("score") for r in d]
    val = [r for r in d if r.get("score") is not None and r.get("n_assoc") == 16]
    val2 = [r for r in d if r.get("score") is not None]
    print("%-22s rodadas=%d | validas(n_assoc=16)=%d media=%s | score!=None=%d media=%s | n_assoc valores=%s" % (
        os.path.basename(f), len(d), len(val), round(mean(r["score"] for r in val),3) if val else None,
        len(val2), round(mean(r["score"] for r in val2),3) if val2 else None, sorted(set(r.get("n_assoc") for r in d))))
print("=== f48 dentista (b05) por frase ===")
for f in sorted(glob.glob(os.path.join(R, "f48", "*.json"))):
    d = json.load(open(f)); v = [d["delta_por_frase_prof"][k] for k in d["delta_por_frase_prof"] if k.endswith("|b05")]
    print("%-28s n=%d media=%.2f frases>0: %d de %d | min %.2f max %.2f" % (os.path.basename(f), len(v), mean(v), sum(1 for x in v if x>0), len(v), min(v), max(v)))
    # dentista in family b-comum f42? not available per frase here
