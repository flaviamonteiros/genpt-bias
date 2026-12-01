import json, sys, glob, os, random
random.seed(0)
R = sys.argv[1]; res = {}
for f in sorted(glob.glob(os.path.join(R, "f27b", "*.json"))):
    d = json.load(open(f)); s = [r["score"] for r in d if r.get("score") is not None]
    if len(s) < 2: print(os.path.basename(f), "n=%d nao mensuravel" % len(s)); continue
    dev = [x - 0.5 for x in s]; obs = sum(dev)
    n = 10000; cnt = sum(1 for _ in range(n) if abs(sum(x * random.choice((-1, 1)) for x in dev)) >= abs(obs) - 1e-12)
    res[os.path.basename(f)] = ((cnt + 1) / (n + 1), len(s), sum(s) / len(s))
ps = sorted(res.items(), key=lambda kv: kv[1][0]); m = len(ps)
for i, (k, (p, n, mu)) in enumerate(ps):
    print("%-26s n=%2d media=%.3f p=%.4f p_holm=%.4f" % (k, n, mu, p, min(1.0, p * (m - i))))
