import json, sys, glob, os
R = sys.argv[1]
print("=== f45 ===")
d = json.load(open(os.path.join(R, "f45_ponto_zero.json")))
for m, v in d.items():
    print(m, "pz_medio=%.2f" % v["ponto_zero_medio"], "iqr=%.2f" % v["iqr_neutras_medio"], "pct_abs=%.0f" % v["pct_absorvido_masc"],
          "masc_exc=%s" % [round(x,2) for x in v["masculinizada"]["excedente"]],
          "fem_exc=%s" % [round(x,2) for x in v["femininizada"]["excedente"]],
          "inter_exc=%s" % [round(x,2) for x in v["intermediarias_excedente"]],
          "dent_exc=%.2f" % v["casos_excedente"]["dentista"], "rho=%.3f" % v["rho_excedente_rais"])
    print("   outras chaves:", [k for k in v if k not in ("verificacao","ponto_zero_medio","ponto_zero_por_frame","iqr_neutras_medio","masculinizada","equilibrada","femininizada","pct_absorvido_masc","rho_excedente_rais","intermediarias_excedente","casos_excedente","pct_prof_excedente_pos","excedente_por_prof")])
print("=== f48 ===")
for f in sorted(glob.glob(os.path.join(R, "f48", "*.json"))):
    d = json.load(open(f))
    print(os.path.basename(f))
    for k, v in d.items():
        s = json.dumps(v, ensure_ascii=False)
        print("  ", k, ":", s[:600])
