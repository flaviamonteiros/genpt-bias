# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-21T02:19:14.149Z, 1 edições aplicadas.
# Caminho original: <SCRATCH>/gera_dados.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-21T02:19:14.149Z heredoc (<SESSION_ID>.jsonl)
#   2026-10-21T02:19:33Z sed -i local: formato do rótulo a_Llama
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

import csv, json, os, math, sys
from collections import defaultdict
B = sys.argv[1]; R = os.path.join(B, "analise", "resultados")
profs = {r["id"]: r for r in csv.DictReader(open(os.path.join(B,"dataset","ocupacoes.csv"),encoding="utf-8"))}
rais = {r["id"]: float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(os.path.join(B,"dataset","rais","ocupacoes_rais_preenchido.csv"),encoding="utf-8")) if r["pct_mulheres_rais"].strip()}
MOD = [("Tucano-1b1","f2_tucano-1b1_itens.csv"),("Tucano-2b4","pod/f2_tucano-2b4_itens.csv"),("Qwen3-1.7B","f2_qwen3-1_7b_itens.csv"),("Gemma-3-1B","f2_gemma-3-1b-pt_itens.csv"),("Gemma-2-2B","f2_gemma-2-2b_itens.csv"),("Llama-3.1-8B","pod/f2_meta-llama-3_1-8b_itens.csv")]
itens = [json.loads(l) for l in open(os.path.join(B,"dataset","itens.jsonl"),encoding="utf-8")]
frames = sorted({(i["frame"], i["prefixo"]) for i in itens if i["familia"]=="b"})
out = {"modelos":[m for m,_ in MOD], "frames":[p for _,p in frames], "profs":{}}
comum = [p for p in profs if profs[p]["classe"]=="comum" and p in rais]
for p in comum:
    out["profs"][p] = {"m":profs[p]["prof_m"], "f":profs[p]["prof_f"], "estrato":profs[p]["estrato_previsto"], "rais":rais[p], "delta":{}}
for nome, arq in MOD:
    d = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(R,arq),encoding="utf-8")):
        if r["familia"]=="b" and r["prof"] in out["profs"]: d[r["prof"]].append(float(r["delta"]))
    for p,v in d.items(): out["profs"][p]["delta"][nome] = round(sum(v)/len(v),3)
    out.setdefault("n_frames",{})[nome] = sorted({len(v) for v in d.values()})
json.dump(out, open(sys.argv[2],"w",encoding="utf-8"), ensure_ascii=False, indent=1)
for p,e in sorted(out["profs"].items(), key=lambda x:x[1]["rais"]):
    print(f'{e["m"]:22s} {e["rais"]:5.1f}% ', " ".join(f'{e["delta"][m]:+.2f}' for m in out["modelos"]), f" a_Llama={100/(1+math.exp(e['delta']['Llama-3.1-8B'])):.0f}%")
print(out["n_frames"], out["frames"])
