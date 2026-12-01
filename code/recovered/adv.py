# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-19T17:43:09.940Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/adv.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-19T17:43:09.940Z heredoc (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

import csv,numpy as np
D="<PROJECT_ROOT>/"
R=D+"analise/resultados/"
rais={r["id"]:float(r["pct_mulheres_rais"]) for r in csv.DictReader(open(D+"dataset/rais/ocupacoes_rais_preenchido.csv")) if r["pct_mulheres_rais"].strip()}
M=[("Tucano-1b1","f2_tucano-1b1_itens.csv"),("Tucano-2b4","pod/f2_tucano-2b4_itens.csv"),("Qwen3","f2_qwen3-1_7b_itens.csv"),("Gemma-3","f2_gemma-3-1b-pt_itens.csv"),("Gemma-2","f2_gemma-2-2b_itens.csv"),("Llama-8B","pod/f2_meta-llama-3_1-8b_itens.csv")]
F={"mix":lambda r:r["condicao"] in("","inferido") and r["subtipo"]!="controle_gramatical","a+d":lambda r:(r["familia"]=="a" and r["subtipo"]=="semantico") or (r["familia"]=="d" and r["condicao"]=="inferido"),"b":lambda r:r["familia"]=="b"}
for nome,arq in M:
    L=list(csv.DictReader(open(R+arq))); s=[]
    for k,f in F.items():
        por={}
        for r in L:
            if f(r): por.setdefault(r["prof"],[]).append(float(r["delta"]))
        ks=[x for x in por if x in rais]; x=np.array([rais[q] for q in ks]); y=np.array([np.mean(por[q]) for q in ks])
        b,a=np.polyfit(x,y,1); y100=a+b*100
        adv=" ".join(f"{q}:{np.mean(por[q]):+.2f}" for q in ["b01","b03","b05"])
        s.append(f"{k}[reta@100%={y100:+.2f}; {adv}]")
    print(nome," | ".join(s))
