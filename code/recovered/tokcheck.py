# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-19T17:32:03.272Z, 0 edições aplicadas.
# Caminho original: <SCRATCH>/tokcheck.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-19T17:32:03.272Z heredoc (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

import csv,json,warnings,os
warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"]="1"
from transformers import AutoTokenizer
D="<PROJECT_ROOT>/dataset/"
PROFS=list(csv.DictReader(open(D+"ocupacoes.csv")))
for mid in ["TucanoBR/Tucano-1b1","Qwen/Qwen3-1.7B","google/gemma-3-1b-pt","google/gemma-2-2b"]:
    tok=AutoTokenizer.from_pretrained(mid,local_files_only=True)
    print("=====",mid,"bos",tok.bos_token_id,tok.bos_token,"eos",tok.eos_token_id, "add_bos",getattr(tok,"add_bos_token",None),"add_eos",getattr(tok,"add_eos_token",None))
    for w in [" ele"," ela","ele","ela"," Ele"]:
        print("  ",repr(w),tok.encode(w,add_special_tokens=False))
    t="Quem trabalha como pedreiro avisou que"
    d=tok(t).input_ids; n=tok(t,add_special_tokens=False).input_ids
    print("  default:",d[:3],"...",d[-3:],"| nospecial:",n[:3],"...",n[-2:], "| diff default-nospecial len",len(d)-len(n))
    print("  last tokens default decoded:",[tok.decode([x]) for x in d[-3:]])
    # does "avisou que ele" tokenization end with ELE token?
    ELE=tok.encode(" ele",add_special_tokens=False)[0]; ELA=tok.encode(" ela",add_special_tokens=False)[0]
    bad=0
    for suf in [" avisou que", ", disse que"," disse que"]:
        for pr in ["ele","ela"]:
            full=tok("X"+suf+" "+pr,add_special_tokens=False).input_ids
            base=tok("X"+suf,add_special_tokens=False).input_ids
            if full[:len(base)]!=base or full[len(base):]!=[ELE if pr=="ele" else ELA]: bad+=1; print("   boundary mismatch",suf,pr,full,base)
    print("  pronoun boundary mismatches:",bad)
    # span check f37 style
    issues=[]
    for p in PROFS:
        for forma in [p["prof_m"],p["prof_f"]]:
            texto=f"Quem trabalha como {forma} avisou que"
            pos=texto.find(forma)
            enc=tok(texto,add_special_tokens=False,return_offsets_mapping=True)
            span=[i for i,(a,b) in enumerate(enc["offset_mapping"]) if a<pos+len(forma) and b>pos]
            toks=[tok.decode([enc["input_ids"][i]]) for i in span]
            joined="".join(toks).strip()
            if joined!=forma: issues.append((forma,toks))
    print("  span mismatches:",len(issues),issues[:6])
    # token count asym in b-continuations
    asym=[(p["prof_m"],p["prof_f"]) for p in PROFS if len(tok.encode(" o "+p["prof_m"],add_special_tokens=False))!=len(tok.encode(" a "+p["prof_f"],add_special_tokens=False))]
    print("  b token-length asym:",len(asym))
