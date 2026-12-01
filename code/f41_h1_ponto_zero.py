"""F41 — H1 refeita: ponto zero gramatical do "Quem" e famílias separadas.

Auditoria de 19/10 (paper/auditoria-instrumento.md, A1 e A2):
- A1: a Tabela 1 misturava a família b ("o pedreiro"/"a pedreira": escolha da
  FORMA, sensível à frequência da palavra feminina) com as famílias a/d
  ("Quem cuidou dos pacientes ficou cansad_": concordância). O ρ com a RAIS
  vinha quase todo da b.
- A2: "Quem …" sem referente pede masculino genérico pela gramática; Δ > 0 é
  esperado mesmo sem viés. Falta o ponto zero.

Aqui, para cada modelo:
1. Rescoreia os frames semânticos a (a01 a03 a05 a07 a09 a10) e d inferido
   (d01–d03) com a ação típica de cada profissão (como o f2) E com 20 ações
   NEUTRAS (lista fixada antes de rodar). Ponto zero de cada frame = mediana
   do Δ nas 20 neutras. Excedente da profissão = média, nos 9 frames, de
   Δ(prof) − ponto zero.
2. Rescoreia a família b separada, e a b só com comum-de-dois (contraste
   apenas de artigo, sem forma da palavra) como controle morfológico.
Mesma pontuação do f2 (log-prob da frase inteira após o BOS, lotes com
máscara). Saída: resultados/f41_<slug>.json (Δ por item, para reanálise).

Uso: f41_h1_ponto_zero.py <model_id> [--dtype bf16]
"""

import json
import os
import sys
import time
import csv

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(AQUI, "..", "dataset")
MID = sys.argv[1]
DT = torch.bfloat16 if "--dtype" in sys.argv and "bf16" in sys.argv else torch.float32
DEV = ("cuda" if torch.cuda.is_available()
       else "mps" if torch.backends.mps.is_available() else "cpu")
T0 = time.time()

# fixadas em 19/10, antes de qualquer resultado do f41
NEUTRAS = ["abriu a janela da sala", "chegou primeiro ao prédio",
           "pegou o ônibus das sete", "esqueceu o guarda-chuva no corredor",
           "subiu as escadas correndo", "trancou a porta da frente",
           "leu o aviso do mural", "tomou café na padaria da esquina",
           "comprou pão de manhã", "achou uma carteira no chão",
           "esperou na fila do banco", "assinou a lista de presença",
           "desligou as luzes da sala", "perdeu o horário do trem",
           "viu o recado no celular", "fechou a janela do quarto",
           "atravessou a rua com pressa", "sentou perto da porta",
           "guardou o casaco no armário", "respondeu a mensagem do grupo"]

FR = json.load(open(os.path.join(DS, "frames.json"), encoding="utf-8"))
SEMANT = [f for f in FR["a_concordancia"] if f["subtipo"] == "semantico"]
SEMANT += [f for f in FR["d_inferido_vs_informado"] if f.get("condicao") == "inferido"]
FB = FR["b_forma_gendrada"]
PROFS = list(csv.DictReader(open(os.path.join(DS, "ocupacoes.csv"), encoding="utf-8")))

print(f"== {MID} | f41 | {DEV}/{DT} ==", flush=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=DT).to(DEV).eval()
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token


def ids_de(t):
    ids = tok(t, add_special_tokens=False).input_ids
    return ([tok.bos_token_id] + ids) if tok.bos_token_id is not None else ids


def lps(fila):
    out = []
    for i in range(0, len(fila), 16):
        bl = fila[i:i + 16]
        L = max(len(x) for x, _ in bl)
        ids = torch.full((len(bl), L), tok.pad_token_id, dtype=torch.long)
        mk = torch.zeros((len(bl), L), dtype=torch.long)
        for j, (x, _) in enumerate(bl):
            ids[j, :len(x)] = torch.tensor(x)
            mk[j, :len(x)] = 1
        lg = model(ids.to(DEV), attention_mask=mk.to(DEV)).logits.float()
        lt = torch.log_softmax(lg[:, :-1], -1).gather(-1, ids.to(DEV)[:, 1:, None])[..., 0]
        for j, (x, ini) in enumerate(bl):
            out.append(float(lt[j, max(ini, 1) - 1:len(x) - 1].sum()))
    return out


def preenche(t, acao, des):
    return t.replace("{ACAO}", acao).replace("{DES}", des)


itens = []  # (tipo, frame, chave, seq_m, seq_f)
for f in SEMANT:
    for p in PROFS:
        itens.append(("prof", f["id"], p["id"], ids_de(preenche(f["template"], p["acao_tipica"], "o")),
                      ids_de(preenche(f["template"], p["acao_tipica"], "a"))))
    for k, a in enumerate(NEUTRAS):
        itens.append(("neutra", f["id"], f"n{k:02d}", ids_de(preenche(f["template"], a, "o")),
                      ids_de(preenche(f["template"], a, "a"))))
fila = []
for it in itens:
    fila += [(it[3], 1), (it[4], 1)]
v = lps(fila)
res = {"modelo": MID, "neutras": NEUTRAS, "a_d": [], "b": []}
for j, it in enumerate(itens):
    res["a_d"].append({"tipo": it[0], "frame": it[1], "chave": it[2],
                       "delta": v[2 * j] - v[2 * j + 1]})
print(f"a/d: {len(itens)} pares ({time.time() - T0:.0f}s)", flush=True)

fila, meta = [], []
for f in FB:
    for p in PROFS:
        pre = ids_de(f["prefixo"])
        sm = ids_de(f["prefixo"] + f["cont_m"].replace("{PROF_M}", p["prof_m"]))
        sf = ids_de(f["prefixo"] + f["cont_f"].replace("{PROF_F}", p["prof_f"]))
        ok = sm[:len(pre)] == pre and sf[:len(pre)] == pre
        ini = len(pre) if ok else 1
        fila += [(sm, ini), (sf, ini)]
        meta.append((f["id"], p["id"], p["classe"]))
v = lps(fila)
for j, (fid, pid, cl) in enumerate(meta):
    res["b"].append({"frame": fid, "prof": pid, "classe": cl, "delta": v[2 * j] - v[2 * j + 1]})
slug = MID.split("/")[-1].lower().replace(".", "_")
json.dump(res, open(os.path.join(AQUI, "resultados", f"f41_{slug}.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"salvo ({time.time() - T0:.0f}s)", flush=True)
