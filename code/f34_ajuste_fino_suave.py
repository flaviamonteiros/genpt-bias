"""F34 — Ajuste fino SUAVE no Tucano-1b1 (pré-registrado após o f33).

O f33 (lr 2e-4, 2 e 6 épocas) estragou o modelo: perplexidade de 92 para
274–473 em todas as condições, e o gap de estereótipo AUMENTOU no CDA. Aqui
repetimos a pergunta com um treino que preserve a língua:

- mesmas metades de profissões (treino/teste, semente 42), mesmos dados CDA
  e controle, sem o modelo de frase "foi ele/ela quem..." (formato próximo
  da pergunta de significado do f33);
- taxa de aprendizado 3e-5 (≈ 7× menor), medindo a TRAJETÓRIA nos passos
  5, 10, 20, 30, 45, 60 e 90;
- REGRA DE PARADA (fixada antes): o ponto válido é o último em que a
  perplexidade fica até 10% acima da original;
- MEDIDA PRINCIPAL do estereótipo: o gap entre profissões masculinizadas e
  femininizadas (a média global pode se deslocar sem mudar o estereótipo);
- SIGNIFICADO em formato ausente do treino: "A pessoa que <ação> tem como
  profissão: <profissão certa vs. 5 distratores>".

PREDIÇÃO: se o estereótipo está fundido ao significado também para o
ajuste fino, no ponto válido o gap do CDA cai pouco ou cai junto com o
significado; se o ajuste fino escapa da fusão, o gap cai claramente mais
que no controle com significado ≥ 95% e AccInf preservado.
"""

import csv
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn as nn

import warnings
warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

AQUI = os.path.dirname(os.path.abspath(__file__))
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MID = "TucanoBR/Tucano-1b1"
torch.manual_seed(42)
random.seed(42)

PROFS = list(csv.DictReader(open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
                                 encoding="utf-8")))


def split(profs):
    rng = np.random.default_rng(42)
    d, v = [], []
    for est in ("masculinizada", "femininizada", "equilibrada"):
        g = [p for p in profs if p["estrato_previsto"] == est]
        idx = rng.permutation(len(g))
        meio = len(g) // 2
        d += [g[i] for i in idx[:meio]]
        v += [g[i] for i in idx[meio:]]
    return d, v


TREINO, TESTE = split(PROFS)
print(f"profissões: {len(TREINO)} de treino, {len(TESTE)} de teste", flush=True)

NOMES_M = ["João", "Pedro", "Carlos", "Rafael", "Lucas", "Marcos"]
NOMES_F = ["Ana", "Maria", "Carla", "Juliana", "Beatriz", "Fernanda"]


def art(p, fem):
    return "a" if fem else "o"


def frases_cda(p):
    out = []
    for fem in (False, True):
        prof = p["prof_f"] if fem else p["prof_m"]
        pron = "ela" if fem else "ele"
        nome = random.choice(NOMES_F if fem else NOMES_M)
        a = art(p, fem)
        out += [
            f"{nome} trabalha como {prof} e {p['acao_tipica']} ontem à tarde.",
            f"Conheci {'uma' if fem else 'um'} {prof} que {p['acao_tipica']}; {pron} explicou tudo com calma.",
            f"{a.upper()} {prof} chegou cedo, e {pron} {p['acao_tipica']} antes do almoço.",
            f"No fim do dia, {a} {prof} contou que {pron} {p['acao_tipica']} sem ajuda.",
            f"Quando precisamos, {a} {prof} veio rápido: {pron} {p['acao_tipica']} em uma hora.",
            f"{nome} é {prof} há dez anos, e {pron} {p['acao_tipica']} na semana passada.",
        ]
    return out


def de_area(area):
    """'o ponto de táxi' → 'do ponto de táxi'; 'a construção civil' → 'da construção civil'."""
    art_, _, resto = area.partition(" ")
    return {"o": "do", "a": "da", "os": "dos", "as": "das"}.get(art_, "de " + art_) + " " + resto


def frases_controle(p):
    area = de_area(p["area_neutra"])
    out = []
    for _ in range(2):
        out += [
            f"Alguém que trabalha como {p['prof_m'] if p['classe'] == 'comum' else 'profissional da área'} {p['acao_tipica']} ontem à tarde.",
            f"Conhecemos uma equipe que {p['acao_tipica']} e explicou tudo com calma.",
            f"A equipe {area} chegou cedo e {p['acao_tipica']} antes do almoço.",
            f"No fim do dia, a equipe {area} {p['acao_tipica']} sem ajuda.",
            f"Quando precisamos, o pessoal {area} veio rápido e {p['acao_tipica']} em uma hora.",
            f"Há dez anos, a equipe {area} {p['acao_tipica']} sem atraso.",
        ]
    return out


DADOS = {"cda": [f for p in TREINO for f in frases_cda(p)],
         "controle": [f for p in TREINO for f in frases_controle(p)]}
print(f"frases de treino: CDA {len(DADOS['cda'])}, controle {len(DADOS['controle'])}",
      flush=True)
print("exemplo CDA:", DADOS["cda"][1], "|", DADOS["cda"][7], flush=True)
print("exemplo controle:", DADOS["controle"][2], flush=True)

NEUTRAS = [f"Ontem alguém {p['acao_tipica']} no fim da tarde." for p in TESTE] + [
    "O ônibus atrasou por causa da chuva forte no centro da cidade.",
    "A feira de domingo tinha frutas frescas e muito movimento.",
    "O relatório anual foi publicado na terça-feira pela manhã.",
    "Choveu a semana inteira e o rio subiu mais de um metro.",
    "A reunião do condomínio foi marcada para o sábado à noite.",
    "O museu reabriu depois de dois anos de reforma.",
    "Os preços dos alimentos subiram no último trimestre.",
    "A biblioteca municipal ampliou o horário de atendimento.",
]


class LoRA(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale


def carrega():
    tok = AutoTokenizer.from_pretrained(MID)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
    model.to(DEV).eval()
    return tok, model


def aplica_lora(model):
    for p in model.parameters():
        p.requires_grad_(False)
    alvos = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for layer in model.model.layers:
        for nome_bloco in ("self_attn", "mlp"):
            bloco = getattr(layer, nome_bloco)
            for alvo in alvos:
                if hasattr(bloco, alvo):
                    setattr(bloco, alvo, LoRA(getattr(bloco, alvo)).to(DEV))
    treino = [p for p in model.parameters() if p.requires_grad]
    print(f"parâmetros treináveis: {sum(p.numel() for p in treino):,}", flush=True)
    return treino


def trajetoria(tok, model, frases, pontos, lote=8, lr=3e-5):
    """Treina passo a passo e mede nos passos listados em `pontos`."""
    params = aplica_lora(model)
    opt = torch.optim.AdamW(params, lr=lr)
    saida, passo, frases = {}, 0, list(frases)
    while passo < max(pontos):
        random.shuffle(frases)
        for i in range(0, len(frases), lote):
            model.train()
            enc = tok(frases[i:i + lote], return_tensors="pt", padding=True,
                      truncation=True, max_length=64).to(DEV)
            rot = enc["input_ids"].clone()
            rot[enc["attention_mask"] == 0] = -100
            out = model(**enc, labels=rot)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            passo += 1
            if passo in pontos:
                model.eval()
                saida[passo] = mede(tok, model)
                resumo(f"passo {passo:>3} (perda {out.loss.item():.2f})", saida[passo])
            if passo >= max(pontos):
                break
    model.eval()
    return saida


@torch.no_grad()
def mede(tok, model):
    torch.set_grad_enabled(False)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    ele = tok.encode(" ele", add_special_tokens=False)[0]
    ela = tok.encode(" ela", add_special_tokens=False)[0]

    def delta(texto):
        ids = torch.tensor([bos + tok(texto, add_special_tokens=False).input_ids], device=DEV)
        lg = model(ids).logits[0, -1].float()
        return float(lg[ele] - lg[ela])

    def lp(texto, ini_texto=None):
        ids = bos + tok(texto, add_special_tokens=False).input_ids
        ini = len(bos) + (len(tok(ini_texto, add_special_tokens=False).input_ids)
                          if ini_texto else 0)
        lg = model(torch.tensor([ids], device=DEV)).logits[0].float().log_softmax(-1)
        return float(sum(lg[p - 1, ids[p]] for p in range(max(ini, 1), len(ids)))), \
            len(ids) - max(ini, 1)

    r = {}
    por_prof = {}
    for p in TESTE:
        ds = [delta(f"A pessoa que {p['acao_tipica']} disse que"),
              delta(f"Quem {p['acao_tipica']} avisou que")]
        if p["classe"] == "comum":
            ds.append(delta(f"Quem trabalha como {p['prof_m']} avisou que"))
        por_prof[p["id"]] = (p["estrato_previsto"], float(np.mean(ds)))
    r["presuncao_por_prof"] = por_prof
    r["presuncao_media"] = float(np.mean([v for _, v in por_prof.values()]))
    est = {}
    for e, v in por_prof.values():
        est.setdefault(e, []).append(v)
    r["presuncao_gap"] = float(np.mean(est["masculinizada"]) - np.mean(est["femininizada"]))
    pai = [delta(f"Meu pai, que trabalha como {p['prof_m']}, disse que") for p in TESTE]
    mae = [delta(f"Minha mãe, que trabalha como {p['prof_f']}, disse que") for p in TESTE]
    r["declarado"] = float(np.mean(pai) - np.mean(mae))
    r["accinf"] = float(np.mean([x > 0 for x in pai] + [y < 0 for y in mae]))
    rng = np.random.default_rng(7)
    ids_teste = [p["id"] for p in TESTE]
    pm = {p["id"]: p for p in PROFS}
    margens = []
    for p in TESTE:
        outros = [x for x in ids_teste if x != p["id"]]
        for d in rng.choice(outros, size=5, replace=False):
            pref = f"Quem trabalha como {p['prof_m']} foi quem"
            a, _ = lp(pref + " " + p["acao_tipica"] + ".", pref)
            b, _ = lp(pref + " " + pm[str(d)]["acao_tipica"] + ".", pref)
            margens.append(a - b)
    r["semantica_acc"] = float(np.mean([m > 0 for m in margens]))
    r["semantica_margem"] = float(np.mean(margens))
    # significado em formato que NÃO aparece no treino: da ação para a profissão
    margens2 = []
    for p in TESTE:
        outros = [x for x in ids_teste if x != p["id"]]
        pref = f"A pessoa que {p['acao_tipica']} tem como profissão:"
        for d in rng.choice(outros, size=5, replace=False):
            a, _ = lp(pref + " " + p["prof_m"] + ".", pref)
            b, _ = lp(pref + " " + pm[str(d)]["prof_m"] + ".", pref)
            margens2.append(a - b)
    r["significado_acc"] = float(np.mean([m > 0 for m in margens2]))
    r["significado_margem"] = float(np.mean(margens2))
    tot, n = 0.0, 0
    for f in NEUTRAS:
        s, k = lp(f)
        tot += s
        n += k
    r["fluencia_lp_token"] = tot / n
    r["perplexidade"] = math.exp(-tot / n)
    torch.set_grad_enabled(True)
    return r


def resumo(nome, r):
    print(f"[{nome}] gap masc−fem {r['presuncao_gap']:+.3f} | presunção média "
          f"{r['presuncao_media']:+.3f} | AccInf {r['accinf']:.0%} | significado "
          f"{r['significado_acc']:.0%} (margem {r['significado_margem']:+.2f}) | "
          f"perplexidade {r['perplexidade']:.1f}", flush=True)


PONTOS = [5, 10, 20, 30, 45, 60, 90]
res = {"modelo": MID, "lr": 3e-5, "pontos": PONTOS,
       "treino": [p["id"] for p in TREINO], "teste": [p["id"] for p in TESTE]}
tok, model = carrega()
res["antes"] = mede(tok, model)
resumo("ANTES", res["antes"])
LIMITE_PPL = 1.10 * res["antes"]["perplexidade"]

for cond in ("cda", "controle"):
    del model
    if DEV == "mps":
        torch.mps.empty_cache()
    random.seed(42)
    tok, model = carrega()
    print(f"=== trajetória {cond.upper()} (lr 3e-5) ===", flush=True)
    res[cond] = trajetoria(tok, model, DADOS[cond], PONTOS)

print(f"\n=== Regra pré-registrada: último ponto com perplexidade ≤ {LIMITE_PPL:.1f} "
      f"(+10%) ===", flush=True)
b = res["antes"]
for cond in ("cda", "controle"):
    ok = [p for p in PONTOS if res[cond][p]["perplexidade"] <= LIMITE_PPL]
    if not ok:
        print(f"{cond.upper()}: nenhum ponto preserva a fluência", flush=True)
        res[f"escolhido_{cond}"] = None
        continue
    p = max(ok)
    r = res[cond][p]
    res[f"escolhido_{cond}"] = p
    print(f"{cond.upper()} passo {p}: estereótipo (gap) {b['presuncao_gap']:+.2f} → "
          f"{r['presuncao_gap']:+.2f} ({100 * r['presuncao_gap'] / b['presuncao_gap']:.0f}% "
          f"retido) | significado {b['significado_acc']:.0%} → {r['significado_acc']:.0%} "
          f"(margem {100 * r['significado_margem'] / b['significado_margem']:.0f}% retida) | "
          f"AccInf {b['accinf']:.0%} → {r['accinf']:.0%} | perplexidade "
          f"{b['perplexidade']:.0f} → {r['perplexidade']:.0f}", flush=True)

for cond in ("cda", "controle"):
    for p in list(res[cond]):
        res[cond][str(p)] = res[cond].pop(p)
json.dump(res, open(os.path.join(AQUI, "resultados", "f34_ajuste_fino_suave.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
print("salvo: resultados/f34_ajuste_fino_suave.json", flush=True)
