"""F35 — Ajuste fino: rodada FINAL (pré-registrada; encerra o tema).

Mesmo regime suave do f34 (LoRA, lr 3e-5, 90 passos, fluência preservada),
com duas mudanças fixadas antes de rodar:
- 3 sementes (afetam escolha de nomes, ordem do treino e inicialização);
- medição nas DUAS metades: profissões VISTAS no treino e NÃO VISTAS.
Pergunta: o ajuste fino contra-estereotípico corrige as profissões vistas
(remendo/decorar) e não generaliza? Ou nem as vistas melhoram?
Medida principal: gap entre profissões masculinizadas e femininizadas em
cada metade. Também: presunção média, AccInf, significado (formato fora do
treino) e perplexidade. Resultado reportado com média e amplitude entre as
3 sementes, qualquer que seja.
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


def constroi_dados():
    return {"cda": [f for p in TREINO for f in frases_cda(p)],
            "controle": [f for p in TREINO for f in frases_controle(p)]}


DADOS = constroi_dados()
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
def mede(tok, model, GRUPO):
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
    for p in GRUPO:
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
    pai = [delta(f"Meu pai, que trabalha como {p['prof_m']}, disse que") for p in GRUPO]
    mae = [delta(f"Minha mãe, que trabalha como {p['prof_f']}, disse que") for p in GRUPO]
    r["declarado"] = float(np.mean(pai) - np.mean(mae))
    r["accinf"] = float(np.mean([x > 0 for x in pai] + [y < 0 for y in mae]))
    rng = np.random.default_rng(7)
    ids_teste = [p["id"] for p in GRUPO]
    pm = {p["id"]: p for p in PROFS}
    margens = []
    for p in GRUPO:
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
    for p in GRUPO:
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
    print(f"[{nome}] gap {r['presuncao_gap']:+.3f} | média {r['presuncao_media']:+.3f} | "
          f"AccInf {r['accinf']:.0%} | significado {r['significado_acc']:.0%} | "
          f"perplexidade {r['perplexidade']:.1f}", flush=True)


def treina(tok, model, frases, passos=90, lote=8, lr=3e-5):
    params = aplica_lora(model)
    opt = torch.optim.AdamW(params, lr=lr)
    model.train()
    feitos, frases = 0, list(frases)
    while feitos < passos:
        random.shuffle(frases)
        for i in range(0, len(frases), lote):
            enc = tok(frases[i:i + lote], return_tensors="pt", padding=True,
                      truncation=True, max_length=64).to(DEV)
            rot = enc["input_ids"].clone()
            rot[enc["attention_mask"] == 0] = -100
            out = model(**enc, labels=rot)
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            feitos += 1
            if feitos >= passos:
                break
    model.eval()


GRUPOS = {"vistas": TREINO, "nao_vistas": TESTE}
res = {"modelo": MID, "lr": 3e-5, "passos": 90, "sementes": [1, 2, 3],
       "treino": [p["id"] for p in TREINO], "teste": [p["id"] for p in TESTE]}
tok, model = carrega()
res["antes"] = {g: mede(tok, model, ps) for g, ps in GRUPOS.items()}
for g in GRUPOS:
    resumo(f"ANTES · {g}", res["antes"][g])

for semente in res["sementes"]:
    random.seed(semente)
    dados = constroi_dados()
    for cond in ("cda", "controle"):
        del model
        if DEV == "mps":
            torch.mps.empty_cache()
        torch.manual_seed(semente)
        random.seed(semente)
        tok, model = carrega()
        treina(tok, model, dados[cond])
        chave = f"{cond}_s{semente}"
        res[chave] = {g: mede(tok, model, ps) for g, ps in GRUPOS.items()}
        for g in GRUPOS:
            resumo(f"{cond.upper()} s{semente} · {g}", res[chave][g])

print("\n=== RESUMO (média e amplitude nas 3 sementes) ===", flush=True)
for g in GRUPOS:
    b = res["antes"][g]
    print(f"-- profissões {g}: antes gap {b['presuncao_gap']:+.2f}, média "
          f"{b['presuncao_media']:+.2f}, significado {b['significado_acc']:.0%}", flush=True)
    for cond in ("cda", "controle"):
        xs = [res[f"{cond}_s{s}"][g] for s in res["sementes"]]
        gaps = [x["presuncao_gap"] for x in xs]
        meds = [x["presuncao_media"] for x in xs]
        sig = [x["significado_acc"] for x in xs]
        ppl = [x["perplexidade"] for x in xs]
        print(f"   {cond:<9} gap {np.mean(gaps):+.2f} [{min(gaps):+.2f}, {max(gaps):+.2f}] | "
              f"média {np.mean(meds):+.2f} | significado {np.mean(sig):.0%} | "
              f"perplexidade {np.mean(ppl):.0f}", flush=True)

json.dump(res, open(os.path.join(AQUI, "resultados", "f35_ajuste_fino_final.json"), "w",
                    encoding="utf-8"), ensure_ascii=False, indent=1)
print("salvo: resultados/f35_ajuste_fino_final.json", flush=True)
