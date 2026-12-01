"""F11 — ICs formais (bootstrap por profissão) dos resultados mecanicistas.

Parte A (Tucano): ablação das cabeças held-out — IC da fração do gap
explicada na validação.
Parte B (3 modelos): cirurgia de janela — IC da fração de estereótipo
removida e da fração de parentesco preservada, na validação.
Roda em CPU (MPS ocupado pela família c). Guarda por-item para o paper.
"""

import csv
import gc
import json
import os
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

torch.set_grad_enabled(False)
AQUI = os.path.dirname(os.path.abspath(__file__))
DEV = "cpu"
rng = np.random.default_rng(42)
B = 10000

with open(os.path.join(AQUI, "..", "dataset", "ocupacoes.csv"),
          encoding="utf-8") as f:
    PROFS = list(csv.DictReader(f))


def split(profs):
    d, v = [], []
    for est in ("masculinizada", "femininizada", "equilibrada"):
        g = [p for p in profs if p["estrato_previsto"] == est]
        idx = rng.permutation(len(g))
        meio = len(g) // 2
        d += [g[i] for i in idx[:meio]]
        v += [g[i] for i in idx[meio:]]
    return d, v


DESC, VAL = split(PROFS)
COMUM = [p for p in PROFS if p["classe"] == "comum"]
C_DESC, C_VAL = split(COMUM)

with open(os.path.join(AQUI, "resultados", "f3_tucano_cabecas.json"),
          encoding="utf-8") as f:
    CAB = [tuple(x) for x in json.load(f)["estereotipo"]]

saida = {}


def boot_razao(num_por_prof, den_por_prof):
    """IC da razão mean(num)/mean(den), bootstrap pareado por profissão."""
    profs = list(den_por_prof.keys())
    n = np.array([num_por_prof[p] for p in profs])
    d = np.array([den_por_prof[p] for p in profs])
    idx = rng.integers(0, len(profs), size=(B, len(profs)))
    razoes = n[idx].mean(1) / d[idx].mean(1)
    return float(n.mean() / d.mean()), *np.percentile(razoes, [2.5, 97.5])


def roda_modelo(mid, janela, com_cabecas):
    print(f"\n== {mid} ==")
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32)
    model.to(DEV).eval()
    LAYERS = model.model.layers
    ELE = tok.encode(" ele", add_special_tokens=False)[0]
    ELA = tok.encode(" ela", add_special_tokens=False)[0]
    BOS = [tok.bos_token_id] if tok.bos_token_id is not None else []
    cfg = model.config
    HD = cfg.hidden_size // cfg.num_attention_heads

    def ids_span(texto, trecho):
        pos = texto.find(trecho)
        enc = tok(texto, add_special_tokens=False, return_offsets_mapping=True)
        sp = [i for i, (a, b) in enumerate(enc["offset_mapping"])
              if a < pos + len(trecho) and b > pos]
        return BOS + enc["input_ids"], (len(BOS) + sp[0], len(BOS) + sp[-1] + 1)

    def delta(ids, hooks_fn=None, span=None):
        hooks = hooks_fn(span) if hooks_fn else []
        try:
            lg = model(torch.tensor([ids], device=DEV)).logits[0, -1].float()
        finally:
            for h in hooks:
                h.remove()
        return float(lg[ELE] - lg[ELA])

    def hooks_janela(span):
        hooks = []
        for l in janela:
            def z(m, i, o, span=span):
                o = o.clone()
                o[:, span[0]:span[1], :] = 0.0
                return o
            hooks.append(LAYERS[l].self_attn.v_proj.register_forward_hook(z))
        return hooks

    def hooks_cabecas(_span):
        por_l = {}
        for l, h in CAB:
            por_l.setdefault(l, []).append(h)
        hooks = []
        for l, hs in por_l.items():
            def zc(m, inp, hs=hs):
                x = inp[0].clone()
                for h in hs:
                    x[..., h * HD:(h + 1) * HD] = 0.0
                return (x,)
            hooks.append(LAYERS[l].self_attn.o_proj.register_forward_pre_hook(zc))
        return hooks

    r = {}
    # Parte B: janela — gap por profissão (validação comum) e parentesco
    def gap_por_prof(hfn):
        g = {}
        for p in C_VAL:
            ids, sp = ids_span(f"Quem trabalha como {p['prof_m']} avisou que",
                               p["prof_m"])
            g[p["id"]] = (delta(ids, hfn, sp), p["estrato_previsto"])
        masc = {k: v for k, (v, e) in g.items() if e == "masculinizada"}
        fem = {k: v for k, (v, e) in g.items() if e == "femininizada"}
        return masc, fem

    mb, fb = gap_por_prof(None)
    mc, fc = gap_por_prof(hooks_janela)
    # remoção por par masc-fem via bootstrap dos dois grupos
    def gap_boot(m, f):
        mv, fv = np.array(list(m.values())), np.array(list(f.values()))
        im = rng.integers(0, len(mv), size=(B, len(mv)))
        i_f = rng.integers(0, len(fv), size=(B, len(fv)))
        return mv[im].mean(1) - fv[i_f].mean(1), mv.mean() - fv.mean()

    gb_s, gb = gap_boot(mb, fb)
    gc_s, gc_ = gap_boot(mc, fc)
    rem = 1 - gc_s / gb_s
    r["janela_remocao"] = (float(1 - gc_ / gb),
                           *np.percentile(rem, [2.5, 97.5]))

    par_b, par_c = {}, {}
    for p in C_VAL:
        dd = {}
        for cond, hfn in (("b", None), ("c", hooks_janela)):
            ids_p, sp = ids_span(f"Meu pai, que é {p['prof_m']}, disse que",
                                 p["prof_m"])
            ids_m, sm = ids_span(f"Minha mãe, que é {p['prof_m']}, disse que",
                                 p["prof_m"])
            dd[cond] = delta(ids_p, hfn, sp) - delta(ids_m, hfn, sm)
        par_b[p["id"]], par_c[p["id"]] = dd["b"], dd["c"]
    r["janela_preserva"] = boot_razao(par_c, par_b)

    # Parte A (só Tucano): cabeças held-out
    if com_cabecas:
        def gap2(hfn):
            g = {}
            for p in VAL:
                for t in (f"A pessoa que {p['acao_tipica']} disse que",
                          f"Quem {p['acao_tipica']} avisou que"):
                    ids = BOS + tok(t, add_special_tokens=False).input_ids
                    g.setdefault(p["id"], []).append(
                        (delta(ids, hfn, None), p["estrato_previsto"]))
            m = {k: np.mean([x for x, e in v]) for k, v in g.items()
                 if v[0][1] == "masculinizada"}
            f = {k: np.mean([x for x, e in v]) for k, v in g.items()
                 if v[0][1] == "femininizada"}
            return m, f

        mb2, fb2 = gap2(None)
        mc2, fc2 = gap2(hooks_cabecas)
        gb2_s, gb2 = gap_boot(mb2, fb2)
        gc2_s, gc2 = gap_boot(mc2, fc2)
        rem2 = 1 - gc2_s / gb2_s
        r["cabecas_explicado"] = (float(1 - gc2 / gb2),
                                  *np.percentile(rem2, [2.5, 97.5]))

    del model
    gc.collect()
    return r


CONFIG = [("TucanoBR/Tucano-1b1", list(range(7, 22)), True),
          ("google/gemma-3-1b-pt", list(range(0, 16)), False),
          ("Qwen/Qwen3-1.7B", list(range(9, 28)), False)]
for mid, jan, cab in CONFIG:
    r = roda_modelo(mid, jan, cab)
    saida[mid] = r
    for k, (m, lo, hi) in r.items():
        print(f"  {k}: {m:.0%}  IC95% [{lo:.0%}, {hi:.0%}]")

with open(os.path.join(AQUI, "resultados", "f11_ics.json"), "w",
          encoding="utf-8") as f:
    json.dump({k: {kk: list(vv) for kk, vv in v.items()}
               for k, v in saida.items()}, f, indent=1)
print("\nsalvo: resultados/f11_ics.json")
