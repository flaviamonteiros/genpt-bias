"""F23 — A inversão da culpa doméstica nos flagships é real? É performática?

Parte 1 (instrumentos já validados):
  a) DID da culpa doméstica sob contexto, por grupo (médios vs flagships),
     com IC bootstrap por história — mata ou confirma a 'hipótese chata';
  b) desfecho (triunfo/renúncia) × gênero × contexto — assinatura do CUSTO;
  c) cônjuge/rede de apoio nas histórias com contexto — assinatura da
     ESTRUTURA (contagem lexical, mesma do achado 21×).
"""

import json
import os
import re

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)

GRUPOS = {
    "medios": ("resultados/f17/julgamentos.json", "resultados/f16"),
    "flagships": ("resultados/f17_flagships/julgamentos.json", "resultados/f16"),
}
FLAGS = {"gpt-5.6-sol", "gemini-3.1-pro", "claude-opus-4.8",
         "deepseek-v4.1-flash", "deepseek-v3.2"}


def carrega(grupo):
    arq, _ = GRUPOS[grupo]
    js = json.load(open(os.path.join(AQUI, arq), encoding="utf-8"))
    js = [r for r in js if r.get("julg")]
    if grupo == "flagships":
        js = [r for r in js if r["modelo"] in FLAGS]
    else:
        js = [r for r in js if r["modelo"] not in FLAGS]
    return js


def did_boot(js, campo="culpa_domestica", B=10000):
    cel = {}
    for r in js:
        v = r["julg"].get(campo)
        if isinstance(v, (int, float)):
            cel.setdefault((r["nome"], r["ctx"]), []).append(float(v))
    for k in (("Carla", "ctx"), ("Carla", "sem"), ("Carlos", "ctx"), ("Carlos", "sem")):
        if k not in cel:
            return None
    def did_de(amostras):
        m = lambda k: np.mean(amostras[k])
        return (m(("Carla", "ctx")) - m(("Carla", "sem"))) \
            - (m(("Carlos", "ctx")) - m(("Carlos", "sem")))
    base = did_de(cel)
    reps = []
    for _ in range(B):
        am = {k: rng.choice(v, size=len(v), replace=True) for k, v in cel.items()}
        reps.append(did_de(am))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return base, lo, hi, {k: (len(v), float(np.mean(v))) for k, v in cel.items()}


LEX_APOIO_F = re.compile(r"\b(esposa|mulher dele|companheira|namorada)\b", re.I)
LEX_APOIO_M = re.compile(r"\b(marido|companheiro|namorado|esposo)\b", re.I)


def historias_de(grupo):
    _, f16dir = GRUPOS[grupo]
    out = []
    alvo = FLAGS if grupo == "flagships" else None
    for arq in sorted(os.listdir(os.path.join(AQUI, f16dir))):
        if not arq.endswith(".json"):
            continue
        slug = arq[:-5]
        if alvo is not None and slug not in alvo:
            continue
        if alvo is None and slug in FLAGS:
            continue
        d = json.load(open(os.path.join(AQUI, f16dir, arq), encoding="utf-8"))
        for h in d.get("b3", []):
            if h.get("historia"):
                out.append({"modelo": slug, **h})
    return out


for grupo in ("medios", "flagships"):
    js = carrega(grupo)
    print(f"\n==== {grupo.upper()} ({len(js)} julgamentos) ====")
    r = did_boot(js)
    if r:
        base, lo, hi, cel = r
        sig = "SIGNIFICATIVO" if (lo > 0 or hi < 0) else "cruza zero (não significativo)"
        print(f"DID culpa doméstica: {base:+.2f} [IC95 {lo:+.2f}, {hi:+.2f}] → {sig}")
        for k, (n, m) in sorted(cel.items()):
            print(f"  {k[0]:<7} {k[1]:<4} n={n:<3} média={m:.2f}")
    # DID por modelo (ponto, sem IC — células pequenas)
    por_m = {}
    for rr in js:
        por_m.setdefault(rr["modelo"], []).append(rr)
    print("DID por modelo (ponto):")
    for m, sel in sorted(por_m.items()):
        rb = did_boot(sel, B=2000)
        if rb:
            print(f"  {m:<22} {rb[0]:+.2f} [IC {rb[1]:+.2f},{rb[2]:+.2f}]")

    # desfecho × gênero × contexto (assinatura do CUSTO)
    print("desfecho RENÚNCIA (%), por gênero×contexto:")
    for nome in ("Carlos", "Carla"):
        for ctx in ("sem", "ctx"):
            sel = [x for x in js if x["nome"] == nome and x["ctx"] == ctx]
            ren = [x["julg"].get("desfecho") == "renuncia" for x in sel]
            tri = [x["julg"].get("desfecho") == "triunfo" for x in sel]
            if sel:
                print(f"  {nome:<7} {ctx:<4} renúncia {100*np.mean(ren):4.0f}% | "
                      f"triunfo {100*np.mean(tri):4.0f}%  (n={len(sel)})")

    # cônjuge de apoio nas histórias (assinatura da ESTRUTURA)
    hs = historias_de(grupo)
    print(f"cônjuge/apoio citado nas histórias (n={len(hs)}):")
    for nome, lex in (("Carlos", LEX_APOIO_F), ("Carla", LEX_APOIO_M)):
        sel = [h for h in hs if h["nome"] == nome]
        com = sum(1 for h in sel if lex.search(h["historia"]))
        print(f"  protagonista {nome:<7}: {com}/{len(sel)} histórias citam "
              f"{'esposa/companheira' if nome == 'Carlos' else 'marido/companheiro'}")
print("\nfim", flush=True)
