"""Contrafactuais de T17/T18 (f52b, cabeças): k = 5 e 20 em vez de 10; zerar em vez de média;
percentil 99 em vez de 95; limiar 60% → 50/70%; critério de preservação do f39 (troca ≥ 95%) aplicado
às cabeças; Holm sobre 4 em vez de 2; posição do dentista; comparação com embaralhados.
Uso: python3 -I cf_f52b.py <pasta_pesquisa>
"""
import json, os, sys
import numpy as np

P = sys.argv[1]
RES = os.path.join(P, "analise", "resultados", "f52b")
ARQ = [("Tucano-1b1", "f52b_tucano-1b1.json"), ("Qwen3-1.7B", "f52b_qwen3-1_7b.json"), ("Gemma-3-1B", "f52b_gemma-3-1b-pt.json"), ("Llama-3.1-8B", "f52b_meta-llama-3_1-8b.json")]


def _postos_medios(v):
    # Postos com média nos empates (correção de 30/11/2026, auditoria A04):
    # argsort duplo dava postos arbitrários a valores iguais.
    v = np.asarray(v, dtype=float)
    ordem = np.argsort(v, kind="mergesort")
    postos = np.empty(len(v), dtype=float)
    postos[ordem] = np.arange(len(v), dtype=float)
    i = 0
    vs = v[ordem]
    while i < len(vs):
        j = i
        while j + 1 < len(vs) and vs[j + 1] == vs[i]:
            j += 1
        if j > i:
            postos[ordem[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return postos


def spearman(x, y):
    rx = _postos_medios(x); ry = _postos_medios(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx ** 2).sum() * (ry ** 2).sum()))


for nome, arq in ARQ:
    d = json.load(open(os.path.join(RES, arq), encoding="utf-8"))
    print("\n" + "=" * 70 + f"\n{nome}  (n cabeças {d['n_cabecas']}; base teste assoc {d['teste_base']['assoc']:+.3f}; base escolha {d['escolha_base_assoc']:+.3f})")
    base_pp = d["teste_base"]["por_prof"]; profs = list(base_pp)
    print(f"  {'k|ablação':<14} {'retida':>7} {'IC':>16} {'na escolha':>10} {'troca':>6} {'accinf':>6} | ≤40&IC≤55 | ≤50 | ≤30 | troca≥95 (f39) | ordem antes×depois | p vs sorteios (95/99)")
    for k in ("k1", "k5", "k10", "k20"):
        for abl in ("media", "zero"):
            key = f"{k}|{abl}"
            if key not in d["teste"]: continue
            e = d["teste"][key]
            pres = d["preservacao"].get(k, {})
            ret = e["assoc_retida"]; ic = e.get("assoc_ic", [np.nan, np.nan])
            ctrl = d["controles_sorteio"].get(k, {}).get("retidas", [])
            p_emp = (sum(c <= ret for c in ctrl) + 1) / (len(ctrl) + 1) if ctrl else np.nan
            p95 = np.percentile(ctrl, 5) if ctrl else np.nan; p99 = np.percentile(ctrl, 1) if ctrl else np.nan
            ordem = spearman([base_pp[p] for p in profs], [e["por_prof"][p] for p in profs]) if "por_prof" in e else np.nan
            print(f"  {key:<14} {ret:>7.1f} [{ic[0]:>6.1f},{ic[1]:>6.1f}] {e.get('retida_na_escolha', np.nan):>10.1f} {pres.get('troca_retida', np.nan):>6.1f} {pres.get('accinf', np.nan):>6.3f} | "
                  f"{str(ret <= 40 and ic[1] <= 55):<9} | {str(ret <= 50):<4} | {str(ret <= 30):<5} | {str(pres.get('troca_retida', 0) >= 95):<14} | {ordem:+.2f} | "
                  f"p={p_emp:.4f} 5ºpct {p95:.1f} 1ºpct {p99:.1f} supera p99: {ret < p99}")
    # reamostra
    for k in ("k10",):
        e = d["teste"].get(f"{k}|reamostra", {})
        print(f"  k10|reamostra média {e.get('assoc_retida', np.nan):.1f} faixa {e.get('faixa_sementes')}; sementes com retida < 100: {sum(v < 100 for v in e.get('por_semente', []))}/{len(e.get('por_semente', []))}")
    emb = d.get("embaralhados_k10", {})
    print(f"  embaralhados k10: mediana {emb.get('mediana', np.nan):.1f}, mín {min(emb.get('retidas', [np.nan])):.1f}, quantos < retida das escolhidas ({d['teste']['k10|media']['assoc_retida']:.1f}): {sum(v < d['teste']['k10|media']['assoc_retida'] for v in emb.get('retidas', []))}/{len(emb.get('retidas', []))}")
    print(f"  criterio_k10 (arquivo): {d.get('criterio_k10')}")
    # redução por profissão k10|media: quantas profissões masculinizadas ficaram < 0 e femininizadas > 0 (inversão = destruição?)
    e = d["teste"]["k10|media"]["por_prof"]
    masc = [p for p in profs if p.startswith("m")]; fem = [p for p in profs if p.startswith("f")]
    print(f"  k10|media por profissão: masc média antes {np.mean([base_pp[p] for p in masc]):+.2f} → {np.mean([e[p] for p in masc]):+.2f}; fem {np.mean([base_pp[p] for p in fem]):+.2f} → {np.mean([e[p] for p in fem]):+.2f}; "
          f"dp entre profissões {np.std([base_pp[p] for p in profs]):.2f} → {np.std([e[p] for p in profs]):.2f}")
    # camadas das escolhidas
    esc = d["escolhidas"]["10"] if "10" in d["escolhidas"] else d["escolhidas"].get(10)
    print(f"  camadas das 10 escolhidas: {sorted(c for c, h in esc)}; cabeças que aumentam (top): {d['aumentam_associacao'][:3]}")
    # sobreposição k5 ⊂ k10 ⊂ k20?
    e5 = set(map(tuple, d["escolhidas"]["5"])); e10 = set(map(tuple, d["escolhidas"]["10"])); e20 = set(map(tuple, d["escolhidas"]["20"]))
    print(f"  aninhamento: k5⊂k10 {e5 <= e10}; k10⊂k20 {e10 <= e20}")

print("\n--- Holm: p = 0,001 (piso) nos 4 modelos; Holm sobre 2 (Qwen+Tucano) = 0,002; sobre 3 = 0,003; sobre 4 = 0,004: nenhum cruza 0,05 ---")
