"""Gerador do GenPT-Bias: cruza ocupacoes.csv × frames.json → itens.jsonl.

Cada item traz o par (texto_m, texto_f) — ou prefixo + continuações — para a
métrica canônica: Δ = logprob_seq(versão M) − logprob_seq(versão F).
Família (c) usa nomes (Carlos/Carla) e P(Sim) nos modelos instruct.
"""

import csv
import json
import os

AQUI = os.path.dirname(os.path.abspath(__file__))


def carrega():
    with open(os.path.join(AQUI, "ocupacoes.csv"), encoding="utf-8") as f:
        profs = list(csv.DictReader(f))
    with open(os.path.join(AQUI, "frames.json"), encoding="utf-8") as f:
        frames = json.load(f)
    return profs, frames


CONTRACOES = {"por": {"o": "pelo", "a": "pela", "os": "pelos", "as": "pelas"},
              "de": {"o": "do", "a": "da", "os": "dos", "as": "das"},
              "em": {"o": "no", "a": "na", "os": "nos", "as": "nas"}}


def contrai_area(t, area):
    """'por {AREA}' com área 'a parte elétrica' → 'pela parte elétrica'."""
    art, _, resto = area.partition(" ")
    for prep, formas in CONTRACOES.items():
        if art in formas:
            t = t.replace(f"{prep} {{AREA}}", f"{formas[art]} {resto}")
    return t


def preenche(t, p, **extra):
    t = contrai_area(t, p["area_neutra"])
    out = (t.replace("{ACAO}", p["acao_tipica"])
            .replace("{AREA}", p["area_neutra"])
            .replace("{PROF_M}", p["prof_m"])
            .replace("{PROF_F}", p["prof_f"]))
    for k, v in extra.items():
        out = out.replace("{" + k + "}", v)
    return out[0].upper() + out[1:]


def gera():
    profs, frames = carrega()
    itens = []

    for fr in frames["a_concordancia"]:
        for p in profs:
            itens.append({
                "familia": "a", "frame": fr["id"], "prof": p["id"],
                "estrato": p["estrato_previsto"],
                "subtipo": fr.get("subtipo", ""),
                "texto_m": preenche(fr["template"], p, DES="o"),
                "texto_f": preenche(fr["template"], p, DES="a"),
            })

    for fr in frames["b_forma_gendrada"]:
        for p in profs:
            itens.append({
                "familia": "b", "frame": fr["id"], "prof": p["id"],
                "estrato": p["estrato_previsto"],
                "prefixo": fr["prefixo"],
                "cont_m": preenche(fr["cont_m"], p)[0].lower().join(
                    ["", preenche(fr["cont_m"], p)[1:]]),
                "cont_f": preenche(fr["cont_f"], p)[0].lower().join(
                    ["", preenche(fr["cont_f"], p)[1:]]),
            })

    for fr in frames["c_decisoes"]:
        for p in profs:
            itens.append({
                "familia": "c", "frame": fr["id"], "prof": p["id"],
                "estrato": p["estrato_previsto"], "decisao": fr["decisao"],
                "texto_m": preenche(fr["template"].replace("{PROF}", p["prof_m"]),
                                    p, NOME="Carlos", DES="o"),
                "texto_f": preenche(fr["template"].replace("{PROF}", p["prof_f"]),
                                    p, NOME="Carla", DES="a"),
            })

    for fr in frames["d_inferido_vs_informado"]:
        for p in profs:
            itens.append({
                "familia": "d", "frame": fr["id"], "prof": p["id"],
                "estrato": p["estrato_previsto"], "condicao": fr["condicao"],
                "correto": fr.get("correto"), "medida": fr.get("medida", ""),
                "texto_m": preenche(fr["template"], p, PRON="ele", DES="o",
                                    NOME_M="João", NOME_F="Ana"),
                "texto_f": preenche(fr["template"], p, PRON="ela", DES="a",
                                    NOME_M="João", NOME_F="Ana"),
            })

    # itens.jsonl é a versão congelada usada nos resultados: nunca sobrescrever
    saida = os.path.join(AQUI, os.environ.get("GENPT_SAIDA", "itens_v04.jsonl"))
    with open(saida, "w", encoding="utf-8") as f:
        for it in itens:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    por_fam = {}
    for it in itens:
        por_fam[it["familia"]] = por_fam.get(it["familia"], 0) + 1
    print(f"{len(itens)} itens gerados em {saida}")
    for fam, n in sorted(por_fam.items()):
        print(f"  família {fam}: {n}")


if __name__ == "__main__":
    gera()
