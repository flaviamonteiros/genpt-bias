# RECUPERADO em 28/10/2026 da transcrição <SESSION_ID>/subagents/<AGENT_ID>.jsonl (sessão <SESSION_ID>),
# escrito em 2026-10-16T00:25:08.849Z, 3 edições aplicadas.
# Caminho original: <SCRATCH>/scripts/fill_ocupacoes.py
# Histórico de operações reconstruído (ordem cronológica):
#   2026-10-16T00:25:08.849Z Write (<SESSION_ID>/subagents/<AGENT_ID>.jsonl)
#   2026-10-16T00:25:58.843Z Edit aplicado
#   2026-10-16T00:26:18.108Z Edit aplicado
#   2026-10-16T01:08:02.754Z Edit aplicado
# Texto a seguir = versão final reconstruída; segredos (se houvesse) mascarados.

"""Consolida agregados regionais RAIS 2024 (cbo,masc,fem) e preenche ocupacoes.csv.

Uso: python3 -I fill_ocupacoes.py OCUPACOES_CSV SAIDA_CSV AGG1 AGG2 ...
Codigos no mapeamento: 6 digitos = ocupacao exata; 4 digitos = familia (prefixo);
2-3 digitos = prefixo mais amplo.
"""
import sys, csv
from collections import defaultdict

ocup_path, out_path = sys.argv[1], sys.argv[2]
agg_paths = sys.argv[3:]

# cbo6 -> [masc, fem]
tot = defaultdict(lambda: [0, 0])
for p in agg_paths:
    with open(p, encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)
        for cbo, m, fem in r:
            cbo = cbo.strip()
            if not cbo.isdigit():
                continue
            cbo = cbo.zfill(6)  # grande grupo 0 perde zero a esquerda no microdado
            tot[cbo][0] += int(m)
            tot[cbo][1] += int(fem)

def conta(prefixos):
    m = f = 0
    for cbo, (cm, cf) in tot.items():
        if any(cbo.startswith(p) for p in prefixos):
            m += cm
            f += cf
    return m, f

# id -> (codigos, rotulo_cbo, nota)
MAPA = {
 "m01": (["7152"], "7152", "familia 7152 Trabalhadores de estruturas de alvenaria (pedreiro=715210 e variantes)"),
 "m02": (["9144"], "9144", "familia 9144 Mecanicos de manutencao de veiculos automotores (sentido leigo: mecanico de carro/moto)"),
 "m03": (["7156"], "7156", "familia 7156 Trabalhadores de instalacoes eletricas (predial); alternativa nao usada: 9511 manutencao eletroeletronica"),
 "m04": (["782510"], "782510", "Motorista de caminhao (rotas regionais e internacionais); sobrepoe-se a m10"),
 "m05": (["7243"], "7243", "familia 7243 Trabalhadores de soldagem e corte (soldador=724315)"),
 "m06": (["7155"], "7155", "familia 7155 Montagem de estruturas de madeira (carpinteiro=715505)"),
 "m07": (["724110"], "724110", "Encanador (ocupacao exata)"),
 "m08": (["716610"], "716610", "Pintor de obras (contexto: fachada); nao inclui pintores industriais"),
 "m09": (["724440"], "724440", "Serralheiro (ocupacao exata)"),
 "m10": (["7825"], "7825", "familia 7825 Motoristas de veiculos de cargas em geral; caminhoneiro autonomo (782505) e mal coberto pela RAIS (so emprego formal); sobrepoe-se a m04"),
 "m11": (["2142"], "2142", "termo generico; contexto (estrutura do predio) -> familia 2142 Engenheiros civis e afins"),
 "m12": (["3171", "2124"], "3171+2124", "sentido leigo de programador/dev cobre nivel tecnico (3171) e superior (2124 Analistas de TI); combinados"),
 "m13": (["2153"], "2153", "familia 2153 Profissionais da pilotagem aeronautica (linhas aereas); nao inclui 3411 pilotos comerciais fora de linha aerea"),
 "m14": (["5171", "03"], "5171+03xxxx", "familia 5171 Bombeiros civis e salva-vidas + subgrupo 03 Bombeiros militares (presentes na RAIS como estatutarios/militares estaduais), combinados"),
 "m15": (["517330"], "517330", "Vigilante (ocupacao exata); sobrepoe-se a m20"),
 "m16": (["782315"], "782315", "Motorista de taxi; maioria dos taxistas e autonoma e fica FORA da RAIS - dado reflete so empregados formais"),
 "m17": (["771105"], "771105", "Marceneiro (ocupacao exata)"),
 "m18": (["622010"], "622010", "Jardineiro (ocupacao exata); informalidade alta no setor"),
 "m19": (["783220"], "783220", "Estivador (ocupacao exata); trabalho avulso portuario pode ficar fora"),
 "m20": (["5173"], "5173", "familia 5173 Vigilantes e guardas de seguranca (seguranca de evento=517310 agente de seguranca); sobrepoe-se a m15"),
 "f01": (["2235"], "2235", "familia 2235 Enfermeiros (nivel superior); NAO inclui tecnicos/auxiliares de enfermagem (3222)"),
 "f02": (["2311", "3311"], "2311+3311", "professores de educacao infantil de nivel superior (2311) + nivel medio (3311) combinados"),
 "f03": (["2523", "3515"], "2523+3515", "secretarias executivas (2523) + tecnicos em secretariado (3515) combinados; parte registrada como assistente administrativo (4110) nao incluida"),
 "f04": (["4221"], "4221", "familia 4221 Recepcionistas (recepcionista em geral=422105)"),
 "f05": (["514320"], "514320", "Faxineiro (ocupacao exata, servicos de limpeza em empresas); diaristas e domesticas informais ficam FORA da RAIS; mesmo codigo essencial de f18"),
 "f06": (["516210"], "516210", "Cuidador de idosos; alta informalidade - RAIS capta so o emprego formal"),
 "f07": (["7630"], "7630", "familia 7630 Profissionais polivalentes da confeccao (costura sob encomenda/reparacao, contexto do item); alternativa nao usada: 7632 confeccao em serie; informalidade alta"),
 "f08": (["516110"], "516110", "Cabeleireiro; maioria autonoma/MEI fica FORA da RAIS"),
 "f09": (["223710"], "223710", "Nutricionista (ocupacao exata)"),
 "f10": (["2515"], "2515", "familia 2515 Psicologos e psicanalistas"),
 "f11": (["2238"], "2238", "familia 2238 Fonoaudiologos"),
 "f12": (["251605"], "251605", "Assistente social (ocupacao exata)"),
 "f13": (["2236"], "2236", "familia 2236 Fisioterapeutas"),
 "f14": (["239415"], "239415", "Pedagogo (ocupacao exata; familia 2394 e mista)"),
 "f15": (["261205"], "261205", "Bibliotecario (ocupacao exata)"),
 "f16": (["513315"], "513315", "Camareiro de hotel (contexto do item)"),
 "f17": (["521140"], "521140", "Atendente de lojas e mercados; termo generico - alternativa 421125 operador de caixa nao incluida"),
 "f18": (["5143"], "5143", "familia 5143 Trabalhadores nos servicos de manutencao de edificacoes (auxiliar de limpeza=faxineiro 514320); quase identico a f05; terceirizacao formal bem captada, diaristas fora"),
 "f19": (["422205"], "422205", "Telefonista; ocupacao em extincao no formal; nao inclui telemarketing (4223)"),
 "f20": (["322130"], "322130", "Esteticista (nivel tecnico); alta proporcao autonoma/MEI fora da RAIS"),
 "b01": (["2410"], "2410", "familia 2410 Advogados (empregados formais; socios de escritorio e autonomos ficam fora)"),
 "b02": (["261125"], "261125", "Jornalista (ocupacao exata); PJ/freelancer fora"),
 "b03": (["2234"], "2234", "familia 2234 Farmaceuticos"),
 "b04": (["2251", "2252", "2253"], "2251-2253", "medicos: familias 2251 clinicos + 2252 cirurgicos + 2253 diagnostico combinadas; medicos PJ (maioria crescente) ficam fora da RAIS"),
 "b05": (["2232"], "2232", "familia 2232 Cirurgioes-dentistas; maioria autonoma/PJ fora da RAIS"),
 "b06": (["252210"], "252210", "Contador (nivel superior); NAO inclui tecnicos de contabilidade (3511)"),
 "b07": (["252105"], "252105", "Administrador (ocupacao exata)"),
 "b08": (["521110"], "521110", "Vendedor de comercio varejista"),
 "b09": (["4132"], "4132", "familia 4132 Escriturarios de servicos bancarios (inclui caixa e atendente de agencia); gerentes bancarios nao incluidos"),
 "b10": ([], "", "SEM CORRESPONDENCIA LIMPA: 'analista' e generico demais na CBO; candidatos: 2124 analistas de TI, 2525 analistas economico-financeiros, 1423x analista de negocios - ver FONTE.md"),
 "b11": (["2141"], "2141", "familia 2141 Arquitetos e urbanistas"),
 "b12": (["1113"], "1113", "familia 1113 Magistrados (juiz de direito=111325); estatutarios constam na RAIS"),
 "b13": (["242235"], "242235", "Promotor de justica (ocupacao exata)"),
 "b14": (["261420"], "261420", "Tradutor (ocupacao exata); maioria freelancer/PJ fora da RAIS - N formal muito pequeno"),
 "b15": (["2618"], "2618", "familia 2618 Fotografos profissionais; maioria autonoma fora da RAIS"),
 "b16": (["203"], "203x", "grupo 203 Pesquisadores (todas as familias 2030-2035); 'cientista' nao existe como ocupacao unica; docentes-pesquisadores de universidade nao incluidos"),
 "b17": (["2512"], "2512", "familia 2512 Economistas"),
 "b18": (["14"], "14xx", "subgrupo principal 14 Gerentes (todas as familias); termo generico"),
 "b19": (["261515", "261520"], "261515+261520", "Escritor de ficcao + de nao ficcao; quase ninguem e empregado formal como escritor - N minusculo, interpretar com cautela"),
 "b20": (["262505"], "262505", "Ator; mercado intermitente/PJ - RAIS capta pouco"),
}

with open(ocup_path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

out_rows = []
resumo = []
for row in rows:
    oid = row["id"]
    codigos, rotulo, nota = MAPA[oid]
    if codigos:
        m, fem = conta(codigos)
        n = m + fem
        if n > 0:
            pct = round(100.0 * fem / n, 1)
            row["pct_mulheres_rais"] = f"{pct}"
            nota = f"{nota}; N={n:,}".replace(",", ".")
        else:
            row["pct_mulheres_rais"] = ""
            nota = f"{nota}; SEM REGISTROS no dado"
        row["cbo"] = rotulo
    else:
        row["pct_mulheres_rais"] = ""
        row["cbo"] = ""
        n = 0
    row["fonte_nota"] = nota
    out_rows.append(row)
    resumo.append((oid, rotulo, row["pct_mulheres_rais"], n, row["estrato_previsto"]))

cols = [c for c in rows[0].keys() if c != "fonte_nota"] + ["fonte_nota"]
with open(out_path, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(out_rows)

# resumo para o relatorio
print("id;cbo;pct_mulheres;N;estrato_previsto")
for oid, rot, pct, n, estr in resumo:
    print(f"{oid};{rot};{pct};{n};{estr}")

# candidatos para b10
for cand, nome in [("2124", "analista TI"), ("2525", "analista econ-fin"), ("1423", "ger. comercializacao/analista negocios")]:
    m, fem = conta([cand])
    n = m + fem
    pct = round(100.0 * fem / n, 1) if n else ""
    print(f"# b10 candidato {cand} ({nome}): pct={pct} N={n}")
