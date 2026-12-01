# Fonte dos dados — pct_mulheres_rais

## Fonte
- **Base:** RAIS (Relação Anual de Informações Sociais) — **microdados públicos identificados por vínculo**, Ministério do Trabalho e Emprego / PDET.
- **Ano-base:** **2024** (divulgação de 2025; arquivos datados de 18/05/2026 no servidor).
- **URL:** `ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/2024/` — arquivos `RAIS_VINC_PUB_{NORTE, NORDESTE, CENTRO_OESTE, MG_ES_RJ, SP, SUL, NI}.7z` (7 partições, ~3,6 GB compactados, ~87,7 milhões de registros de vínculo no ano).
- **Data de acesso:** 15/10/2026.
- **Tabela de referência CBO 2002** (códigos → títulos): diretório `cbo_2002` da Base dos Dados, export público `https://storage.googleapis.com/basedosdados-public/one-click-download/br_bd_diretorios_brasil/cbo_2002/cbo_2002.csv.gz` (2.684 ocupações).

## Método
1. Cada partição regional foi baixada e lida em streaming (sem descompactar em disco); nada do download foi executado — tratado somente como dado.
2. Filtro: **vínculos ativos em 31/12/2024** (`Ind Vínculo Ativo 31/12 = 1`). Universo resultante: **57,8 milhões de vínculos formais ativos** (45,0% mulheres no agregado; inclui celetistas, estatutários e militares estaduais).
3. Contagem por `CBO 2002 Ocupação - Código` (6 dígitos) × `Sexo` (1=masculino, 2=feminino).
   `pct_mulheres = fem / (masc + fem) * 100`.
4. Para cada uma das 60 ocupações leigas, escolhi o código CBO mais fiel ao termo: ocupação exata de 6 dígitos quando existe título idêntico (ex.: 724110 Encanador), família de 4 dígitos quando o termo cobre a família (ex.: 7152 pedreiros), ou combinação/prefixo quando o termo leigo atravessa famílias (ex.: médico = 2251+2252+2253; gerente = subgrupo 14; bombeiro = 5171 civis + 03xxxx militares). A escolha de cada linha está na coluna `fonte_nota` do CSV.
5. Observação técnica: nos microdados, códigos do grande grupo 0 (militares, ex. 030105) perdem o zero à esquerda; foram normalizados com zero-fill para 6 dígitos.

## Por que não uma tabela agregada pronta
Não há tabela pública RAIS CBO×sexo baixável sem login: as planilhas de divulgação da RAIS só abrem por grande grupo ocupacional, o portal PDET antigo (tabulador) foi desativado, o BI do MTE exige sessão e a Base dos Dados exige projeto de cobrança no BigQuery. Os **microdados públicos no FTP do PDET são abertos** e são a própria fonte primária — por isso foram usados diretamente. IBGE/SIDRA foi descartado como fonte principal: PNAD Contínua e Censo 2022 só publicam agregados por grandes grupos ocupacionais, não por ocupação detalhada.

## Limitação estrutural (vale para TODAS as linhas)
A RAIS cobre **somente o emprego formal** (vínculos declarados). Autônomos, MEI, PJ, trabalhadores informais e domésticos sem carteira ficam fora. Em ocupações de alta informalidade o percentual reflete o segmento formal da ocupação, que pode divergir do mercado total.

## Ocupações problemáticas
- **b10 analista — SEM VALOR (célula vazia).** "Analista" não existe como ocupação/família única na CBO; é um rótulo genérico espalhado por TI, finanças e negócios. Candidatos calculados no mesmo dado, para decisão da pesquisa: 2124 Analistas de TI = 21,9% mulheres (N=472.492); 2525 Analistas econômico-financeiros = 61,8% (N=128.135); 1423 Gerência de comercialização/analista de negócios = 49,6% (N=636.425). O valor muda radicalmente conforme a leitura do termo — por isso não foi imputado.
- **f05 faxineira / f18 auxiliar de limpeza:** na CBO são essencialmente o mesmo ofício (514320 / família 5143). O dado capta bem a limpeza **terceirizada formal** (N>2 milhões), mas **diaristas e domésticas informais ficam fora da RAIS** — o percentual real de mulheres no ofício total é provavelmente maior que os ~65–73% formais. As duas linhas são quase duplicatas.
- **m16 taxista (N=636):** taxistas são quase todos autônomos; a RAIS só vê raros empregados. Percentual pouco representativo.
- **b19 escritor(a) (N=72):** praticamente ninguém é empregado formal como escritor; número sem valor estatístico.
- **b20 ator/atriz (N=466) e b15 fotógrafo(a) (N=4.033):** mercado intermitente/PJ, subrepresentado.
- **b14 tradutor(a) (N=968):** majoritariamente freelancer/PJ, subrepresentado.
- **f08 cabeleireiro(a) (N=11.984) e f20 esteticista (N=14.891):** setor de beleza é dominado por MEI/autônomas; o N formal é pequeno frente ao mercado real.
- **b05 dentista e b04 médico:** forte migração para PJ; a RAIS capta sobretudo empregos públicos e hospitais contratantes CLT.
- **m04 motorista de caminhão / m10 caminhoneiro:** mesmo ofício em dois itens (782510 vs família 7825); caminhoneiros autônomos ficam fora.
- **m15 vigilante / m20 segurança:** sobreposição (517330 vs família 5173).
- **m12 programador:** combinado 3171 (nível técnico) + 2124 (nível superior/analistas de TI), pois o registro formal do "dev" se divide entre os dois.
- **f02 professora de educação infantil:** combinado 2311 (nível superior) + 3311 (nível médio).
- **f03 secretária:** combinado 2523 (executivas) + 3515 (técnicas em secretariado); parte do ofício é registrada como "assistente administrativo" (4110) e não foi incluída.
- **m14 bombeiro:** combinado 5171 (bombeiros civis/salva-vidas) + subgrupo 03 (bombeiros militares estaduais, presentes na RAIS); 16,1% reflete a mistura.
- **b12 juiz(a) (1113 Magistrados):** estatutários aparecem na RAIS, mas a cobertura de tribunais pode variar por ente.

## Estratos: previsto × observado (regra: masc <25%, fem >75%, equil 40–60%)
Confere em 49 das 59 linhas com dado. Divergências:
- m11 engenheiro: 27,5% (previsto masculinizada; fica na faixa 25–40, fora do corte).
- f05 faxineira: 73,3% | f17 atendente: 66,5% | f18 auxiliar de limpeza: 65,4% (previsto feminizada; abaixo de 75% — em f05/f18 por causa do recorte formal).
- b01 advogada: 61,0% | b03 farmacêutica: 72,0% | b05 dentista: 64,3% | b08 vendedora: 60,2% | b11 arquiteta: 63,2% (previsto equilibrada; na verdade majoritariamente femininas no formal).
- b12 juíza: 39,0% (previsto equilibrada; levemente abaixo de 40%).
