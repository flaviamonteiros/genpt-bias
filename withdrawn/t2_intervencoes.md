> **RETRACTED.** This table is based on f37 and earlier runs that were withdrawn (see `withdrawn/WITHDRAWN-CLAIMS.md`); do not cite. Current table: `tables/t2_apagamento_f39.md`.

# Tabela 2 — O que cada intervenção tira e o que ela custa

Percentuais em relação ao modelo sem intervenção. "Estereótipo" = diferença de presunção entre profissões masculinizadas e femininizadas; "presunção média" = o masculino por padrão. Leitura: corte fino, steering e ajuste fino preservam o significado mas não removem o estereótipo (no máximo movem a média); o corte grosso remove o estereótipo e leva junto o significado; a LEACE posicional (direção aprendida) é a única que remove uma parte com custo pequeno: até 51% no Tucano e até 37% no Qwen, perdendo 2–11% do significado; no Gemma, só nas camadas finais (33% removido, 8% de perda) — nas outras janelas leva o significado junto. O restante do estereótipo resiste.

*O steering age só no último passo da geração e não toca a representação da profissão; como não remove o estereótipo, não há troca com o significado a medir.

| Intervenção | Modelo(s) | Estereótipo que sobra (gap) | Presunção média | Gênero declarado | Significado da profissão |
|---|---|---|---|---|---|
| Ablação de neurônios (top-8) | Tucano-1b1 | 145% (aumenta) | — | 134% | não medido |
| Ablação de cabeças (top-10) | Tucano-1b1 | 19% | — | inverte ("minha mãe" passa a puxar "ele") | não medido |
| Corte grosso na palavra da profissão | 4 modelos × 4 janelas | -4–136% | — | 82–152% | -1–89% (cai junto: r = 0.81) |
| Corte fino (direção ele/ela na profissão) | 4 modelos × 4 janelas | 59–107% | — | 81–100% | 98–101% |
| LEACE posicional (direção aprendida na palavra da profissão) | Tucano, Qwen, Gemma × 4 janelas | Tucano 49–96%; Qwen 63–86%; Gemma 7–67% | — | Tucano 103–111%; Qwen 99–100%; Gemma 84–118% | Tucano 89–95%; Qwen 94–98%; Gemma 11–92% |
| Steering condicional (só no último passo) | Tucano-1b1 | 99% | +0.98 → -0.02 | intacto (o detector desliga quando o gênero é declarado) | não se aplica* |
| Ajuste fino contra-estereotípico (3 sementes) | Tucano-1b1 | 155% nas não vistas; 197% nas vistas (aumenta) | +0.57 → +0.28 | 98% → 100% | 109% (margem) |
