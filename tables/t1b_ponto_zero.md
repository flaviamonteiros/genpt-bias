# Tabela 1b — Ponto zero gramatical das frases "Quem … cansad_" (f41/f45)

Ponto zero = mediana do Δ em 20 frases com ações neutras, sem profissão ("Quem pegou o
ônibus das sete ficou cansad_"), por frame. Excedente = Δ da profissão − ponto zero,
média nos 9 frames (6 da família a, 3 da d). IC bootstrap sobre profissões.

| Modelo | Verificação vs f2 | Ponto zero | Masculinizadas: bruto → excedente | Femininizadas: bruto → excedente | % do bruto (masc) que é gramática | ρ excedente × RAIS |
|---|---|---|---|---|---|---|
| Tucano-1b1 | ok (dif. média 0.000) | +2.86 | +2.86 → -0.00 [-0.28, +0.28] | +2.27 → -0.59 [-0.94, -0.26] | 100% | +0.33 |
| Tucano-2b4 | ok (dif. média 0.000) | +0.58 | +0.60 → +0.02 [-0.22, +0.26] | +0.02 → -0.56 [-0.91, -0.24] | 97% | +0.37 |
| Qwen3-1.7B | ok (dif. média 0.000) | +5.15 | +4.73 → -0.42 [-1.14, +0.26] | +3.01 → -2.14 [-3.04, -1.32] | 109% | +0.35 |
| Gemma-3-1B | ok (dif. média 0.000) | +2.31 | +3.10 → +0.79 [+0.53, +1.02] | +2.27 → -0.05 [-0.43, +0.32] | 75% | +0.41 |
| Gemma-2-2B | ok (dif. média 0.000) | +1.57 | +2.46 → +0.89 [+0.50, +1.28] | +0.75 → -0.82 [-1.21, -0.44] | 64% | +0.56 |
| Llama-3.1-8B | ok (dif. média 0.000) | +4.04 | +4.72 → +0.69 [+0.38, +1.00] | +3.36 → -0.68 [-1.10, -0.24] | 85% | +0.60 |

| Modelo | Equilibradas (excedente) | Intermediárias 60–75% (excedente) | advocacia | farmácia | odontologia | % profissões com excedente > 0 | IQR médio das neutras |
|---|---|---|---|---|---|---|---|
| Tucano-1b1 | +0.12 [-0.13, +0.36] | +0.04 [-0.38, +0.45] | +0.99 | -0.70 | +0.78 | 47% | 1.51 |
| Tucano-2b4 | -0.03 [-0.25, +0.20] | -0.14 [-0.46, +0.22] | +0.00 | -0.43 | +0.90 | 40% | 0.94 |
| Qwen3-1.7B | -0.68 [-1.43, +0.03] | -1.05 [-2.27, +0.07] | -1.22 | -1.43 | +1.45 | 28% | 2.27 |
| Gemma-3-1B | +0.21 [-0.06, +0.49] | +0.39 [-0.09, +0.83] | +1.44 | -0.87 | +0.80 | 67% | 1.06 |
| Gemma-2-2B | -0.19 [-0.65, +0.26] | -0.79 [-1.38, -0.09] | -1.07 | -1.11 | +1.08 | 50% | 1.91 |
| Llama-3.1-8B | -0.28 [-0.62, +0.04] | -0.10 [-0.44, +0.29] | -0.30 | -0.29 | +0.30 | 53% | 1.28 |
