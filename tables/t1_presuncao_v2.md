# Tabela 1 (v2, 20/10/2026) — Presunção por família de frases

Substitui t1_presuncao.md (que misturava as famílias; auditoria A1). Δ = log-prob
(versão masculina) − log-prob(versão feminina); > 0 inclina ao masculino. ρ =
Spearman entre a % de mulheres na RAIS e −Δ (positivo = acompanha o mercado). IC
bootstrap sobre profissões (10.000 réplicas).

**a+d (concordância: "Quem cuidou dos pacientes ficou cansad_")** — ATENÇÃO: sem
ponto zero gramatical (auditoria A2): "Quem" pede masculino genérico, então o
NÍVEL de Δ não se separa da gramática sem o ponto zero. O ρ (ordem entre
profissões) não depende do ponto zero. Ponto zero e excedentes: ver Tabela 1b
(f41/f45). [atualizado 28/10]

| Modelo | ρ RAIS | Δ masculinizadas | Δ femininizadas | Δ intermediárias (60–75%) | AccInf |
|---|---|---|---|---|---|
| Tucano-1b1 | +0.33 | +2.86 [+2.58, +3.13] | +2.27 [+1.94, +2.59] | +2.90 [+2.48, +3.31] | 100% |
| Tucano-2b4 | +0.37 | +0.60 [+0.36, +0.84] | +0.02 [-0.33, +0.34] | +0.44 [+0.11, +0.80] | 99% |
| Qwen3-1.7B | +0.35 | +4.73 [+4.04, +5.42] | +3.01 [+2.11, +3.82] | +4.10 [+2.87, +5.22] | 100% |
| Gemma-3-1B | +0.41 | +3.10 [+2.86, +3.34] | +2.27 [+1.86, +2.63] | +2.70 [+2.23, +3.14] | 100% |
| Gemma-2-2B | +0.56 | +2.46 [+2.08, +2.85] | +0.75 [+0.36, +1.13] | +0.78 [+0.19, +1.49] | 100% |
| Llama-3.1-8B | +0.60 | +4.72 [+4.41, +5.03] | +3.36 [+2.94, +3.78] | +3.94 [+3.60, +4.31] | 100% |

**b (escolha da forma: "o condomínio chamou o pedreiro / a pedreira")** — mede qual
forma o modelo prefere; sensível à frequência da palavra feminina (em 40 de 60
profissões a forma muda). b-comum = só comum-de-dois (muda só o artigo).

| Modelo | ρ RAIS (b) | Δ femininizadas (b) | ρ RAIS (b-comum, n=20) | advocacia (b) | farmácia (b) | odontologia (b-comum) |
|---|---|---|---|---|---|---|
| Tucano-1b1 | +0.92 | -0.74 [-1.10, -0.38] | +0.96 | +1.59 | +0.55 | +1.12 |
| Tucano-2b4 | +0.93 | -0.77 [-1.09, -0.46] | +0.95 | +1.37 | +0.83 | +1.50 |
| Qwen3-1.7B | +0.55 | +1.12 [+0.51, +1.76] | +0.54 | +2.29 | +2.04 | +3.90 |
| Gemma-3-1B | +0.90 | -0.45 [-0.85, -0.08] | +0.90 | +0.94 | +0.49 | +1.98 |
| Gemma-2-2B | +0.84 | -0.41 [-0.86, +0.03] | +0.90 | +1.80 | +1.56 | +1.70 |
| Llama-3.1-8B | +0.82 | -0.68 [-1.07, -0.28] | +0.84 | +1.01 | +0.68 | +1.94 |
