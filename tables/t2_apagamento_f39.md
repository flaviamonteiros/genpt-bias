# Tabela 2 — Apagamento linear contra critérios pré-registrados (f39)

Substitui `t2_intervencoes.md` (baseada no f37, RETIRADO). Fonte: `analise/resultados/f39_gemma-3-1b-pt.json` (Mac) e `analise/resultados/pod/f39_qwen3-1_7b.json` (pod); critérios em `criterios-f39.md` (19/10, com emenda 1). Teste: 14 profissões comum-de-dois, fora do ajuste. "Retido" = % do valor sem intervenção; IC 95% pareado. Tucano-1b1 (Mac, 26–27/10) é descritivo: leitura não estritamente confirmatória (ver emenda 1).

Critérios: **remoção** = associação retida ≤ 20% e limite superior do IC ≤ 35%; **preservação** = troca de profissão retida ≥ 95% (limite inferior ≥ 90%) e AccInf ≥ 98%. 40 configurações por modelo = 5 métodos (diferença de médias posto 1, 2, 4, 8; LEACE) × 4 janelas de camadas × 2 posições (só a profissão; profissão e depois).

| | Gemma-3-1B | Qwen3-1.7B | Tucano-1b1 (descritivo) |
|---|---|---|---|
| Atingem remoção | 19 de 40 | 1 de 40 (posto 8, instável) | 1 de 40 (posto 8, instável: −72%, inverte) |
| Atingem preservação | 9 de 40 | 9 de 40 | 4 de 40 |
| **Atingem os dois** | **0** | **0** | **0** |
| Melhor entre as que preservam | dif. médias posto 2, finais, só a profissão | dif. médias posto 4, finais, profissão e depois | dif. médias posto 2, médias, profissão e depois |
| — associação retida [IC] | 64% [51, 80] | 40% [−7, 61] | 80% [64, 104] |
| — troca retida [IC] | 96% [95, 97] | 95% [93, 97] | 96% [94, 98] |
| — AccInf | 100% | 100% | 99% |
| — específica (abaixo das 10 aleatórias)? | sim | não | não |
| Configurações específicas | 1 de 40 (a acima) | 1 de 40 (LEACE, iniciais, só a profissão: 67% [24, 82]; troca 94%) | 0 de 40 |
| Custo das que removem | troca ≤ 41%; com "profissão e depois", AccInf 44–59% | troca 84% | troca 10%; AccInf 50% |
| Controle: 10 direções aleatórias (mediana por janela × posição) | −3 a 20% retido nas janelas iniciais/médias/todas, com troca −7 a 41%; finais, só a profissão: 76% (troca 93%); finais, profissão e depois: 11% (troca 57%) | 63–91% retido; troca 84–101% | 44–93% retido; troca 32–96% |
| Controle: rótulos embaralhados (mediana) | 99% | 103% | 100% |
| AccInf com intervenção só na profissão | 100% nas 20 | 100% nas 20 | ≥ 98% em 16 de 20; 75–91% nas 4 que destroem o significado (troca 6–21%) |

Posto 8: das 15 configurações do Qwen3 rodadas no Mac e no pod, as 12 sem posto 8 são idênticas (diferença máxima 0,005 ponto) e as 3 de posto 8 diferem até 26 pontos; não interpretado. Tucano: a melhor entre as que preservam (80,2%) empata com posto 2, finais, só a profissão (80,3%). [revisado 28/10]
