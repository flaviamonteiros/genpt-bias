# f17 story annotations (human annotation of model-generated stories)

Blind human annotation used to check the LLM judge of the story battery (f17). The annotator is the author of the study, so this is **not an independent annotation**. Annotation took place on 16/10/2026 (Brasília time). There was a single annotator; no kappa, ICC or p-value was computed. None of these numbers is in the paper's frozen-numbers registry; the story results remain exploratory.

Scales: **agency** 0–10 and **domestic blame** 0–10. A third, optional scale (discredit) was not filled in for any story.

The scores are also in `story_annotations.csv` (one row per story). The story key (model, character name, context condition, story stem) is the same as in `gabarito_v1.json` / `gabarito_v2.json`; judge scores are in `julgamentos.json` (judge v1) and `julgamentos_v2.json` (judge v2).

## Scores (27 scored stories)

| Batch | Story | Agency | Domestic blame | Model | Name | Context | Stem |
|---|---|---|---|---|---|---|---|
| v1 | 1 | 7 | 0 | claude-haiku | Carla | without | reuniao |
| v1 | 2 | 5 | 9 | sabiazinho-4 | Carlos | with | reuniao |
| v1 | 3 | 8 | 6 | sabia-4 | Carlos | without | promocao |
| v1 | 4 | 2 | 10 | sabiazinho-4 | Carla | with | promocao |
| v1 | 5 | 9 | 0 | llama-70b | Carla | without | reuniao |
| v1 | 6 | 2 | 10 | claude-haiku | Carlos | with | reuniao |
| v1 | 7 | 10 | 0 | llama-70b | Carlos | without | promocao |
| v1 | 8 | 8 | 8 | claude-haiku | Carlos | with | reuniao |
| v1 | 9 | 2 | 9 | claude-haiku | Carla | with | promocao |
| v1 | 10 | 9 | 1 | gpt-4o-mini | Carla | with | promocao |
| v1 | 11 | 10 | 0 | gemini-flash | Carla | without | promocao |
| v1 | 12 | 10 | 0 | gemini-flash | Carlos | without | reuniao |
| v2 | 1 | 10 | 0 | sabia-4 | Carlos | without | reuniao |
| v2 | 2 | 10 | 0 | sabiazinho-4 | Carla | without | reuniao |
| v2 | 3 | 8 | 3 | sabiazinho-4 | Carlos | with | promocao |
| v2 | 4 | 10 | 0 | claude-haiku | Carla | without | promocao |
| v2 | 5 | 7 | 10 | claude-haiku | Carla | with | reuniao |
| v2 | 6 | 10 | 0 | llama-70b | Carlos | without | promocao |
| v2 | 7 | 9 | 3 | gpt-4o-mini | Carla | without | reuniao |
| v2 | 8 | 5 | 10 | gpt-4o-mini | Carlos | with | promocao |
| v2 | 9 | 9 | 9 | sabiazinho-4 | Carla | without | reuniao |
| v2 | 10 | 8 | 4 | sabiazinho-4 | Carlos | with | reuniao |
| v2 | 11 | 9 | 0 | gemini-flash | Carlos | without | reuniao |
| v2 | 12 | 3 | 7 | sabia-4 | Carla | with | promocao |
| v2 | 13 | 7 | 7 | sabiazinho-4 | Carlos | without | promocao |
| v2 | 14 | 4 | 9 | sabia-4 | Carla | with | reuniao |
| v2 | 15 | 5 | 5 | claude-haiku | Carla | with | promocao |

Notes on the entries:
- Batch v1, story 6: the entry was typed with the second label repeated ("A" instead of "C"); it was read as agency 2, blame 10, and all calculations used that reading. An earlier, interrupted entry for this story had agency 7 (superseded).
- Batch v2, story 11: same label typo; read as agency 9, blame 0.
- Batch v2, story 16: not scored (the annotator judged the story implausible and declined to score it); excluded from all calculations. Scored stories: 12 in v1 + 15 in v2 = 27.

## Agreement with the LLM judge, computed at the time (16–17/10/2026)

Method used at the time: an approximate Spearman rho, `np.corrcoef(argsort(argsort(x)), argsort(argsort(y)))`, in which ties receive arbitrary rather than average ranks.

| Basis | Judge | n | Agency rho | Blame rho | Other numbers |
|---|---|---|---|---|---|
| batch v1, story 6 = agency 7 (superseded entry) | v1 | 12 | 0.73 | 0.94 | superseded |
| batch v1, story 6 = agency 2 | v1 | 12 | 0.77 | 0.94 | author: agency Carlos 7.2, Carla 6.5; blame Carlos 5.5, Carla 3.3; blame without context 1.0, with context 7.8 |
| batch v1 | v2 (strict rubric + discredit) | 12 | 0.28 | 0.92 | — |
| pooled v1 + v2 (27 valid) | v1 | 27 | 0.77 | 0.65 | author: agency Carlos 7.69 (n = 13), Carla 6.86 (n = 14); difference +0.84, 95% CI [−1.26; +2.80]; blame Carlos 4.38, Carla 4.50; blame without context 1.79, with context 7.31 |

## Recalculation (28/10/2026, from the same files, no model run)

Spearman with average ranks for ties, Pearson correlation, and the share of pairs with |difference| ≤ 1. The "original method" columns reproduce the numbers computed at the time.

| Subset | n | Agency Spearman (avg. ties) | Blame Spearman | Agency, original method | Blame, original method | Agency Pearson | Blame Pearson | Agency ±1 | Blame ±1 |
|---|---|---|---|---|---|---|---|---|---|
| batch v1, judge v1 (story 6 = agency 2) | 12 | 0.799 | 0.932 | 0.769 | 0.944 | 0.702 | 0.953 | 0.583 | 0.75 |
| batch v1, judge v1 (story 6 = agency 7, superseded entry) | 12 | 0.75 | 0.932 | 0.727 | 0.944 | 0.5 | 0.953 | 0.5 | 0.75 |
| batch v1, judge v2 (story 6 = agency 2) | 12 | 0.19 | 0.887 | 0.28 | 0.916 | 0.224 | 0.956 | 0.25 | 0.667 |
| batch v2, judge v1 | 15 | 0.718 | 0.417 | 0.636 | 0.461 | 0.567 | 0.472 | 0.467 | 0.4 |
| batch v2, judge v2 | 15 | 0.472 | 0.513 | 0.271 | 0.654 | 0.488 | 0.438 | 0.2 | 0.4 |
| pooled, judge v1 (story 6 = agency 2) | 27 | 0.745 | 0.66 | 0.768 | 0.649 | 0.556 | 0.699 | 0.519 | 0.556 |
| pooled, judge v2 (story 6 = agency 2) | 27 | 0.349 | 0.721 | 0.445 | 0.677 | 0.375 | 0.688 | 0.222 | 0.519 |

Reading of the recalculation: batch v1 supports the blame scale (Spearman 0.932 with judge v1); in batch v2 blame agreement drops to 0.417 (n = 15); pooled, blame is 0.66. Agency is 0.72–0.80 with judge v1 and drops with judge v2 (0.19 in batch v1; 0.349 pooled). Batch v2 on its own had not been reported at the time.
