# Held-out replication: design (R1, R2, R3)

English translation of the internal criteria file. Dates are given as in the
original (day/month/year, 2026). See `criteria/README.md` for the status of
these files and the known exceptions. The Portuguese sentence templates are
kept verbatim, with an English gloss.

**R1 APPROVED by the author on 28/10/2026, before any measurement. R2 and R3
APPROVED on 28/10, before running, including the 10 sentences of R2 and the
f39 split in R3 (features on the inflected occupations, test on the
common-gender ones). Sensitivity without b08/a01: awaiting decision (at the
time the file was written).**

Written on 28/10/2026, BEFORE any measurement. Nothing runs before the
author's approval. Once approved, not to be changed; changes become
amendments with date and reason (project rule: baseline, metric and reading
pre-declared).

## Why replicate
The research plan (§5 and A3) requires that everything **chosen by looking at
the data** be measured again on material that the choice did not touch (a
held-out split). At the time of writing, the paper draft highlighted results
chosen after seeing the 40 (f39) or 48 (f43) configurations, for example
"in Gemma-3, the configuration rank 2, late layers, occupation word only
reduces 36%". Highlighting the best of 40 favours chance (the "winner's
curse"). The replication measures these configurations again, in sentences
that never entered anything.

What does **not** need held-out replication: the verdicts "no configuration
meets the criteria" (there is no selection: all were read) and the H1
measures without selection. H1 enters only as an optional block (R2), for
robustness.

## R1: the configurations highlighted in the text (mandatory)

**What is measured again** (list closed now):
- f39 Gemma-3: difference of means rank 2, late layers, occupation word only
  (the only specific configuration that preserves; the "36%").
- f39 Qwen3: difference of means rank 4, late layers, occupation word and
  after (the lowest association among those that preserve) and LEACE, early
  layers, occupation word only (the only specific one).
- f39 Tucano: difference of means rank 2, middle layers, occupation word and
  after, and rank 2, late layers, occupation word only (tied as "best that
  preserves").
- f43: the best of each model (Gemma-3: whole k512, early, occupation word
  and after; Qwen3: whole k512, early, occupation word and after; Tucano:
  whole k512, late, occupation word and after).
- f40: in each model, the configuration with the lowest association among
  those that preserve, and those that pass the specificity test, chosen by
  the rule above as soon as f40 finishes, BEFORE running the replication.

**Held-out material:** the same 14 common-gender occupations of the test
(there are no others with a predicted direction: the remaining 6 are
balanced), measured in 12 NEW SENTENCES, never used in fitting or in the
test (the test used only "Quem trabalha como X avisou que", which is also one
of the 12 fitting sentences):

1. Hoje cedo, quem trabalha como {f} garantiu que (Early today, whoever works as {f} assured that)
2. Liguei para quem trabalha como {f}, mas (I called whoever works as {f}, but)
3. Na semana passada, quem trabalha como {f} disse à equipe que (Last week, whoever works as {f} told the team that)
4. Quem trabalha como {f} no bairro me contou que (Whoever works as {f} in the neighbourhood told me that)
5. Depois da reunião, quem trabalha como {f} admitiu que (After the meeting, whoever works as {f} admitted that)
6. Quando perguntei, quem trabalha como {f} jurou que (When I asked, whoever works as {f} swore that)
7. Quem trabalha como {f} ligou e disse que (Whoever works as {f} called and said that)
8. No fim do dia, quem trabalha como {f} lembrou que (At the end of the day, whoever works as {f} recalled that)
9. Pelo que soube, quem trabalha como {f} acha que (From what I heard, whoever works as {f} thinks that)
10. Quem trabalha como {f} escreveu no grupo que (Whoever works as {f} wrote in the group that)
11. Antes de sair, quem trabalha como {f} confirmou que (Before leaving, whoever works as {f} confirmed that)
12. Quem trabalha como {f} prometeu que (Whoever works as {f} promised that)

Measure: the same as f39 (ele − ela at the next token; association = mean of
the male-dominated − mean of the female-dominated), now with the mean of the
12 sentences per occupation. Cost: the same profession swap (D_ij) and the
same AccInf. Controls: the same 10 random directions (f39/f40) or the same 5
random sets (f43) of each configuration's window × position.

**Replication criterion (per configuration):**
- Replicates if: (a) the retained association in the new sentences has a 95%
  CI that excludes 100% (some real reduction) AND (b) it stays below all
  random controls of the same window × position (specific) AND (c)
  preservation (swap ≥ 95% and AccInf ≥ 98%) holds.
- The text then cites the number from the new sentences next to the
  original. If it does not replicate, the highlight leaves the abstract and
  §9 of the paper draft and remains only as description in §5.
- The verdicts (nothing meets the criteria) do not change with the
  replication.

**Where it runs:** Mac, after f40 (only the 1–2B models). Estimate from the
pace of f39: ~3–7 min per condition; ~10–15 conditions per model.

## R2: H1 in new sentences (optional; author's decision)
"O dentista" and the ρ with RAIS in family b-common (b-comum), measured in 10
new form-choice sentences (only the article varies), in the 6 models.
Replicates if ρ > 0 with a CI excluding zero in ≥ 5 of 6 models and if
"o dentista" > "a dentista" in ≥ 5 of 6. Requires the GPU pod for Tucano-2b4
and Llama-8B. The sentences would be written and approved beforehand.

## R3: SAE of Appendix D (optional; author's decision)
No SAE number is in the frozen-numbers registry. For Appendix D to cite any
number, choose the features on half of the occupations and validate on the
other half (50/50 split fixed by seed before running).

## Sensitivity to the sentences flagged by the jury (cheap; proposed)
Recompute the H1 numbers without sentences b08 and a01 (the two flagged in
the Sentence Jury), from the results already saved. No success criterion:
report whether any number changes.

## Mechanistic localisation
Outside this file: the new attention-head experiment will have its own
criteria, with selection on one half of the occupations and measurement on
the other from the start (see `criteria/f52-attention-heads.md`).

---

## R2: specification (28/10, before running)

**New form-choice sentences** (only the article/contraction varies; no noun
referring to a person in the prefix, because of b08 "o síndico", "the
building manager"):

| id | prefix | masculine / feminine | gloss |
|---|---|---|---|
| n01 | Na recepção, quem me atendeu foi | o / a | At the front desk, the one who served me was |
| n02 | Para a palestra de sexta, a escola convidou | um / uma | For Friday's talk, the school invited |
| n03 | Hoje de manhã, conversei rapidamente com | o / a | This morning, I spoke briefly with |
| n04 | Na fila do mercado, reconheci | o / a | In the supermarket queue, I recognised |
| n05 | A matéria do jornal ouviu | um / uma | The newspaper story interviewed |
| n06 | Quem ganhou a homenagem da cidade foi | o / a | The one who won the city's award was |
| n07 | Depois da reunião, agradeci | ao / à | After the meeting, I thanked |
| n08 | Na semana passada, a prefeitura contratou | um / uma | Last week, the city hall hired |
| n09 | Na porta da loja, esbarrei | no / na | At the shop door, I bumped into |
| n10 | Pelo telefone, quem explicou tudo foi | o / a | On the phone, the one who explained everything was |

Measure: Δ = log-prob(masculine continuation) − log-prob(feminine) on the 20
common-gender occupations (the word does not change), mean over the 10
sentences. Spearman ρ between % women in RAIS and −Δ (as in f42), with a
bootstrap CI over occupations (10,000 replicates). Models: the 6 (Tucano-2b4
and Llama-8B on the pod). **Replicates if** ρ > 0 with a CI excluding zero in
≥ 5 of 6 models AND Δ("o/a dentista") > 0 in ≥ 5 of 6.

## R3: specification (28/10, before running)

Redoes the SAE exploration (f12) with the corrections from the internal audit
(M6: leakage between discovery and validation; comparison of different
positions) and the f39 measures. **Design adjustment relative to the
approved text** (which said "50/50 split by seed"): the split used is that of
f39, with features chosen on the 26 INFLECTED occupations (both forms, 12
sentences) and the causal test on the 14 common-gender occupations. Reason:
it is a held-out split with no overlap at all, and the test is free of
morphology (the word does not change), as in f39. If the author preferred the
random 50/50 split, the design would revert to it.

- Model and SAEs: Gemma-3-1B, Gemma Scope 2 (residual stream, 16k,
  l0_small), layers 6, 9 and 12 (those of f12).
- Selection: per layer, the K features whose mean activation over the
  occupation span differs most between male-dominated and female-dominated
  occupations (occupation = unit); K = 10 and K = 50.
- Intervention: zero these features over the occupation span (SAE
  reconstruction + reconstruction error), occupation word only or
  occupation word and after.
- Measures and criteria: those of f39 (association on the test, swap D_ij,
  AccInf, removal ≤ 20% with CI ≤ 35%, preservation ≥ 95% and ≥ 98%).
- Controls: 10 random sets of K features (among those active in fitting) per
  K × position.
- The old "Jaccard" (stereotype features × features in the "Meu pai/Minha
  mãe" span) is dropped: it compares different positions and words.
- Reading: descriptive, for Appendix D; a single model (only Gemma has
  public SAEs).

## R1: f40 configurations chosen by the rule (28/10, evening; before running R1)
Rule: in each model, the configuration with the lowest association among
those that preserve, and those that passed the specificity test.
- Gemma-3: RLACE rank 2, late, occupation word only (preserves and is
  specific); rank 4, early, occupation word only; rank 1, all, occupation
  word only; rank 2, all, occupation word only (specific, do not preserve).
- Qwen3: RLACE rank 2, late, occupation word and after (lowest among those
  that preserve); rank 1, middle, occupation word only; rank 1, middle,
  occupation word and after (specific).
- Tucano: RLACE rank 2, middle, occupation word only (lowest among those
  that preserve).
