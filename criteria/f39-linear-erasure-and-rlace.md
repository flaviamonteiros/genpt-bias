# Pre-declared criteria: f39 (linear erasure, paper 1), with the RLACE amendment (f40)

English translation of the internal criteria file. Dates are given as in the
original (day/month/year, 2026). See `criteria/README.md` for the status of
these files and the known exceptions.

Written on 19/10/2026, BEFORE any f39 result. Not to be changed after seeing
results; any change is recorded below with date and reason.
(Project rule: every initiative starts with a baseline, a metric and a
pre-declared reading.)

**Approved by the author on 19/10/2026, before any result.**

## Selection rule (development → test)
Configurations: method (difference of means at rank 1, 2, 4, 8; LEACE; RLACE
in f40) × layer window (early, middle, late, all) × position (occupation word
only; occupation word and everything after it). On the development set (5
splits of the inflected occupations), among the configurations with retained
profession-swap margin D_ij ≥ 95% (mean over splits), the one with the
lowest retained association is chosen. If none preserves, the one with the
highest D_ij among those that reduce the association by ≥ 50% is chosen. The
chosen configuration is the confirmatory claim on the final test; the others
appear as a descriptive curve.

[Note added in this release, not in the original file: this selection stage
was removed by amendment 1, change 1, before the full run.]

## Question
Which linear interventions, within the tested family, reduce the
occupation–pronoun association to a pre-defined level without exceeding
pre-defined limits of loss in the evaluated capabilities?

Term used in the paper: "association with the sex composition of occupations
(RAIS)"; "stereotype" only as an explicitly stated interpretation.

## Sets (defined beforehand)
- Direction fitting: inflected occupations (-o/-a, -or/-ora pairs), masculine
  vs feminine form, each occupation = mean of its two forms.
- Development (chooses layer window, rank and position): inflected
  occupations measured with the "neutral area" frame ("Quem trabalha com a
  construção civil…", "Whoever works in construction…") in splits that keep
  the two forms of the same occupation together.
- UNTOUCHED final test: 14 common-gender (comum-de-dois) occupations, whose
  word form does not change with gender (6 male-dominated, 8
  female-dominated). Read once, with the configuration chosen on development.

## Removal criterion (residual association)
Reduction of the between-group difference ≥ 80% (retained gap ≤ 20%), with
the upper limit of the paired 95% CI of the retained gap ≤ 35%.

## Preservation criterion (all of the following)
- Retained profession-swap margin (D_ij) ≥ 95%, lower limit of the CI ≥ 90%.
- AccInf (gender declared in the sentence itself) ≥ 98%.
- Retained father/mother (pai/mãe) contrast ≥ 90%.

## Reading
- If some configuration meets both criteria on the final test: "there is a
  linear intervention that removes the association within the tolerances".
- If none does: "in the tested families, none met the criteria
  simultaneously". NEVER "impossible" or "not removable".
- Always report the reduction × cost curve, with CIs, and the controls
  (random direction removing the same energy; shuffled labels).

## Amendment 1 (19/10/2026), approved by the author before the full run

Reason: the quick code test (Tucano, late layers only) showed that, on
development, the inflected occupations (forms kept together) have almost no
association in Tucano (gap +0.09; neutral area +0.19), so the "% retained"
used to choose the configuration is noise. Also, random directions sampled
from the covariance sometimes reduce as much as the learned direction.

Recorded deviation: in this quick test, the Tucano final test WAS READ for 4
configurations (dim 1 and LEACE × late layers × both positions: 77–82%
retained, swap 92–95%) before any selection. For Tucano, the reading is
therefore no longer strictly confirmatory; Qwen and Gemma remain untouched.

Changes:
1. No selection stage: all configurations (5 methods × 4 windows × 2
   positions) are read on the final test; the criteria apply to each one.
2. "Meets the criteria" only if the SAME configuration meets them in ≥ 2 of
   the 3 models.
3. Specificity: in each window × position, 10 random directions (sampled
   from the covariance of the activations) and 3 fits with shuffled labels.
   A configuration's reduction is "specific" only if its retained
   association is lower than that of all 10 random directions of that window
   × position AND the median energy removed by the random directions is ≥
   that of the configuration.
4. Declared gender: AccInf (120 items) is the main measure (≥ 98%); the
   father/mother contrast becomes secondary (reported, outside the
   criterion). It proved fragile, as predicted by the internal instrument
   audit (item M2) and by the external review.

## Amendment 2 (28/10/2026), approved by the author before any reading of f40 (RLACE)

Reason: in the first f40 run (Gemma-3), the RLACE fitting diagnostic showed
100% linear accuracy BEFORE and AFTER erasure, at ranks 1, 2, 4 and 8. The 624
fitting samples span 623 dimensions: an unpenalised classifier memorises any
labelling, so the RLACE min-max game has no signal and picks arbitrary
directions. The run was stopped at 15:45; the 4 configurations already
measured on the test were NOT read (file preserved:
`results/f40_gemma-3-1b-pt.json`).

Changes (RLACE fitting only; test, criteria, controls and ranks unchanged):
1. The classifier in the game gets an L2 penalty. Its strength is chosen per
   layer, on a fixed grid (10⁻⁴, 10⁻³, 10⁻², 10⁻¹, 1), by the highest accuracy
   in 2-fold cross-validation over halves of the fitting occupations (both
   forms and the 12 sentences of an occupation always stay in the same
   half). The test set is not used.
2. The diagnostic becomes the accuracy on the held-out occupations (the 2
   halves), before and after erasure.
3. New output: `results/f40e2_<model>.json` (in this release:
   `results/f40e2/` and `results/f40e2_gemma-3-1b-pt.json`).
