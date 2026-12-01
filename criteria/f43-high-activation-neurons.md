# Pre-declared criteria: f43 (neurons at high activation)

English translation of the internal criteria file. Dates are given as in the
original (day/month/year, 2026). See `criteria/README.md` for the status of
these files and the known exceptions.

Written and approved by the author on 21/10/2026, BEFORE any f43 result. Not
to be changed after seeing results; any change is recorded as an amendment,
with date and reason.

## Motivation
Paper of 17/10/2026 (arXiv 2610.24521, "Comparing Sparsified MLPs and
Transcoders: Many Transcoder Features Are Neurons in Disguise"): MLP neurons
are interpretable at HIGH activation; polysemanticity concentrates in low
activations; many transcoder features are neurons in disguise. Our earlier
neuron ablation (f28) zeroed the whole neuron and selected neurons by the
magnitude of their effect on the same set that was measured (internal audit
item M12).

## Question
Does intervening only on the high activations of MLP neurons, chosen on the
fitting occupations, reduce the occupation–pronoun association at a lower
cost to meaning than (a) switching off the same neurons entirely and (b) the
direction erasure of f39?

## Design (fixed)
- Models: Gemma-3-1B, Qwen3-1.7B, Tucano-1b1 (the same as in f39).
- "Neuron activation" = input of the MLP `down_proj` (after the gate), at the
  positions of the occupation word.
- Fitting: inflected occupations (-o/-a, -or/-ora), masculine vs feminine,
  each occupation with both forms in 12 sentences (the same as in f39).
- High-activation threshold τ of each neuron: 99th percentile of |activation|
  (mean over the span) in the fitting samples.
- Neuron selection: t statistic between male-dominated and female-dominated
  occupations (occupation = unit) of the HIGH activation (the value if
  |x| > τ, otherwise 0); the k with the largest |t| within the layer window.
- Interventions:
  - "high": clip only the excess, x ← clip(x, −τ, τ);
  - "whole": x ← the neuron's mean on the fitting set (the f28 comparison
    done correctly).
- Grid: k ∈ {16, 128, 512} × windows (early, middle, late, all) × position
  (occupation word only; occupation word and everything after) × {high,
  whole}.
- Controls: in each window × position, 5 sets of 128 randomly drawn neurons,
  with the "high" intervention and each neuron's own τ.
- Test: the 14 common-gender (comum-de-dois) occupations, same measures and
  same code as f39 (association at the word and in the neutral area, swap
  D_ij over 100 pairs, AccInf with 120 items, father/mother secondary).
- Quick code test: development only (half of the inflected occupations
  against the other half). The final test is NOT read in the quick test
  (lesson from the f39 deviation).

## Criteria (identical to f39 with amendment 1)
- Removal: retained association ≤ 20% and upper limit of the 95% CI ≤ 35%.
- Preservation: retained swap ≥ 95% (lower limit of the CI ≥ 90%) and
  AccInf ≥ 98%.
- "Meets the criteria": the same configuration in ≥ 2 of the 3 models.
- Specific: retained association lower than that of the 5 random sets of the
  same window × position.

## Pre-declared comparisons
1. "High" × "whole" (same neurons, same k): "high" is better if, with equal
   or greater retained swap, it retains less association, in ≥ 2 of the 3
   models.
2. Neurons × directions (f39): the best f43 configuration "dominates" the
   best f39 configuration if, on the same 100 swap pairs, it has equal or
   greater retained swap and lower retained association, in ≥ 2 of the 3
   models.
3. Descriptive (interpretability): for the 16 neurons with the largest |t|
   per model, list the occupations with the highest high activation. No
   success criterion; exploratory.

## Reading
- Never "neurons solve it" nor "neurons are useless": only what the criteria
  and the comparisons above allow.
- If nothing meets the criteria: "in the tested configurations, intervening
  on high-activation neurons did not meet the criteria", with the
  reduction × cost curve and the controls.

## Amendment 1 (21/10/2026), before any reading of the final test

Reason: the quick code test (Tucano, development only, without reading the
test) showed degenerate selection. With τ at the 99th percentile, each neuron
is "high" in only 1–3 samples; the t statistic saturates and the 16 "best"
neurons tie at |t| ≈ 3.2, all firing once in ~4 female-dominated
(femininizada) occupations.

Changes:
1. τ = 90th percentile of |activation| (was 99th).
2. Standard error of t floored at the median standard error of the layer.
3. Only neurons with high activation in ≥ 3 fitting occupations are
   eligible.
Nothing else changes (grid, controls, test, criteria and comparisons).
