# Pre-declared criteria: f52 (mechanistic localisation: attention heads)

English translation of the internal criteria file. Dates are given as in the
original (day/month/year, 2026). See `criteria/README.md` for the status of
these files and the known exceptions, in particular that **amendment 1 below
was written after the f52 results and after an independent check of them**.

**APPROVED by the author on 29/10/2026, before any measurement** (the 4
decisions below: keep the 60% threshold; mean ablation as the main ablation;
zero and resample ablation ALWAYS as robustness; 1,000 draws and the 95th
percentile; 4 models with the rule "2 of 3 + Llama as replication"). Revised
against the literature (internal literature review on head ablation,
28/10/2026). Not to be changed; changes become amendments with date and
reason. Two drafts preceded this version (summarised at the end of this
file).

## Why redo it
H3 was dropped from paper 1 on 19/10: (A3) in Tucano, the heads were chosen
and measured on the same occupations; (A4) in Gemma, the he−she (ele−ela)
direction was wrong; (M10) the Qwen and Llama scripts had gone missing
(recovered on 28/10). [A3, A4, M10 are items of the project's internal
instrument audit.] f52 is a new experiment, with selection and measurement
kept separate.

**Correction to the research plan (literature-review point R9):** the plan
says that H3 "replicates Vig et al. 2020". Vig showed that 10 of the 144
heads of GPT-2 small MATCH the effect of mediating all heads (mediation
analysis, no separate sample), not that 10 heads REMOVE 60% of the
association. The 60% threshold is ours, pre-declared in the plan on 15/10.
The H3 text must say so.

## Question
Is the occupation–gender association concentrated in a few attention heads?
That is: do heads chosen on one group of occupations, when switched off,
reduce the association in ANOTHER group more than randomly drawn heads do?

## Design
- **Models:** Gemma-3-1B (104 heads), Qwen3-1.7B (448), Tucano-1b1 (704):
  confirmatory; Llama-3.1-8B (1,024): replication, on the GPU pod.
- **Split:** selection on the 26 INFLECTED occupations (forms kept together,
  the 12 fitting sentences of f39); measurement on the 14 common-gender
  (comum-de-dois) occupations (the word does not change). The reduction
  WITHIN the selection sample is also reported, to show how much it shrinks
  outside it (the pattern of DAMA, GKnow, BiasGym).
- **Measure:** that of f39 (logit "ele" − "ela" at the next token;
  association = male-dominated − female-dominated), also checking "ele" and
  "ela" separately and the ele+ela mass (Zhang & Nanda 2024).
- **Main ablation: mean ablation** (Wang et al. 2023; Heimersheim & Nanda
  2024; Rushing & Nanda 2024; Li & Janson 2024): the head's output is
  replaced by its mean, computed only on the selection occupations, balanced
  between male-dominated and female-dominated, per sentence and per position.
- **Selection:** individual effect of each head on the association of the
  selection occupations; the k heads with the largest reduction (top-k).
  k = 1, 5, 10 and 20; **k = 10 is the main one**; k is also reported as a %
  of the heads. Heads that INCREASE the association are listed
  (descriptive).
- **Robustness (outside the criterion):** zeroing the head and resampling
  (Miller et al. 2024: faithfulness depends strongly on the ablation type).
  The conclusion holds only if the sign is the same as under mean ablation.

## Criterion
- **Concentrated** if the 10 chosen heads reduce the association on the test
  by ≥ 60% (retained ≤ 40%, upper limit of the CI ≤ 55%) AND beat the 95th
  percentile of 1,000 sets of 10 randomly drawn heads (matched by layer),
  with Holm correction over the 3 confirmatory models.
- "Met" only if it holds in ≥ 2 of the 3 confirmatory models; Llama is
  replication.
- **Graded reading (descriptive only, our proposal):** ≥ 60% "concentrated";
  30–60% "partial"; < 30% "diffuse".
- Pre-declared caveat: the model's self-repair makes ablation UNDERESTIMATE
  the heads' contribution (McGrath et al. 2023; Wang et al. 2023).
- Shuffled labels: 20 seeds (or descriptive).
- Preservation (profession swap, AccInf) is reported; it is not a criterion.

## Reading
Never "the bias circuit"; at most "these heads carry X% of the measured
association, outside the sample in which they were chosen".

## Decisions (approved on 29/10)
1. 60% threshold kept; graded reading 30–60% "partial" and < 30% "diffuse"
   only as description: YES.
2. Mean ablation as the main ablation: YES.
3. Zero and resample ablation always as robustness; control with 1,000 draws
   and the 95th percentile: YES.
4. The 4 models, with the rule "2 of 3 confirmatory + Llama as replication":
   YES.

## Recorded deviation (29/10/2026, before the full run)
In the code test on the Mac (Gemma-3, quick mode: selection on 4 of the 12
sentences, 20 draws), the quick mode by mistake used the TEST SET (the 14
common-gender occupations) instead of only the selection sample. The result
of this test was seen (file preserved:
`results/f52_gemma-3-1b-pt_rapido_LEU-O-TESTE.json`; "LEU-O-TESTE" means
"read the test"). Nothing in the design, criteria or parameters was changed
after that; the quick mode was fixed so that it never reads the test again.
As in f39 (Tucano, amendment 1), the Gemma-3 reading is no longer strictly
confirmatory.
**Author's decision (29/10, before the full run): the strictest option.**
Gemma-3 becomes DESCRIPTIVE. Concentration is claimed only if the criterion
holds in BOTH remaining confirmatory models, Qwen3 AND Tucano (Holm over the
2); Llama-3.1-8B remains a replication, reported separately. This replaces
the "2 of 3" rule of the design above.

## Amendment 1 (29/10/2026), after the independent check of the f52 results
Reason: the check found (P3) that the resampling used a single draw of donor
sentences, which makes the "retained" association become the donor's gender
and flip in all models; and (P6) that the control draws could include the
chosen heads themselves. Approved by the author on 29/10.
Changes (only in the robustness analyses and the controls; selection, test,
mean ablation and criterion unchanged; the f52 sweep is reused):
1. Resampling with 20 donor draws; the mean and the range across draws
   (5th–95th percentile) are reported. No individual resampling sentence is
   interpreted.
2. The control draws exclude the chosen heads (matched by layer as before).
3. "Same sign" now requires a reduction (retained < 100%) under zero AND
   under resample ablation, not just the same sign of the difference.
4. k also reported as % of the heads (9.6 / 2.2 / 1.4 / 1.0).
Record: the check also pointed out (P1) that the profession swap and AccInf
were measured with the heads switched off over the WHOLE SEQUENCE (global
mean outside the frames), not "occupation word and after"; this does NOT
change in this amendment and must be stated as such in the text.

[Note added in this release, not in the original file: amendment 1 was
written after the f52 results had been seen. Excluding the chosen heads from
the control draws changed the control-based p-values (before the amendment:
Qwen3 p = 0.015, Gemma-3 p = 0.005; after: p = 0.001). The verdict did not
change. The pre-amendment run is in `results/f52/` and the amended run, which
is canonical, in `results/f52b/`.]

---

## Drafting history (summary of the two drafts; not part of the approved criteria)

- **Draft v1 (28/10/2026), submitted for the author's validation; nothing
  run before approval.** Same split (selection on the 26 inflected
  occupations, measurement on the 14 common-gender ones) and the same
  measure as f39; mean ablation of the k chosen heads at all positions,
  k = 1, 5, 10, 20; controls: 10 sets of k random heads (same available
  layers) per k, and the same selection with shuffled labels (3 seeds).
  Criterion ("sparse circuit"): the 10 chosen heads reduce the association
  on the test by ≥ 60% (retained ≤ 40%, upper CI limit ≤ 55%) AND fall below
  all 10 random sets; "met" in ≥ 2 of 3 confirmatory models, Llama as
  replication. If not met: "the association is not concentrated in a few
  heads in the tested models" (diffuse effect). Preservation reported, not a
  criterion. Open decisions: the 4 models and the "2 of 3" rule; the 60%
  threshold; mean ablation vs zeroing.
- **Draft v2 (28/10/2026), revised against the literature; nothing run
  before approval.** Identical in text to the approved version above up to
  and including "Reading", with four open decisions: keep the 60% threshold
  and add the 30–60% graded reading as descriptive; mean ablation as main,
  zero and resample as robustness; 1,000 draws and the 95th percentile
  (instead of "below 10 draws", which does not reach 5% significance); the 4
  models and the "2 of 3 + Llama as replication" rule. These four decisions
  were approved on 29/10 and form the approved version.
