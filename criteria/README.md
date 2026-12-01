# Pre-declared criteria

This folder holds English translations of the four internal criteria files
that fixed, before the corresponding runs, the decision rules for the
intervention and replication experiments.

| File | Experiment | Approved |
|---|---|---|
| `f39-linear-erasure-and-rlace.md` | f39 linear erasure (difference of means, LEACE) and f40 RLACE; amendment 1 (19/10/2026) and amendment 2 for RLACE (28/10/2026) | 19/10/2026 |
| `f43-high-activation-neurons.md` | f43 neurons at high activation; amendment 1 (21/10/2026) | 21/10/2026 |
| `f52-attention-heads.md` | f52/f52b attention-head ablation; recorded deviation and amendment 1 (29/10/2026) | 29/10/2026 |
| `replication-heldout-R1-R3.md` | Held-out replications R1, R2, R3 | 28/10/2026 |

## What kind of pre-registration this is

- These criteria were **self-registered** in dated internal files before the
  corresponding runs. There was **no external registry** (no OSF, AsPredicted
  or similar), and no time-stamped third-party record exists.
- The files were **not public until this release**. Readers can check their
  internal consistency and their agreement with the result files, but not
  their dates independently.
- The translations are faithful and complete as to rules, thresholds,
  amendments, deviations and dates. Internal remarks (references to
  conversations, assistants, local file paths, budget notes) were removed.
  Notes added in this release are marked as such.
- Codes such as A1, A3, A4, M2, M6, M10, M12, M13 refer to items of the
  project's internal instrument audit; P1, P3, P6 refer to points of the
  independent check of f52. Those documents are not part of this release.

## Known exceptions

1. **Pilot runs had already measured the f39 test set.** Pilot runs f30
   (18/10/2026) and f38 (19/10/2026) measured the 14 common-gender test
   occupations before the f39 criteria were written (19/10/2026).
2. **f39 amendment 1 followed a code test that read the Tucano test set.**
   The quick code test read the final test for 4 Tucano configurations before
   amendment 1 was written; the file records this as a deviation and
   declares the Tucano reading no longer strictly confirmatory.
3. **f43 amendment 1 followed a development-only pilot.** The quick code
   test that motivated it did not read the final test.
4. **f52: deviation before the full run.** The Gemma-3 quick test read the
   test set by mistake; by the author's decision before the full run, Gemma-3
   became descriptive and the confirmatory claim requires both Qwen3 and
   Tucano.
5. **f52 amendment 1 was written after the results and after an independent
   check.** It changed only the robustness analyses and the control draws
   (the controls now exclude the chosen heads). The change in the control
   draws moved the control p-values (before: Qwen3 p = 0.015, Gemma-3
   p = 0.005; after: p = 0.001). The verdict is unchanged. The
   pre-amendment run is kept in `results/f52/`; the amended run in
   `results/f52b/` is canonical (see `MANIFEST.md`).
6. **R3 design adjustment.** The R3 specification replaced the approved
   "50/50 split by seed" with the f39 split before running; the file states
   the reason.
