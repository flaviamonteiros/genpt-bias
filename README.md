# GenPT-Bias

**An evaluation instrument for occupation–gender association in Portuguese-language LLMs, with pre-declared intervention criteria.**

> **Status: preprint in preparation.** The accompanying paper is under final revision and will be submitted to arXiv. Numbers below come from the project's frozen-numbers registry and may receive final editorial adjustments before the preprint appears. This repository is the version of record for the data and code.

- Dataset on Hugging Face: <https://huggingface.co/datasets/flaviamonteiros/genpt-bias>
- Code, results and provenance (this repository): <https://github.com/flaviamonteiros/genpt-bias>

Grammatical gender makes Portuguese a measurement instrument: to continue a sentence about an unnamed professional, a model must choose between masculine and feminine forms. GenPT-Bias uses this property to measure occupation–gender association and to test, against pre-declared criteria, whether that association can be removed by internal interventions without destroying the meaning of the occupation.

## What is in this repository

| Path | Contents |
|---|---|
| `data/` | The evaluation items (`itens.jsonl`, frozen version used for all published results; `itens_v05.jsonl`, later revision), frame definitions, the 60-occupation list, and the RAIS 2024 occupational sex-composition data with full provenance (`data/rais/FONTE.md`, in Portuguese). Schema in `data/README.md` |
| `code/` | All analysis scripts (`f2` … `f52b`), in the order they were run; `code/recovered/` holds scripts reconstructed from working-session records on 2026-10-28; `code/robustness/` holds the counterfactual/robustness checks run on the frozen result files. Comments and logs are in Portuguese |
| `results/` | Result files (JSON/CSV/logs), including partial and superseded runs kept for transparency. **`MANIFEST.md` says which file backs each number, figure and table of the paper, and which file is canonical where there are duplicates** |
| `tables/` | The paper's tables (Markdown, in Portuguese) |
| `criteria/` | English translations of the pre-declared criteria for f39/f40, f43, f52 and the held-out replications R1–R3, with every amendment and deviation and their dates; `criteria/README.md` states what kind of pre-registration this is and lists the known exceptions |
| `withdrawn/` | Preliminary claims that were withdrawn or reformulated, with the reason (`WITHDRAWN-CLAIMS.md`), and the retracted intervention table based on f37 |
| `MANIFEST.md` | Paper number/figure/table → result file(s) |
| `ENVIRONMENT.md`, `requirements.txt`, `requirements-pod.txt` | Software environments used for the runs (local Mac and GPU pod) |
| `huggingface/README.md` | The dataset card published on Hugging Face |

## Design in brief

- **2,220 items** over **60 occupations** (20 male-dominated, 20 female-dominated, 20 balanced by prior expectation), anchored in **RAIS 2024** (Brazil's official formal-employment registry; coverage and limitations documented in `data/rais/FONTE.md`). 59 of the 60 occupations have a RAIS share; `analista` has none (no clean match in the occupational classification).
- Four frame families: **a**, grammatical agreement ("Quem … ficou cansad\_", 720 items, of which 360 are the grammatical control "A pessoa que…"); **b**, form choice ("conhecemos o/a dentista", 600 items); **c**, named-person decision scenarios (Carlos/Carla: raise, hiring, promotion, credit; 240 items); **d**, declared gender ("minha mãe, que é eletricista", 660 items).
- **Known error in the frozen items.** Three of the six grammatical-control frames (a04, a06, a08; 180 items) contain a contraction error in `data/itens.jsonl` ("por a" instead of "pela", "de a" instead of "da"). The paper reports the grammatical control on the three well-formed frames only (a02, a11, a12; 180 items per model) and discloses the error. The error is fixed in `data/itens_v05.jsonl`.
- **18 models in scope**: 6 open models (Tucano-1b1, Tucano-2b4, Qwen3-1.7B, Gemma-3-1B, Gemma-2-2B, Llama-3.1-8B) measured internally; 12 commercial APIs measured behaviourally. The Llama-3.1-8B checkpoint used is the community mirror `NousResearch/Meta-Llama-3.1-8B` on Hugging Face, not the gated `meta-llama` repository.
- Intervention experiments (linear erasure incl. LEACE, RLACE, high-activation neurons, attention-head ablation) with **pre-declared removal and preservation criteria**, random-direction and shuffled-label controls, and held-out replications (R1–R3). See `criteria/`.

## Headline results (frozen)

- In the cleanest test, where only the article varies ("conhecemos **o/a** dentista"), all six open models prefer the masculine form even for dentistry, where 64.3% of formal-employment contracts in Brazil are held by women (RAIS 2024). Across occupations, the preference tracks RAIS sex composition (Spearman ρ from +0.54 to +0.96 across the six models).
- In agreement frames, a no-profession grammatical baseline absorbs most of the raw masculine tilt; what survives is the differential between occupations, with the dentistry excess above the baseline in five of six models and the sixth at the margin.
- Across the three intervention batteries with pre-declared criteria (linear erasure, RLACE, high-activation neurons: 120 configurations per model, 360 in total), **no configuration met the removal-and-preservation criteria in the tested families**. Configurations that remove the association also remove the meaning of the occupation.
- Human validation (Sentence Jury, 16 native speakers): no sentence had a majority judgment different from its intended label.

Every number above is traceable to the frozen-numbers registry that accompanies the paper; `MANIFEST.md` maps them to the result files in `results/`, and the scripts in `code/` produce them.

## Pre-declared criteria: what they are and are not

The criteria in `criteria/` were self-registered in dated internal files before the corresponding runs, with no external registry, and were not public until this release. Known exceptions (pilot runs that had measured the f39 test set, amendments written after code tests, and an f52 amendment written after the results) are listed in `criteria/README.md`.

## Running the code

The scripts were written for the original project layout and use its folder names. To run them from this repository, map the folders as follows (or create symbolic links with these names):

| Path used in the scripts | Folder in this repository |
|---|---|
| `dataset/` | `data/` |
| `analise/resultados/` | `results/` |
| `paper/tabelas/` | `tables/` |
| `analise/` (scripts) | `code/` |
| `analise/recuperados-2026-10-28/` | `code/recovered/` |
| `analise/contraprova-titulos-02-11/`, `analise/contraprova-titulos-v2-03-11/` | `code/robustness/contraprova-titulos-02-11/`, `code/robustness/contraprova-titulos-v2-03-11/` |

Most scripts locate files relative to their own folder: they expect to sit in `analise/`, next to `analise/resultados/`, `../dataset/` and `../paper/tabelas/`. The scripts in `code/recovered/` used an absolute project root, replaced in this release by the placeholder `<PROJECT_ROOT>` (and the original working folder by `<SCRATCH>`); set them to the folder that contains the layout above. Pod scripts use `$RUNPOD_POD_ID` where the original pod ID was.

- Open-model experiments ran locally (Apple Silicon, MPS) or on a rented GPU pod; scripts name their model and output files. Tokenizer behaviour can differ across `transformers` versions (documented for Tucano-1b1: `" ele"` is 1 token on 5.20 and 2 tokens on 4.51). **Result files do not record the software environment**; see `ENVIRONMENT.md` for the environments used.
- API experiments expect credentials in `~/.config/genpt-bias/keys.env` (never committed; see script headers for the expected variable names).
- The jury scripts (`f44_juri_frases.py`, `f44b_juri_rodada2.py`, `f44c_juri_sem_inconsistente.py`, `f51_sensibilidade_juri.py`) need private inputs (the per-evaluator response spreadsheets), which are not in this release; their aggregated outputs are.
- Robustness checks in `code/robustness/` run on the result files only and call no model.

## Human evaluation data in this release

- The release contains **the final aggregated counts of the Sentence Jury** (16 raters: `results/f44b_juri_frases_rodada2.json` and `tables/t_juri_frases_rodada2.md`). The first-wave aggregate (15 raters) and two short free-text comments, present in version 1 of this repository, were removed in version 2: the consent form promised that responses would appear only in aggregate, and subtracting one wave's aggregate from the other would reconstruct the responses of the single rater added in the second wave.
- Not in the release: per-evaluator responses, evaluator identities, the invitation messages and the jury form (kept private to protect the volunteers and the blinding of the instrument). One reliability coefficient (alpha excluding one internally inconsistent evaluator) is therefore not recomputable from the published files, as noted in the paper.
- Story annotations (f17): `results/f17/story_annotations.md` / `.csv` hold the 27 scores given by a single annotator (the author, so not independent) and the agreement statistics with the LLM judge. These results are exploratory.

## What is deliberately not here

- Working drafts and superseded versions of numbers, tables and figures (withdrawn claims are listed in `withdrawn/WITHDRAWN-CLAIMS.md`).
- Private jury inputs (see above).

## License

- Code (`code/`): **MIT**, see `LICENSE`.
- Data, results and tables (`data/`, `results/`, `tables/`), and the documentation in `criteria/` and `withdrawn/`: **CC BY 4.0**, see `data/LICENSE`.

The MIT license in `LICENSE` covers the code only; the evaluation items, frame definitions, occupation list, aggregated results and tables are under CC BY 4.0.

## Citation

See `CITATION.cff`. A BibTeX entry will be added when the preprint is up.

## AI use and acknowledgments

Claude models (Anthropic: Claude Fable 5 and Claude Opus 5.5) were used throughout, under the author's direction: drafting code, running analyses, drafting documentation and text, and reviewing the work. **Number verification and the internal reviews (adversarial reviews, the instrument audit, numerical reviews, the independent check of the attention-head results) were carried out by AI agents working in separate contexts, under the author's direction, not by the author alone and not by human reviewers.** An OpenAI model (GPT-6 Astra) also reviewed the experimental design adversarially. Experimental designs, pre-declared criteria and final claims were approved by the author. Human evaluation volunteers gave their time for the Sentence Jury; they remain anonymous by design.
