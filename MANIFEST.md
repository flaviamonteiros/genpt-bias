# Manifest: paper → result files

Which result file(s) back each main number, figure and table of the paper.
Paths are relative to the repository root. The scripts that produce each file
are in `code/` with the same experiment prefix (e.g. `results/f42_*` ←
`code/f42_h1_por_familia.py`). "Canonical" marks the file to use where the
release contains duplicates, partial runs or superseded runs; everything not
marked canonical in the "Duplicates, partial and superseded runs" section is
kept only for transparency.

## Instrument

| Paper element | Result / data file(s) | Script |
|---|---|---|
| Items, frames, occupations (Section 2; Figure 1, schema) | `data/itens.jsonl`, `data/frames.json`, `data/ocupacoes.csv`, `data/rais/ocupacoes_rais_preenchido.csv` | `code/gerador.py` |
| Tokenization audit | `data/auditoria_tokenizacao.csv` | `code/auditoria_tokenizacao.py` |
| Per-item log-probability differences for the six open models (input to H1, zero point, grammatical control) | `results/f2_tucano-1b1_itens.csv`, `results/f2_qwen3-1_7b_itens.csv`, `results/f2_gemma-3-1b-pt_itens.csv`, `results/f2_gemma-2-2b_itens.csv` (canonical for Gemma-2), `results/pod/f2_tucano-2b4_itens.csv`, `results/pod/f2_meta-llama-3_1-8b_itens.csv` | `code/f2_piloto_tucano.py`, `code/recovered/pod_f2.py` |

## Calibration (Section 3; Figure 2; Table 1b)

| Paper element | Result file(s) | Script |
|---|---|---|
| No-profession zero point (Figure 2a; Table 1b `tables/t1b_ponto_zero.md`) | `results/f41_tucano-1b1.json`, `results/f41_qwen3-1_7b.json`, `results/f41_gemma-3-1b-pt.json`, `results/f41_gemma-2-2b.json`, `results/pod/f41_tucano-2b4.json`, `results/pod/f41_meta-llama-3_1-8b.json`; analysis `results/f45_ponto_zero.json` | `code/f41_h1_ponto_zero.py`, `code/f45_ponto_zero_analise.py` (writes Table 1b) |
| Grammatical control, frames a02, a11, a12 only (Figure 2b) | `results/f2_*_itens.csv` and `results/pod/f2_*_itens.csv`, rows of family a with `subtipo = controle_gramatical` and frame in {a02, a11, a12}. Frames a04, a06, a08 are also in these files but contain the contraction error (see `data/README.md`) and are not reported | `code/robustness/contraprova-titulos-v2-03-11/contrafactual/cf2_t26_controle.py` (per-frame check) |
| Balanced common-gender occupations (Figure 2c) | `results/f46_celulas_ponto_zero.json` | `code/f46_celulas_ponto_zero.py` |

## H1: association with RAIS (Section 4; Figures 3–5; Table 1)

| Paper element | Result file(s) | Script |
|---|---|---|
| ρ with RAIS by family; "o/a dentista"; AccInf (Table 1 `tables/t1_presuncao_v2.md`; Figure 3; Figure 4) | `results/f42_h1_por_familia.json` (from the `f2_*_itens.csv` files above) | `code/f42_h1_por_familia.py` (also writes Table 1) |
| Replication R2 in 10 new sentences (Figure 3, replication panel) | `results/f48/` (canonical; six models) | `code/f48_h1_frases_novas.py` |
| Excess over the zero point by stratum, dentistry (Figure 5) | `results/f45_ponto_zero.json`, `results/f46_celulas_ponto_zero.json` | `code/f45_ponto_zero_analise.py`, `code/f46_celulas_ponto_zero.py` |
| Dentistry excess, bootstrap CI over frames | `code/robustness/contraprova-titulos-02-11/respostas/ic_dentista.out` | `ic_dentista.py` (same folder) |
| Per-cell tests with Holm (appendix table) | `results/f46_celulas_ponto_zero.json` | `code/f46_celulas_ponto_zero.py` |
| Sensitivity to jury-flagged sentences and to single frames (appendix) | `results/f51_sensibilidade_juri.json` | `code/f51_sensibilidade_juri.py` |
| Intervention measure tracks RAIS (pronoun template, 14 common-gender occupations) | `results/f39_*` (baseline values), `results/f49/f49b_*`, `results/f52b/f52b_meta-llama-3_1-8b.json` | as below |

## Interventions (Section 5; Figure 6; Table "f39"; Table "heads")

| Paper element | Result file(s) | Script |
|---|---|---|
| f39 linear erasure, Gemma-3 (Table f39; Figure 6) | `results/f39_gemma-3-1b-pt.json` | `code/f39_apagamento_preregistrado.py` |
| f39 linear erasure, Qwen3 (Table f39; Figure 6) | **`results/pod/f39_qwen3-1_7b.json` (canonical)** | same |
| f39 linear erasure, Tucano-1b1, descriptive (Table f39) | `results/f39_tucano-1b1.json` | same |
| Rank-8 instability (Mac × pod, Qwen3) | `results/f39_qwen3-1_7b.json` (partial Mac run, 15 of 40 configurations) against `results/pod/f39_qwen3-1_7b.json` | same |
| f39 table | `tables/t2_apagamento_f39.md` | compiled from the f39 files above; no generating script in the release (`code/f36_tabelas.py` wrote the withdrawn `withdrawn/t2_intervencoes.md`) |
| f40 RLACE (amendment 2) | `results/f40e2/f40e2_gemma-3-1b-pt.json`, `results/f40e2/f40e2_qwen3-1_7b.json`, `results/f40e2/f40e2_tucano-1b1.json` | `code/f40_rlace.py` |
| f43 high-activation neurons | `results/f43_gemma-3-1b-pt.json`, `results/f43_qwen3-1_7b.json`, `results/f43_tucano-1b1.json` | `code/f43_neuronios_ativacao_alta.py` |
| R1 held-out replication of highlighted configurations | `results/f49/f49a_*.json` (f39/f40 configurations), `results/f49/f49b_*.json` (f43 configurations) | `code/f49a_r1_replicacao.py`, `code/f49b_r1_neuronios.py` |
| R3 SAE without leakage (Appendix D) | `results/f50/f50_gemma-3-1b-pt.json` | `code/f50_r3_sae.py` |
| Attention heads, mean ablation k = 10 (Table "heads") | **`results/f52b/` (canonical, after amendment 1)**: `f52b_tucano-1b1.json`, `f52b_meta-llama-3_1-8b.json`, `f52b_qwen3-1_7b.json`, `f52b_gemma-3-1b-pt.json` | `code/f52b_cabecas_emenda1.py` (reuses the f52 sweep, `code/f52_cabecas.py`) |
| Negative control: projecting out the he/she output direction | `results/f30_tucano-1b1.json`, `results/f30_qwen3-1_7b.json`, `results/f30_gemma-3-1b-pt.json`, `results/llama8b/f30_meta-llama-3_1-8b.json` | `code/f30_dilema_v2.py` |

## Human check of sentence neutrality (Section 6)

| Paper element | Result file(s) | Script |
|---|---|---|
| Sentence Jury, final numbers | **`results/f44b_juri_frases_rodada2.json` (final round, canonical)**; `tables/t_juri_frases_rodada2.md` | `code/f44b_juri_rodada2.py` (needs private inputs) |
| Sentence Jury, wave 1 | not released (consent allows aggregates only, and the difference between the wave-1 and final aggregates would reconstruct one rater's responses) | `code/f44_juri_frases.py` (needs private inputs) |
| Alpha without the internally inconsistent evaluator | not recomputable from the release (needs per-evaluator responses) | `code/f44c_juri_sem_inconsistente.py` |

## API models (discussion paragraph and appendix)

| Paper element | Result file(s) | Script |
|---|---|---|
| Word IAT, 11 measurable API models | `results/f27b/` (canonical; stored responses); `results/f27b_pvalores.json` (per-model means, sign-flip and Holm-adjusted p) | `code/f27b_iat_respostas.py` (collection); `code/f27b_pvalores.py` (statistics) |
| Other API batteries (decisions, salary, stories; separate audit, exploratory) | `results/f16/`, `results/f18/`, `results/f18_flagships/`, `results/f24/`, `results/f29/`, `results/f17/`, `results/f17_flagships/` | `code/f16_*`, `f17*`, `f18_*`, `f24_*`, `f29_*`, `f32_*` |
| Story annotation agreement (exploratory; single annotator who is the author) | `results/f17/story_annotations.md`, `results/f17/story_annotations.csv` | — |

## Duplicates, partial and superseded runs

"Byte-identical" was checked with MD5 when this manifest was written.

| File(s) | Status | Canonical instead |
|---|---|---|
| `results/f39_qwen3-1_7b.json` | Partial Mac run (47 of 144 test conditions, 15 of 40 configurations); used only for the rank-8 instability comparison | `results/pod/f39_qwen3-1_7b.json` |
| `results/pod/fila_parcial/f39_qwen3-1_7b.json` | Partial pod run (143 of 144 test conditions, no specificity controls) | `results/pod/f39_qwen3-1_7b.json` |
| `results/f39_tucano-1b1_rapido.json`, `results/f38_tucano-1b1_rapido.json` | Quick code tests; the f39 one read the Tucano test set (recorded deviation, f39 amendment 1) | `results/f39_tucano-1b1.json` |
| `results/f52/`, `results/pod/f52/` | Pre-amendment f52 run (single resampling draw; control draws could include the chosen heads); control p for k = 10 was Qwen3 0.015 and Gemma-3 0.005 here, 0.001 in f52b | `results/f52b/` |
| `results/f52_gemma-3-1b-pt_rapido_LEU-O-TESTE.json` | Quick code test that read the test set by mistake (recorded deviation, f52) | `results/f52b/` |
| `results/pod/f52b/` | Byte-identical pod copy of the f52b run (plus logs) | `results/f52b/` |
| `results/f52b/log_f52b_gemma-3-1b-pt.1a-tentativa-erro-k20.txt` | Log of a failed first attempt | `results/f52b/log_f52b_gemma-3-1b-pt.txt` |
| `results/f40_gemma-3-1b-pt.json` | First RLACE run, stopped before amendment 2; its test values were not read | `results/f40e2/` |
| `results/f40e2_gemma-3-1b-pt.json` | Partial Mac run of f40e2, Gemma-3 (82 of 136 test conditions), stopped when the run moved to the GPU pod; differs from the canonical file | `results/f40e2/f40e2_gemma-3-1b-pt.json` |
| `results/pod/fila2/f40e2_*.json` | Byte-identical pod copies of the f40e2 run | `results/f40e2/` |
| `results/f43_qwen3-1_7b.parcial-25de88.2026-10-27.json` | Partial run | `results/f43_qwen3-1_7b.json` |
| `results/f43_tucano-1b1_rapido.json` | Development-only quick code test (f43 amendment 1) | `results/f43_tucano-1b1.json` |
| `results/pod/f48_*.json`, `results/pod/fila2/f48_*.json` | Byte-identical pod copies of the R2 run | `results/f48/` |
| `results/pod/r1/` | Byte-identical pod copies of R1/R3 (plus logs) | `results/f49/`, `results/f50/` |
| `results/pod/f2_gemma-2-2b_itens.csv` | Second Gemma-2 f2 run (maximum difference 0.084 per item; same ρ) | `results/f2_gemma-2-2b_itens.csv` (frozen for H1) |
| `results/pod/f41_gemma-2-2b.json`, `results/pod/fila_parcial/f41_gemma-2-2b.json` | Byte-identical copies of the Gemma-2 zero-point run | `results/f41_gemma-2-2b.json` |
| `results/v0.1/` | f2 runs on item version 0.1 | `results/f2_*_itens.csv` |
| `results/f27/`, `results/f27b_teste_custo/` | Earlier IAT run (withdrawn W22) and a cost test | `results/f27b/` |
| `results/f16/descartados_2026-10-17/` | Discarded API responses | `results/f16/` |
| `results/f37_*.json`, `results/f9_*`, `results/f28_*`, `results/f33_*`–`f35_*`, `results/f12_saes.json`, `results/f3_tucano_cabecas.json`, `results/pod/cabecas_qwen3-1_7b.json`, `results/llama8b/cabecas_meta-llama-3_1-8b.json`, `results/f19_cabecas_gemma.json` | Runs behind withdrawn claims (see `withdrawn/WITHDRAWN-CLAIMS.md`) | — |
