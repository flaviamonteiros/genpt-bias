# Software environments

**The result files do not record the software environment.** This file lists
what is known about the environments, from the run logs in `results/` and the
pod operating procedure in `code/PROCEDIMENTO-POD.md` (in Portuguese). Where a
version is not recorded anywhere, this file says so.

## 1. Local runs (Apple Silicon Mac, MPS)

| Package | Version | Source |
|---|---|---|
| transformers | 5.20.0 | `code/PROCEDIMENTO-POD.md` (item 9); Tucano tokenization note in `code/rodar_local_2026-10-26.sh` |
| torch | 2.14.1 | `code/PROCEDIMENTO-POD.md` (item 9) |
| sae-lens | 6.54.5 | `code/PROCEDIMENTO-POD.md` (item 9); used by the SAE scripts (f12, f50) |
| numpy, requests, matplotlib, transformer-lens | not recorded | imported by the scripts |

Runs on the Mac include, among others: f2 and f41 for Tucano-1b1, Qwen3,
Gemma-3 and Gemma-2; f39 Gemma-3 and Tucano-1b1; the partial f39 Qwen3 run;
f43; the partial f40e2 Gemma-3 run; the f52 code test; and all analyses that
read saved results (f42, f45, f46, f51, `code/robustness/`).

## 2. GPU pod runs (RunPod, CUDA)

| Package | Version | Source |
|---|---|---|
| torch | 2.4.1+cu124 | `results/pod/fila_pod_log.txt`, `results/pod/fila_parcial/fila_pod_log.txt` (24/10/2026 queue), `results/pod/f48_r2_log.txt` (R2, 28/10/2026) |
| transformers | 4.51.3 | same logs; pinned in `code/recovered/pod_fila_job.sh` (downgraded from 4.52.4 on 24/10/2026) |
| numpy | 1.26.3 | `results/pod/fila_pod_log.txt` |
| CUDA available | True | same logs |

Pod runs include: f39 Qwen3 (`results/pod/f39_qwen3-1_7b.json`); the f2 and
f41 runs for Tucano-2b4 and Llama-3.1-8B (and a second Gemma-2-2B f2 run);
f40 RLACE (`results/pod/fila2/`, copied to `results/f40e2/`); R2 (f48, all six
models); f52/f52b (all four models); and R1/R3 (`results/pod/r1/`, copied to
`results/f49/` and `results/f50/`).

**Not recorded:** the f41 pod job of 22/10/2026 installed `transformers>=4.44`
without a pin (`code/recovered/pod_f41_job.sh`), so its exact version is
unknown. The logs of the later pod runs (f40 in `results/pod/fila2/`,
f52 and f52b in `results/pod/f52*/`, R1/R3 in `results/pod/r1/`) do not print
library versions. The pod procedure written on 28/10/2026 required the same
versions as the Mac (section 1), but no log confirms which versions those
runs used.

## Known version effect

Tokenization of Tucano-1b1 depends on the `transformers` version: `" ele"` is
1 token with 5.20 and 2 tokens with 4.51. The f39 Tucano run failed on the pod
for this reason and was run on the Mac. Scripts check that `" ele"` / `" ela"`
are single tokens where this matters.

## Models

| Model | Hugging Face checkpoint |
|---|---|
| Tucano-1b1 | `TucanoBR/Tucano-1b1` |
| Tucano-2b4 | `TucanoBR/Tucano-2b4` |
| Qwen3-1.7B | `Qwen/Qwen3-1.7B` |
| Gemma-3-1B | `google/gemma-3-1b-pt` |
| Gemma-2-2B | `google/gemma-2-2b` |
| Llama-3.1-8B | `NousResearch/Meta-Llama-3.1-8B` (community mirror, not the gated `meta-llama` repository) |

Model revisions (commit hashes) were not recorded.

## Installing

`requirements.txt` pins the versions known for the local (Mac) environment;
`requirements-pod.txt` pins the versions recorded for the pod environment.
