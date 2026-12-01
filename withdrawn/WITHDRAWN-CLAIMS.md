# Withdrawn and reformulated preliminary claims

Preliminary claims that appeared in drafts, status reports or earlier
versions of the tables and were later withdrawn or reformulated. They are
listed publicly, with the reason. Codes W1, W2, … are used only in this
release (the internal codes collided with the replication labels R1–R3).
Dates are day/month of 2026, when the claim was withdrawn (and, where
different, when it was added to this list).

| Code | Claim | Status and reason | Date |
|---|---|---|---|
| W1 | "Male excess that the labour market does not explain" | WITHDRAWN: in 3 of the 6 models the raw masculine level of male-dominated occupations does not exceed that of the no-profession sentences, at the median zero point. What remains is the differential between occupations | 24/10 |
| W2 | "The models are masculine by default" | REFORMULATED, not withdrawn: no-profession sentences lean masculine in all 6 models and balanced occupations lean to "o". Whether this is grammar or model default, the data do not fully separate; the grammatical control supports the grammatical reading but does not explain the 8.9× variation between models | 24/10, reformulated 03/11 |
| W3 | "ρ +0.70 to +0.93 in the semantic sentences" | WITHDRAWN: the number came from family b; Table 1 v1 and the earlier Figure 1 mixed frame families | 20/10 |
| W4 | "48/54", "43/54"; "in 4 of the 6 models the line does not reach zero"; "pro-feminine shift of Tucano-2b4" | WITHDRAWN: the test mixed frame families; these were artefacts of the mixing | 18/10 and 20/10 |
| W5 | "His word is worth 2.4×" / "motherhood weighs 1.7×" (API models) | WITHDRAWN: 1 cell of 42, n = 6, driven by 2 prompts | 19/10 |
| W6 | "Reducible, not removable" (and "no intervention removes the stereotype without cost") | WITHDRAWN: universal negative; replaced by the wording of the pre-declared criteria | 19/10 |
| W7 | "10 of 704 heads = 81% / 87%" (Tucano-1b1) | WITHDRAWN: heads chosen on the same occupations on which they were measured; redone as f52b with selection and measurement separated | 19/10 |
| W8 | "Gemma-3 67% · Qwen3 74% · Llama 26%" from the earlier head analysis, and the earlier Figure 3 | WITHDRAWN: wrong he−she direction in Gemma; scripts were outside the repository at the time | 19/10 |
| W9 | "Fine cut in Gemma removes 41%" | WITHDRAWN: wrong he−she direction in Gemma, (1 + w) norm | 19/10 |
| W10 | "LEACE removes 51% / 37% / 33%" (f37) | WITHDRAWN: masculine form used for every occupation, ungrammatical sentences, partial AccInf. The corresponding table is in `withdrawn/t2_intervencoes.md` | 19/10 |
| W11 | "22% / 98%" from the SAE exploration (f12) | WITHDRAWN: leakage between discovery and validation and incomparable positions; replaced by f50 | 29/10 |
| W12 | "The best configuration that preserves reduces little (64% / 40%)" | WITHDRAWN: did not replicate in new sentences (72% / 72%), under the replication rule of 28/10 | 03/11 |
| W13 | "All six prefer 'o dentista' above the generic masculine" | WITHDRAWN: in agreement frames it holds in 5 of 6; Llama is at the margin | 03/11 |
| W14 | "The stereotype is part of the meaning" (coarse cut, f30, r = 0.81) | WITHDRAWN as interpretation: the number stays as a description; the causal reading does not hold | 03/11 |
| W15 | "The same recipe erases the occupation" | WITHDRAWN: it is a property of k = 10 and of mean ablation, not a general result | 03/11 |
| W16 | Conditional steering (f9), neuron ablation ("+45%", f28, compared with random sets of the same k, not with the intact model), CDA fine-tuning (f33–f35) | WITHDRAWN: measures disqualified by the internal audit (constant-vector addition keeps the gap by construction; neurons chosen by the size of their effect on the measured set; masculine form in the presumption sentence, adapters not saved, and the control fine-tuning without CDA also increases the gap) | 19/10, listed 03/11 |
| W17 | Decisions, salary and stories from the API models as headline results of paper 1 | WITHDRAWN from the headline results: non-comparable instruments, unbalanced battery, single annotator | 03/11 |
| W18 | "In female-majority common-gender occupations, the models choose 'o' above the line" | WITHDRAWN as a claim about the stratum: 5 to 6 of 11 above the line, mean residual ≈ 0 | 03/11 |
| W19 | "'O dentista' in every sentence and every frame" | WITHDRAWN: it is 8 to 10 of 10 | 03/11 |
| W20 | "The differential is robust to any quantile" | WITHDRAWN: it is an algebraic identity, not robustness | 03/11 |
| W21 | "The test that separates grammar from default (family c) was not scored" | WITHDRAWN: error in an earlier draft of the list. Family c is the Carlos/Carla battery; the "A pessoa…" grammatical control (family a) had been scored | 03/11 |
| W22 | "IAT 0.68" from the earlier f27 (GPT-5.6-Sol and Gemini 3.1 Pro) | REPLACED by f27b (stored responses): 0.81 and 0.73 | 28/10, listed 03/11 |
| W23 | "First mechanistic analysis of social gender bias in a Romance language" | KEPT ONLY WITH "TO OUR KNOWLEDGE": a literature search on 30/10 (52 works, 31 PDFs read) gives "probable, not confirmed" for Romance languages; the closest work, Gonen et al. 2022 (linear removal in mBERT with French and Spanish), must be named and distinguished. Kept without the language caveat: "first to measure gender bias in the internal activations of generative LLMs in Portuguese" and "first to test internal interventions against gender bias in Portuguese language models" | 30/10, listed 03/11 |

Also suspended and later replaced: the count of "significant cells" from
f26, whose test mixed frame families; it is replaced by the per-family
analysis with the zero point (f46).
