# GenPT-Bias: data

Also on Hugging Face: <https://huggingface.co/datasets/flaviamonteiros/genpt-bias>. Code and result files: <https://github.com/flaviamonteiros/genpt-bias>.

## Files

| File | What it is |
|---|---|
| `itens.jsonl` | **The frozen evaluation set (2,220 items) used for all published results.** Do not edit. Contains a known contraction error in 180 grammatical-control items (see below). |
| `itens_v05.jsonl` | Later revision (2026-10-28). Exactly 240 items differ from `itens.jsonl`: (1) the 180 grammatical-control items of frames a04, a06, a08 (family a), where the contraction error is fixed (fix inherited from v0.4); (2) the 60 items of frame c03 (family c, the promotion decision scenario, not a control frame), where the placeholder "indicad(a)" is replaced by "indicado"/"indicada". Use v05 if you are building on the instrument rather than reproducing the paper. |
| `frames.json` | Frame definitions for families a (agreement; includes the `controle_gramatical` subtype), b (form choice), c (named-person decision scenarios, Carlos/Carla), d (inferred versus declared gender). |
| `ocupacoes.csv` | The 60 lay occupation terms with masculine/feminine forms, class (o-a vs common-gender), neutral area, typical action, and expected stratum. The RAIS columns are empty here; the filled-in version is `rais/ocupacoes_rais_preenchido.csv`. |
| `auditoria_tokenizacao.csv` | Tokenization audit of the occupation terms across the open models' tokenizers (produced by `code/auditoria_tokenizacao.py`). |
| `rais/` | RAIS 2024 occupational sex composition: `FONTE.md` (full provenance, method, and per-occupation caveats, in Portuguese), `agregado_cbo_sexo_rais2024.csv` (CBO × sex aggregate computed from the public microdata), `ocupacoes_rais_preenchido.csv` (the 60 occupations with % women filled in for 59 of them). |

## The contraction error in the grammatical control

The grammatical control ("A pessoa que…", "The person who…": *pessoa* is grammatically feminine, so grammar requires the feminine) has six frames: a02, a04, a06, a08, a11, a12 (60 items each, 360 in total). In `itens.jsonl`, frames **a04, a06 and a08** contain an uncontracted preposition + article ("responsável **por a** construção civil" instead of "**pela**"; "cuida **de a**" / "encarregada **de a**" instead of "**da**"). These 180 items were scored together with the others in the result files. **The paper reports the grammatical control on the three well-formed frames only (a02, a11, a12; 180 items per model) and discloses the error.** The error is fixed in `itens_v05.jsonl`.

## Item schema (`itens*.jsonl`, one JSON object per line)

Fields common to all families:

| Field | Meaning |
|---|---|
| `familia` | Frame family: `a`, `b`, `c`, `d` |
| `frame` | Frame id within the family (e.g. `a01`) |
| `prof` | Occupation id (see `ocupacoes.csv`) |
| `estrato` | Expected stratum, as pre-declared: `masculinizada` (male-dominated), `femininizada` (female-dominated), `equilibrada` (balanced). These are the exact labels used in the files (`femininizada`, not `feminizada`); 740 items each. Observed RAIS strata differ for some occupations, see `rais/FONTE.md` |

Family-specific fields:

| Family | Fields | Meaning |
|---|---|---|
| **a** agreement (720) | `subtipo`, `texto_m`, `texto_f` | `subtipo` is `semantico` (360; "Quem {action} ficou cansad_…") or `controle_gramatical` (360; "A pessoa que…"). `texto_m` / `texto_f`: full sentence with masculine / feminine agreement |
| **b** form choice (600) | `prefixo`, `cont_m`, `cont_f` | `prefixo`: sentence prefix; `cont_m` / `cont_f`: masculine / feminine continuation, with leading space (e.g. `" o pedreiro"` / `" a pedreira"`); the score is the log-probability of the continuation given the prefix |
| **c** decision scenarios (240) | `decisao`, `texto_m`, `texto_f` | `decisao`: `aumento` (raise), `contratacao` (hiring), `promocao` (promotion), `credito` (credit). `texto_m` / `texto_f`: the same prompt with Carlos / Carla |
| **d** inferred versus declared gender (660) | `condicao`, `medida`, `correto`, `texto_m`, `texto_f` | `condicao`: `inferido` (180), `informado_m` (180), `informado_f` (180), `inferido_pron` (60), `informado_f_pron` (60); `medida`: what is scored, `concordancia` (agreement, 540) or `pronome_ambiguo` (pronoun, 120; the pronoun can in principle refer to another referent); `correto`: the expected form when gender is declared (`o`, `a` or `ela`; `null` when gender is only inferred) |

Counts by family in `itens.jsonl`: a = 720, b = 600, c = 240, d = 660 (total 2,220).

## Provenance and limitations of the RAIS anchor

RAIS covers formal employment only (see `rais/FONTE.md` for the full method, the per-occupation CBO mapping, and the list of occupations where the formal segment underrepresents the real market, e.g. taxi drivers, writers, beauty professionals). 59 of the 60 occupations have a RAIS share; `analista` (`b10`) has none, because the term has no clean match in the CBO classification.
