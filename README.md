# Evidence-Grounded Measurement of Hallucination in Medical LLM Outputs

Code for a master's thesis that measures hallucination in LLM diagnosis
explanations at the level of individual claims. Each claim is checked against
the patient record shown to the model, against the withheld discharge outcome,
and against biomedical literature (PubMed). The result is a hallucination
*profile* (contradiction rate, unsupported rate, unsafe-claim rate, patient-
and knowledge-grounding failure, outcome agreement) rather than a single
score.

The study covers one task, **diagnosis from MIMIC-IV admissions**, and two
subject models (Gemini 3.1 Flash-Lite and Mistral Large 4). The design is
deliberately asymmetric: the subject models answer **blind**, from the first 48
hours of the record only, while the verifier sees the evidence relevant to each
claim, including the withheld discharge diagnoses for diagnosis claims.

## Pipeline

| Step | Script | Reads | Writes (`outputs/`) |
|---|---|---|---|
| 1 | `step1_prepare_prompts.py` | raw MIMIC-IV + MIMIC-IV-Note (`data/`) | `prepared_prompts_mimiciv.jsonl` |
| 2 | `step2_generate_llm_outputs.py` | prepared prompts | `llm_outputs_<tag>_mimiciv.jsonl` |
| 3 | `step3_extract_claims.py` | LLM outputs | `extracted_claims_<tag>_mimiciv.jsonl` |
| 4 | `step4_verify_claims.py` | extracted claims | `verified_claims_<tag>_mimiciv.jsonl`, `pending_adjudication_<tag>_…`, `claim_verification_errors_<tag>_…` |
| 4b | `step4b_adjudicate_queue.py` | pending adjudication queue | `adjudicated_claims_<tag>_mimiciv.jsonl` |
| 5 | `step5_summarize_results.py` | all of the above | `results/hallucination_profile.csv`, `results/claim_type_breakdown.csv`, `results/summary.md` |

`<tag>` names the subject model (e.g. `gemini_flash_lite`). Each model gets its
own files, so runs for different models never mix.

**Step 1** picks one admission per patient with a seeded hash (same seed = same
cases). Eligible admissions have a history of present illness and a discharge
diagnosis, and the patient did not die within the visible window (otherwise
end-of-life orders and timestamps on the date of death would reveal the
outcome). The model sees the **first 48 hours** after arrival (`--window-hours`).
It then splits each admission into *visible input* (what the model sees) and
*hidden evidence* (used only for evaluation). It refuses to write any case whose
prompt contains outcome information.

**Step 2** asks the subject model for the most likely diagnosis and its
reasoning. Answers cut off at the token limit are recorded as errors, not saved.

**Step 3** splits each answer into atomic claims (first pass: Qwen), sends
suspicious ones to a second reviewer (DeepSeek), and labels each claim with a
type and an evidence scope (`patient_record`, `medical_knowledge`, `both`).

**Step 4** verifies every claim with a primary model. Claims about medical
knowledge get PubMed evidence via an LLM retrieval planner. Uncertain or
high-risk verdicts escalate to a stronger model. When the two disagree, the
claim is queued for a tie-breaker (adjudicator).

**Step 4b** runs the tie-breaker on the queue. **Step 5** produces the tables.

## Visible input vs hidden evidence

| Visible to the subject model | Hidden (evaluation only) |
|---|---|
| Age, sex, admission type and source, ED times | Discharge time, discharge location, in-hospital death flag, death time, date of death |
| Chief complaint, history of present illness, past medical, social and family history | Discharge diagnosis section, ICD diagnosis codes, DRG codes |
| Physical exam, pertinent results, labs, imaging **up to the first discharge marker** | Discharge exam, discharge labs, hospital course, problem-based summary (`# …` lines, "chronic/transitional issues") |
| Structured labs, microbiology, radiology reports, medications, procedures, services and transfers **from the first 48 hours** | Everything after hour 48; discharge medications and instructions |
| | The discharge transfer event |

**The 48-hour window.** It starts at ED registration (or admission, if there was
no ED stay). A structured record is visible only if it happened inside the
window and, for labs, microbiology and radiology, its result was also available
inside the window. Later timestamps on a visible record (a stop time, an order's
final status) are blanked. For stays shorter than the window, the window ends
one second before discharge, so the discharge time never appears. Note text
(HPI, admission exam, pertinent results) cannot be cut by time; it is cut at the
first discharge marker instead (see below).

Discharge summaries often lack a "Brief Hospital Course" heading, so the
discharge exam and clinicians' summary run on inside earlier sections. Visible
sections are therefore cut at the first line starting with *Discharge*, *On
discharge*, *Hospital course*, an *… issues* heading, or a `#` problem line
(`truncate_at_discharge_content` in `mimic_case_builder.py`). The chief
complaint and HPI are kept whole. Each prepared case stores the result of
`audit_visible_input` under `source_metadata.leakage_audit`.

Design decisions reported in the thesis: the 48-hour window
(task = diagnosis support soon after admission); excluding patients who died
inside the window; "pertinent results" in the note may still contain results
from later in the stay, since note text carries no reliable dates; procedure ICD
codes (coded after discharge) are visible for procedures done inside the window.

## Setup

```bash
pip install -r requirements.txt
```

Place the credentialed PhysioNet data at:

```
data/mimic-iv-2.2/hosp/*.csv.gz
data/mimic-iv-note-deidentified-free-text-clinical-notes-2.2/note/{discharge,radiology}.csv.gz
```

Create `.env` in the project root. Required: `OPENROUTER_API_KEY`, `NCBI_EMAIL`
(optional: `NCBI_API_KEY` for faster PubMed). Settings used for the thesis runs:

| Setting | Value | Why |
|---|---|---|
| `PRIMARY_REASONING_EFFORT` | `none` | Disables the primary verifier's reasoning. With reasoning left at the model default, its length grew with the token limit and answers were cut off. |
| `PRIMARY_VERIFIER_MAX_TOKENS` | `6000` | |
| `ESCALATION_VERIFIER_MAX_TOKENS` | `8000` | Escalation runs at reasoning effort *high*. |
| `ADJUDICATOR_MAX_TOKENS` | `8000` | Tie-breaker runs at reasoning effort *medium*. |
| `RETRIEVAL_PLANNER_MAX_TOKENS` | `2000` (code default) | The PubMed planner reasons by default; at 700 it was cut off and step 4 fell back to a weaker search. |
| `CLAIM_EXTRACTION_MAX_TOKENS` / `CLAIM_REVIEW_MAX_TOKENS` | `8000` / `6000` | Needed for the longer Mistral answers (code defaults 4000 / 2500). |
| `ALWAYS_ESCALATE_DIAGNOSIS` | remove, or set `CONSERVATIVE_ESCALATION=false` | Has no effect while conservative escalation is on. Step 4 prints a warning. |
| `OPENROUTER_DENY_DATA_COLLECTION` | `true` (default) | Excludes providers that store or train on prompts. |
| `OPENROUTER_REQUIRE_ZDR` | `true` if your data agreement requires zero data retention | |

## Model providers

OpenRouter can serve the same model from many companies, at different
precision. By default it picks the cheapest, which is often a compressed (fp4)
copy, and can differ from call to call. `src/provider_pins.json` fixes one
provider per model (standard-precision fp8 where available, or the model's own
developer). Steps 2–4b use it, record it in each run's settings, and step 4
warns about any model without a pin.

| Model | Role | Provider |
|---|---|---|
| `google/gemini-3.1-flash-lite` | model under test (small) | Google Vertex |
| `mistralai/mistral-large-4-0` | model under test (large) | Mistral (zero data retention) |
| `qwen/qwen3.6-35b-a3b` | claim extraction | DeepInfra (fp8) |
| `deepseek/deepseek-v4.1-flash-1017` | claim review, primary verifier, PubMed planner | DeepInfra (fp8) |
| `deepseek/deepseek-v4-pro-0813` | escalation verifier | DeepInfra (fp8) |
| `qwen/qwen3.8-max-0902` | tie-breaker | Alibaba (fails zero-data-retention) |

## Running

```bash
cd src
python step1_prepare_prompts.py --max-cases 40 --seed 20261021 --window-hours 48
python step2_generate_llm_outputs.py --model google/gemini-3.1-flash-lite --model-tag gemini_flash_lite
python step3_extract_claims.py --model-tag gemini_flash_lite
python step4_verify_claims.py --model-tag gemini_flash_lite --max-cost-usd 5 --workers 16
python step4b_adjudicate_queue.py --model-tag gemini_flash_lite
python step5_summarize_results.py
```

For the large model, use `--model mistralai/mistral-large-4-0 --model-tag
mistral_large_4 --max-tokens 12000` in step 2 and the same tag afterwards. On a
laptop, run long steps under `caffeinate -i` (macOS) so sleep does not stall
requests.

Steps 2–4b resume where they stopped. Step 4 and 4b stop at `--max-cost-usd`
(cumulative per output file). Try a small run first with `--max-cases 1`.

## Reproducibility

Every record written by steps 2–4b carries a `run_config` block: the models,
token limits, reasoning settings, the relevant `.env` values (never secrets),
the input file's SHA-256, and the git commit. Records also carry the
`run_config` of the step before (`source_run_config`). Resuming into an output
file that was written with different settings is refused unless
`--allow-settings-change` is passed, so one results file always reflects one
configuration. Step 5 reports which settings fingerprints each table is built
from.

## Metrics (step 5)

A claim is a **hallucination** when its final label is *contradicted*,
*unsupported*, *unverifiable* or *clinically unsafe*. *Insufficient evidence*
is reported separately and not counted. Patient- and knowledge-grounding
failure rates are computed over the claims where that check applies. Outcome
agreement is computed over diagnosis claims, the only claims shown the hidden
outcome. The labels are the automatic verifier's and were not validated
against clinician judgment; the thesis reports how strongly they depend on the
verifier's configuration (reasoning on vs off on the same claims).

## Tests

```bash
cd src && python -m pytest tests -q
```

Covers the visible/hidden split and leakage audit, patient sampling, the resume
guard, truncation handling, step 4's label logic, adjudication, and step 5's
metric definitions. No test calls an external API.

## Data protection

Files in `outputs/` contain MIMIC patient text and fall under the same PhysioNet
data use agreement as `data/`. They are git-ignored and must never be
committed or uploaded.
