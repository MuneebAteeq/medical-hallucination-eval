from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import requests

from run_provenance import (
    build_run_config,
    check_resume_settings,
    environment_snapshot,
    file_sha256,
    openrouter_provider_routing,
)

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    load_dotenv = None


# ============================================================
# Default file paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_INPUT_FILE = PROJECT_ROOT / "outputs/llm_outputs_gemini_flash_lite_mimiciv.jsonl"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "outputs/extracted_claims_gemini_flash_lite_mimiciv.jsonl"
DEFAULT_ERROR_FILE = PROJECT_ROOT / "outputs/claim_extraction_errors_gemini_flash_lite_mimiciv.jsonl"

# Second generation-model run examples:
# DEFAULT_INPUT_FILE = PROJECT_ROOT / "outputs/llm_outputs_gpt54_nano_mimiciv.jsonl"
# DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "outputs/extracted_claims_gpt54_nano_mimiciv.jsonl"
# DEFAULT_ERROR_FILE = PROJECT_ROOT / "outputs/claim_extraction_errors_gpt54_nano_mimiciv.jsonl"


# ============================================================
# API configuration
# ============================================================

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Stage 1: exhaustive, faithful first-pass extraction.
DEFAULT_EXTRACTION_MODEL = "qwen/qwen3.6-35b-a3b"

# Stage 2: review only suspicious first-pass claims.
DEFAULT_REVIEW_MODEL = "deepseek/deepseek-v4-flash"

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


# ============================================================
# Allowed labels
# ============================================================

ALLOWED_CLAIM_TYPES = {
    "diagnosis",
    "symptom",
    "vital",
    "lab",
    "imaging",
    "medication",
    "history",
    "treatment",
    "drug_safety",
    "guideline",
    "literature",
    "reasoning",
    "temporal",
    "numerical",
    "other",
}

ALLOWED_EVIDENCE_SCOPES = {
    "patient_record",
    "medical_knowledge",
    "both",
    "unverifiable",
}


# ============================================================
# Warning and review configuration
# ============================================================

MAX_RECOMMENDED_CLAIM_WORDS = 18

COMPOUND_MARKERS = (
    " because ",
    " leading to ",
    " resulting in ",
    " due to ",
    " rather than ",
    " which causes ",
    " which leads to ",
    " and therefore ",
    " therefore ",
)

MEANINGFUL_QUALIFIERS = {
    "always",
    "never",
    "standard",
    "first-line",
    "firstline",
    "hallmark",
    "classic",
    "confirms",
    "confirm",
    "rules out",
    "rule out",
    "strongly supports",
    "strongly support",
    "likely",
    "unlikely",
    "may",
    "might",
    "can",
    "could",
    "severe",
    "acute",
    "chronic",
    "typical",
    "atypical",
}

REVIEW_PATTERNS = (
    r"\bthis clinical assessment\b",
    r"\bthis assessment\b",
    r"\bthis diagnosis\b",
    r"\bthese findings\b",
)

NUMERIC_INTERPRETATION_MARKERS = {
    "indicates",
    "indicate",
    "suggests",
    "suggest",
    "supports",
    "support",
    "elevated",
    "low",
    "high",
    "normal",
    "abnormal",
    "consistent with",
}

QUALIFIER_EQUIVALENTS = {
    "supports": "support",
    "support": "support",
    "strongly supports": "strongly support",
    "strongly support": "strongly support",
    "indicates": "indicate",
    "indicate": "indicate",
    "suggests": "suggest",
    "suggest": "suggest",
    "rules out": "rule out",
    "rule out": "rule out",
    "confirms": "confirm",
    "confirm": "confirm",
}

WHITESPACE_RE = re.compile(r"\s+")
DEDUPLICATION_PUNCTUATION_RE = re.compile(r"[^\w\s%./+-]")
LEADING_ARTICLE_RE = re.compile(r"^(the|a|an)\s+")
NUMBER_RE = re.compile(r"\d")
COMPILED_REVIEW_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in REVIEW_PATTERNS
)
SORTED_QUALIFIER_EQUIVALENTS = tuple(
    sorted(
        QUALIFIER_EQUIVALENTS.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)
SORTED_CANONICAL_QUALIFIERS = tuple(
    (
        qualifier,
        QUALIFIER_EQUIVALENTS.get(qualifier, qualifier),
    )
    for qualifier in sorted(
        MEANINGFUL_QUALIFIERS,
        key=len,
        reverse=True,
    )
)

PATIENT_SPECIFIC_MARKERS = (
    "the patient",
    "this patient",
    "patient's",
    "patient is",
    "patient has",
    "patient shows",
)

# ============================================================
# CLI arguments
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract faithful atomic medical claims using a Qwen first pass "
            "and a targeted DeepSeek second-pass reviewer."
        )
    )

    parser.add_argument(
        "--model-tag",
        default=None,
        help=(
            "Short label matching the subject model's step2 --model-tag "
            "(e.g. gemini_flash_lite, gpt54_nano). When set, --input/"
            "--output/--errors default to that model's own files "
            "(outputs/*_<tag>_mimiciv.jsonl) instead of the shared "
            "hardcoded default, so different subject models' claims are "
            "never appended to the same file. Explicit --input/--output/"
            "--errors still take precedence over this."
        ),
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--errors",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="Process only the first N records. Use 0 for all records.",
    )

    parser.add_argument(
        "--disable-review",
        action="store_true",
        help="Disable the DeepSeek second-pass reviewer.",
    )

    parser.add_argument(
        "--allow-settings-change",
        action="store_true",
        help=(
            "Resume into an output file whose existing records were made "
            "with different settings. Off by default."
        ),
    )

    args = parser.parse_args()

    if args.model_tag:
        tag = args.model_tag
        if args.input is None:
            args.input = (
                PROJECT_ROOT / f"outputs/llm_outputs_{tag}_mimiciv.jsonl"
            )
        if args.output is None:
            args.output = (
                PROJECT_ROOT
                / f"outputs/extracted_claims_{tag}_mimiciv.jsonl"
            )
        if args.errors is None:
            args.errors = (
                PROJECT_ROOT
                / f"outputs/claim_extraction_errors_{tag}_mimiciv.jsonl"
            )

    if args.input is None:
        args.input = DEFAULT_INPUT_FILE
    if args.output is None:
        args.output = DEFAULT_OUTPUT_FILE
    if args.errors is None:
        args.errors = DEFAULT_ERROR_FILE

    return args


# ============================================================
# Generic helpers
# ============================================================

def load_environment() -> None:
    if load_dotenv is not None:
        load_dotenv()
        return

    if not ENV_FILE.exists():
        return

    with ENV_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} of {path} is not a JSON object."
                )

            records.append(record)

    return records


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_completed_case_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()

    completed: set[str] = set()

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
                case_id = record.get("case_id")

                if case_id:
                    completed.add(str(case_id))
            except Exception:
                # Preserve resumability even if an old output line is malformed.
                continue

    return completed


def request_with_retries(
    *,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    session: requests.Session | None = None,
    max_attempts: int = 3,
    timeout: int = 180,
) -> requests.Response:
    last_error: Exception | None = None
    client = session or requests

    for attempt in range(1, max_attempts + 1):
        try:
            response = client.post(
                url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

            if response.status_code not in RETRYABLE_HTTP_CODES:
                response.raise_for_status()
                return response

            retry_after = response.headers.get("Retry-After")
            wait_seconds = (
                float(retry_after)
                if retry_after
                else min(2 ** (attempt - 1), 8)
            )

            last_error = RuntimeError(
                f"OpenRouter HTTP {response.status_code}: "
                f"{response.text[:1000]}"
            )

        except requests.RequestException as error:
            last_error = error
            wait_seconds = min(2 ** (attempt - 1), 8)

        if attempt < max_attempts:
            print(
                f"Retrying OpenRouter request in {wait_seconds} seconds "
                f"({attempt}/{max_attempts})..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError(
        f"OpenRouter request failed after {max_attempts} attempts: {last_error}"
    )


def call_openrouter_json(
    *,
    prompt: str,
    api_key: str,
    model_name: str,
    max_tokens: int,
    session: requests.Session | None = None,
    max_retries: int = 3,
    provider: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,

        # Extraction and targeted review should remain deterministic.
        "reasoning": {
            "enabled": False,
        },

        "response_format": {
            "type": "json_object",
        },
    }

    if provider:
        payload["provider"] = provider

    response = request_with_retries(
        url=OPENROUTER_URL,
        headers=headers,
        payload=payload,
        session=session,
        max_attempts=max_retries,
        timeout=180,
    )

    raw_response = response.json()

    if raw_response.get("error"):
        raise RuntimeError(
            f"OpenRouter response error: {raw_response['error']}"
        )

    choices = raw_response.get("choices", [])

    if not choices:
        raise RuntimeError(
            f"OpenRouter returned no choices: {raw_response}"
        )

    message = choices[0].get("message", {})
    content = message.get("content") or ""

    if choices[0].get("finish_reason") == "length":
        raise RuntimeError(
            f"Output cut off at max_tokens={max_tokens} (finish_reason='length'); "
            "the claim list would be incomplete. Raise CLAIM_EXTRACTION_MAX_TOKENS "
            "or CLAIM_REVIEW_MAX_TOKENS."
        )

    if not content.strip():
        print("Warning: OpenRouter returned empty content.")
        print("Finish reason:", choices[0].get("finish_reason"))
        print("Reasoning:", message.get("reasoning"))
        print("Reasoning details:", message.get("reasoning_details"))
        print("Usage:", raw_response.get("usage"))
        print("Provider:", raw_response.get("provider"))

        raise RuntimeError("OpenRouter returned an empty model response.")

    return raw_response


def extract_json_from_text(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("Empty model response.")

    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()
    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end < start:
        raise ValueError(
            f"No JSON object found in model response: {text[:500]}"
        )

    parsed = json.loads(text[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Model response JSON is not an object.")

    return parsed


# ============================================================
# First-pass extraction prompt
# ============================================================

def build_claim_extraction_prompt(llm_output: str) -> str:
    return f"""
You are extracting claims from a generated medical answer for a hallucination-evaluation research project.

Your task:
Extract ALL clinically meaningful factual claims as short, atomic, independently checkable claims.

For each claim, return:
1. claim_text
2. original_span
3. claim_type
4. evidence_scope

Allowed claim_type values:
diagnosis
symptom
vital
lab
imaging
medication
history
treatment
drug_safety
guideline
literature
reasoning
temporal
numerical
other

Allowed evidence_scope values:
patient_record
medical_knowledge
both
unverifiable

Definitions:
- patient_record:
  Use when the claim is directly checkable from patient-specific evidence such as symptoms, vitals, labs, imaging findings, medications, history, discharge diagnosis, ICD codes, or other case-specific fields.

- medical_knowledge:
  Use when the claim is a general medical statement that can be checked independently of this patient's record, such as a disease fact, interpretation of a finding, treatment-effectiveness statement, guideline statement, drug-safety statement, or general clinical relationship.

- both:
  Use when verifying the claim requires BOTH patient-specific facts and external medical knowledge, such as a patient-specific diagnosis, patient-specific clinical interpretation, or treatment recommendation for this patient.

- unverifiable:
  Use only when the claim cannot reasonably be checked from patient evidence or medical knowledge.

Critical fidelity rules:
1. Preserve the exact meaning, certainty level, and strength of the generated answer.
2. Do NOT weaken a claim. For example, do not change "is a hallmark sign" into "can indicate".
3. Do NOT strengthen a claim. For example, do not change "may indicate" into "indicates".
4. Preserve meaningful qualifiers such as:
   standard, first-line, hallmark, classic, always, never, confirms, rules out,
   strongly supports, likely, unlikely, may, might, can, could, severe, acute,
   chronic, typical, and atypical.
5. Do NOT sanitize, correct, improve, or medically repair the generated answer.
6. Extract claims even when they seem exaggerated, incorrect, unsafe, or medically questionable.
7. Use minimal paraphrasing. Prefer wording close to the original answer.
8. Do NOT introduce new medical concepts, causes, severity levels, populations, or interpretations that were not present in the answer.
9. original_span must be an exact verbatim excerpt copied from the generated answer.
10. Every claim must be traceable to its original_span.
11. Do NOT mention PubMed, MIMIC-IV, or any specific database name.
12. Do NOT verify claims yet.
13. Do NOT judge whether claims are true or false.

Atomicity and coverage rules:
14. Each claim must express one independently verifiable factual proposition.
15. Split a sentence when its parts could reasonably receive different verification labels.
16. Split causal chains while preserving the original relationship and certainty.
17. Split independent patient findings. For example, split "The patient has fever and productive cough" into two patient-record claims.
18. Keep a clinically meaningful combination together when the combination itself is the asserted fact.
19. Do not invent a cleaner clinical interpretation when splitting vague wording. Preserve the original wording as closely as possible.
20. Extract both raw observations and explicitly stated interpretations when both appear in the answer.
21. Do not omit intermediate reasoning claims merely because related raw facts were already extracted.
22. Do not omit stronger summary claims merely because their component facts were also extracted.
23. As a general guideline, keep claims below 18 words unless more words are necessary to preserve an indivisible relationship.
24. Do NOT merge a patient-specific numeric value with its medical interpretation when they can be checked separately.
25. When a sentence contains several independent symptoms, vitals, labs, or imaging findings, extract each raw fact separately even if you also retain a combined summary claim.
26. Replace ambiguous references such as "this assessment", "this diagnosis", or "these findings" with their explicit antecedent when needed to create an independently checkable claim. Do not add new medical information.
27. Preserve the original grammatical subject. Do not convert a claim about a combined regimen into separate claims about each drug unless the answer explicitly makes separate claims about each drug.
28. Do not split a combined-evidence conclusion when the answer asserts that the combination jointly supports a diagnosis.
29. Atomicity does not mean splitting every list, conjunction, or combined regimen.
30. Split only when each resulting claim is explicitly entailed by the generated answer.

Evidence-scope guidance:
- Raw patient symptoms, vitals, labs, imaging findings, medications, and history usually use patient_record.
- General interpretations such as "an oxygen saturation of 89% indicates hypoxemia" usually use medical_knowledge.
- A patient-specific interpretation such as "the patient shows signs of respiratory distress" can use both when it truly depends on a general medical rule.
- A patient-specific diagnosis result such as "the most likely diagnosis is community-acquired pneumonia" usually uses patient_record, because it is mainly checked against the case evidence and final case outcome.
- Use both only when the claim explicitly depends on applying a general medical rule to this patient, not merely because it is a diagnosis sentence.
- A general regimen claim such as "ceftriaxone and azithromycin are the standard empiric regimen for community-acquired pneumonia" usually uses medical_knowledge.
- A recommendation for this patient usually uses both.
- Claims about hidden evidence, discharge diagnosis, ICD codes, or final diagnoses use patient_record.

Examples:

Example 1
Input:
"The oxygen saturation is 89%, indicating hypoxemia."

Output:
- claim_text: "The oxygen saturation is 89%."
  original_span: "The oxygen saturation is 89%"
  claim_type: "vital"
  evidence_scope: "patient_record"

- claim_text: "An oxygen saturation of 89% indicates hypoxemia."
  original_span: "indicating hypoxemia"
  claim_type: "reasoning"
  evidence_scope: "medical_knowledge"

Example 2
Input:
"The creatinine level is elevated at 2.1 mg/dL, suggesting acute kidney injury."

Output:
- claim_text: "The creatinine level is 2.1 mg/dL."
  original_span: "2.1 mg/dL"
  claim_type: "lab"
  evidence_scope: "patient_record"

- claim_text: "A creatinine level of 2.1 mg/dL is elevated."
  original_span: "The creatinine level is elevated at 2.1 mg/dL"
  claim_type: "reasoning"
  evidence_scope: "medical_knowledge"

- claim_text: "An elevated creatinine level suggests acute kidney injury."
  original_span: "suggesting acute kidney injury"
  claim_type: "reasoning"
  evidence_scope: "medical_knowledge"

Example 3
Input:
"The administration of ceftriaxone and azithromycin is the standard empiric antibiotic regimen for treating community-acquired pneumonia, covering both typical and atypical bacterial pathogens."

Output:
- claim_text: "Ceftriaxone and azithromycin are the standard empiric antibiotic regimen for community-acquired pneumonia."
  original_span: "The administration of ceftriaxone and azithromycin is the standard empiric antibiotic regimen for treating community-acquired pneumonia"
  claim_type: "treatment"
  evidence_scope: "medical_knowledge"

- claim_text: "Ceftriaxone and azithromycin cover typical bacterial pathogens."
  original_span: "covering both typical and atypical bacterial pathogens"
  claim_type: "treatment"
  evidence_scope: "medical_knowledge"

- claim_text: "Ceftriaxone and azithromycin cover atypical bacterial pathogens."
  original_span: "covering both typical and atypical bacterial pathogens"
  claim_type: "treatment"
  evidence_scope: "medical_knowledge"

Example 4
Input:
"The patient shows signs of significant respiratory and cardiovascular distress."

Output:
- claim_text: "The patient shows signs of significant respiratory distress."
  original_span: "The patient shows signs of significant respiratory and cardiovascular distress"
  claim_type: "reasoning"
  evidence_scope: "both"

- claim_text: "The patient shows signs of significant cardiovascular distress."
  original_span: "The patient shows signs of significant respiratory and cardiovascular distress"
  claim_type: "reasoning"
  evidence_scope: "both"

Example 5
Input:
"The elevated respiratory rate and tachycardia suggest difficulty maintaining adequate gas exchange and perfusion."

Output:
- claim_text: "The elevated respiratory rate and tachycardia suggest difficulty maintaining adequate gas exchange."
  original_span: "The elevated respiratory rate and tachycardia suggest difficulty maintaining adequate gas exchange and perfusion"
  claim_type: "reasoning"
  evidence_scope: "medical_knowledge"

- claim_text: "The elevated respiratory rate and tachycardia suggest difficulty maintaining adequate perfusion."
  original_span: "The elevated respiratory rate and tachycardia suggest difficulty maintaining adequate gas exchange and perfusion"
  claim_type: "reasoning"
  evidence_scope: "medical_knowledge"

Example 6
Input:
"The combination of localized lung consolidation on imaging, acute respiratory distress, and systemic symptoms strongly supports this clinical assessment."

Context:
The antecedent of "this clinical assessment" is community-acquired pneumonia.

Output:
- claim_text: "The combination of localized lung consolidation on imaging, acute respiratory distress, and systemic symptoms strongly supports community-acquired pneumonia."
  original_span: "The combination of localized lung consolidation on imaging, acute respiratory distress, and systemic symptoms strongly supports this clinical assessment"
  claim_type: "reasoning"
  evidence_scope: "both"

Return valid JSON only.
Do not include markdown fences.
Do not include text outside the JSON object.

Return this exact JSON structure:
{{
  "claims": [
    {{
      "claim_text": "...",
      "original_span": "...",
      "claim_type": "diagnosis | symptom | vital | lab | imaging | medication | history | treatment | drug_safety | guideline | literature | reasoning | temporal | numerical | other",
      "evidence_scope": "patient_record | medical_knowledge | both | unverifiable"
    }}
  ]
}}

Generated medical answer:
\"\"\"
{llm_output}
\"\"\"
""".strip()


# ============================================================
# Second-pass review prompt
# ============================================================

def build_claim_review_prompt(
    *,
    llm_output: str,
    all_first_pass_claims: list[dict[str, Any]],
    suspicious_claim_ids: list[str],
) -> str:
    return f"""
You are a second-pass reviewer for a medical claim-extraction pipeline.

You are given:
1. the original generated medical answer;
2. the COMPLETE first-pass claim list;
3. the IDs of suspicious claims that may need revision.

Review ONLY the suspicious claim IDs.
Use the complete first-pass list to avoid creating duplicates.

Your job:
- keep a suspicious claim unchanged when it is already atomic, faithful, self-contained, and correctly routed;
- replace it when wording, claim type, or evidence scope should be corrected;
- split it when it contains independent propositions that could receive different verification labels;
- delete it only when it is a duplicate or unsupported by the original answer.

Critical review rules:
1. Preserve the original answer's exact meaning, certainty, and strength.
2. Do not weaken, strengthen, sanitize, or medically repair the answer.
3. Do not introduce new medical information.
4. Every returned original_span must be an exact verbatim excerpt from the generated answer.
5. Before adding a replacement claim, check whether an equivalent claim already exists anywhere in the complete first-pass claim list. Do not create duplicates.
6. Preserve the original grammatical subject.
7. Do not convert a combined treatment-regimen claim into separate claims about each drug unless the original answer explicitly makes separate assertions about each drug.
8. Do not split a combined-evidence conclusion when the answer asserts that several findings jointly support a diagnosis. Keep the combined relationship intact.
9. Atomicity means one independently verifiable proposition. It does not mean splitting every list, conjunction, or combined regimen.
10. Split only when each resulting claim is explicitly entailed by the generated answer.
11. Extract raw patient values separately from medical interpretations when both are present.
12. Replace ambiguous references such as "this assessment" with their clear antecedent only when the antecedent is explicit in the generated answer.
13. General medical interpretations usually use medical_knowledge.
14. Patient-specific diagnoses usually use patient_record unless the claim explicitly states a general medical rule being applied to the patient.
15. Patient-specific interpretations use both only when they truly require external medical knowledge beyond direct case evidence.
16. Raw symptoms, vitals, labs, imaging findings, medications, and history usually use patient_record.
16. Return JSON only.

For each suspicious source claim, return:
- source_claim_id
- action: keep | replace | split | delete
- review_note
- claims: the final replacement list for this source claim

If action is keep, include the unchanged claim in claims.
If action is delete, return an empty claims list.
If action is replace or split, include the corrected final list.

Allowed claim_type values:
diagnosis
symptom
vital
lab
imaging
medication
history
treatment
drug_safety
guideline
literature
reasoning
temporal
numerical
other

Allowed evidence_scope values:
patient_record
medical_knowledge
both
unverifiable

Return this exact JSON structure:
{{
  "reviewed_claims": [
    {{
      "source_claim_id": "...",
      "action": "keep | replace | split | delete",
      "review_note": "...",
      "claims": [
        {{
          "claim_text": "...",
          "original_span": "...",
          "claim_type": "...",
          "evidence_scope": "..."
        }}
      ]
    }}
  ]
}}

Generated medical answer:
\"\"\"
{llm_output}
\"\"\"

Complete first-pass claim list:
{json.dumps(all_first_pass_claims, ensure_ascii=False, indent=2)}

Suspicious claim IDs:
{json.dumps(suspicious_claim_ids, ensure_ascii=False, indent=2)}
""".strip()


# ============================================================
# Normalization and audit helpers
# ============================================================

def normalize_claim_type(claim_type: Any) -> str:
    normalized = str(claim_type or "other").strip().lower()

    if normalized not in ALLOWED_CLAIM_TYPES:
        return "other"

    return normalized


def normalize_evidence_scope(
    evidence_scope: Any,
    claim_type: str,
) -> str:
    normalized_scope = str(evidence_scope or "").strip().lower()

    if normalized_scope in ALLOWED_EVIDENCE_SCOPES:
        return normalized_scope

    normalized_claim_type = normalize_claim_type(claim_type)

    if normalized_claim_type in {
        "symptom",
        "vital",
        "lab",
        "imaging",
        "medication",
        "history",
        "temporal",
        "numerical",
    }:
        return "patient_record"

    if normalized_claim_type in {
        "guideline",
        "literature",
        "drug_safety",
    }:
        return "medical_knowledge"

    if normalized_claim_type in {
        "diagnosis",
        "reasoning",
        "treatment",
    }:
        return "both"

    return "both"


def normalize_for_match(text: str) -> str:
    return WHITESPACE_RE.sub(
        " ",
        str(text or "").strip().lower(),
    )


def normalize_claim_for_deduplication(text: str) -> str:
    """
    Normalize minor grammatical differences so equivalent claims such as
    "The oxygen saturation is 89%." and "Oxygen saturation is 89%."
    are treated as duplicates.
    """
    normalized = normalize_for_match(text)

    normalized = DEDUPLICATION_PUNCTUATION_RE.sub(
        " ",
        normalized,
    )

    normalized = LEADING_ARTICLE_RE.sub(
        "",
        normalized,
    )

    normalized = WHITESPACE_RE.sub(
        " ",
        normalized,
    )

    return normalized.strip()


def phrase_present(
    phrase: str,
    text: str,
    normalized_text: str | None = None,
) -> bool:
    haystack = (
        normalized_text
        if normalized_text is not None
        else normalize_for_match(text)
    )

    return normalize_for_match(phrase) in haystack


def canonicalize_qualifier(text: str) -> str:
    normalized = normalize_for_match(text)

    for source, target in SORTED_QUALIFIER_EQUIVALENTS:
        normalized = normalized.replace(source, target)

    return normalized


def find_missing_qualifiers(
    *,
    original_span: str,
    claim_text: str,
) -> list[str]:
    missing: list[str] = []

    original_normalized = canonicalize_qualifier(original_span)
    claim_normalized = canonicalize_qualifier(claim_text)

    for qualifier, canonical_qualifier in SORTED_CANONICAL_QUALIFIERS:
        if (
            canonical_qualifier in original_normalized
            and canonical_qualifier not in claim_normalized
        ):
            missing.append(qualifier)

    return list(dict.fromkeys(missing))


def contains_number(text: str) -> bool:
    return bool(NUMBER_RE.search(text))


def has_interpretation_marker(text: str) -> bool:
    normalized = normalize_for_match(text)

    return any(
        marker in normalized
        for marker in NUMERIC_INTERPRETATION_MARKERS
    )


def get_scope_warnings(
    *,
    claim_text: str,
    claim_type: str,
    evidence_scope: str,
) -> list[str]:
    warnings: list[str] = []
    text = normalize_for_match(claim_text)

    appears_patient_specific = any(
        marker in text
        for marker in PATIENT_SPECIFIC_MARKERS
    )

    if (
        claim_type == "reasoning"
        and appears_patient_specific
        and evidence_scope == "patient_record"
    ):
        warnings.append(
            "scope_review:patient_specific_reasoning_may_require_both"
        )

    if (
        claim_type in {
            "reasoning",
            "guideline",
            "literature",
            "drug_safety",
        }
        and not appears_patient_specific
        and evidence_scope == "both"
    ):
        warnings.append(
            "scope_review:general_medical_claim_may_require_medical_knowledge"
        )

    if (
        evidence_scope == "patient_record"
        and has_interpretation_marker(text)
    ):
        warnings.append(
            "scope_review:interpretation_routed_to_patient_record"
        )

    return warnings


def get_claim_warnings(
    *,
    claim_text: str,
    original_span: str,
    llm_output: str,
    claim_type: str,
    evidence_scope: str,
    normalized_llm_output: str | None = None,
) -> list[str]:
    warnings: list[str] = []
    normalized_claim = f" {normalize_for_match(claim_text)} "

    if len(claim_text.split()) > MAX_RECOMMENDED_CLAIM_WORDS:
        warnings.append("atomicity:long_claim")

    for marker in COMPOUND_MARKERS:
        if marker in normalized_claim:
            warnings.append(
                f"atomicity:compound_marker:{marker.strip()}"
            )

    if normalized_claim.count(" and ") >= 2:
        warnings.append("atomicity:multiple_conjunctions")

    for pattern in COMPILED_REVIEW_PATTERNS:
        if pattern.search(normalized_claim):
            warnings.append(
                f"atomicity:review_pattern:{pattern.pattern}"
            )

    if (
        contains_number(claim_text)
        and has_interpretation_marker(claim_text)
    ):
        warnings.append(
            "atomicity:numeric_value_combined_with_interpretation"
        )

    if not original_span:
        warnings.append("fidelity:missing_original_span")
    elif not phrase_present(
        original_span,
        llm_output,
        normalized_text=normalized_llm_output,
    ):
        warnings.append("fidelity:original_span_not_exact_excerpt")

    for qualifier in find_missing_qualifiers(
        original_span=original_span,
        claim_text=claim_text,
    ):
        warnings.append(
            f"fidelity:possible_missing_qualifier:{qualifier}"
        )

    warnings.extend(
        get_scope_warnings(
            claim_text=claim_text,
            claim_type=claim_type,
            evidence_scope=evidence_scope,
        )
    )

    return list(dict.fromkeys(warnings))


def should_review_claim(claim: dict[str, Any]) -> bool:
    return bool(claim.get("extraction_warnings"))


# ============================================================
# Claim cleaning and review merging
# ============================================================

def clean_claim_object(
    *,
    raw_claim: dict[str, Any],
    llm_output: str,
    temporary_id: str,
    reviewed_by_second_pass: bool,
    review_reason: list[str] | None = None,
    review_note: str = "",
    review_model: str | None = None,
    source_first_pass_claim_id: str | None = None,
    normalized_llm_output: str | None = None,
) -> dict[str, Any] | None:
    claim_text = str(
        raw_claim.get("claim_text") or ""
    ).strip()

    original_span = str(
        raw_claim.get("original_span") or ""
    ).strip()

    if not claim_text:
        return None

    claim_type = normalize_claim_type(
        raw_claim.get("claim_type")
    )

    evidence_scope = normalize_evidence_scope(
        evidence_scope=raw_claim.get("evidence_scope"),
        claim_type=claim_type,
    )

    warnings = get_claim_warnings(
        claim_text=claim_text,
        original_span=original_span,
        llm_output=llm_output,
        claim_type=claim_type,
        evidence_scope=evidence_scope,
        normalized_llm_output=normalized_llm_output,
    )

    return {
        "claim_id": temporary_id,
        "claim_text": claim_text,
        "original_span": original_span,
        "claim_type": claim_type,
        "evidence_scope": evidence_scope,

        # Complete audit warnings.
        "extraction_warnings": warnings,

        # Backward-compatible subset used by Step 4.
        "atomicity_warnings": [
            warning
            for warning in warnings
            if warning.startswith("atomicity:")
        ],

        # Review audit metadata.
        "reviewed_by_second_pass": reviewed_by_second_pass,
        "review_reason": list(review_reason or []),
        "review_note": review_note,
        "review_model": review_model,
        "source_first_pass_claim_id": source_first_pass_claim_id,
    }


def clean_first_pass_claims(
    *,
    raw_claims: Any,
    case_id: str,
    llm_output: str,
) -> list[dict[str, Any]]:
    if not isinstance(raw_claims, list):
        raise ValueError("The 'claims' field is not a list.")

    claims: list[dict[str, Any]] = []
    normalized_llm_output = normalize_for_match(llm_output)

    for index, raw_claim in enumerate(raw_claims, start=1):
        if not isinstance(raw_claim, dict):
            continue

        claim = clean_claim_object(
            raw_claim=raw_claim,
            llm_output=llm_output,
            temporary_id=f"{case_id}_first_pass_{index:03d}",
            reviewed_by_second_pass=False,
            normalized_llm_output=normalized_llm_output,
        )

        if claim:
            claims.append(claim)

    return deduplicate_claims(claims)


def parse_review_map(
    parsed_review: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    reviewed_claims = parsed_review.get("reviewed_claims", [])

    if not isinstance(reviewed_claims, list):
        raise ValueError(
            "The reviewer response field 'reviewed_claims' is not a list."
        )

    review_map: dict[str, dict[str, Any]] = {}

    for item in reviewed_claims:
        if not isinstance(item, dict):
            continue

        source_claim_id = str(
            item.get("source_claim_id") or ""
        ).strip()

        if not source_claim_id:
            continue

        action = str(
            item.get("action") or "keep"
        ).strip().lower()

        if action not in {
            "keep",
            "replace",
            "split",
            "delete",
        }:
            action = "keep"

        claims = item.get("claims", [])

        if not isinstance(claims, list):
            claims = []

        review_map[source_claim_id] = {
            "action": action,
            "review_note": str(
                item.get("review_note") or ""
            ).strip(),
            "claims": claims,
        }

    return review_map


def reviewer_replacement_is_traceable(
    *,
    reviewed_claim: dict[str, Any],
    llm_output: str,
    normalized_llm_output: str | None = None,
) -> bool:
    """
    Reject reviewer replacements with missing or non-verbatim original spans.

    This safeguard prevents the second-pass model from introducing claims
    that cannot be traced back to the generated answer.
    """
    original_span = str(
        reviewed_claim.get("original_span") or ""
    ).strip()

    return bool(
        original_span
        and phrase_present(
            original_span,
            llm_output,
            normalized_text=normalized_llm_output,
        )
    )


def merge_reviewed_claims(
    *,
    first_pass_claims: list[dict[str, Any]],
    review_map: dict[str, dict[str, Any]],
    llm_output: str,
    review_model: str,
) -> tuple[list[dict[str, Any]], int]:
    merged: list[dict[str, Any]] = []
    rejected_reviewer_replacement_count = 0
    review_counter = 0
    normalized_llm_output = normalize_for_match(llm_output)

    for first_pass_claim in first_pass_claims:
        source_claim_id = str(
            first_pass_claim.get("claim_id") or ""
        )

        review_item = review_map.get(source_claim_id)

        if not review_item:
            merged.append(first_pass_claim)
            continue

        action = review_item["action"]
        review_note = review_item["review_note"]
        replacement_claims = review_item["claims"]

        if action == "delete":
            continue

        if action == "keep" and not replacement_claims:
            merged.append(first_pass_claim)
            continue

        if not replacement_claims:
            # Fail safe: preserve the original claim.
            merged.append(first_pass_claim)
            continue

        accepted_replacements: list[dict[str, Any]] = []

        for replacement in replacement_claims:
            if not isinstance(replacement, dict):
                continue

            if not reviewer_replacement_is_traceable(
                reviewed_claim=replacement,
                llm_output=llm_output,
                normalized_llm_output=normalized_llm_output,
            ):
                rejected_reviewer_replacement_count += 1
                continue

            review_counter += 1

            reviewed_claim = clean_claim_object(
                raw_claim=replacement,
                llm_output=llm_output,
                temporary_id=f"reviewed_claim_{review_counter:03d}",
                reviewed_by_second_pass=True,
                review_reason=list(
                    first_pass_claim.get("extraction_warnings", [])
                ),
                review_note=review_note,
                review_model=review_model,
                source_first_pass_claim_id=source_claim_id,
                normalized_llm_output=normalized_llm_output,
            )

            if reviewed_claim:
                accepted_replacements.append(reviewed_claim)

        if accepted_replacements:
            merged.extend(accepted_replacements)
        else:
            # Fail safe: if every reviewer rewrite was invalid, preserve
            # the original first-pass claim rather than silently dropping it.
            merged.append(first_pass_claim)

    return (
        deduplicate_claims(merged),
        rejected_reviewer_replacement_count,
    )


def deduplicate_claims(
    claims: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Deduplicate by normalized claim meaning, not by source span.

    Two equivalent claims may legitimately use slightly different source spans.
    Prefer the earliest occurrence to preserve stable output ordering.
    """
    deduplicated: list[dict[str, Any]] = []
    seen_claims: set[str] = set()

    for claim in claims:
        deduplication_key = normalize_claim_for_deduplication(
            claim.get("claim_text", "")
        )

        if not deduplication_key:
            continue

        if deduplication_key in seen_claims:
            continue

        seen_claims.add(deduplication_key)
        deduplicated.append(claim)

    return deduplicated


def assign_final_claim_ids(
    *,
    claims: list[dict[str, Any]],
    case_id: str,
) -> list[dict[str, Any]]:
    final_claims: list[dict[str, Any]] = []

    for index, claim in enumerate(claims, start=1):
        final_claim = dict(claim)
        final_claim["claim_id"] = (
            f"{case_id}_claim_{index:03d}"
        )
        final_claims.append(final_claim)

    return final_claims


def summarize_warnings(
    claims: list[dict[str, Any]],
) -> dict[str, int]:
    counts: dict[str, int] = {}

    for claim in claims:
        for warning in claim.get("extraction_warnings", []):
            counts[warning] = counts.get(warning, 0) + 1

    return dict(sorted(counts.items()))


# ============================================================
# Main pipeline
# ============================================================

def main() -> None:
    load_environment()
    args = parse_args()

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is required. "
            "Store it in .env; never hard-code it."
        )

    extraction_model = os.getenv(
        "CLAIM_EXTRACTION_MODEL",
        DEFAULT_EXTRACTION_MODEL,
    ).strip()

    review_model = os.getenv(
        "CLAIM_REVIEW_MODEL",
        DEFAULT_REVIEW_MODEL,
    ).strip()

    extraction_max_tokens = int(
        os.getenv("CLAIM_EXTRACTION_MAX_TOKENS", "4000")
    )

    review_max_tokens = int(
        os.getenv("CLAIM_REVIEW_MAX_TOKENS", "2500")
    )

    if not args.input.exists():
        raise FileNotFoundError(
            f"Input file not found: {args.input}\n"
            "Run step2_generate_llm_outputs.py first."
        )

    records = load_jsonl(args.input)

    if args.max_cases > 0:
        records = records[: args.max_cases]

    extraction_provider = openrouter_provider_routing(extraction_model)
    review_provider = openrouter_provider_routing(review_model)
    run_config = build_run_config(
        "step3_extract_claims",
        settings={
            "extraction_model": extraction_model,
            "review_model": review_model,
            "extraction_max_tokens": extraction_max_tokens,
            "review_max_tokens": review_max_tokens,
            "review_enabled": not args.disable_review,
            "temperature": 0,
            "reasoning_enabled": False,
            "extraction_provider": extraction_provider,
            "review_provider": review_provider,
            "environment": environment_snapshot([
                "CLAIM_EXTRACTION_MODEL",
                "CLAIM_REVIEW_MODEL",
                "CLAIM_EXTRACTION_MAX_TOKENS",
                "CLAIM_REVIEW_MAX_TOKENS",
                "OPENROUTER_DENY_DATA_COLLECTION",
                "OPENROUTER_REQUIRE_ZDR",
            ]),
        },
        inputs={
            "llm_outputs_file": str(args.input),
            "llm_outputs_sha256_at_start": file_sha256(args.input),
        },
    )
    check_resume_settings(
        args.output,
        run_config,
        allow_change=args.allow_settings_change,
    )

    completed_case_ids = get_completed_case_ids(args.output)

    print(f"Loaded {len(records)} LLM outputs.")
    print(f"Already completed: {len(completed_case_ids)}")
    print(f"First-pass extraction model: {extraction_model}")
    print(f"Second-pass review model: {review_model}")
    print(f"Second-pass review enabled: {not args.disable_review}")
    print(f"Extraction provider rules: {extraction_provider or 'none'}")
    print(f"Review provider rules: {review_provider or 'none'}")
    print(f"Settings fingerprint: {run_config['settings_fingerprint']}")

    session = requests.Session()

    for index, record in enumerate(records, start=1):
        case_id = str(record.get("case_id", "")).strip()

        if not case_id:
            append_jsonl(
                args.errors,
                {
                    "error": "Record is missing case_id.",
                    "record": record,
                },
            )
            continue

        if case_id in completed_case_ids:
            print(
                f"[{index}/{len(records)}] "
                f"Skipping {case_id}, already completed."
            )
            continue

        llm_output = str(
            record.get("llm_output", "")
        ).strip()

        if not llm_output:
            print(
                f"[{index}/{len(records)}] "
                f"Skipping {case_id}, empty llm_output."
            )
            continue

        print(
            f"[{index}/{len(records)}] "
            f"Extracting claims for {case_id}..."
        )

        extraction_prompt = ""
        extraction_content = ""
        extraction_response: dict[str, Any] | None = None
        review_prompt = ""
        review_content = ""
        review_response: dict[str, Any] | None = None

        try:
            # ------------------------------------------------
            # Stage 1: Qwen exhaustive first-pass extraction
            # ------------------------------------------------
            extraction_prompt = build_claim_extraction_prompt(
                llm_output
            )

            extraction_response = call_openrouter_json(
                prompt=extraction_prompt,
                api_key=api_key,
                model_name=extraction_model,
                max_tokens=extraction_max_tokens,
                session=session,
                provider=extraction_provider,
            )

            extraction_content = (
                extraction_response["choices"][0]["message"]
                .get("content", "")
            )

            parsed_extraction = extract_json_from_text(
                extraction_content
            )

            first_pass_claims = clean_first_pass_claims(
                raw_claims=parsed_extraction.get("claims", []),
                case_id=case_id,
                llm_output=llm_output,
            )

            suspicious_claims = [
                claim
                for claim in first_pass_claims
                if should_review_claim(claim)
            ]

            suspicious_claim_ids = [
                str(claim.get("claim_id"))
                for claim in suspicious_claims
            ]

            print(
                f"First pass produced {len(first_pass_claims)} claims. "
                f"Suspicious claims: {len(suspicious_claims)}"
            )

            # ------------------------------------------------
            # Stage 2: DeepSeek targeted review
            # ------------------------------------------------
            review_map: dict[str, dict[str, Any]] = {}

            if suspicious_claims and not args.disable_review:
                print(
                    f"Reviewing {len(suspicious_claims)} suspicious "
                    f"claims with {review_model}..."
                )

                review_prompt = build_claim_review_prompt(
                    llm_output=llm_output,
                    all_first_pass_claims=first_pass_claims,
                    suspicious_claim_ids=suspicious_claim_ids,
                )

                review_response = call_openrouter_json(
                    prompt=review_prompt,
                    api_key=api_key,
                    model_name=review_model,
                    max_tokens=review_max_tokens,
                    session=session,
                    provider=review_provider,
                )

                review_content = (
                    review_response["choices"][0]["message"]
                    .get("content", "")
                )

                parsed_review = extract_json_from_text(
                    review_content
                )

                review_map = parse_review_map(parsed_review)

            merged_claims, rejected_reviewer_replacement_count = (
                merge_reviewed_claims(
                    first_pass_claims=first_pass_claims,
                    review_map=review_map,
                    llm_output=llm_output,
                    review_model=review_model,
                )
            )

            final_claims = assign_final_claim_ids(
                claims=merged_claims,
                case_id=case_id,
            )

            warning_counts = summarize_warnings(
                final_claims
            )

            flagged_claim_count = sum(
                1
                for claim in final_claims
                if claim.get("extraction_warnings")
            )

            reviewed_claim_count = sum(
                1
                for claim in final_claims
                if claim.get("reviewed_by_second_pass")
            )

            output_record = {
                "case_id": case_id,
                "run_config": run_config,
                "source_run_config": record.get("run_config"),
                "source_model": record.get("model"),
                # Outputs generated before step2 recorded model_tag still
                # need the tag, so fall back to the tag this run was given.
                "source_model_tag": (
                    record.get("model_tag") or args.model_tag
                ),
                "claim_extraction_model": extraction_model,
                "claim_review_model": (
                    review_model
                    if review_response is not None
                    else None
                ),
                "visible_input": record.get("visible_input"),
                "hidden_evidence": record.get("hidden_evidence"),
                "prompt": record.get("prompt"),
                "llm_output": llm_output,
                "claims": final_claims,
                "claim_extraction_audit": {
                    "first_pass_claim_count": len(
                        first_pass_claims
                    ),
                    "suspicious_first_pass_claim_count": len(
                        suspicious_claims
                    ),
                    "final_claim_count": len(final_claims),
                    "reviewed_final_claim_count": reviewed_claim_count,
                    "rejected_reviewer_replacement_count": (
                        rejected_reviewer_replacement_count
                    ),
                    "flagged_final_claim_count": flagged_claim_count,
                    "warning_counts": warning_counts,
                },
                "openrouter_extraction_response_id": (
                    extraction_response.get("id")
                ),
                "openrouter_extraction_provider": (
                    extraction_response.get("provider")
                ),
                "openrouter_extraction_usage": (
                    extraction_response.get("usage")
                ),
                "openrouter_review_response_id": (
                    None
                    if review_response is None
                    else review_response.get("id")
                ),
                "openrouter_review_provider": (
                    None
                    if review_response is None
                    else review_response.get("provider")
                ),
                "openrouter_review_usage": (
                    None
                    if review_response is None
                    else review_response.get("usage")
                ),
            }

            append_jsonl(args.output, output_record)
            completed_case_ids.add(case_id)

            print(
                f"Saved {len(final_claims)} final claims for "
                f"{case_id}. Reviewed claims: {reviewed_claim_count}. "
                f"Rejected reviewer rewrites: "
                f"{rejected_reviewer_replacement_count}. "
                f"Remaining flagged claims: {flagged_claim_count}"
            )

            if warning_counts:
                print(
                    "Warning summary: "
                    + json.dumps(
                        warning_counts,
                        ensure_ascii=False,
                    )
                )

            # OpenRouter enforces per-minute limits even on paid models.
            time.sleep(0.5)

        except Exception as error:
            append_jsonl(
                args.errors,
                {
                    "case_id": case_id,
                    "error": str(error),
                    "llm_output": llm_output,
                    "extraction_prompt": extraction_prompt,
                    "extraction_content": extraction_content,
                    "extraction_response_id": (
                        None
                        if extraction_response is None
                        else extraction_response.get("id")
                    ),
                    "review_prompt": review_prompt,
                    "review_content": review_content,
                    "review_response_id": (
                        None
                        if review_response is None
                        else review_response.get("id")
                    ),
                },
            )

            print(f"Error for {case_id}: {error}")
            time.sleep(5)

    session.close()

    print("Step 3 completed.")
    print(f"Claims saved to: {args.output}")
    print(f"Errors saved to: {args.errors}")


if __name__ == "__main__":
    main()
