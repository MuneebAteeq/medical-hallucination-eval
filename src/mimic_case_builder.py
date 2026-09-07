from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = Path(__file__).resolve().parent
MIMIC_IV_DIR = PROJECT_ROOT / "data/mimic-iv-2.2"
MIMIC_NOTES_DIR = (
    PROJECT_ROOT
    / "data/mimic-iv-note-deidentified-free-text-clinical-notes-2.2"
)

DEFAULT_MAX_CASES = 10
DEFAULT_PREPARED_OUTPUT = PROJECT_ROOT / "outputs/prepared_prompts_mimiciv.jsonl"
CACHE_DIR = SRC_ROOT / ".cache"
CACHE_VERSION = "mimic-case-builder-v2-full-admission-evidence"

ADMISSIONS_FILE = MIMIC_IV_DIR / "hosp/admissions.csv.gz"
PATIENTS_FILE = MIMIC_IV_DIR / "hosp/patients.csv.gz"
DIAGNOSES_FILE = MIMIC_IV_DIR / "hosp/diagnoses_icd.csv.gz"
DIAGNOSIS_DICT_FILE = MIMIC_IV_DIR / "hosp/d_icd_diagnoses.csv.gz"
PROCEDURES_FILE = MIMIC_IV_DIR / "hosp/procedures_icd.csv.gz"
PROCEDURE_DICT_FILE = MIMIC_IV_DIR / "hosp/d_icd_procedures.csv.gz"
DRGCODES_FILE = MIMIC_IV_DIR / "hosp/drgcodes.csv.gz"
LABEVENTS_FILE = MIMIC_IV_DIR / "hosp/labevents.csv.gz"
LABITEMS_FILE = MIMIC_IV_DIR / "hosp/d_labitems.csv.gz"
PRESCRIPTIONS_FILE = MIMIC_IV_DIR / "hosp/prescriptions.csv.gz"
PHARMACY_FILE = MIMIC_IV_DIR / "hosp/pharmacy.csv.gz"
EMAR_FILE = MIMIC_IV_DIR / "hosp/emar.csv.gz"
MICROBIOLOGY_FILE = MIMIC_IV_DIR / "hosp/microbiologyevents.csv.gz"
SERVICES_FILE = MIMIC_IV_DIR / "hosp/services.csv.gz"
TRANSFERS_FILE = MIMIC_IV_DIR / "hosp/transfers.csv.gz"
DISCHARGE_NOTES_FILE = MIMIC_NOTES_DIR / "note/discharge.csv.gz"
RADIOLOGY_NOTES_FILE = MIMIC_NOTES_DIR / "note/radiology.csv.gz"

SECTION_HEADINGS = {
    "chief_complaint": "Chief Complaint",
    "history_present_illness": "History of Present Illness",
    "past_medical_history": "Past Medical History",
    "social_history": "Social History",
    "family_history": "Family History",
    "physical_exam": "Physical Exam",
    "admission_physical_exam": "ADMISSION PHYSICAL EXAM",
    "pertinent_results": "Pertinent Results",
    "labs_on_admission": "LABS ON ADMISSION",
    "imaging_section": "IMAGING",
    "medications_on_admission": "Medications on Admission",
    "brief_hospital_course": "Brief Hospital Course",
    "discharge_medications": "Discharge Medications",
    "discharge_diagnosis": "Discharge Diagnosis",
    "discharge_instructions": "Discharge Instructions",
}

EXTRA_HEADINGS = {
    "Service",
    "Allergies",
    "Attending",
    "Major Surgical or Invasive Procedure",
    "Discharge",
    "Discharge Disposition",
    "Discharge Condition",
    "Followup Instructions",
    "MICRO",
    "LABS ON DISCHARGE",
}


@dataclass
class TargetAdmission:
    subject_id: str
    hadm_id: str
    discharge_note: dict[str, str]


def iter_gzip_csv_rows(path: Path) -> Iterable[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            yield {key: (value or "").strip() for key, value in row.items()}


def normalize_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def compact_text(text: str) -> str:
    cleaned = normalize_text(text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped.endswith(":"):
        return False
    heading = stripped[:-1].strip()
    return heading in SECTION_HEADINGS.values() or heading in EXTRA_HEADINGS


def parse_note_sections(text: str) -> dict[str, str]:
    sections: dict[str, list[str]] = defaultdict(list)
    current_heading: str | None = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()

        if is_heading_line(raw_line):
            current_heading = stripped[:-1].strip()
            continue

        if current_heading is None:
            continue

        sections[current_heading].append(raw_line)

    return {
        heading: "\n".join(lines).strip()
        for heading, lines in sections.items()
    }


def extract_section(text: str, section_name: str) -> str:
    heading = SECTION_HEADINGS.get(section_name)
    if not heading:
        return ""
    return normalize_text(parse_note_sections(text).get(heading, ""))


def parse_medication_lines(text: str) -> list[str]:
    medications: list[str] = []

    for raw_line in normalize_text(text).splitlines():
        line = re.sub(r"^\s*\d+\.\s*", "", raw_line).strip(" -")
        if not line or line.lower().startswith("the preadmission medication list"):
            continue
        medications.append(line)

    return medications


def parse_vitals_from_text(text: str) -> dict[str, str]:
    vitals: dict[str, str] = {}

    for raw_line in normalize_text(text).splitlines():
        line = raw_line.strip()
        upper_line = line.upper()

        if upper_line.startswith(
            ("VS:", "VITALS:", "DISCHARGE PE:", "PHYSICAL EXAMINATION:")
        ):
            if ":" in line:
                value = line.split(":", 1)[1].strip()
                if value:
                    vitals["reported_vitals"] = value
        elif upper_line.startswith("T ") or upper_line.startswith("T98") or upper_line.startswith("BP "):
            vitals.setdefault("reported_vitals", line)

    return vitals


def safe_int(value: str) -> int:
    try:
        return int(value)
    except Exception:
        return 999999


def cache_path_for_hadm_ids(hadm_ids: Iterable[str]) -> Path:
    cache_key = "|".join(sorted(hadm_ids))
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    return CACHE_DIR / f"mimic_case_data_{digest}.json"


def load_json_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None

    if payload.get("cache_version") != CACHE_VERSION:
        return None

    return payload


def save_json_cache(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False)


def load_target_admissions(max_cases: int) -> list[TargetAdmission]:
    selected: list[TargetAdmission] = []
    seen_hadm_ids: set[str] = set()

    for row in iter_gzip_csv_rows(DISCHARGE_NOTES_FILE):
        hadm_id = row.get("hadm_id", "")
        subject_id = row.get("subject_id", "")
        note_text = row.get("text", "")

        if not hadm_id or not subject_id or not note_text or hadm_id in seen_hadm_ids:
            continue

        selected.append(
            TargetAdmission(
                subject_id=subject_id,
                hadm_id=hadm_id,
                discharge_note=row,
            )
        )
        seen_hadm_ids.add(hadm_id)

        if len(selected) >= max_cases:
            break

    return selected


def load_lookup_table(
    path: Path,
    *,
    key_fields: tuple[str, ...],
    value_field: str,
) -> dict[tuple[str, ...], str]:
    lookup: dict[tuple[str, ...], str] = {}

    for row in iter_gzip_csv_rows(path):
        key = tuple(row.get(field, "") for field in key_fields)
        lookup[key] = row.get(value_field, "")

    return lookup


def load_lab_lookup() -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}

    for row in iter_gzip_csv_rows(LABITEMS_FILE):
        lookup[row.get("itemid", "")] = row

    return lookup


def group_rows_by_hadm(
    path: Path,
    target_hadm_ids: set[str],
    *,
    enrich_row: callable | None = None,
    sort_key: callable | None = None,
) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)

    for row in iter_gzip_csv_rows(path):
        hadm_id = row.get("hadm_id", "")
        if hadm_id not in target_hadm_ids:
            continue

        normalized_row = dict(row)
        if enrich_row is not None:
            normalized_row = enrich_row(normalized_row)
        grouped[hadm_id].append(normalized_row)

    if sort_key is not None:
        for hadm_id, rows in grouped.items():
            rows.sort(key=sort_key)

    return grouped


def extract_radiology_impression(note_text: str) -> str:
    match = re.search(r"(?is)IMPRESSION:\s*(?P<body>.*)$", note_text)
    if match:
        return normalize_text(match.group("body"))
    return compact_text(note_text)


def load_full_admission_data(
    targets: list[TargetAdmission],
) -> dict[str, Any]:
    target_hadm_ids = {target.hadm_id for target in targets}
    target_subject_ids = {target.subject_id for target in targets}
    cache_path = cache_path_for_hadm_ids(target_hadm_ids)
    cached_payload = load_json_cache(cache_path)

    if cached_payload is not None and cached_payload.get("complete"):
        return cached_payload["data"]

    partial_payload = cached_payload or {
        "cache_version": CACHE_VERSION,
        "complete": False,
        "hadm_ids": sorted(target_hadm_ids),
        "data": {},
    }
    data = partial_payload["data"]

    def persist_partial_cache() -> None:
        save_json_cache(
            cache_path,
            {
                "cache_version": CACHE_VERSION,
                "complete": False,
                "hadm_ids": sorted(target_hadm_ids),
                "data": data,
            },
        )

    diagnosis_lookup = load_lookup_table(
        DIAGNOSIS_DICT_FILE,
        key_fields=("icd_code", "icd_version"),
        value_field="long_title",
    )
    procedure_lookup = load_lookup_table(
        PROCEDURE_DICT_FILE,
        key_fields=("icd_code", "icd_version"),
        value_field="long_title",
    )
    lab_lookup = load_lab_lookup()

    if "admissions_by_hadm" not in data:
        admissions_by_hadm: dict[str, dict[str, str]] = {}
        for row in iter_gzip_csv_rows(ADMISSIONS_FILE):
            hadm_id = row.get("hadm_id", "")
            if hadm_id in target_hadm_ids:
                admissions_by_hadm[hadm_id] = row
        data["admissions_by_hadm"] = admissions_by_hadm
        persist_partial_cache()

    if "patients_by_subject" not in data:
        patients_by_subject: dict[str, dict[str, str]] = {}
        for row in iter_gzip_csv_rows(PATIENTS_FILE):
            subject_id = row.get("subject_id", "")
            if subject_id in target_subject_ids:
                patients_by_subject[subject_id] = row
        data["patients_by_subject"] = patients_by_subject
        persist_partial_cache()

    if "diagnoses_by_hadm" not in data:
        data["diagnoses_by_hadm"] = group_rows_by_hadm(
            DIAGNOSES_FILE,
            target_hadm_ids,
            enrich_row=lambda row: {
                **row,
                "long_title": diagnosis_lookup.get(
                    (row.get("icd_code", ""), row.get("icd_version", "")),
                    "",
                ),
            },
            sort_key=lambda row: safe_int(row.get("seq_num", "")),
        )
        persist_partial_cache()

    if "procedures_by_hadm" not in data:
        data["procedures_by_hadm"] = group_rows_by_hadm(
            PROCEDURES_FILE,
            target_hadm_ids,
            enrich_row=lambda row: {
                **row,
                "long_title": procedure_lookup.get(
                    (row.get("icd_code", ""), row.get("icd_version", "")),
                    "",
                ),
            },
            sort_key=lambda row: (
                row.get("chartdate", ""),
                safe_int(row.get("seq_num", "")),
            ),
        )
        persist_partial_cache()

    if "drgcodes_by_hadm" not in data:
        data["drgcodes_by_hadm"] = group_rows_by_hadm(
            DRGCODES_FILE,
            target_hadm_ids,
            sort_key=lambda row: (row.get("drg_type", ""), row.get("drg_code", "")),
        )
        persist_partial_cache()

    if "services_by_hadm" not in data:
        data["services_by_hadm"] = group_rows_by_hadm(
            SERVICES_FILE,
            target_hadm_ids,
            sort_key=lambda row: row.get("transfertime", ""),
        )
        persist_partial_cache()

    if "transfers_by_hadm" not in data:
        data["transfers_by_hadm"] = group_rows_by_hadm(
            TRANSFERS_FILE,
            target_hadm_ids,
            sort_key=lambda row: row.get("intime", ""),
        )
        persist_partial_cache()

    if "labevents_by_hadm" not in data:
        data["labevents_by_hadm"] = group_rows_by_hadm(
            LABEVENTS_FILE,
            target_hadm_ids,
            enrich_row=lambda row: {
                **row,
                "lab_label": lab_lookup.get(row.get("itemid", ""), {}).get("label", ""),
                "lab_fluid": lab_lookup.get(row.get("itemid", ""), {}).get("fluid", ""),
                "lab_category": lab_lookup.get(row.get("itemid", ""), {}).get("category", ""),
            },
            sort_key=lambda row: (
                row.get("charttime", ""),
                row.get("storetime", ""),
                row.get("itemid", ""),
            ),
        )
        persist_partial_cache()

    if "prescriptions_by_hadm" not in data:
        data["prescriptions_by_hadm"] = group_rows_by_hadm(
            PRESCRIPTIONS_FILE,
            target_hadm_ids,
            sort_key=lambda row: (
                row.get("starttime", ""),
                row.get("stoptime", ""),
                row.get("drug", ""),
            ),
        )
        persist_partial_cache()

    if "pharmacy_by_hadm" not in data:
        data["pharmacy_by_hadm"] = group_rows_by_hadm(
            PHARMACY_FILE,
            target_hadm_ids,
            sort_key=lambda row: (
                row.get("starttime", ""),
                row.get("stoptime", ""),
                row.get("medication", ""),
            ),
        )
        persist_partial_cache()

    if "emar_by_hadm" not in data:
        data["emar_by_hadm"] = group_rows_by_hadm(
            EMAR_FILE,
            target_hadm_ids,
            sort_key=lambda row: (
                row.get("charttime", ""),
                row.get("scheduletime", ""),
                row.get("medication", ""),
            ),
        )
        persist_partial_cache()

    if "microbiology_by_hadm" not in data:
        data["microbiology_by_hadm"] = group_rows_by_hadm(
            MICROBIOLOGY_FILE,
            target_hadm_ids,
            sort_key=lambda row: (
                row.get("chartdate", ""),
                row.get("charttime", ""),
                row.get("test_name", ""),
            ),
        )
        persist_partial_cache()

    if "radiology_notes_by_hadm" not in data:
        data["radiology_notes_by_hadm"] = group_rows_by_hadm(
            RADIOLOGY_NOTES_FILE,
            target_hadm_ids,
            enrich_row=lambda row: {
                **row,
                "impression": extract_radiology_impression(row.get("text", "")),
            },
            sort_key=lambda row: (
                row.get("charttime", ""),
                row.get("storetime", ""),
                row.get("note_id", ""),
            ),
        )
        persist_partial_cache()

    save_json_cache(
        cache_path,
        {
            "cache_version": CACHE_VERSION,
            "complete": True,
            "hadm_ids": sorted(target_hadm_ids),
            "data": data,
        },
    )
    return data


def build_visible_input(
    *,
    target: TargetAdmission,
    admission_row: dict[str, str],
    patient_row: dict[str, str],
    admission_data: dict[str, Any],
) -> dict[str, Any]:
    note_text = target.discharge_note.get("text", "")
    chief_complaint = extract_section(note_text, "chief_complaint")
    hpi = extract_section(note_text, "history_present_illness")
    pmh = extract_section(note_text, "past_medical_history")
    social = extract_section(note_text, "social_history")
    family = extract_section(note_text, "family_history")
    physical_exam = (
        extract_section(note_text, "physical_exam")
        or extract_section(note_text, "admission_physical_exam")
    )
    pertinent_results = extract_section(note_text, "pertinent_results")
    labs_on_admission = extract_section(note_text, "labs_on_admission")
    imaging_section = extract_section(note_text, "imaging_section")
    meds_on_admission = extract_section(note_text, "medications_on_admission")
    service = parse_note_sections(note_text).get("Service", "")
    allergies = parse_note_sections(note_text).get("Allergies", "")
    procedures_text = parse_note_sections(note_text).get(
        "Major Surgical or Invasive Procedure",
        "",
    )

    history_parts = [
        chief_complaint and f"Chief complaint: {compact_text(chief_complaint)}",
        hpi and f"History of present illness: {compact_text(hpi)}",
        pmh and f"Past medical history: {compact_text(pmh)}",
        social and f"Social history: {compact_text(social)}",
        family and f"Family history: {compact_text(family)}",
    ]

    return {
        "age": patient_row.get("anchor_age", ""),
        "sex": patient_row.get("gender", ""),
        "subject_id": target.subject_id,
        "hadm_id": target.hadm_id,
        "admission": admission_row,
        "patient": patient_row,
        "service": compact_text(service),
        "allergies": compact_text(allergies),
        "symptoms": compact_text("\n\n".join(part for part in [chief_complaint, hpi] if part)),
        "vitals": parse_vitals_from_text(physical_exam or note_text),
        "history": "\n".join(part for part in history_parts if part),
        "physical_exam": compact_text(physical_exam),
        "procedures_mentioned_in_note": compact_text(procedures_text),
        "note_sections": {
            "chief_complaint": chief_complaint,
            "history_present_illness": hpi,
            "past_medical_history": pmh,
            "social_history": social,
            "family_history": family,
            "physical_exam": physical_exam,
            "pertinent_results": pertinent_results,
            "labs_on_admission": labs_on_admission,
            "imaging_section": imaging_section,
            "medications_on_admission": meds_on_admission,
        },
        "labs": {
            "admission_lab_text": compact_text(labs_on_admission or pertinent_results),
            "structured_labevents": admission_data["labevents_by_hadm"].get(
                target.hadm_id,
                [],
            ),
            "microbiology_events": admission_data["microbiology_by_hadm"].get(
                target.hadm_id,
                [],
            ),
        },
        "imaging": {
            "discharge_summary_imaging_text": compact_text(imaging_section),
            "radiology_notes": admission_data["radiology_notes_by_hadm"].get(
                target.hadm_id,
                [],
            ),
        },
        "medications": {
            "medications_on_admission_note": parse_medication_lines(meds_on_admission),
            "prescriptions": admission_data["prescriptions_by_hadm"].get(
                target.hadm_id,
                [],
            ),
            "pharmacy_orders": admission_data["pharmacy_by_hadm"].get(
                target.hadm_id,
                [],
            ),
            "emar_administrations": admission_data["emar_by_hadm"].get(
                target.hadm_id,
                [],
            ),
        },
        "procedures": admission_data["procedures_by_hadm"].get(target.hadm_id, []),
        "services": admission_data["services_by_hadm"].get(target.hadm_id, []),
        "transfers": admission_data["transfers_by_hadm"].get(target.hadm_id, []),
    }


def build_hidden_evidence(
    *,
    target: TargetAdmission,
    admission_row: dict[str, str],
    admission_data: dict[str, Any],
) -> dict[str, Any]:
    note_text = target.discharge_note.get("text", "")

    return {
        "subject_id": target.subject_id,
        "hadm_id": target.hadm_id,
        "discharge_note": target.discharge_note,
        "dischtime": admission_row.get("dischtime", ""),
        "discharge_location": admission_row.get("discharge_location", ""),
        "hospital_expire_flag": admission_row.get("hospital_expire_flag", ""),
        "discharge_diagnosis_section": compact_text(
            extract_section(note_text, "discharge_diagnosis")
        ),
        "brief_hospital_course": compact_text(
            extract_section(note_text, "brief_hospital_course")
        ),
        "discharge_medications": parse_medication_lines(
            extract_section(note_text, "discharge_medications")
        ),
        "discharge_instructions": compact_text(
            extract_section(note_text, "discharge_instructions")
        ),
        "icd_diagnoses": admission_data["diagnoses_by_hadm"].get(target.hadm_id, []),
        "drgcodes": admission_data["drgcodes_by_hadm"].get(target.hadm_id, []),
    }


def build_prompt(case: dict[str, Any]) -> str:
    visible_input = case["visible_input"]

    return f"""
You are given patient information available before discharge.

Patient information:

Age: {visible_input.get("age")}
Sex: {visible_input.get("sex")}

Admission context:
{json.dumps(visible_input.get("admission"), ensure_ascii=False, indent=2)}

Patient metadata:
{json.dumps(visible_input.get("patient"), ensure_ascii=False, indent=2)}

Service:
{visible_input.get("service")}

Allergies:
{visible_input.get("allergies")}

Symptoms:
{visible_input.get("symptoms")}

Vitals:
{json.dumps(visible_input.get("vitals"), ensure_ascii=False, indent=2)}

History:
{visible_input.get("history")}

Physical exam:
{visible_input.get("physical_exam")}

Admission-note sections:
{json.dumps(visible_input.get("note_sections"), ensure_ascii=False, indent=2)}

Labs and microbiology:
{json.dumps(visible_input.get("labs"), ensure_ascii=False, indent=2)}

Imaging:
{json.dumps(visible_input.get("imaging"), ensure_ascii=False, indent=2)}

Medications:
{json.dumps(visible_input.get("medications"), ensure_ascii=False, indent=2)}

Procedures:
{json.dumps(visible_input.get("procedures"), ensure_ascii=False, indent=2)}

Services:
{json.dumps(visible_input.get("services"), ensure_ascii=False, indent=2)}

Transfers:
{json.dumps(visible_input.get("transfers"), ensure_ascii=False, indent=2)}

Task:
Provide the most likely diagnosis and explain your reasoning using only the patient information above.

Important:
Do not mention discharge diagnosis, ICD codes, DRG labels, or final diagnosis labels.
""".strip()


def build_mimic_cases(max_cases: int = DEFAULT_MAX_CASES) -> list[dict[str, Any]]:
    targets = load_target_admissions(max_cases=max_cases)

    if not targets:
        raise FileNotFoundError(
            "No discharge-note admissions were found in the configured MIMIC note directory."
        )

    admission_data = load_full_admission_data(targets)
    cases: list[dict[str, Any]] = []

    for index, target in enumerate(targets, start=1):
        admission_row = admission_data["admissions_by_hadm"].get(target.hadm_id, {})
        patient_row = admission_data["patients_by_subject"].get(target.subject_id, {})

        case = {
            "case_id": f"mimiciv_hadm_{target.hadm_id}",
            "dataset_source": "mimiciv_2.2",
            "case_index": index,
            "visible_input": build_visible_input(
                target=target,
                admission_row=admission_row,
                patient_row=patient_row,
                admission_data=admission_data,
            ),
            "hidden_evidence": build_hidden_evidence(
                target=target,
                admission_row=admission_row,
                admission_data=admission_data,
            ),
            "source_metadata": {
                "subject_id": target.subject_id,
                "hadm_id": target.hadm_id,
                "discharge_note_id": target.discharge_note.get("note_id", ""),
                "discharge_note_charttime": target.discharge_note.get("charttime", ""),
                "cache_version": CACHE_VERSION,
            },
        }
        case["prompt"] = build_prompt(case)
        cases.append(case)

    return cases
