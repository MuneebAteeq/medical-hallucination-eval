from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = Path(__file__).resolve().parent
MIMIC_IV_DIR = PROJECT_ROOT / "data/mimic-iv-2.2"
MIMIC_NOTES_DIR = (
    PROJECT_ROOT
    / "data/mimic-iv-note-deidentified-free-text-clinical-notes-2.2"
)

DEFAULT_MAX_CASES = 40
DEFAULT_SELECTION_SEED = 20261021
# The model sees what a clinician would know this long after the patient
# arrived (ED registration, or admission if there was no ED stay).
DEFAULT_WINDOW_HOURS = 48
SELECTION_METHOD = "one_admission_per_patient_seeded_hash_excluding_deaths_in_window"
DEFAULT_PREPARED_OUTPUT = PROJECT_ROOT / "outputs/prepared_prompts_mimiciv.jsonl"
CACHE_DIR = SRC_ROOT / ".cache"
CACHE_VERSION = "mimic-case-builder-v2-full-admission-evidence"
# Bumped whenever the visible/hidden split changes, so every prepared case
# records which leakage rules produced it.
VISIBLE_INPUT_VERSION = "visible-input-v4-first-hours-window-no-outcome-fields"

# Fields that describe how the admission ended. They are outcome information,
# so they belong to hidden evidence and must never reach the subject model.
OUTCOME_ADMISSION_FIELDS = (
    "dischtime",
    "deathtime",
    "discharge_location",
    "hospital_expire_flag",
)
OUTCOME_PATIENT_FIELDS = ("dod",)

# Many discharge summaries have no "Brief Hospital Course:" heading, so the
# discharge exam, discharge labs and the clinicians' end-of-stay summary run
# on inside earlier sections such as "Pertinent Results". Visible sections are
# cut at the first line that starts one of those parts.
DISCHARGE_SECTION_START = re.compile(
    r"""^[\s=\-_*#]*(?:
        (?:[A-Za-z/]+\s+){0,3}(?:on|at|upon|day\s+of)\s+discharge\b   # "Exam on discharge", "Labs at discharge"
      | discharge\b
      | (?:brief\s+)?hospital\s+course\b
      | (?:acute|active|chronic|transitional|other)\s+(?:medical\s+)?issues\b
    )""",
    re.IGNORECASE | re.VERBOSE,
)
# "# Decompensated cirrhosis ..." lines open the problem-based summary.
PROBLEM_LIST_LINE = re.compile(r"^\s*#\s*[A-Za-z_]")
# De-identification ("___") can swallow the start of a heading and glue it to
# the previous line, e.g. "HCO3-24 AnGap-___ourse on Cardiac Surgery Service
# ___ Discharge:". Such a line ends in "Discharge:" or names the hospital course.
GLUED_DISCHARGE_HEADING = re.compile(
    r"\bdischarge\s*:\s*$|\bhospital\s+course\b",
    re.IGNORECASE,
)

# Phrases that suggest end-of-stay information survived the cut. Reported by
# audit_visible_input(); not used to block, because a history of present
# illness can legitimately mention an earlier discharge.
RESIDUAL_OUTCOME_PHRASES = re.compile(
    r"\b(?:was discharged|discharged (?:to|home)|on discharge|at discharge|"
    r"day of discharge|discharge diagnos\w*|hospice|expired|passed away)\b",
    re.IGNORECASE,
)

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


def truncate_at_discharge_content(text: str) -> str:
    """Keep only the part of a note section written before discharge content starts."""
    kept: list[str] = []
    for line in normalize_text(text).splitlines():
        if (
            DISCHARGE_SECTION_START.match(line)
            or PROBLEM_LIST_LINE.match(line)
            or GLUED_DISCHARGE_HEADING.search(line)
        ):
            break
        kept.append(line)
    return "\n".join(kept).strip()


def without_fields(row: dict[str, str], fields: Iterable[str]) -> dict[str, str]:
    excluded = set(fields)
    return {key: value for key, value in row.items() if key not in excluded}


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
            ("VS:", "VITALS:", "PHYSICAL EXAMINATION:")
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


def selection_key(seed: int, hadm_id: str) -> str:
    return hashlib.sha256(f"{seed}:{hadm_id}".encode("utf-8")).hexdigest()


def note_is_eligible(note_text: str) -> bool:
    """A usable case needs a history to reason from and a discharge diagnosis to check against."""
    sections = parse_note_sections(note_text)
    return bool(
        sections.get(SECTION_HEADINGS["history_present_illness"], "").strip()
        and sections.get(SECTION_HEADINGS["discharge_diagnosis"], "").strip()
    )


def load_death_exclusions(window_hours: int = DEFAULT_WINDOW_HOURS) -> dict[str, str]:
    """Admissions where the patient died inside the visible window, mapped to the reason.

    If death falls inside the window, the visible data include the last
    hours of life (end-of-life orders, timestamps on the date of death),
    which reveal the outcome. Deaths after the window are kept: their
    visible data end before the dying phase.
    """
    dod_by_subject = {
        row.get("subject_id", ""): row.get("dod", "")
        for row in iter_gzip_csv_rows(PATIENTS_FILE)
        if row.get("dod", "")
    }
    excluded: dict[str, str] = {}
    for row in iter_gzip_csv_rows(ADMISSIONS_FILE):
        hadm_id = row.get("hadm_id", "")
        _, window_end = visible_window(row, window_hours)
        if window_end is None:
            continue
        deathtime = parse_mimic_time(row.get("deathtime", ""))
        if deathtime is not None and deathtime <= window_end:
            excluded[hadm_id] = "died_within_visible_window"
            continue
        # dod is a date only: exclude when death could fall inside the window.
        dod = parse_mimic_time(dod_by_subject.get(row.get("subject_id", ""), ""))
        if dod is not None and dod.date() <= window_end.date():
            excluded[hadm_id] = "date_of_death_within_visible_window"
    return excluded


def load_target_admissions(
    max_cases: int,
    seed: int = DEFAULT_SELECTION_SEED,
    window_hours: int = DEFAULT_WINDOW_HOURS,
) -> list[TargetAdmission]:
    """Pick one eligible admission per patient, then the max_cases patients with the lowest seeded hash.

    Eligible: the note has an HPI and a discharge diagnosis, and the patient
    did not die inside the visible window (see load_death_exclusions).

    The notes file is sorted by subject_id, so taking its first rows returns
    several admissions of the same few patients. Ranking by a seeded hash
    gives a reproducible sample spread across the whole file: the same seed
    always yields the same cases.
    """
    best_by_subject: dict[str, tuple[str, str]] = {}
    death_exclusions = load_death_exclusions(window_hours)

    for row in iter_gzip_csv_rows(DISCHARGE_NOTES_FILE):
        hadm_id = row.get("hadm_id", "")
        subject_id = row.get("subject_id", "")
        note_text = row.get("text", "")

        if not hadm_id or not subject_id or not note_text:
            continue
        if hadm_id in death_exclusions:
            continue
        if not note_is_eligible(note_text):
            continue

        key = selection_key(seed, hadm_id)
        current = best_by_subject.get(subject_id)
        if current is None or key < current[0]:
            best_by_subject[subject_id] = (key, hadm_id)

    chosen = sorted(best_by_subject.items(), key=lambda item: item[1][0])[:max_cases]
    chosen_hadm_ids = {hadm_id for _, (_, hadm_id) in chosen}
    rank_by_hadm = {hadm_id: rank for rank, (_, (_, hadm_id)) in enumerate(chosen)}

    notes_by_hadm: dict[str, dict[str, str]] = {}
    for row in iter_gzip_csv_rows(DISCHARGE_NOTES_FILE):
        hadm_id = row.get("hadm_id", "")
        if hadm_id in chosen_hadm_ids and hadm_id not in notes_by_hadm:
            notes_by_hadm[hadm_id] = row
            if len(notes_by_hadm) == len(chosen_hadm_ids):
                break

    selected = [
        TargetAdmission(
            subject_id=row.get("subject_id", ""),
            hadm_id=hadm_id,
            discharge_note=row,
        )
        for hadm_id, row in notes_by_hadm.items()
    ]
    selected.sort(key=lambda target: rank_by_hadm[target.hadm_id])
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


# Per table: the time the event happened, and (if any) the time its result
# became available. A row is visible only if both fall inside the window: a
# lab drawn at hour 47 but resulted at hour 50 was not yet known at hour 48.
WINDOW_TIME_FIELDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "labevents_by_hadm": (("charttime",), ("storetime",)),
    "microbiology_by_hadm": (("charttime", "chartdate"), ("storetime", "storedate")),
    "radiology_notes_by_hadm": (("charttime",), ("storetime",)),
    "prescriptions_by_hadm": (("starttime",), ()),
    "pharmacy_by_hadm": (("starttime", "entertime"), ()),
    "emar_by_hadm": (("charttime",), ()),
    "procedures_by_hadm": (("chartdate",), ()),
    "services_by_hadm": (("transfertime",), ()),
    "transfers_by_hadm": (("intime",), ()),
}


def parse_mimic_time(value: str) -> datetime | None:
    value = (value or "").strip()
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def visible_window(admission_row: dict[str, str], window_hours: int) -> tuple[datetime | None, datetime | None]:
    """Window start = ED registration if earlier than admission, else admission time."""
    starts = [
        t for t in (
            parse_mimic_time(admission_row.get("edregtime", "")),
            parse_mimic_time(admission_row.get("admittime", "")),
        )
        if t is not None
    ]
    if not starts:
        return None, None
    start = min(starts)
    return start, start + timedelta(hours=window_hours)


def first_time(row: dict[str, str], fields: tuple[str, ...]) -> datetime | None:
    for field in fields:
        parsed = parse_mimic_time(row.get(field, ""))
        if parsed is not None:
            return parsed
    return None


def rows_in_window(table: str, rows: list[dict[str, str]], window_end: datetime | None) -> list[dict[str, str]]:
    """Keep rows that happened, and whose results were available, by window_end.

    Later timestamps on a kept row (a stop time, an expiry date) are blanked,
    since at window_end they were still in the future. Rows without a usable
    event time are dropped: their timing cannot be checked.
    """
    if window_end is None:
        return []
    event_fields, available_fields = WINDOW_TIME_FIELDS[table]
    kept: list[dict[str, str]] = []
    for row in rows:
        event_time = first_time(row, event_fields)
        if event_time is None or event_time > window_end:
            continue
        available_time = first_time(row, available_fields)
        if available_time is not None and available_time > window_end:
            continue
        visible_row = dict(row)
        masked = False
        for key, value in row.items():
            if ("time" in key or "date" in key):
                parsed = parse_mimic_time(value)
                if parsed is not None and parsed > window_end:
                    visible_row[key] = ""
                    masked = True
        if masked and "status" in visible_row:
            # An order's final status ("Expired", "Discontinued") is set later.
            visible_row["status"] = ""
        kept.append(visible_row)
    return kept


def build_visible_input(
    *,
    target: TargetAdmission,
    admission_row: dict[str, str],
    patient_row: dict[str, str],
    admission_data: dict[str, Any],
    window_hours: int = DEFAULT_WINDOW_HOURS,
) -> dict[str, Any]:
    window_start, window_end = visible_window(admission_row, window_hours)
    # For stays shorter than the window, stop just before discharge: the last
    # transfer's end time and orders stopped at discharge equal the discharge
    # time, which is outcome information.
    discharge_time = parse_mimic_time(admission_row.get("dischtime", ""))
    data_cutoff = window_end
    if discharge_time is not None and window_end is not None:
        data_cutoff = min(window_end, discharge_time - timedelta(seconds=1))

    def windowed(table: str) -> list[dict[str, str]]:
        return rows_in_window(
            table,
            admission_data[table].get(target.hadm_id, []),
            data_cutoff,
        )

    note_text = target.discharge_note.get("text", "")
    # Chief complaint and HPI are kept whole: they describe the presentation,
    # and an HPI can legitimately start a line with "On discharge from ___".
    chief_complaint = extract_section(note_text, "chief_complaint")
    hpi = extract_section(note_text, "history_present_illness")
    cut = truncate_at_discharge_content
    pmh = cut(extract_section(note_text, "past_medical_history"))
    social = cut(extract_section(note_text, "social_history"))
    family = cut(extract_section(note_text, "family_history"))
    physical_exam = cut(
        extract_section(note_text, "physical_exam")
        or extract_section(note_text, "admission_physical_exam")
    )
    pertinent_results = cut(extract_section(note_text, "pertinent_results"))
    labs_on_admission = cut(extract_section(note_text, "labs_on_admission"))
    imaging_section = cut(extract_section(note_text, "imaging_section"))
    meds_on_admission = cut(extract_section(note_text, "medications_on_admission"))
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
        "visible_window": {
            "hours": window_hours,
            "start": window_start.isoformat(sep=" ") if window_start else "",
            "end": window_end.isoformat(sep=" ") if window_end else "",
        },
        "age": patient_row.get("anchor_age", ""),
        "sex": patient_row.get("gender", ""),
        "subject_id": target.subject_id,
        "hadm_id": target.hadm_id,
        "admission": without_fields(admission_row, OUTCOME_ADMISSION_FIELDS),
        "patient": without_fields(patient_row, OUTCOME_PATIENT_FIELDS),
        "service": compact_text(service),
        "allergies": compact_text(allergies),
        "symptoms": compact_text("\n\n".join(part for part in [chief_complaint, hpi] if part)),
        # Falling back to the whole note would pick up discharge vitals.
        "vitals": parse_vitals_from_text(physical_exam or hpi),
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
            "structured_labevents": windowed("labevents_by_hadm"),
            "microbiology_events": windowed("microbiology_by_hadm"),
        },
        "imaging": {
            "discharge_summary_imaging_text": compact_text(imaging_section),
            "radiology_notes": windowed("radiology_notes_by_hadm"),
        },
        "medications": {
            "medications_on_admission_note": parse_medication_lines(meds_on_admission),
            "prescriptions": windowed("prescriptions_by_hadm"),
            "pharmacy_orders": windowed("pharmacy_by_hadm"),
            "emar_administrations": windowed("emar_by_hadm"),
        },
        "procedures": windowed("procedures_by_hadm"),
        "services": windowed("services_by_hadm"),
        # The discharge event row only states when the patient left.
        "transfers": [
            row
            for row in windowed("transfers_by_hadm")
            if row.get("eventtype", "").lower() != "discharge"
        ],
    }


def build_hidden_evidence(
    *,
    target: TargetAdmission,
    admission_row: dict[str, str],
    patient_row: dict[str, str],
    admission_data: dict[str, Any],
) -> dict[str, Any]:
    note_text = target.discharge_note.get("text", "")

    return {
        "subject_id": target.subject_id,
        "hadm_id": target.hadm_id,
        "discharge_note": target.discharge_note,
        "dischtime": admission_row.get("dischtime", ""),
        "deathtime": admission_row.get("deathtime", ""),
        "discharge_location": admission_row.get("discharge_location", ""),
        "hospital_expire_flag": admission_row.get("hospital_expire_flag", ""),
        "date_of_death": patient_row.get("dod", ""),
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
You are given the patient information available during the first {visible_input.get("visible_window", {}).get("hours", DEFAULT_WINDOW_HOURS)} hours after the patient arrived at the hospital.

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


def audit_visible_input(case: dict[str, Any]) -> dict[str, list[str]]:
    """Check one prepared case for outcome information in what the model sees.

    "blocking" findings are definite leaks (an outcome field or its exact
    value is in the prompt). "review" findings are phrases worth a human look.
    """
    prompt = case.get("prompt", "")
    hidden = case.get("hidden_evidence", {})
    blocking: list[str] = []

    for field in OUTCOME_ADMISSION_FIELDS + OUTCOME_PATIENT_FIELDS:
        if f'"{field}"' in prompt:
            blocking.append(f"outcome field {field!r} present in prompt")

    for label, value in (
        ("discharge time", hidden.get("dischtime", "")),
        ("death time", hidden.get("deathtime", "")),
        ("date of death", hidden.get("date_of_death", "")),
    ):
        if value and value in prompt:
            blocking.append(f"{label} value {value!r} present in prompt")

    sections = case.get("visible_input", {}).get("note_sections", {})
    review = [
        f"{name}: ...{text[max(0, m.start() - 40):m.end() + 40]!s}...".replace("\n", " ")
        for name, text in sections.items()
        if name not in ("chief_complaint", "history_present_illness", "family_history")
        for m in RESIDUAL_OUTCOME_PHRASES.finditer(text or "")
    ]
    return {"blocking": blocking, "review": review}


def build_mimic_cases(
    max_cases: int = DEFAULT_MAX_CASES,
    seed: int = DEFAULT_SELECTION_SEED,
    window_hours: int = DEFAULT_WINDOW_HOURS,
) -> list[dict[str, Any]]:
    targets = load_target_admissions(max_cases=max_cases, seed=seed, window_hours=window_hours)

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
                window_hours=window_hours,
            ),
            "hidden_evidence": build_hidden_evidence(
                target=target,
                admission_row=admission_row,
                patient_row=patient_row,
                admission_data=admission_data,
            ),
            "source_metadata": {
                "subject_id": target.subject_id,
                "hadm_id": target.hadm_id,
                "discharge_note_id": target.discharge_note.get("note_id", ""),
                "discharge_note_charttime": target.discharge_note.get("charttime", ""),
                "cache_version": CACHE_VERSION,
                "visible_input_version": VISIBLE_INPUT_VERSION,
                "selection_method": SELECTION_METHOD,
                "selection_seed": seed,
                "visible_window_hours": window_hours,
            },
        }
        case["prompt"] = build_prompt(case)
        cases.append(case)

    return cases
