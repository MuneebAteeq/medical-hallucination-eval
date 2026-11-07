import unittest
from unittest import mock

import mimic_case_builder as builder


NOTE = """Chief Complaint:
abdominal distension

History of Present Illness:
On discharge from her last admission she felt well. Now distended.

Physical Exam:
VS: 98.1 107/61 78 18 97RA
Abdomen: distended

DISCHARGE PHYSICAL EXAM
=======================
VS: 98.4 95/55 80 18 95RA
Abdomen: improved

Pertinent Results:
ADMISSION LABS
WBC-5.6

DISCHARGE LABS
WBC-4.8
She was discharged to home with hospice.

# Decompensated cirrhosis: lactulose

Discharge Diagnosis:
Decompensated cirrhosis
"""

ADMISSION = {
    "subject_id": "1", "hadm_id": "10", "admittime": "2180-05-06 22:23:00",
    "dischtime": "2180-05-07 17:15:00", "deathtime": "", "discharge_location": "HOSPICE",
    "hospital_expire_flag": "0", "admission_type": "URGENT",
}
PATIENT = {"subject_id": "1", "gender": "F", "anchor_age": "52", "dod": "2180-09-09"}
EMPTY_DATA = {
    key: {}
    for key in (
        "labevents_by_hadm", "microbiology_by_hadm", "radiology_notes_by_hadm",
        "prescriptions_by_hadm", "pharmacy_by_hadm", "emar_by_hadm",
        "procedures_by_hadm", "services_by_hadm", "diagnoses_by_hadm", "drgcodes_by_hadm",
    )
}
EMPTY_DATA["transfers_by_hadm"] = {"10": [
    {"eventtype": "admit", "careunit": "Med", "intime": "2180-05-06 22:23:00", "outtime": "2180-05-07 17:15:00"},
    {"eventtype": "discharge", "careunit": "", "intime": "2180-05-07 17:15:00", "outtime": ""},
]}


def build_case():
    target = builder.TargetAdmission(subject_id="1", hadm_id="10", discharge_note={"text": NOTE})
    case = {
        "case_id": "mimiciv_hadm_10",
        "visible_input": builder.build_visible_input(
            target=target, admission_row=ADMISSION, patient_row=PATIENT, admission_data=EMPTY_DATA),
        "hidden_evidence": builder.build_hidden_evidence(
            target=target, admission_row=ADMISSION, patient_row=PATIENT, admission_data=EMPTY_DATA),
    }
    case["prompt"] = builder.build_prompt(case)
    return case


class VisibleInputLeakageTests(unittest.TestCase):
    def test_outcome_fields_are_hidden_not_visible(self):
        case = build_case()
        for field in builder.OUTCOME_ADMISSION_FIELDS:
            self.assertNotIn(field, case["visible_input"]["admission"])
        self.assertNotIn("dod", case["visible_input"]["patient"])
        self.assertEqual(case["hidden_evidence"]["date_of_death"], "2180-09-09")
        self.assertEqual(case["hidden_evidence"]["discharge_location"], "HOSPICE")

    def test_discharge_exam_labs_and_summary_are_cut(self):
        case = build_case()
        prompt = case["prompt"]
        for leaked in ("98.4 95/55", "WBC-4.8", "hospice", "lactulose", "improved"):
            self.assertNotIn(leaked, prompt)
        self.assertIn("WBC-5.6", prompt)
        self.assertEqual(case["visible_input"]["vitals"], {"reported_vitals": "98.1 107/61 78 18 97RA"})

    def test_history_mentioning_an_earlier_discharge_is_kept(self):
        self.assertIn("On discharge from her last admission", build_case()["prompt"])

    def test_discharge_transfer_event_is_dropped(self):
        events = [row["eventtype"] for row in build_case()["visible_input"]["transfers"]]
        self.assertEqual(events, ["admit"])

    def test_audit_is_clean_after_fix_and_catches_a_leak(self):
        case = build_case()
        self.assertEqual(builder.audit_visible_input(case)["blocking"], [])
        leaky = dict(case, prompt=case["prompt"] + '\n"dischtime": "2180-05-07 17:15:00"')
        self.assertTrue(builder.audit_visible_input(leaky)["blocking"])


class SelectionTests(unittest.TestCase):
    def rows(self):
        eligible = "History of Present Illness:\nx\n\nDischarge Diagnosis:\ny\n"
        rows = [
            {"subject_id": "1", "hadm_id": "11", "text": eligible},
            {"subject_id": "1", "hadm_id": "12", "text": eligible},
            {"subject_id": "1", "hadm_id": "13", "text": eligible},
            {"subject_id": "2", "hadm_id": "21", "text": eligible},
            {"subject_id": "3", "hadm_id": "31", "text": "History of Present Illness:\nno diagnosis section\n"},
            {"subject_id": "4", "hadm_id": "41", "text": eligible},
        ]
        def adm(subject, hadm, deathtime="", flag="0"):
            return {"subject_id": subject, "hadm_id": hadm, "admittime": "2180-01-01 08:00:00",
                    "edregtime": "", "dischtime": "2180-01-12 10:00:00", "deathtime": deathtime,
                    "hospital_expire_flag": flag}
        admissions = [adm("1", h) for h in ("11", "12", "13")] + [
            adm("2", "21"), adm("4", "41"),
            adm("5", "51", deathtime="2180-01-02 09:00:00", flag="1"),   # dies at hour 25: inside 48 h
            adm("6", "61"),                                              # dod on day 2: inside 48 h
            adm("7", "71", deathtime="2180-01-11 09:00:00", flag="1"),   # dies on day 10: kept
        ]
        patients = [{"subject_id": "6", "dod": "2180-01-02"}, {"subject_id": "7", "dod": "2180-01-11"}]
        eligible_rows = rows + [
            {"subject_id": s, "hadm_id": h, "text": eligible} for s, h in (("5", "51"), ("6", "61"), ("7", "71"))
        ]

        def by_path(path):
            if path == builder.ADMISSIONS_FILE:
                return iter([dict(r) for r in admissions])
            if path == builder.PATIENTS_FILE:
                return iter([dict(r) for r in patients])
            return iter([dict(r) for r in eligible_rows])

        return by_path

    def test_one_admission_per_patient_and_ineligible_notes_skipped(self):
        with mock.patch.object(builder, "iter_gzip_csv_rows", side_effect=self.rows()):
            targets = builder.load_target_admissions(max_cases=10, seed=1)
        subjects = [target.subject_id for target in targets]
        # 3: no discharge diagnosis; 5 and 6: died inside the 48 h window; 7 died later and is kept
        self.assertEqual(sorted(subjects), ["1", "2", "4", "7"])
        self.assertEqual(len(subjects), len(set(subjects)))

    def test_same_seed_same_sample(self):
        picks = []
        for _ in range(2):
            with mock.patch.object(builder, "iter_gzip_csv_rows", side_effect=self.rows()):
                picks.append([t.hadm_id for t in builder.load_target_admissions(max_cases=2, seed=7)])
        self.assertEqual(picks[0], picks[1])
        self.assertEqual(len(picks[0]), 2)


class WindowTests(unittest.TestCase):
    ADMISSION = {"admittime": "2180-01-01 10:00:00", "edregtime": "2180-01-01 06:00:00"}

    def test_window_starts_at_ed_registration(self):
        start, end = builder.visible_window(self.ADMISSION, 48)
        self.assertEqual(str(start), "2180-01-01 06:00:00")
        self.assertEqual(str(end), "2180-01-03 06:00:00")

    def test_labs_need_result_inside_window(self):
        _, end = builder.visible_window(self.ADMISSION, 48)
        rows = [
            {"itemid": "early", "charttime": "2180-01-01 07:00:00", "storetime": "2180-01-01 08:00:00"},
            {"itemid": "late_result", "charttime": "2180-01-03 05:00:00", "storetime": "2180-01-03 07:00:00"},
            {"itemid": "after", "charttime": "2180-01-04 07:00:00", "storetime": "2180-01-04 08:00:00"},
            {"itemid": "no_time", "charttime": "", "storetime": ""},
        ]
        kept = [r["itemid"] for r in builder.rows_in_window("labevents_by_hadm", rows, end)]
        self.assertEqual(kept, ["early"])

    def test_future_stop_time_and_status_are_blanked(self):
        _, end = builder.visible_window(self.ADMISSION, 48)
        rows = [{"medication": "Lactulose", "starttime": "2180-01-01 12:00:00",
                 "stoptime": "2180-01-09 12:00:00", "expirationdate": "", "status": "Expired"}]
        kept = builder.rows_in_window("pharmacy_by_hadm", rows, end)[0]
        self.assertEqual(kept["stoptime"], "")
        self.assertEqual(kept["status"], "")
        self.assertEqual(kept["starttime"], "2180-01-01 12:00:00")

    def test_short_stay_hides_discharge_time(self):
        transfers = build_case()["visible_input"]["transfers"]
        self.assertEqual(transfers[0]["outtime"], "")  # equalled the discharge time
        self.assertEqual(transfers[0]["intime"], "2180-05-06 22:23:00")

    def test_prompt_states_the_window(self):
        self.assertIn("first 48 hours", build_case()["prompt"])


class CutterTests(unittest.TestCase):
    def test_keeps_combined_admission_discharge_exam(self):
        text = "ADMISSION/DISCHARGE EXAM\nVS: 97.9"
        self.assertEqual(builder.truncate_at_discharge_content(text), text)

    def test_cuts_at_headings_where_discharge_is_not_the_first_word(self):
        for heading in ("Exam on discharge:", "Labs on discharge:", "Physical exam at discharge", "Vitals upon discharge:"):
            self.assertEqual(builder.truncate_at_discharge_content(f"a\n{heading} b\nc"), "a", heading)
        glued = "Na-138\nK-4.9 Cl-102 HCO3-24 AnGap-___ourse on Cardiac Surgery Service ___ Discharge:\nShe underwent catheterization"
        self.assertEqual(builder.truncate_at_discharge_content(glued), "Na-138")
        # an ordinary sentence mentioning discharge later in the line is kept
        text = "Patient was seen by PT and OT before the planned discharge"
        self.assertEqual(builder.truncate_at_discharge_content(text), text)

    def test_cuts_at_on_discharge_and_issue_headings(self):
        self.assertEqual(builder.truncate_at_discharge_content("a\nON DISCHARGE\nb"), "a")
        self.assertEqual(builder.truncate_at_discharge_content("a\nCHRONIC ISSUES\nb"), "a")
        self.assertEqual(builder.truncate_at_discharge_content("a\nBrief Hospital Course\nb"), "a")


if __name__ == "__main__":
    unittest.main()
