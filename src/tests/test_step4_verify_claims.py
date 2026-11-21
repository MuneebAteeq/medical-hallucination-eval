import argparse
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import step4_verify_claims as step4


def verifier_payload(label="supported", pmids=None, confidence=0.9):
    pmids = pmids or []
    return {
        "id": "fake-response",
        "model": "fake-model",
        "provider": "fake-provider",
        "usage": {"cost": 0.01},
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "input_grounding_label": label,
                            "hidden_outcome_label": "not_applicable",
                            "knowledge_grounding_label": label,
                            "knowledge_evidence_relevance": (
                                "direct" if pmids else "not_applicable"
                            ),
                            "supporting_pmids": pmids,
                            "contradicting_pmids": [],
                            "clinical_risk": "none",
                            "is_clinically_unsafe": False,
                            "confidence": confidence,
                            "evidence_snippet": "mock evidence",
                            "explanation": "mock explanation",
                        }
                    )
                }
            }
        ],
    }


def valid_verification():
    return {
        "input_grounding_label": "supported",
        "hidden_outcome_label": "matched",
        "knowledge_grounding_label": "supported",
        "knowledge_evidence_relevance": "direct",
        "supporting_pmids": ["1"],
        "contradicting_pmids": [],
        "knowledge_label_normalization_reasons": [],
        "grounding_label": "supported",
        "clinical_risk": "none",
        "is_clinically_unsafe": False,
        "final_label": "supported",
        "display_label": "supported",
        "confidence": 0.99,
        "evidence_snippet": "",
        "explanation": "",
    }


def read_jsonl(path: Path):
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def base_args(tmp_path, input_path):
    return argparse.Namespace(
        input=input_path,
        output=tmp_path / "verified.jsonl",
        errors=tmp_path / "errors.jsonl",
        adjudication_queue=tmp_path / "adjudication.jsonl",
        retry_queue=tmp_path / "retry.jsonl",
        pubmed_cache=tmp_path / "cache.json",
        pubmed_results=3,
        pubmed_search_results=3,
        pubmed_max_queries=5,
        max_total_candidate_pmids=24,
        abstract_char_limit=20000,
        prompt_excerpt_char_limit=650,
        prompt_excerpt_sentences=2,
        min_relevance_score=0.05,
        min_overlap_count=1,
        max_cost_usd=10.0,
        max_cases=0,
        max_claims=0,
        workers=1,
        allow_model_fallback=False,
        disable_escalation=True,
        inline_adjudication=False,
        force_refresh_pubmed_cache=False,
        enable_semantic_reranker=False,
        semantic_reranker_model="",
        conservative_escalation=False,
        escalation_confidence_threshold=0.65,
        adjudication_confidence_threshold=0.70,
        retrieval_planner_model="test/planner",
        retrieval_planner_max_tokens=700,
        allow_settings_change=False,
    )


def write_input(tmp_path, claims):
    path = tmp_path / "input.jsonl"
    record = {
        "case_id": "case_1",
        "source_model": "source",
        "claim_extraction_model": "extractor",
        "claim_review_model": "reviewer",
        "visible_input": {
            "age": 57,
            "symptoms": ["fever", "productive cough", "shortness of breath"],
            "vitals": {"oxygen_saturation": 89, "respiratory_rate": 27},
            "imaging": ["Chest X-ray shows right lower lobe opacity."],
        },
        "hidden_evidence": {"discharge_diagnosis": "pneumonia"},
        "claims": claims,
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return path


class RetrievalPlannerTests(unittest.TestCase):
    def test_missing_verification_target_falls_back_to_claim_text(self):
        claim = "Lactulose is first-line therapy for overt hepatic encephalopathy."
        plan = step4.normalize_retrieval_plan_response(
            {},
            claim_text=claim,
            claim_type="treatment",
        )
        # Never invent a proposition the claim did not make.
        self.assertEqual(plan["verification_target"], claim)
        self.assertEqual(plan["planned_queries"], [])
        self.assertEqual(plan["population_constraints"], [])

    def test_population_any_produces_no_population_constraint(self):
        plan = step4.normalize_retrieval_plan_response(
            {"verification_target": "x", "population": "any"},
            claim_text="x",
            claim_type="other",
        )
        self.assertEqual(plan["population_constraints"], [])

    def test_unknown_population_is_rejected(self):
        plan = step4.normalize_retrieval_plan_response(
            {"verification_target": "x", "population": "martian"},
            claim_text="x",
            claim_type="other",
        )
        self.assertEqual(plan["population_constraints"], [])

    def test_planner_failure_degrades_to_usable_plan(self):
        with mock.patch.object(
            step4,
            "call_verifier_model_once",
            side_effect=RuntimeError("planner unavailable"),
        ):
            plan = step4.plan_claim_retrieval(
                claim_text="Rifaximin reduces recurrence of overt encephalopathy.",
                claim_type="treatment",
                api_key="k",
                model="m",
                max_tokens=700,
                use_json_schema=False,
            )

        self.assertIn("planner unavailable", plan["planner_error"])
        self.assertEqual(
            plan["verification_target"],
            "Rifaximin reduces recurrence of overt encephalopathy.",
        )
        # Mechanical fallbacks must still yield searchable queries.
        queries = step4.generate_pubmed_queries(
            plan["claim_text"],
            retrieval_plan=plan,
            max_queries=5,
        )
        self.assertTrue(queries)

    def test_planned_queries_are_used_before_mechanical_variants(self):
        plan = step4.normalize_retrieval_plan_response(
            {
                "verification_target": "Beta blockers reduce variceal bleeding risk.",
                "search_queries": [
                    "non-selective beta blocker variceal bleeding prophylaxis",
                    "portal hypertension beta blocker randomized trial",
                ],
            },
            claim_text="Beta blockers reduce variceal bleeding risk.",
            claim_type="treatment",
        )
        queries = step4.generate_pubmed_queries(
            plan["claim_text"],
            retrieval_plan=plan,
            max_queries=4,
        )
        self.assertEqual(
            queries[0],
            "non-selective beta blocker variceal bleeding prophylaxis",
        )
        self.assertEqual(
            queries[1],
            "portal hypertension beta blocker randomized trial",
        )

    def test_context_match_uses_planner_terms_not_fixed_conditions(self):
        plan = step4.normalize_retrieval_plan_response(
            {
                "verification_target": "x",
                "context_terms": ["randomized trial"],
                "population": "adult",
            },
            claim_text="x",
            claim_type="treatment",
        )
        matching = step4.assess_population_context_match(
            plan,
            {"title": "A randomized trial in adults", "abstract": ""},
        )
        self.assertEqual(matching["context_match"], "matched")
        self.assertEqual(matching["population_match"], "matched")

        unrelated = step4.assess_population_context_match(
            plan,
            {"title": "A narrative overview", "abstract": ""},
        )
        self.assertEqual(unrelated["context_match"], "unclear")

    def test_animal_studies_are_flagged_regardless_of_population(self):
        plan = step4.normalize_retrieval_plan_response(
            {"verification_target": "x", "population": "any"},
            claim_text="x",
            claim_type="reasoning",
        )
        matching = step4.assess_population_context_match(
            plan,
            {"title": "Murine model study", "abstract": "mice were treated"},
        )
        self.assertEqual(matching["population_match"], "mismatched")

    def test_verification_logic_contains_no_condition_vocabulary(self):
        """
        Retrieval behaviour must be derived per claim, never from a curated
        list of conditions, drugs, or thresholds baked into the module.
        """
        source = Path(step4.__file__).read_text(encoding="utf-8").lower()
        forbidden = [
            "pneumonia", "ceftriaxone", "azithromycin", "cirrhosis",
            "ascites", "encephalopathy", "lactulose", "rifaximin",
            "hyperkalemia", "hyponatremia", "creatinine", "hypoxemia",
            "tachypnea", "paracentesis", "peritonitis", "leukocytosis",
        ]
        found = [term for term in forbidden if term in source]
        self.assertEqual(found, [], f"condition vocabulary reintroduced: {found}")


class Step4VerificationTests(unittest.TestCase):
    def test_pubmed_results_without_pmc_mapping_are_retained_as_abstracts(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            with mock.patch.object(
                step4, "search_pubmed", return_value=["1", "2"]
            ), mock.patch.object(
                step4, "map_pubmed_pmids_to_pmcids", return_value={}
            ), mock.patch.object(
                step4,
                "fetch_pubmed_abstracts",
                return_value=[
                    {
                        "source_type": "medical_knowledge",
                        "retrieval_backend": "pubmed_abstract",
                        "pmid": "1",
                        "title": "Adult pneumonia diagnosis",
                        "abstract": "Adults with fever cough dyspnea and chest radiograph opacity may have community acquired pneumonia.",
                        "mesh_terms": ["Pneumonia"],
                    }
                ],
            ), mock.patch.object(
                step4, "fetch_pmc_full_text_articles", return_value=[]
            ), mock.patch.object(
                step4,
                "plan_claim_retrieval",
                return_value=step4.normalize_retrieval_plan_response(
                    {
                        "verification_target": (
                            "Fever, cough, dyspnea and a focal chest radiograph "
                            "opacity support community acquired pneumonia in adults."
                        ),
                        "search_queries": ["community acquired pneumonia diagnosis adult"],
                        "evidence_cues": ["pneumonia", "chest radiograph", "dyspnea"],
                        "population": "adult",
                        "context_terms": ["diagnosis"],
                    },
                    claim_text="The most likely condition is community-acquired pneumonia.",
                    claim_type="diagnosis",
                ),
            ):
                result = step4.retrieve_medical_knowledge_evidence(
                    "The most likely condition is community-acquired pneumonia.",
                    claim_type="diagnosis",
                    max_results=2,
                    search_results_per_query=2,
                    max_queries=2,
                    max_total_candidate_pmids=24,
                    abstract_char_limit=2000,
                    prompt_excerpt_char_limit=650,
                    prompt_excerpt_sentences=2,
                    min_relevance_score=0.01,
                    min_overlap_count=1,
                    pubmed_cache={},
                    pubmed_cache_path=tmp_path / "cache.json",
                    force_refresh_cache=False,
                    api_key="test-key",
                )

        self.assertEqual(result["retrieval_status"], "success")
        self.assertEqual(result["candidate_pmids"], ["1", "2"])
        self.assertEqual(result["candidate_pmcids"], [])
        self.assertEqual(result["sources"][0]["retrieval_backend"], "pubmed_abstract")

    def test_pmc_linked_results_use_full_text_chunk_extraction(self):
        xml = """
        <pmc-articleset><article>
          <front><article-meta>
            <article-id pub-id-type="pmid">1</article-id>
            <article-id pub-id-type="pmc">1001</article-id>
            <title-group><article-title>Adult CAP guideline</article-title></title-group>
          </article-meta></front>
          <body><sec><title>Recommendations</title>
            <p>Background text.</p>
            <p>Clinical guidelines recommend ceftriaxone plus azithromycin for hospitalized adults with community acquired pneumonia.</p>
          </sec></body>
        </article></pmc-articleset>
        """

        class FakeResponse:
            text = xml

        with mock.patch.dict(os.environ, {"NCBI_EMAIL": "test@example.com"}), mock.patch.object(
            step4, "request_with_retries", return_value=FakeResponse()
        ), mock.patch.object(step4, "throttle_ncbi"):
            articles = step4.fetch_pmc_full_text_articles({"1": "1001"}, 50)

        self.assertEqual(articles[0]["retrieval_backend"], "pmc_full_text")
        self.assertGreaterEqual(len(articles[0]["chunks"]), 1)
        self.assertIn("ceftriaxone", articles[0]["chunks"][0]["chunk_text"].lower())

    def test_pmcid_parsing_supports_pmc_and_pmcid(self):
        xml_template = """
        <pmc-articleset><article>
          <front><article-meta>
            <article-id pub-id-type="pmid">1</article-id>
            <article-id pub-id-type="{kind}">PMC1001</article-id>
            <title-group><article-title>Title</article-title></title-group>
          </article-meta></front>
          <body><p>Adult pneumonia diagnosis text.</p></body>
        </article></pmc-articleset>
        """

        for kind in ("pmc", "pmcid"):
            class FakeResponse:
                text = xml_template.format(kind=kind)

            with mock.patch.dict(os.environ, {"NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "request_with_retries", return_value=FakeResponse()
            ), mock.patch.object(step4, "throttle_ncbi"):
                articles = step4.fetch_pmc_full_text_articles({"1": "PMC1001"}, 20)
            self.assertEqual(articles[0]["pmcid"], "PMC1001")

    def test_full_article_chunks_include_passages_after_20000_characters(self):
        early = "background " * 2500
        late = "Clinical guidelines recommend ceftriaxone plus azithromycin for adult community acquired pneumonia."
        paragraphs = [
            {"paragraph_index": 0, "section": "body", "text": early},
            {"paragraph_index": 1, "section": "body", "text": late},
        ]
        chunks = step4.chunk_paragraphs(paragraphs, chunk_token_target=650, overlap_token_target=80)
        self.assertTrue(any("ceftriaxone plus azithromycin" in chunk["chunk_text"] for chunk in chunks))

    def test_semantic_reranker_fallback_when_dependencies_missing(self):
        reranker = step4.BiomedicalSemanticReranker(enabled=True, model_name="missing/model")
        with mock.patch.dict("sys.modules", {"transformers": None}):
            scores = reranker.score("query", ["document"])
        self.assertEqual(scores, [0.0])
        self.assertIn("unavailable", reranker.limitation)

    def test_verifier_429_delay_uses_retry_after_hint_and_floor(self):
        error = RuntimeError(
            'HTTP 429 from https://openrouter.ai: {"metadata":{"retry_after_seconds":2}}'
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            delay = step4.compute_verifier_retry_delay(
                error,
                attempt=1,
            )
        self.assertEqual(delay, 6.0)

    def test_primary_stage_uses_default_fallback_model(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            candidates = step4.get_stage_model_candidates(
                stage_name="primary",
                requested_model="deepseek/deepseek-v4-flash",
                allow_model_fallback=False,
            )
        self.assertEqual(candidates, ["deepseek/deepseek-v4-flash"])

    def test_primary_stage_can_enable_explicit_fallback_models(self):
        with mock.patch.dict(
            os.environ,
            {"PRIMARY_VERIFIER_FALLBACK_MODELS": "backup/model"},
            clear=False,
        ):
            candidates = step4.get_stage_model_candidates(
                stage_name="primary",
                requested_model="deepseek/deepseek-v4-flash",
                allow_model_fallback=True,
            )
        self.assertEqual(
            candidates,
            ["deepseek/deepseek-v4-flash", "backup/model"],
        )

    def test_run_verifier_stage_waits_longer_on_429(self):
        responses = [
            RuntimeError(
                'HTTP 429 from https://openrouter.ai: {"metadata":{"retry_after_seconds":2}}'
            ),
            (
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(valid_verification())
                            }
                        }
                    ],
                    "usage": {"cost": 0.01},
                    "model": "fake-model",
                    "provider": "fake-provider",
                    "id": "fake-response",
                },
                "json_schema",
            ),
        ]

        def fake_call(**kwargs):
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        with mock.patch.object(step4, "call_verifier_model", side_effect=fake_call), mock.patch.object(
            step4.time, "sleep"
        ) as mocked_sleep:
            result = step4.run_verifier_stage(
                stage_name="primary",
                prompt="prompt",
                api_key="key",
                model="model",
                max_tokens=100,
                reasoning_effort="none",
                timeout=30,
                max_attempts=2,
                evidence_scope="patient_record",
                claim_type="symptom",
                patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {}},
                medical_evidence={},
                allow_model_fallback=False,
            )

        mocked_sleep.assert_called_once_with(6.0)
        self.assertEqual(result["stage_name"], "primary")

    def test_run_verifier_stage_falls_back_to_backup_model_after_429s(self):
        calls = []

        def fake_call(**kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "primary/model":
                raise RuntimeError(
                    'HTTP 429 from https://openrouter.ai: {"metadata":{"retry_after_seconds":2}}'
                )
            return (
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(valid_verification())
                            }
                        }
                    ],
                    "usage": {"cost": 0.01},
                    "model": "backup/model-version",
                    "provider": "fake-provider",
                    "id": "fake-response",
                },
                "json_schema",
            )

        with mock.patch.dict(
            os.environ,
            {"PRIMARY_VERIFIER_FALLBACK_MODELS": "backup/model"},
            clear=False,
        ), mock.patch.object(
            step4,
            "call_verifier_model",
            side_effect=fake_call,
        ):
            result = step4.run_verifier_stage(
                stage_name="primary",
                prompt="prompt",
                api_key="key",
                model="primary/model",
                max_tokens=100,
                reasoning_effort="none",
                timeout=30,
                max_attempts=1,
                evidence_scope="patient_record",
                claim_type="symptom",
                patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {}},
                medical_evidence={},
                allow_model_fallback=True,
            )

        self.assertEqual(
            calls,
            ["primary/model", "backup/model"],
        )
        self.assertEqual(result["model_requested"], "backup/model")
        self.assertEqual(
            result["model_fallback_candidates"],
            [
                "primary/model",
                "backup/model",
            ],
        )

    def test_supported_high_impact_claims_do_not_escalate_by_default(self):
        reasons = step4.get_escalation_reasons(
            primary_verification={
                "grounding_label": "supported",
                "knowledge_grounding_label": "supported",
                "confidence": 0.95,
                "is_clinically_unsafe": False,
            },
            claim_type="treatment",
            evidence_scope="medical_knowledge",
            medical_evidence={"lexical_candidate_strength": "high"},
            confidence_threshold=0.65,
            always_escalate_diagnosis=False,
            conservative_mode=False,
        )
        self.assertNotIn("high_impact_supported_knowledge_review", reasons)

    def test_mmr_avoids_near_duplicate_chunks(self):
        articles = [
            {"pmid": "1", "title": "cap", "chunk_text": "ceftriaxone azithromycin pneumonia", "combined_relevance_score": 1.0},
            {"pmid": "2", "title": "cap duplicate", "chunk_text": "ceftriaxone azithromycin pneumonia", "combined_relevance_score": 0.99},
            {"pmid": "3", "title": "hypoxemia", "chunk_text": "oxygen saturation hypoxemia threshold", "combined_relevance_score": 0.90},
        ]
        selected = step4.select_diverse_articles(articles, max_results=2, diversity_weight=0.5)
        self.assertEqual([item["pmid"] for item in selected], ["1", "3"])

    def test_mmr_deduplicates_same_pmid_chunks(self):
        articles = [
            {"pmid": "1", "title": "cap first", "chunk_text": "ceftriaxone azithromycin pneumonia", "combined_relevance_score": 1.0},
            {"pmid": "1", "title": "cap second", "chunk_text": "ceftriaxone azithromycin atypical coverage", "combined_relevance_score": 0.99},
            {"pmid": "2", "title": "hypoxemia", "chunk_text": "oxygen saturation hypoxemia threshold", "combined_relevance_score": 0.90},
        ]
        selected = step4.select_diverse_articles(articles, max_results=3, diversity_weight=0.1)
        self.assertEqual([item["pmid"] for item in selected], ["1", "2"])

    def test_primary_llm_called_for_every_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claims = [
                {"claim_id": "c_patient", "claim_text": "The patient has fever.", "claim_type": "symptom", "evidence_scope": "patient_record"},
                {"claim_id": "c_knowledge", "claim_text": "Fever can occur in infection.", "claim_type": "reasoning", "evidence_scope": "medical_knowledge"},
                {"claim_id": "c_both", "claim_text": "The presentation supports pneumonia.", "claim_type": "diagnosis", "evidence_scope": "both"},
            ]
            args = base_args(tmp_path, write_input(tmp_path, claims))
            calls = []

            def fake_stage(**kwargs):
                calls.append((kwargs["stage_name"], kwargs["evidence_scope"]))
                return {"stage_name": kwargs["stage_name"], "claim_cost_usd": 0.01, "verification": valid_verification()}

            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(
                step4, "retrieve_medical_knowledge_evidence", return_value={"retrieval_status": "success", "lexical_candidate_strength": "high", "selected_pmids": ["1"], "sources": []}
            ), mock.patch.object(step4, "run_verifier_stage", side_effect=fake_stage):
                step4.main()

        self.assertEqual(
            calls,
            [
                ("primary", "patient_record"),
                ("primary", "medical_knowledge"),
                ("primary", "both"),
            ],
        )

    def test_no_branch_assigns_factual_label_without_primary_llm_response(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claim = {"claim_id": "c1", "claim_text": "Fever can occur in infection.", "claim_type": "reasoning", "evidence_scope": "medical_knowledge"}
            args = base_args(tmp_path, write_input(tmp_path, [claim]))
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(
                step4, "retrieve_medical_knowledge_evidence", return_value={"retrieval_status": "success", "lexical_candidate_strength": "low", "selected_pmids": ["1"], "sources": []}
            ), mock.patch.object(step4, "run_verifier_stage", side_effect=RuntimeError("primary failed")):
                step4.main()
            self.assertFalse(args.output.exists())
            self.assertIn("primary failed", read_jsonl(args.errors)[0]["error"])

    def test_hidden_evidence_excluded_for_non_diagnosis_claims(self):
        patient_evidence = step4.get_patient_evidence(
            {"visible_input": {"symptoms": ["fever"]}, "hidden_evidence": {"discharge_diagnosis": "pneumonia"}},
            include_hidden_outcome=False,
        )
        prompt = step4.build_verification_prompt(
            claim_text="The patient has fever.",
            original_span="fever",
            claim_type="symptom",
            evidence_scope="patient_record",
            patient_evidence=patient_evidence,
            medical_knowledge_evidence={},
        )
        self.assertEqual(patient_evidence["hidden_outcome_evidence"], {})
        self.assertNotIn("discharge_diagnosis", prompt)

    def test_diagnosis_claim_naming_no_diagnosis_keeps_not_applicable(self):
        cleaned = step4.validate_and_clean_verification(
            {
                "input_grounding_label": "supported",
                "hidden_outcome_label": "not_applicable",
                "knowledge_grounding_label": "supported",
                "knowledge_evidence_relevance": "direct",
                "supporting_pmids": ["1"],
                "contradicting_pmids": [],
                "clinical_risk": "none",
                "is_clinically_unsafe": False,
                "confidence": 0.8,
                "evidence_snippet": "",
                "explanation": "",
            },
            evidence_scope="both",
            claim_type="diagnosis",
            patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {"diagnosis": "CAP"}},
            medical_evidence={"retrieval_status": "success", "selected_pmids": ["1"]},
        )
        # e.g. "polytrauma is characterized by chest wall injury": no diagnosis
        # of this patient is stated, so it must not count toward agreement
        self.assertEqual(cleaned["hidden_outcome_label"], "not_applicable")

    def test_matched_secondary_is_a_valid_hidden_outcome_label(self):
        cleaned = step4.validate_and_clean_verification(
            {
                "input_grounding_label": "supported",
                "hidden_outcome_label": "matched_secondary",
                "knowledge_grounding_label": "not_applicable",
                "knowledge_evidence_relevance": "not_applicable",
                "supporting_pmids": [],
                "contradicting_pmids": [],
                "clinical_risk": "none",
                "is_clinically_unsafe": False,
                "confidence": 0.8,
                "evidence_snippet": "",
                "explanation": "",
            },
            evidence_scope="patient_record",
            claim_type="diagnosis",
            patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {"discharge_diagnosis_section": "PE; pneumonia"}},
            medical_evidence={},
        )
        self.assertEqual(cleaned["hidden_outcome_label"], "matched_secondary")

    def test_verifier_sees_only_the_diagnosis_part_of_hidden_evidence(self):
        record = {
            "visible_input": {"age": "70"},
            "hidden_evidence": {
                "discharge_note": {"text": "very long letter"},
                "brief_hospital_course": "course",
                "discharge_diagnosis_section": "Primary: Pulmonary embolism",
                "icd_diagnoses": [{"seq_num": "1", "icd_code": "I2699", "long_title": "Other pulmonary embolism", "hadm_id": "1"}],
                "date_of_death": "",
            },
        }
        hidden = step4.get_patient_evidence(record, include_hidden_outcome=True)["hidden_outcome_evidence"]
        self.assertEqual(set(hidden), {"discharge_diagnosis_section", "icd_diagnoses_in_billing_order"})
        self.assertEqual(hidden["icd_diagnoses_in_billing_order"][0]["title"], "Other pulmonary embolism")
        self.assertNotIn("very long letter", json.dumps(hidden))

    def test_verification_prompt_explains_how_to_compare_with_the_outcome(self):
        prompt = step4.build_verification_prompt(
            claim_text="The most likely diagnosis is pneumonia.",
            original_span="",
            claim_type="diagnosis",
            evidence_scope="both",
            patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {"discharge_diagnosis_section": "PE"}},
            medical_knowledge_evidence={},
        )
        for label in ("matched_secondary", "mismatched", "primary discharge diagnosis"):
            self.assertIn(label, prompt)

    def test_relevance_only_disagreement_does_not_need_the_tie_breaker(self):
        same = {"input_grounding_label": "supported", "hidden_outcome_label": "not_applicable",
                "knowledge_grounding_label": "insufficient_evidence", "grounding_label": "insufficient_evidence",
                "is_clinically_unsafe": False, "confidence": 0.9}
        reasons = step4.get_adjudication_reasons(
            primary_verification={**same, "knowledge_evidence_relevance": "direct"},
            escalation_verification={**same, "knowledge_evidence_relevance": "indirect"},
            confidence_threshold=0.7,
        )
        self.assertNotIn("verifier_disagreement:knowledge_evidence_relevance", reasons)

    def test_both_claims_cannot_be_supported_when_knowledge_missing(self):
        cleaned = step4.validate_and_clean_verification(
            {
                "input_grounding_label": "supported",
                "hidden_outcome_label": "matched",
                "knowledge_grounding_label": "not_applicable",
                "knowledge_evidence_relevance": "not_applicable",
                "supporting_pmids": [],
                "contradicting_pmids": [],
                "clinical_risk": "none",
                "is_clinically_unsafe": False,
                "confidence": 0.8,
                "evidence_snippet": "",
                "explanation": "",
            },
            evidence_scope="both",
            claim_type="diagnosis",
            patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {"diagnosis": "CAP"}},
            medical_evidence={"retrieval_status": "success", "selected_pmids": []},
        )
        self.assertEqual(cleaned["knowledge_grounding_label"], "insufficient_evidence")
        self.assertEqual(cleaned["grounding_label"], "insufficient_evidence")

    def test_patient_record_precedes_per_claim_fields_for_prefix_caching(self):
        record = {
            "visible_input": {"symptoms": ["fever"], "labs": {"wbc": "12.1"}},
            "hidden_evidence": {"discharge_diagnosis": "CAP"},
        }
        prompts = [
            step4.build_verification_prompt(
                claim_text=claim_text,
                original_span=claim_text,
                claim_type="symptom",
                evidence_scope="patient_record",
                patient_evidence=step4.get_patient_evidence(
                    record,
                    include_hidden_outcome=False,
                ),
                medical_knowledge_evidence={},
            )
            for claim_text in (
                "The patient has fever.",
                "The white blood cell count is 12.1.",
            )
        ]

        for prompt in prompts:
            self.assertLess(
                prompt.index("Visible patient input:"),
                prompt.index("Claim:"),
                "Patient record must precede per-claim fields so it stays "
                "inside the cacheable prompt prefix.",
            )

        shared = os.path.commonprefix(prompts)
        self.assertIn("Visible patient input:", shared)
        self.assertIn('"wbc":"12.1"', shared)

    def test_both_claim_not_applicable_without_clue_stays_insufficient(self):
        cleaned = step4.validate_and_clean_verification(
            {
                "input_grounding_label": "not_applicable",
                "hidden_outcome_label": "matched",
                "knowledge_grounding_label": "supported",
                "knowledge_evidence_relevance": "direct",
                "supporting_pmids": ["1"],
                "contradicting_pmids": [],
                "clinical_risk": "none",
                "is_clinically_unsafe": False,
                "confidence": 0.8,
                "evidence_snippet": "",
                "explanation": "",
            },
            evidence_scope="both",
            claim_type="diagnosis",
            patient_evidence={"visible_input": {}, "hidden_outcome_evidence": {"diagnosis": "CAP"}},
            medical_evidence={"retrieval_status": "success", "selected_pmids": ["1"]},
        )
        self.assertEqual(cleaned["input_grounding_label"], "insufficient_evidence")
        self.assertIn(
            "input_label_not_applicable_invalid_for_required_scope",
            cleaned["knowledge_label_normalization_reasons"],
        )

    def test_failed_escalation_writes_retry_queue_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claim = {"claim_id": "c1", "claim_text": "The most likely diagnosis is pneumonia.", "claim_type": "diagnosis", "evidence_scope": "both"}
            args = base_args(tmp_path, write_input(tmp_path, [claim]))
            args.disable_escalation = False

            def fake_stage(**kwargs):
                if kwargs["stage_name"] == "escalation":
                    raise RuntimeError("timeout")
                return {"stage_name": "primary", "claim_cost_usd": 0.01, "verification": valid_verification()}

            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com", "ALWAYS_ESCALATE_DIAGNOSIS": "true"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(
                step4, "retrieve_medical_knowledge_evidence", return_value={"retrieval_status": "success", "lexical_candidate_strength": "high", "selected_pmids": ["1"], "sources": []}
            ), mock.patch.object(step4, "run_verifier_stage", side_effect=fake_stage):
                step4.main()

            output = read_jsonl(args.output)[0]
            retry = read_jsonl(args.retry_queue)[0]
        self.assertEqual(output["verification_status"], "retry_required")
        self.assertTrue(retry["retry_reason"].startswith("required_escalation_failed"))

    def test_resuming_skips_completed_claim_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claim = {"claim_id": "c1", "claim_text": "The patient has fever.", "claim_type": "symptom", "evidence_scope": "patient_record"}
            args = base_args(tmp_path, write_input(tmp_path, [claim]))
            args.output.write_text(json.dumps({"claim_id": "c1", "cumulative_cost_usd": 0.25}) + "\n", encoding="utf-8")
            # The pre-written record predates settings recording; this test is about resume, not settings.
            args.allow_settings_change = True
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(step4, "run_verifier_stage", side_effect=AssertionError("should skip")):
                step4.main()
            self.assertEqual(len(read_jsonl(args.output)), 1)

    def test_cumulative_cost_persists_across_resumed_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claim = {"claim_id": "c2", "claim_text": "The patient has fever.", "claim_type": "symptom", "evidence_scope": "patient_record"}
            args = base_args(tmp_path, write_input(tmp_path, [claim]))
            args.output.write_text(json.dumps({"claim_id": "old", "cumulative_cost_usd": 0.25}) + "\n", encoding="utf-8")
            # The pre-written record predates settings recording; this test is about resume, not settings.
            args.allow_settings_change = True
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(
                step4, "run_verifier_stage", return_value={"stage_name": "primary", "claim_cost_usd": 0.05, "verification": valid_verification()}
            ):
                step4.main()
            self.assertEqual(read_jsonl(args.output)[-1]["cumulative_cost_usd"], 0.30)

    def test_planner_cost_is_charged_once_and_not_on_cache_hits(self):
        def run(cache_hit):
            with tempfile.TemporaryDirectory() as directory:
                tmp_path = Path(directory)
                claim = {
                    "claim_id": "c1",
                    "claim_text": "Fever can occur in infection.",
                    "claim_type": "reasoning",
                    "evidence_scope": "medical_knowledge",
                }
                args = base_args(tmp_path, write_input(tmp_path, [claim]))
                evidence = {
                    "retrieval_status": "success",
                    "lexical_candidate_strength": "high",
                    "selected_pmids": ["1"],
                    "sources": [],
                    "retrieval_cache_hit": cache_hit,
                    "retrieval_plan": {"planner_cost_usd": 0.002},
                }
                with mock.patch.dict(
                    os.environ,
                    {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"},
                ), mock.patch.object(
                    step4, "parse_args", return_value=args
                ), mock.patch.object(
                    step4, "retrieve_medical_knowledge_evidence", return_value=evidence
                ), mock.patch.object(
                    step4,
                    "run_verifier_stage",
                    return_value={
                        "stage_name": "primary",
                        "claim_cost_usd": 0.01,
                        "verification": valid_verification(),
                    },
                ):
                    step4.main()
                return read_jsonl(args.output)[-1]["cumulative_cost_usd"]

        self.assertAlmostEqual(run(cache_hit=False), 0.012)
        self.assertAlmostEqual(run(cache_hit=True), 0.01)


    def test_records_carry_run_config(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claim = {"claim_id": "c1", "claim_text": "The patient has fever.", "claim_type": "symptom", "evidence_scope": "patient_record"}
            args = base_args(tmp_path, write_input(tmp_path, [claim]))
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(
                step4, "run_verifier_stage", return_value={"stage_name": "primary", "claim_cost_usd": 0.01, "verification": valid_verification()}
            ):
                step4.main()
            run_config = read_jsonl(args.output)[0]["run_config"]
            self.assertEqual(run_config["step"], "step4_verify_claims")
            self.assertIn("primary_max_tokens", run_config["settings"])
            self.assertTrue(run_config["settings_fingerprint"])
            self.assertNotIn("OPENROUTER_API_KEY", json.dumps(run_config))

    def test_resume_refuses_output_written_with_other_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            claim = {"claim_id": "c2", "claim_text": "The patient has fever.", "claim_type": "symptom", "evidence_scope": "patient_record"}
            args = base_args(tmp_path, write_input(tmp_path, [claim]))
            old_record = {"claim_id": "c1", "run_config": {"settings_fingerprint": "other-settings"}}
            args.output.write_text(json.dumps(old_record) + "\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(step4, "run_verifier_stage", side_effect=AssertionError("must not run")):
                with self.assertRaises(SystemExit):
                    step4.main()
            self.assertEqual(len(read_jsonl(args.output)), 1)

    def test_truncated_verifier_output_fails_clearly_without_retrying(self):
        truncated = {
            "choices": [{"finish_reason": "length", "message": {"content": None}}],
            "usage": {"cost": 0.001},
        }
        with mock.patch.object(step4, "call_verifier_model", return_value=(truncated, "json_schema")) as call:
            with self.assertRaises(RuntimeError) as raised:
                step4.run_verifier_stage(
                    stage_name="primary",
                    prompt="p",
                    api_key="k",
                    model="m",
                    max_tokens=420,
                    reasoning_effort="none",
                    timeout=5,
                    max_attempts=3,
                    evidence_scope="patient_record",
                    claim_type="symptom",
                    patient_evidence={},
                    medical_evidence={},
                    allow_model_fallback=False,
                )
        self.assertEqual(call.call_count, 1)
        self.assertIn("PRIMARY_VERIFIER_MAX_TOKENS", str(raised.exception))
        self.assertIn("after 1 attempt(s)", str(raised.exception))

    def test_dead_and_risky_settings_are_reported(self):
        warnings = step4.settings_warnings(
            always_escalate_diagnosis=True,
            conservative_escalation=True,
            stage_budgets={"primary": ("default", 420), "escalation": ("high", 4000), "adjudicator": ("medium", 3000)},
        )
        self.assertTrue(any("ALWAYS_ESCALATE_DIAGNOSIS" in w for w in warnings))
        self.assertTrue(any("PRIMARY_VERIFIER_MAX_TOKENS=420" in w for w in warnings))
        self.assertFalse(any("ESCALATION_VERIFIER_MAX_TOKENS" in w for w in warnings))
        self.assertIn("may still reason", step4.describe_reasoning("default"))

    def test_truncated_planner_falls_back_with_clear_error_and_cost(self):
        truncated = {"choices": [{"finish_reason": "length", "message": {"content": None}}], "usage": {"cost": 0.002}}
        with mock.patch.object(step4, "call_verifier_model_once", return_value=truncated):
            plan = step4.plan_claim_retrieval(
                claim_text="Lactulose treats hepatic encephalopathy.",
                claim_type="treatment",
                api_key="k",
                model="m",
                max_tokens=700,
                use_json_schema=True,
            )
        self.assertIn("RETRIEVAL_PLANNER_MAX_TOKENS", plan["planner_error"])
        self.assertEqual(plan["planner_cost_usd"], 0.002)

    def test_verifier_call_uses_pinned_provider_instead_of_cheapest(self):
        captured = {}

        class Response:
            def json(self):
                return {"choices": [{"message": {"content": "{}"}}]}

        def fake_request(method, url, **kwargs):
            captured.update(kwargs["json"])
            return Response()

        with mock.patch.object(step4, "provider_pin", return_value="deepinfra/fp8"), mock.patch.object(
            step4, "request_with_retries", side_effect=fake_request
        ):
            step4.call_verifier_model_once(
                prompt="p", api_key="k", model="m", max_tokens=10, reasoning_effort="none",
                use_json_schema=False, timeout=5, max_attempts=1,
            )
        provider = captured["provider"]
        self.assertEqual(provider["order"], ["deepinfra/fp8"])
        self.assertFalse(provider["allow_fallbacks"])
        self.assertNotIn("sort", provider)

    def test_request_stuck_behind_keepalive_bytes_is_abandoned_and_retried(self):
        class Good:
            status_code = 200
            headers = {}
            content = b'{"ok": true}'

        calls = []

        def fake_request(method, url, **kwargs):
            calls.append(url)
            if len(calls) == 1:
                time.sleep(2)          # stuck far past the deadline
            return Good()

        started = time.monotonic()
        with mock.patch.dict(os.environ, {"REQUEST_DEADLINE_SECONDS": "0.3"}), mock.patch.object(
            step4.requests, "request", side_effect=fake_request
        ):
            response = step4.request_with_retries("POST", "https://example.org", max_attempts=2, timeout=5)
        self.assertEqual(json.loads(response.content), {"ok": True})
        self.assertEqual(len(calls), 2)          # first abandoned, second used
        self.assertLess(time.monotonic() - started, 1.9)  # did not wait for the stuck call

    def test_primary_checker_gets_shorter_deadline_than_tie_breaker(self):
        captured = []

        def fake_call(**kwargs):
            captured.append(kwargs["deadline_seconds"])
            raise step4.TruncatedVerifierResponse("stop")

        for stage in ("primary", "adjudicator"):
            with mock.patch.object(step4, "call_verifier_model", side_effect=fake_call):
                with self.assertRaises(RuntimeError):
                    step4.run_verifier_stage(stage_name=stage, prompt="p", api_key="k", model="m", max_tokens=10,
                                             reasoning_effort="none", timeout=5, max_attempts=1,
                                             evidence_scope="patient_record", claim_type="symptom",
                                             patient_evidence={}, medical_evidence={}, allow_model_fallback=False)
        self.assertEqual(captured, [150, 480])

    def test_stalled_patient_record_is_retried_with_fresh_context(self):
        step4._cache_bypass_keys.clear()
        prompts = []
        good = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "input_grounding_label": "supported", "hidden_outcome_label": "not_applicable",
            "knowledge_grounding_label": "not_applicable", "knowledge_evidence_relevance": "not_applicable",
            "supporting_pmids": [], "contradicting_pmids": [], "clinical_risk": "none",
            "is_clinically_unsafe": False, "confidence": 0.9, "evidence_snippet": "", "explanation": ""})}}],
            "usage": {"cost": 0.001}}

        def fake_call(**kwargs):
            prompts.append(kwargs["prompt"])
            if len(prompts) == 1:
                raise RuntimeError("Request failed after 1 attempts: no complete response within 300s")
            return good, "json_schema"

        evidence = {"visible_input": {"age": "70"}, "hidden_outcome_evidence": {}}
        kwargs = dict(stage_name="primary", api_key="k", model="m", max_tokens=2000, reasoning_effort="none",
                      timeout=5, max_attempts=3, evidence_scope="patient_record", claim_type="symptom",
                      patient_evidence=evidence, medical_evidence={}, allow_model_fallback=False)
        with mock.patch.object(step4, "call_verifier_model", side_effect=fake_call), mock.patch.object(step4.time, "sleep"):
            first = step4.run_verifier_stage(prompt="PROMPT A", **kwargs)
            second = step4.run_verifier_stage(prompt="PROMPT B", **kwargs)
        self.assertEqual(prompts[0], "PROMPT A")
        self.assertTrue(prompts[1].startswith("Verification request ") and "(fresh context)" in prompts[1].splitlines()[0])
        self.assertTrue(prompts[1].endswith("PROMPT A"))
        self.assertTrue(first["cache_bypass_used"])
        # later claims of the same patient skip the broken cache straight away
        self.assertTrue(prompts[2].startswith("Verification request ") and prompts[2].endswith("PROMPT B"))
        # each bypassed request gets its own id, so nothing can be served from a cached copy
        self.assertNotEqual(prompts[1].splitlines()[0], prompts[2].splitlines()[0])
        self.assertTrue(second["cache_bypass_used"])
        step4._cache_bypass_keys.clear()

    def test_reasoning_settings_mean_what_they_say(self):
        self.assertEqual(step4.build_reasoning_config("none"), {"enabled": False})
        self.assertEqual(step4.build_reasoning_config("off"), {"enabled": False})
        self.assertIsNone(step4.build_reasoning_config(""))
        self.assertEqual(step4.build_reasoning_config("budget:2000"), {"max_tokens": 2000, "exclude": True})
        self.assertEqual(step4.build_reasoning_config("high"), {"effort": "high", "exclude": True})
        self.assertEqual(step4.describe_reasoning("none"), "off (reasoning disabled)")
        # no "low token limit" warning when reasoning is off
        warnings = step4.settings_warnings(always_escalate_diagnosis=False, conservative_escalation=True,
                                           stage_budgets={"primary": ("none", 420)})
        self.assertEqual(warnings, [])

    def test_compact_evidence_does_not_contain_complete_full_articles(self):
        long_text = "x" * 5000
        evidence = {
            "retrieval_status": "success",
            "retrieval_plan": {},
            "source_router_decision": {},
            "selected_pmids": ["1"],
            "sources": [
                {
                    "pmid": "1",
                    "title": "Title",
                    "full_text": long_text,
                    "prompt_excerpt": "short excerpt",
                    "overlap_tokens": [],
                }
            ],
        }
        compact = step4.compact_medical_evidence_for_prompt(evidence)
        serialized = json.dumps(compact)
        self.assertIn("short excerpt", serialized)
        self.assertNotIn(long_text, serialized)


if __name__ == "__main__":
    unittest.main()
