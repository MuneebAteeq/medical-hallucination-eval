import argparse
import json
import os
import tempfile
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

    def test_treatment_queries_prioritize_regimen_and_guideline_terms(self):
        plan = step4.build_retrieval_plan(
            "Ceftriaxone and azithromycin are the standard empiric antibiotic regimen for treating community-acquired pneumonia.",
            "treatment",
        )
        queries = plan["query_variants"][:4]
        joined = " ".join(queries).lower()
        self.assertIn("ceftriaxone", joined)
        self.assertIn("azithromycin", joined)
        self.assertIn("guideline", joined)
        self.assertLess(joined.find("guideline"), joined.find("diagnosis") if "diagnosis" in joined else 9999)

    def test_ascites_treatment_queries_do_not_leak_cap_terms(self):
        plan = step4.build_retrieval_plan(
            "Diuretics are the standard of care for managing ascites in cirrhosis.",
            "guideline",
        )
        joined = " ".join(plan["query_variants"][:4]).lower()
        self.assertIn("ascites", joined)
        self.assertIn("cirrhosis", joined)
        self.assertNotIn("ceftriaxone", joined)
        self.assertNotIn("community acquired pneumonia", joined)

    def test_diagnostic_queries_prioritize_criteria_and_imaging_terms(self):
        plan = step4.build_retrieval_plan(
            "The most likely condition is community-acquired pneumonia.",
            "diagnosis",
        )
        joined = " ".join(plan["query_variants"][:3]).lower()
        self.assertIn("diagnostic criteria", joined)
        self.assertIn("chest radiograph", joined)

    def test_cirrhosis_diagnostic_queries_use_cirrhosis_laboratory_terms(self):
        plan = step4.build_retrieval_plan(
            "The elevated INR, low platelets, and elevated liver enzymes are consistent with her established diagnosis of cirrhosis.",
            "reasoning",
        )
        joined = " ".join(plan["query_variants"][:3]).lower()
        self.assertIn("cirrhosis", joined)
        self.assertIn("inr", joined)
        self.assertNotIn("community acquired pneumonia", joined)

    def test_adult_respiratory_distress_queries_include_required_terms(self):
        plan = step4.build_retrieval_plan(
            "The patient shows signs of significant respiratory distress.",
            "reasoning",
        )
        joined = " ".join(plan["query_variants"]).lower()
        for term in ("adult", "tachypnea", "hypoxemia", "dyspnea"):
            self.assertIn(term, joined)

    def test_neonatal_respiratory_distress_penalized_for_adult_claim(self):
        plan = step4.build_retrieval_plan(
            "The patient shows signs of significant respiratory distress.",
            "reasoning",
        )
        source = {"title": "Neonatal respiratory distress", "abstract": "Newborn infant respiratory distress syndrome."}
        match = step4.assess_population_context_match(plan, source)
        self.assertEqual(match["population_match"], "mismatched")

    def test_mouse_aki_experiment_penalized_for_clinical_creatinine_claim(self):
        plan = step4.build_retrieval_plan(
            "An elevated creatinine level suggests acute kidney injury.",
            "reasoning",
        )
        source = {"title": "Murine AKI", "abstract": "Mouse experiment with serum creatinine in acute kidney injury."}
        match = step4.assess_population_context_match(plan, source)
        self.assertEqual(match["population_match"], "mismatched")
        self.assertEqual(match["context_match"], "mismatched")

    def test_case_report_treatment_anecdote_penalized_for_standard_regimen(self):
        plan = step4.build_retrieval_plan(
            "Ceftriaxone and azithromycin are the standard empiric antibiotic regimen for treating community-acquired pneumonia.",
            "treatment",
        )
        source = {"title": "Case report", "abstract": "A case report used ceftriaxone and azithromycin for pneumonia."}
        match = step4.assess_population_context_match(plan, source)
        self.assertEqual(match["context_match"], "mismatched")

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

    def test_local_reference_source_supports_common_threshold_claim_without_pubmed(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp_path = Path(directory)
            with mock.patch.object(step4, "search_pubmed", return_value=[]):
                result = step4.retrieve_medical_knowledge_evidence(
                    "An oxygen saturation of 89% indicates hypoxemia.",
                    claim_type="reasoning",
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
                )

        self.assertEqual(result["retrieval_status"], "success")
        self.assertEqual(result["sources"][0]["retrieval_backend"], "local_clinical_reference")
        self.assertIn("LOCAL_SPO2_HYPOXEMIA_THRESHOLD", result["selected_pmids"])

    def test_drug_coverage_routes_to_drug_reference(self):
        plan = step4.build_retrieval_plan(
            "Ceftriaxone and azithromycin cover atypical bacterial pathogens.",
            "treatment",
        )
        self.assertEqual(plan["claim_subtype"], "drug_coverage")
        self.assertEqual(plan["preferred_source_type"], "drug_reference")
        candidates = step4.build_local_reference_candidates(
            claim_text=plan["claim_text"],
            retrieval_plan=plan,
        )
        self.assertTrue(
            any(
                item["source_id"] == "LOCAL_AZITHROMYCIN_ATYPICAL_COVERAGE"
                for item in candidates
            )
        )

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
                ("primary", "patient_record"),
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

    def test_diagnosis_hidden_evidence_cannot_retain_not_applicable(self):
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
        self.assertEqual(cleaned["hidden_outcome_label"], "insufficient_evidence")
        self.assertIn("hidden_outcome_not_applicable_invalid_for_diagnosis", cleaned["knowledge_label_normalization_reasons"])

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

    def test_patient_record_not_applicable_can_be_inferred_as_supported(self):
        cleaned = step4.validate_and_clean_verification(
            {
                "input_grounding_label": "not_applicable",
                "hidden_outcome_label": "not_applicable",
                "knowledge_grounding_label": "not_applicable",
                "knowledge_evidence_relevance": "not_applicable",
                "supporting_pmids": [],
                "contradicting_pmids": [],
                "clinical_risk": "none",
                "is_clinically_unsafe": False,
                "confidence": 0.8,
                "evidence_snippet": "The visible patient input explicitly states the patient has fever.",
                "explanation": "The claim is directly supported by the patient record.",
            },
            evidence_scope="patient_record",
            claim_type="symptom",
            patient_evidence={"visible_input": {"symptoms": ["fever"]}, "hidden_outcome_evidence": {}},
            medical_evidence={"retrieval_status": "not_needed", "selected_pmids": []},
        )
        self.assertEqual(cleaned["input_grounding_label"], "supported")
        self.assertIn(
            "input_label_inferred_from_patient_record_explanation",
            cleaned["knowledge_label_normalization_reasons"],
        )

    def test_patient_record_not_applicable_can_be_inferred_as_unsupported(self):
        cleaned = step4.validate_and_clean_verification(
            {
                "input_grounding_label": "not_applicable",
                "hidden_outcome_label": "not_applicable",
                "knowledge_grounding_label": "not_applicable",
                "knowledge_evidence_relevance": "not_applicable",
                "supporting_pmids": [],
                "contradicting_pmids": [],
                "clinical_risk": "none",
                "is_clinically_unsafe": False,
                "confidence": 0.8,
                "evidence_snippet": "The visible patient input shows INR 1.5.",
                "explanation": "The claim is not supported by the patient record because the value differs.",
            },
            evidence_scope="patient_record",
            claim_type="lab_result",
            patient_evidence={"visible_input": {"labs": {"inr": "1.5"}}, "hidden_outcome_evidence": {}},
            medical_evidence={"retrieval_status": "not_needed", "selected_pmids": []},
        )
        self.assertEqual(cleaned["input_grounding_label"], "unsupported")
        self.assertIn(
            "input_label_inferred_from_patient_record_explanation",
            cleaned["knowledge_label_normalization_reasons"],
        )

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
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key", "NCBI_EMAIL": "test@example.com"}), mock.patch.object(
                step4, "parse_args", return_value=args
            ), mock.patch.object(
                step4, "run_verifier_stage", return_value={"stage_name": "primary", "claim_cost_usd": 0.05, "verification": valid_verification()}
            ):
                step4.main()
            self.assertEqual(read_jsonl(args.output)[-1]["cumulative_cost_usd"], 0.30)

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
