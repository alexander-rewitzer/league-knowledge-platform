"""Qualification plumbing is explicitly distinguished from empirical quality evidence."""

from copy import deepcopy
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    GoldConfig, initialize_gold_store, load_gold_snapshot, stage_gold_snapshot, publish_gold_snapshot,
    RetrievalIndexError, profile_document,
)
from retrieval_fixtures import FakeEmbedding, profile, qualification_snapshot

_path=Path(__file__).resolve().parents[1]/"tools/qualify_retrieval.py"
_spec=importlib.util.spec_from_file_location("qualify_retrieval",_path)
qualification=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(qualification)


class QualificationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.gold=GoldConfig(self.root/"gold")
        initialize_gold_store(self.gold);base=load_gold_snapshot(self.gold).reference
        staged=stage_gold_snapshot(qualification_snapshot(),config=self.gold,base=base)
        publish_gold_snapshot(staged,config=self.gold,expected_base=base)
        self.loaded=load_gold_snapshot(self.gold)
        self.cases=json.loads((Path(__file__).parent/"fixtures/retrieval/qualification-cases.json").read_text())
        self.cases.update(labels_reviewed=True,reviewed_by="contract-test-only",snapshot_reference=asdict(self.loaded.reference))
        self.candidates=[{"name":name,"model_path":str(self.root),"profile":profile_document(profile(revision=name,max_tokens=192)),
                          "approved_for_local_use":True} for name in ("fixture-1","fixture-2")]

    def test_default_unreviewed_labels_and_missing_assets_produce_no_measurements(self):
        self.cases["labels_reviewed"]=False
        with patch.object(qualification,"load_gold_snapshot",side_effect=AssertionError):
            result=qualification.qualify(self.cases,[],self.gold)
        self.assertEqual(result["status"],"BLOCKED")
        self.assertEqual(result["reasons"],["LABELS_UNREVIEWED","COMPARATIVE_QUALIFICATION_BLOCKED_ASSETS_UNAVAILABLE"])
        self.assertIsNone(result["latency_measurements"]);self.assertIsNone(result["model_selected"])

    def test_unapproved_assets_are_never_loaded(self):
        self.candidates[0]["approved_for_local_use"]=False
        with patch.object(qualification,"LocalSentenceTransformerEmbedding",side_effect=AssertionError):
            result=qualification.qualify(self.cases,self.candidates,self.gold)
        self.assertEqual(result["status"],"BLOCKED")

    def test_contract_doubles_exercise_all_cases_without_claiming_model_quality(self):
        result=qualification.qualify(self.cases,self.candidates,self.gold,_factory=lambda path,p:FakeEmbedding(p))
        self.assertEqual(result["status"],"COMPLETED_TECHNICAL_QUALIFICATION")
        self.assertEqual(result["evidence_scope"],"contract_test_only")
        self.assertEqual(result["latency_measurements"],"contract_test_only")
        self.assertIsNone(result["model_selected"]);self.assertIs(result["answer_quality_validated"],False)
        self.assertIs(result["end_to_end_answer_latency_measured"],False)
        for c in result["candidates"]:
            self.assertEqual(c["status"],"COMPLETE");self.assertEqual(len(c["cases"]),12)
            self.assertTrue(all(v["retrieval"]["count"]==10 for v in c["cases"]))
        # Results intentionally remain in test memory and are not benchmark evidence.

    def test_mismatched_snapshot_and_invented_labels_are_rejected(self):
        for field,value in (("snapshot_reference",{}),("evidence_kind","claimed-real")):
            cases=deepcopy(self.cases);cases[field]=value
            with self.assertRaises(RetrievalIndexError):qualification.qualify(cases,self.candidates,self.gold,_factory=lambda p,s:FakeEmbedding(s))
        cases=deepcopy(self.cases);cases["cases"][0]["grades"]={"gku-"+"f"*32:2}
        with self.assertRaises(RetrievalIndexError):qualification.qualify(cases,self.candidates,self.gold,_factory=lambda p,s:FakeEmbedding(s))

    def test_one_candidate_failure_does_not_become_a_comparative_success(self):
        def factory(path,spec):
            if spec.revision=="fixture-1":raise RetrievalIndexError("MODEL_ASSETS_UNAVAILABLE")
            return FakeEmbedding(spec)
        result=qualification.qualify(self.cases,self.candidates,self.gold,_factory=factory)
        self.assertEqual(result["status"],"INCOMPLETE_QUALIFICATION")
        self.assertEqual(result["candidates"][0]["failure"],"MODEL_ASSETS_UNAVAILABLE")
        self.assertIsNone(result["model_selected"])

    def test_metric_calculation_and_timer_summary_are_only_fixture_math(self):
        metrics=qualification.relevance_metrics(["a","c","b"],{"a":2,"b":1},[["a","b"]])
        self.assertEqual(metrics["recall_at_3"],1.0);self.assertTrue(metrics["full_support_at_5"])
        self.assertGreater(metrics["ndcg_at_5"],0);self.assertLess(metrics["ndcg_at_5"],1)
        self.assertEqual(qualification.distribution([1,2,3,4]),{"count":4,"p50_ns":2.5,"p95_ns":4})
        self.assertIsNone(qualification.distribution([]))


if __name__=="__main__":unittest.main()
