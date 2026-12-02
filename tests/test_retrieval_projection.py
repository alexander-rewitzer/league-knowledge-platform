"""Profiles, exact cosine and lossless derived window contracts."""

from dataclasses import replace
import json
import math
import unittest

from league_knowledge_platform.retrieval_index_models import (
    EmbeddingAsset, RetrievalIndexError, cosine_score, decode_embedding_profile,
    normalize_vector, profile_document, RetrievalIndexConfig,
)
from league_knowledge_platform.retrieval_index_projection import passage_windows, project_gold
from league_knowledge_platform.gold_store import GoldSnapshotReference, LoadedGoldSnapshot
from league_knowledge_platform import GoldSnapshot
from test_gold_inspection import inspection_snapshot
from retrieval_fixtures import FakeEmbedding, profile


class ProfileTests(unittest.TestCase):
    def test_profile_roundtrip_and_order_independence(self):
        a = EmbeddingAsset("z.json", "a" * 64)
        b = EmbeddingAsset("weights.safetensors", "b" * 64)
        x = profile(assets=(a,b), runtime_versions=(("z", "1"),("a", "2")))
        y = profile(assets=(b,a), runtime_versions=(("a", "2"),("z", "1")))
        self.assertEqual(x.fingerprint, y.fingerprint)
        self.assertEqual(x, decode_embedding_profile(json.loads(json.dumps(profile_document(x)))))

    def test_model_tokenizer_instructions_window_and_runtime_change_profile(self):
        p = profile()
        for delta in ({"model_id":"other"},{"revision":"fixture-v2"},{"dimensions":32},{"max_tokens":100},
            {"query_prefix":"question: "},{"passage_prefix":""},{"pooling":"other"},
            {"assets":(EmbeddingAsset("tokenizer.json","b"*64),)}, {"runtime_versions":(("torch","2"),)}):
            with self.subTest(delta=delta): self.assertNotEqual(p.fingerprint, replace(p, **delta).fingerprint)

    def test_invalid_profiles_are_explicit(self):
        for delta in ({"revision":"main"},{"schema_version":True},{"projection_version":2},
            {"dimensions":True},{"max_tokens":0},{"normalize":False},{"metric":"other"},
            {"query_prefix":None},{"assets":[]},{"runtime_versions":(("x","1"),("x","2"))}):
            with self.subTest(delta=delta), self.assertRaises(RetrievalIndexError): profile(**delta)
        for path in ("../weights", "/absolute", "a//b", "a\\b", "C:weights", "a/./b"):
            with self.subTest(path=path), self.assertRaises(RetrievalIndexError): EmbeddingAsset(path,"a"*64)
        value = profile_document(profile()); value["unknown"] = True
        with self.assertRaises(RetrievalIndexError): decode_embedding_profile(value)
        value = profile_document(profile()); value["runtime_versions"] = ["ab"]
        with self.assertRaises(RetrievalIndexError): decode_embedding_profile(value)
        value = profile_document(profile()); value.pop("preprocessing_version")
        with self.assertRaises(RetrievalIndexError): decode_embedding_profile(value)
        with self.assertRaises(RetrievalIndexError): profile(preprocessing_version=2)

    def test_vector_validation_and_shared_scorer(self):
        self.assertEqual(normalize_vector((3.0,4.0),2),(0.6,0.8))
        self.assertAlmostEqual(cosine_score((0.6,0.8),(0.6,0.8)),1)
        for value in ((0.,0.),(math.nan,1.),(math.inf,1.),(True,1.),(1.,)):
            with self.subTest(value=value), self.assertRaises(RetrievalIndexError): normalize_vector(value,2)

    def test_config_rejects_unsafe_or_nonfinite_settings(self):
        for args in ({"path":"a.json"},{"timeout_seconds":float("inf")},{"timeout_seconds":True}):
            with self.subTest(args=args), self.assertRaises(RetrievalIndexError): RetrievalIndexConfig(**args)


class ProjectionTests(unittest.TestCase):
    def test_all_active_units_have_exact_context_and_body_without_inferred_ids(self):
        snapshot=inspection_snapshot()
        result=project_gold(LoadedGoldSnapshot(GoldSnapshotReference("a"*32,"b"*64),snapshot))
        self.assertEqual(sum(len(d.units) for d in result),5)
        for d in result:
            for u in d.units:
                self.assertTrue(u.text.endswith("\n"+u.view.unit.content))
                self.assertIn(u.view.document_title,json.loads(u.text.split("\n")[0]).values())
                self.assertNotIn(u.view.unit.knowledge_id,u.text)
                self.assertEqual(json.loads(u.payload)["topic_id"],u.view.topic.topic_id)

    def test_empty_projection_and_invalid_input(self):
        self.assertEqual(project_gold(LoadedGoldSnapshot(GoldSnapshotReference("a"*32,"b"*64),GoldSnapshot())),())
        with self.assertRaises(RetrievalIndexError): project_gold(None)

    def test_windows_cover_exact_unicode_including_late_content_and_whitespace(self):
        f=FakeEmbedding(profile(max_tokens=29))
        value=" 雪 Cafe\u0301 \n"*80+"TAIL SUPPORT"
        windows=passage_windows(value,f)
        self.assertEqual("".join(w[2] for w in windows),value)
        self.assertTrue("".join(w[2] for w in windows[-2:]).endswith("TAIL SUPPORT"))
        self.assertEqual(windows,passage_windows(value,f))
        for a,b,text in windows:
            self.assertEqual(text,value[a:b]); self.assertLessEqual(f.token_count(text,query=False),f.profile.max_tokens)

    def test_whole_passage_at_exact_boundary_and_one_character_over(self):
        f=FakeEmbedding(profile(max_tokens=20))
        n=20-len(f.profile.passage_prefix)-2
        self.assertEqual(passage_windows("x"*n,f),((0,n,"x"*n),))
        self.assertEqual(len(passage_windows("x"*(n+1),f)),2)

    def test_impossible_capacity_and_bad_tokenizer_do_not_truncate(self):
        with self.assertRaises(RetrievalIndexError): passage_windows("value",FakeEmbedding(profile(max_tokens=1)))
        f=FakeEmbedding(); f.token_count=lambda value,query: True
        with self.assertRaises(RetrievalIndexError): passage_windows("value",f)

    def test_metadata_only_change_changes_joint_fingerprint(self):
        s=inspection_snapshot(); ref=GoldSnapshotReference("a"*32,"b"*64)
        a=project_gold(LoadedGoldSnapshot(ref,s))
        doc=s.documents[0]
        updated=replace(doc,title="New title",version=replace(doc.version,document_version=2))
        b=project_gold(LoadedGoldSnapshot(ref,GoldSnapshot((updated,*s.documents[1:]))))
        self.assertNotEqual(a[0].payload,b[0].payload)


if __name__=="__main__": unittest.main()
