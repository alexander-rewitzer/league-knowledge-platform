"""Offline canonical/index persistence, incremental maintenance and pinned search."""

from dataclasses import FrozenInstanceError, replace
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    GoldConfig, GoldEntity, GoldRelation, GoldRelationKind, GoldSnapshot, GoldStatus,
    initialize_gold_store, load_gold_snapshot, stage_gold_snapshot, publish_gold_snapshot,
    enable_gold_integration_history, build_knowledge_catalog, require_catalog_snapshot,
)
from league_knowledge_platform.retrieval_index import (
    rebuild_retrieval_index, synchronize_retrieval_index, open_retrieval_index,
)
from league_knowledge_platform.retrieval_index_models import RetrievalIndexConfig, RetrievalIndexError
from league_knowledge_platform import _retrieval_index_filesystem as fs
from gold_document_fixtures import document, topic
from test_gold_models import unit, identity
from test_gold_inspection import inspection_snapshot
from retrieval_fixtures import FakeEmbedding, profile


def files(root):
    return {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@contextmanager
def database(path):
    connection=sqlite3.connect(path)
    try:
        with connection:yield connection
    finally:connection.close()


class IndexFixture(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.gold=GoldConfig(self.root/"gold")
        self.index=RetrievalIndexConfig(self.root/"index.sqlite3")
        initialize_gold_store(self.gold)
        self.snapshot=inspection_snapshot(); self.publish(self.snapshot)
        self.embedding=FakeEmbedding()

    def publish(self,snapshot,**kwargs):
        base=load_gold_snapshot(self.gold).reference
        staged=stage_gold_snapshot(snapshot,config=self.gold,base=base,**kwargs)
        return publish_gold_snapshot(staged,config=self.gold,expected_base=base)

    def rebuild(self,embedding=None):
        return rebuild_retrieval_index(embedding or self.embedding,gold_config=self.gold,index_config=self.index)

    def sync(self,embedding=None):
        return synchronize_retrieval_index(embedding or self.embedding,gold_config=self.gold,index_config=self.index)

    def open(self,embedding=None,loaded=None):
        return open_retrieval_index(loaded or load_gold_snapshot(self.gold),embedding or self.embedding,index_config=self.index)

    def change_title(self):
        d=self.snapshot.documents[0]
        changed=replace(d,title=f"New title {d.document_version+1}",version=replace(d.version,document_version=d.document_version+1))
        self.snapshot=GoldSnapshot((changed,*self.snapshot.documents[1:])); self.publish(self.snapshot)
        return changed


class IndexPersistenceTests(IndexFixture):
    def test_explicit_rebuild_and_pinned_match_use_canonical_context_and_provenance(self):
        before=files(self.gold.root); result=self.rebuild(); session=self.open()
        self.assertEqual(result.snapshot_reference,session.snapshot_reference)
        page=session.search("wave",limit=5)
        self.assertEqual(len(page.matches),5)
        self.assertEqual(len({m.knowledge_id for m in page.matches}),5)
        self.assertTrue(all(m.unit.unit.status is GoldStatus.ACTIVE for m in page.matches))
        for m in page.matches:
            self.assertEqual(m.unit.unit,session.get_gold_unit(m.knowledge_id).unit)
            self.assertTrue(m.unit.unit.provenance)
        self.assertEqual(files(self.gold.root),before)

    def test_unchanged_sync_does_not_embed_write_or_rebuild(self):
        a=self.rebuild(); self.embedding.passages.clear(); before=files(self.root)
        with patch("league_knowledge_platform.retrieval_index._write_changes",side_effect=AssertionError), \
             patch("league_knowledge_platform.retrieval_index._write_metadata",side_effect=AssertionError): b=self.sync()
        self.assertEqual(b.generation,a.generation); self.assertFalse(b.rebuilt)
        self.assertEqual((b.changed_documents,b.removed_documents,self.embedding.passages),((),(),[]))
        self.assertEqual(files(self.root),before)

    def test_only_changed_document_is_reembedded_and_other_rows_preserved(self):
        self.rebuild(); self.embedding.passages.clear()
        with database(self.index.path) as c: before=c.execute("SELECT * FROM chunks ORDER BY knowledge_id,ordinal").fetchall()
        doc=self.change_title(); result=self.sync()
        self.assertEqual(result.changed_documents,(doc.document_id,))
        self.assertTrue(self.embedding.passages)
        with database(self.index.path) as c: after=c.execute("SELECT * FROM chunks ORDER BY knowledge_id,ordinal").fetchall()
        untouched={identity(4),identity(5)}
        self.assertEqual([r for r in before if r[0] in untouched],[r for r in after if r[0] in untouched])
        self.assertEqual(len(self.open().search("wave",limit=99).matches),5)

    def test_relocation_updates_binding_without_reembedding(self):
        old=self.rebuild(); self.embedding.passages.clear()
        self.publish(self.snapshot,routes={d.document_id:d.document_id for d in self.snapshot.documents})
        result=self.sync()
        self.assertNotEqual(result.snapshot_reference,old.snapshot_reference)
        self.assertEqual(result.changed_documents,()); self.assertEqual(self.embedding.passages,[])

    def test_added_document_is_indexed_without_reembedding_old_documents(self):
        self.rebuild(); self.embedding.passages.clear()
        added=replace(document(4,topics=(topic(9,(9,)),),units=(unit(9),)),entity=GoldEntity("concepts","new","New"))
        self.snapshot=GoldSnapshot((*self.snapshot.documents,added));self.publish(self.snapshot)
        result=self.sync()
        self.assertEqual(result.changed_documents,(added.document_id,))
        self.assertEqual(len(self.open().search("wave",limit=100).matches),6)

    def test_merge_retirement_and_document_pruning_remove_stale_vectors(self):
        a=document(1,topics=(topic(1,(1,)),),units=(unit(1),))
        b=document(2,topics=(topic(2,(2,)),),units=(unit(2),))
        # Use an independent fresh canonical store to preserve identity transitions.
        self.gold=GoldConfig(self.root/"other-gold"); initialize_gold_store(self.gold)
        self.publish(GoldSnapshot((a,b)),routes={d.document_id:d.document_id for d in (a,b)}); self.rebuild()
        old=replace(unit(1),status=GoldStatus.MERGED,merged_into=identity(2))
        b=replace(b,version=replace(b.version,document_version=2),historical_units=(old,))
        self.publish(GoldSnapshot((b,))); result=self.sync()
        self.assertEqual(result.removed_documents,(a.document_id,))
        session=self.open(); self.assertEqual(tuple(m.knowledge_id for m in session.search("claim",limit=5).matches),(identity(2),))
        self.assertIs(session.get_gold_unit(identity(1)).unit.status,GoldStatus.MERGED)
        self.assertIsNone(session.get_gold_unit(identity(1)).topic)

    def test_empty_gold_ready_projection_without_embedding_or_model_load(self):
        self.gold=GoldConfig(self.root/"empty-gold"); initialize_gold_store(self.gold)
        with patch.object(self.embedding,"token_count",side_effect=AssertionError), \
             patch.object(self.embedding,"embed_passages",side_effect=AssertionError), \
             patch.object(self.embedding,"embed_queries",side_effect=AssertionError):
            result=self.rebuild(); page=self.open().search("anything",limit=4)
        self.assertEqual(page.matches,()); self.assertEqual(result.changed_documents,())

    def test_incremental_and_rebuild_have_equivalent_logical_rows(self):
        self.rebuild(); self.change_title(); self.sync()
        with database(self.index.path) as c:
            expected=[c.execute(f"SELECT * FROM {t} ORDER BY 1,2").fetchall() for t in ("documents","units","chunks")]
        self.rebuild()
        with database(self.index.path) as c:
            actual=[c.execute(f"SELECT * FROM {t} ORDER BY 1,2").fetchall() for t in ("documents","units","chunks")]
        self.assertEqual(actual,expected)

    def test_profile_switch_requires_explicit_rebuild_and_old_session_survives(self):
        self.rebuild(); held=self.open(); other=FakeEmbedding(profile(revision="fixture-v2",max_tokens=150))
        before=files(self.root)
        with self.assertRaises(RetrievalIndexError) as caught:self.sync(other)
        self.assertEqual(caught.exception.code,"PROFILE_MISMATCH"); self.assertEqual(files(self.root),before)
        self.rebuild(other)
        self.assertEqual(self.open(other).profile,other.profile)
        with self.assertRaises(RetrievalIndexError):self.open()
        self.assertEqual(len(held.search("wave",limit=2).matches),2)

    def test_pre_policy_index_is_rejected_until_explicit_rebuild(self):
        self.rebuild()
        from league_knowledge_platform.retrieval_index_models import json_text
        with database(self.index.path) as c:
            metadata=json.loads(c.execute("SELECT payload FROM index_metadata").fetchone()[0])
            metadata["profile"].pop("preprocessing_version")
            metadata["profile_sha256"]=sha256(json_text(metadata["profile"]).encode()).hexdigest()
            c.execute("UPDATE index_metadata SET payload=?",(json_text(metadata),))
        before=files(self.root);self.embedding.passages.clear()
        for call in (self.open,self.sync):
            with self.assertRaises(RetrievalIndexError) as caught:call()
            self.assertEqual(caught.exception.code,"PROFILE_FIELDS")
            self.assertEqual(files(self.root),before)
        self.assertEqual(self.embedding.passages,[])
        self.rebuild();self.open()

    def test_missing_index_requires_explicit_initialization_never_empty_fallback(self):
        for call in (self.sync,self.open):
            with self.assertRaises(RetrievalIndexError) as caught:call()
            self.assertEqual(caught.exception.code,"INDEX_MISSING")
        self.assertFalse(self.index.path.exists())

    def test_bad_canonical_input_never_changes_ready_index(self):
        self.rebuild(); before=self.index.path.read_bytes()
        (self.gold.root/"CURRENT.json").write_bytes(b"corrupt")
        with self.assertRaises(RetrievalIndexError) as caught: self.sync()
        self.assertEqual(caught.exception.code,"GOLD_INPUT")
        self.assertEqual(self.index.path.read_bytes(),before)

    def test_no_index_path_inside_canonical_gold(self):
        before=files(self.gold.root)
        with self.assertRaises(RetrievalIndexError):
            rebuild_retrieval_index(self.embedding,gold_config=self.gold,
                index_config=RetrievalIndexConfig(self.gold.root/"index.sqlite3"))
        self.assertEqual(files(self.gold.root),before)

    def test_coordinated_history_is_read_and_validated(self):
        enable_gold_integration_history(self.gold); before=files(self.gold.root)
        self.rebuild();self.open();self.assertEqual(files(self.gold.root),before)
        next((self.gold.root/"history").glob("*.json")).write_bytes(b"corrupt")
        with self.assertRaises(RetrievalIndexError) as caught: self.sync()
        self.assertEqual(caught.exception.code,"GOLD_INPUT")


class IndexSearchTests(IndexFixture):
    def setUp(self):super().setUp();self.rebuild()

    def test_repeated_sessions_search_and_lookup_need_no_sql_or_gold_reads(self):
        loaded=load_gold_snapshot(self.gold);catalog=build_knowledge_catalog(loaded);held=self.open(loaded=loaded)
        before=files(self.root)
        with patch("sqlite3.connect",side_effect=AssertionError), \
             patch("league_knowledge_platform.retrieval_index.project_gold",side_effect=AssertionError):
            for _ in range(10):
                require_catalog_snapshot(catalog,held.snapshot_reference)
                page=held.search("wave",limit=2)
                self.assertEqual(held.get_gold_unit(page.matches[0].knowledge_id),page.matches[0].unit)
        self.assertEqual(files(self.root),before)

    def test_new_gold_and_index_do_not_refresh_held_session(self):
        old_gold=load_gold_snapshot(self.gold);held=self.open(loaded=old_gold)
        old=held.search("wave",limit=5);self.change_title()
        with self.assertRaises(RetrievalIndexError) as caught:self.open()
        self.assertEqual(caught.exception.code,"SNAPSHOT_MISMATCH")
        self.sync();new=self.open()
        self.assertNotEqual(new.snapshot_reference,held.snapshot_reference)
        self.assertEqual(tuple(m.unit for m in held.search("wave",limit=5).matches),tuple(m.unit for m in old.matches))
        with self.assertRaises(RetrievalIndexError):self.open(loaded=old_gold)

    def test_filters_are_exact_and_topics_require_document(self):
        held=self.open();doc=self.snapshot.documents[0]
        page=held.search("wave",limit=100,entity_namespace="concepts")
        self.assertEqual(tuple(m.knowledge_id for m in page.matches),(identity(4),))
        self.assertEqual(held.search("wave",limit=4,entity_key="unseen").matches,())
        page=held.search("wave",limit=100,document_id=doc.document_id,topic_id=doc.topics[0].topic_id)
        self.assertEqual({m.knowledge_id for m in page.matches},{p.knowledge_id for p in doc.topics[0].units})
        with self.assertRaises(RetrievalIndexError) as caught: held.search("wave",limit=2,topic_id=doc.topics[0].topic_id)
        self.assertEqual(caught.exception.code,"TOPIC_REQUIRES_DOCUMENT")

    def test_invalid_inputs_and_model_failures_are_not_empty_evidence(self):
        held=self.open()
        for args in ({"query":"","limit":1},{"query":"x","limit":True},{"query":"x","limit":0},
            {"query":"x","limit":1,"document_id":"invented"},{"query":"\ud800","limit":1}):
            with self.subTest(args=args),self.assertRaises(RetrievalIndexError):held.search(**args)
        with self.assertRaises(RetrievalIndexError) as caught:held.search("x"*500,limit=1)
        self.assertEqual(caught.exception.code,"QUERY_CAPACITY")
        self.embedding.fail=True
        with self.assertRaises(RetrievalIndexError) as caught:held.search("private-query",limit=1)
        self.assertEqual(caught.exception.code,"EMBEDDING_FAILED");self.assertNotIn("private-query",str(caught.exception))

    def test_exact_ties_have_stable_id_order_and_one_match_per_unit(self):
        held=self.open()
        with patch("league_knowledge_platform.retrieval_index.cosine_score",return_value=0.25):
            page=held.search("wave",limit=100)
        self.assertEqual(tuple(m.knowledge_id for m in page.matches),tuple(identity(n) for n in range(1,6)))
        self.assertEqual(self.embedding.queries,["wave"])

    def test_immutable_session_and_original_historical_references(self):
        held=self.open()
        with self.assertRaises(FrozenInstanceError):held.generation="changed"
        with self.assertRaises(TypeError):held._views[identity(1)]=None
        self.assertEqual(held.get_gold_unit(identity(6)).unit.merged_into,identity(7))
        with self.assertRaises(RetrievalIndexError):held.get_gold_unit(identity(99))
        with self.assertRaises(RetrievalIndexError):held.get_gold_unit("invented")

    def test_search_timings_are_measured_local_stages_not_quality_claims(self):
        with patch("league_knowledge_platform.retrieval_index.perf_counter_ns",side_effect=(10,30,60,100)):
            page=self.open().search("wave",limit=2)
        self.assertEqual((page.query_embedding_ns,page.search_ns,page.resolution_ns),(20,30,40))

    def test_profile_drift_during_tokenization_is_rejected_before_results(self):
        held=self.open(); original=self.embedding.token_count
        def count(text,*,query):
            result=original(text,query=query)
            if query:self.embedding.profile=replace(self.embedding.profile,revision="changed-mid-query")
            return result
        with patch.object(self.embedding,"token_count",side_effect=count),self.assertRaises(RetrievalIndexError) as caught:
            held.search("wave",limit=2)
        self.assertEqual(caught.exception.code,"PROFILE_MISMATCH")

    def test_profile_drift_fails_even_when_filters_match_no_rows_without_inference(self):
        held=self.open()
        self.assertEqual(held.search("wave",limit=2,entity_key="absent").matches,())
        self.embedding.profile=replace(self.embedding.profile,revision="changed-before-query")
        with patch.object(self.embedding,"token_count",side_effect=AssertionError("No tokenizer needed")), \
             patch.object(self.embedding,"embed_queries",side_effect=AssertionError("No model needed")):
            for filters in ({},{"entity_key":"absent"}):
                with self.subTest(filters=filters),self.assertRaises(RetrievalIndexError) as caught:
                    held.search("wave",limit=2,**filters)
                self.assertEqual(caught.exception.code,"PROFILE_MISMATCH")


class IndexFailureTests(IndexFixture):
    def setUp(self):super().setUp();self.rebuild()

    def test_embedding_failure_keeps_ready_state_and_cleans_owned_staging(self):
        self.change_title();before=files(self.root);self.embedding.fail=True
        for call in (self.sync,self.rebuild):
            with self.subTest(call=call.__name__),self.assertRaises(RetrievalIndexError):call()
            self.assertEqual(files(self.root),before)

    def test_sql_failure_rolls_back_rows_and_sync_metadata(self):
        self.change_title();before=self.index.path.read_bytes()
        from league_knowledge_platform import retrieval_index as module
        original=module._write_changes
        def fail(c,rows,remove):original(c,rows,remove);raise sqlite3.OperationalError("fault")
        with patch.object(module,"_write_changes",side_effect=fail),self.assertRaises(RetrievalIndexError):self.sync()
        self.assertEqual(self.index.path.read_bytes(),before)

    def test_rebuild_publication_failure_preserves_ready_database(self):
        before=files(self.root)
        with patch.object(fs,"replace_database",side_effect=OSError),self.assertRaises(RetrievalIndexError):self.rebuild()
        self.assertEqual(files(self.root),before);self.open()

    def test_post_commit_confirmation_failure_is_explicit_and_retry_is_noop(self):
        self.change_title()
        from league_knowledge_platform import retrieval_index as module
        original=module._read_database;calls=[]
        def read(path,config):
            calls.append(1)
            if len(calls)==2:raise OSError("after commit")
            return original(path,config)
        with patch.object(module,"_read_database",side_effect=read),self.assertRaises(RetrievalIndexError):self.sync()
        self.embedding.passages.clear();self.sync();self.assertEqual(self.embedding.passages,[]);self.open()

    def test_only_one_maintenance_invocation_has_ownership(self):
        with fs.maintenance_guard(self.index.path):
            with self.assertRaises(RetrievalIndexError) as caught:self.sync()
            self.assertEqual(caught.exception.code,"INDEX_BUSY")

    def test_gold_advance_during_preparation_keeps_actual_old_snapshot_label(self):
        self.change_title()
        original=self.embedding.embed_passages; called=[]
        def passages(values):
            if not called:
                called.append(True)
                self.change_title()
            return original(values)
        captured=load_gold_snapshot(self.gold)
        with patch.object(self.embedding,"embed_passages",side_effect=passages):result=self.sync()
        self.assertEqual(result.snapshot_reference,captured.reference)
        self.assertNotEqual(result.snapshot_reference,load_gold_snapshot(self.gold).reference)
        self.open(loaded=captured)
        with self.assertRaises(RetrievalIndexError):self.open()

    def test_schema_mapping_vector_and_partial_state_corruption_fail_not_empty(self):
        mutations=("PRAGMA user_version=99", "DELETE FROM chunks", "UPDATE chunks SET vector=x'00'",
                   "UPDATE units SET payload='{}'", "DELETE FROM index_metadata")
        pristine=self.index.path.read_bytes()
        for sql in mutations:
            try:
                with database(self.index.path) as c:c.execute(sql)
                before=files(self.root)
                with self.subTest(sql=sql),self.assertRaises(RetrievalIndexError):self.open()
                self.assertEqual(files(self.root),before)
            finally:self.index.path.write_bytes(pristine)

    def test_explicit_rebuild_recovers_corrupt_database_without_gold_changes(self):
        gold=files(self.gold.root);self.index.path.write_bytes(b"broken sqlite")
        with self.assertRaises(RetrievalIndexError):self.open()
        self.rebuild();self.open();self.assertEqual(files(self.gold.root),gold)

    def test_explicit_rebuild_replaces_unrecoverable_derived_journal_but_failure_preserves_it(self):
        self.index.path.write_bytes(b"corrupt database")
        journal=self.index.path.with_name(self.index.path.name+"-journal");journal.write_bytes(b"corrupt journal")
        before=files(self.root)
        with patch.object(fs,"replace_database",side_effect=OSError),self.assertRaises(RetrievalIndexError):self.rebuild()
        # Explicit SQLite recovery may discard an unusable cold journal even if
        # replacement later fails. The existing DB and canonical Gold survive.
        after=files(self.root)
        self.assertEqual(after.get("index.sqlite3"),before["index.sqlite3"])
        self.assertEqual({k:v for k,v in after.items() if k.startswith("gold/")},
                         {k:v for k,v in before.items() if k.startswith("gold/")})
        self.rebuild();self.open();self.assertFalse(journal.exists())

    def test_interrupted_sql_writer_requires_no_query_time_repair(self):
        script='''import sqlite3,sys,os
c=sqlite3.connect(sys.argv[1],isolation_level=None)
c.execute("PRAGMA cache_size=1")
c.execute("BEGIN IMMEDIATE")
c.execute("UPDATE documents SET payload=?",("x"*100000,))
os._exit(7)
'''
        result=subprocess.run([sys.executable,"-B","-c",script,str(self.index.path)],capture_output=True)
        self.assertEqual(result.returncode,7)
        before=files(self.root)
        try:self.open()
        except RetrievalIndexError:pass
        self.assertEqual(files(self.root),before)
        self.sync();self.open()


if __name__=="__main__":unittest.main()
