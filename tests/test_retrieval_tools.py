"""Offline contracts for the bounded query tool surface."""

from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    GoldConfig, GoldRelationKind, GoldStatus, RetrievalIndexError, build_knowledge_catalog,
    enable_gold_integration_history, initialize_gold_store, load_gold_snapshot, open_retrieval_tools,
)
from test_gold_models import identity
from test_gold_inspection import inspection_snapshot
from test_retrieval_index import IndexFixture, files


class RetrievalToolTests(IndexFixture):
    def bind(self, *, max_page_size=3):
        loaded = load_gold_snapshot(self.gold)
        return open_retrieval_tools(loaded, self.open(loaded=loaded), max_page_size=max_page_size)

    def assert_code(self, code, function, *args, **kwargs):
        with self.assertRaises(RetrievalIndexError) as caught:
            function(*args, **kwargs)
        self.assertEqual(caught.exception.code, code)
        return caught.exception

    def test_existing_index_ranking_and_canonical_search_evidence(self):
        self.rebuild()
        loaded = load_gold_snapshot(self.gold)
        index = self.open(loaded=loaded)
        tools = open_retrieval_tools(loaded, index, max_page_size=5)
        expected = index.search("wave", limit=5)
        actual = tools.search("wave", limit=5)
        self.assertEqual(actual.matches, expected.matches)
        self.assertEqual(actual.snapshot_reference, loaded.reference)
        self.assertEqual((actual.generation, actual.profile_sha256), (tools.generation, tools.profile_sha256))
        self.assertTrue(all(match.unit.unit.status is GoldStatus.ACTIVE for match in actual.matches))
        for match in actual.matches:
            self.assertIs(match.unit, tools.get_unit(match.knowledge_id))
        view = tools.get_unit(identity(4))
        general = next(doc for doc in loaded.snapshot.documents if doc.entity.namespace == "concepts")
        self.assertEqual((view.document_id, view.document_version, view.topic.topic_id),
                         (general.document_id, general.document_version, general.topics[0].topic_id))
        self.assertEqual(view.unit.provenance, general.units[0].provenance)

    def test_catalog_document_qualified_topics_and_optional_hierarchy(self):
        self.rebuild()
        loaded = load_gold_snapshot(self.gold)
        catalog = build_knowledge_catalog(loaded)
        tools = self.bind(max_page_size=2)
        ahri, general = (next(entity for entity in catalog.entities if entity.entity.entity_key == key)
                         for key in ("ahri", "wave-control"))
        ahri_doc, general_doc = ahri.documents[0], general.documents[0]
        shared_topic = general_doc.topics[0].topic_id
        for doc, expected in ((ahri_doc, {identity(1), identity(2)}), (general_doc, {identity(4)})):
            with self.subTest(document=doc.document_id):
                result = tools.search("wave", document_id=doc.document_id, topic_id=shared_topic, limit=2)
                self.assertEqual({match.knowledge_id for match in result.matches}, expected)
                members = tools.inspect_context(document_id=doc.document_id, topic_id=shared_topic, limit=2)
                self.assertEqual({entry.knowledge_id for entry in members.entries}, expected)
                self.assertEqual((members.snapshot_reference, members.generation),
                                 (tools.snapshot_reference, tools.generation))
        documents = tools.inspect_context(entity_namespace=general.entity.namespace,
                                          entity_key=general.entity.entity_key, limit=2)
        entry, = documents.entries
        self.assertEqual((entry.document_id, entry.title, entry.entity, entry.domain_key),
                         (general_doc.document_id, general_doc.title, general.entity, general_doc.domain_key))
        topics = tools.inspect_context(document_id=ahri_doc.document_id, limit=1)
        next_page = tools.inspect_context(document_id=ahri_doc.document_id, limit=1, offset=1)
        self.assertTrue(topics.has_more)
        self.assertFalse(next_page.has_more)
        self.assertEqual(tuple(entry.topic_id for entry in topics.entries + next_page.entries),
                         tuple(topic.topic_id for topic in ahri_doc.topics))
        self.assertTrue(all(entry.document_id == ahri_doc.document_id for entry in topics.entries + next_page.entries))
        self.assertEqual(len(tools.inspect_context(limit=2).entries), 2)
        unrelated_topic = next(t.topic_id for t in ahri_doc.topics if t.topic_id != shared_topic)
        self.assert_code("UNKNOWN_TOPIC", tools.inspect_context, document_id=general_doc.document_id,
                         topic_id=unrelated_topic, limit=2)

    def test_actual_relation_edges_historical_successors_and_provenance(self):
        snapshot = inspection_snapshot()
        ahri = next(doc for doc in snapshot.documents if doc.entity.entity_key == "ahri")
        general = next(doc for doc in snapshot.documents if doc.entity.namespace == "concepts")
        current = ahri.units[0]
        version = replace(ahri.version, document_version=ahri.document_version + 1)
        updated = replace(current, provenance=current.provenance + general.units[0].provenance)
        self.publish(replace(snapshot, documents=tuple(
            replace(doc, version=version, units=(updated, *ahri.units[1:])) if doc is ahri else doc
            for doc in snapshot.documents)))
        self.rebuild()
        tools = self.bind()
        edges = tools.follow_relations(identity(1), limit=1)
        other = tools.follow_relations(identity(1), limit=1, offset=1)
        self.assertTrue(edges.has_more)
        self.assertFalse(other.has_more)
        self.assertEqual([(edge.kind, edge.target_knowledge_id, edge.status) for edge in edges.entries + other.entries],
                         [(GoldRelationKind.CONTRADICTS, identity(7), GoldStatus.MERGED),
                          (GoldRelationKind.RELATED_TO, identity(4), GoldStatus.ACTIVE)])
        self.assertIs(tools.get_unit(identity(6)).unit.status, GoldStatus.MERGED)
        for historic, successor, status in ((6, 7, GoldStatus.MERGED), (7, 1, GoldStatus.ACTIVE)):
            merge, = tools.follow_relations(identity(historic), limit=1).entries
            self.assertEqual((merge.kind, merge.target_knowledge_id, merge.status), ("merged_into", identity(successor), status))
        self.assertEqual(tools.follow_relations(identity(4), limit=2).entries, ())
        first = tools.get_provenance(identity(1), limit=1)
        second = tools.get_provenance(identity(1), limit=1, offset=1)
        self.assertTrue(first.has_more)
        self.assertFalse(second.has_more)
        self.assertEqual(first.entries + second.entries, updated.provenance)
        item = second.entries[0]
        self.assertEqual((item.source_knowledge_artifact.source_id, item.source_item_id),
                         ("B", "source-item-000002"))

    def test_absent_and_mismatched_index_and_invalid_limits_fail_explicitly(self):
        loaded = load_gold_snapshot(self.gold)
        self.assert_code("INDEX_MISSING", self.open, loaded=loaded)
        self.assert_code("INVALID_RETRIEVAL_INDEX", open_retrieval_tools, loaded, None, max_page_size=1)
        self.rebuild()
        index = self.open(loaded=loaded)
        for n in (False, 0, "2", 1.0):
            with self.subTest(max_page_size=n):
                self.assert_code("INVALID_PAGE_SIZE", open_retrieval_tools, loaded, index, max_page_size=n)
        self.change_title()
        current = load_gold_snapshot(self.gold)
        self.assert_code("SNAPSHOT_MISMATCH", self.open, loaded=current)
        self.assert_code("SNAPSHOT_MISMATCH", open_retrieval_tools, current, index, max_page_size=1)

    def test_filter_reference_and_request_failures_do_not_embed(self):
        self.rebuild()
        tools = self.bind(max_page_size=2)
        ahri = next(doc for doc in self.snapshot.documents if doc.entity.entity_key == "ahri")
        general = next(doc for doc in self.snapshot.documents if doc.entity.namespace == "concepts")
        for code, args in (
            ("INVALID_FILTER", {"document_id": "bogus"}),
            ("UNKNOWN_DOCUMENT", {"document_id": "gdoc-" + "0" * 32}),
            ("TOPIC_REQUIRES_DOCUMENT", {"topic_id": general.topics[0].topic_id}),
            ("UNKNOWN_TOPIC", {"document_id": general.document_id, "topic_id": ahri.topics[0].topic_id}),
            ("UNKNOWN_ENTITY", {"entity_namespace": "champions", "entity_key": "wave-control"}),
            ("UNKNOWN_DOMAIN", {"domain_key": "missing"}),
            ("SCOPE_MISMATCH", {"document_id": general.document_id, "domain_key": ahri.domain_key}),
            ("SCOPE_MISMATCH", {"document_id": general.document_id, "entity_key": "ahri"}),
        ):
            with self.subTest(code=code, args=args):
                self.assert_code(code, tools.search, "wave", limit=2, **args)
        for limit in (True, 0, 3, 1.0):
            with self.subTest(limit=limit):
                self.assert_code("INVALID_LIMIT", tools.search, "wave", limit=limit)
                self.assert_code("INVALID_LIMIT", tools.inspect_context, limit=limit)
                self.assert_code("INVALID_LIMIT", tools.follow_relations, identity(1), limit=limit)
                self.assert_code("INVALID_LIMIT", tools.get_provenance, identity(1), limit=limit)
        for offset in (True, -1, 0.0):
            self.assert_code("INVALID_OFFSET", tools.inspect_context, limit=1, offset=offset)
            self.assert_code("INVALID_OFFSET", tools.follow_relations, identity(1), limit=1, offset=offset)
            self.assert_code("INVALID_OFFSET", tools.get_provenance, identity(1), limit=1, offset=offset)
        self.assert_code("INVALID_REFERENCE", tools.get_unit, "invented")
        self.assert_code("UNKNOWN_REFERENCE", tools.get_unit, identity(999))
        self.assert_code("INVALID_QUERY", tools.search, " ", limit=1)
        self.assert_code("QUERY_CAPACITY", tools.search, "x" * 100, limit=1)
        self.assertEqual(self.embedding.queries, [])

    def test_ordinary_no_match_empty_gold_and_embedding_failure_distinct(self):
        self.rebuild()
        tools = self.bind()
        self.assertEqual(tools.search("wave", limit=2, entity_key="ahri", domain_key="tempo").matches, ())
        self.assertEqual(self.embedding.queries, [])
        self.embedding.fail = True
        error = self.assert_code("EMBEDDING_FAILED", tools.search, "wave", limit=2)
        self.assertNotIn("private-query", str(error))
        self.embedding.fail = False
        self.gold = GoldConfig(self.root / "empty")
        initialize_gold_store(self.gold)
        self.rebuild()
        empty = self.bind()
        self.assertEqual(empty.search("anything", limit=1).matches, ())
        self.assertEqual(empty.inspect_context(limit=1).entries, ())
        self.assert_code("UNKNOWN_REFERENCE", empty.get_unit, identity(1))

    def test_pinned_session_and_explicit_matching_older_pair_survive_publication(self):
        self.rebuild()
        old_gold = load_gold_snapshot(self.gold)
        old_index = self.open(loaded=old_gold)
        prior = open_retrieval_tools(old_gold, old_index, max_page_size=3)
        changed = self.change_title()
        self.sync()
        current = self.bind()
        kept = open_retrieval_tools(old_gold, old_index, max_page_size=3)
        self.assertNotEqual(prior.snapshot_reference, current.snapshot_reference)
        self.assertNotEqual(prior.generation, current.generation)
        self.assertEqual((kept.snapshot_reference, kept.generation), (prior.snapshot_reference, prior.generation))
        old = next(doc for doc in old_gold.snapshot.documents if doc.document_id == changed.document_id)
        for tools, expected in ((prior, old), (kept, old), (current, changed)):
            view = tools.get_unit(expected.units[0].knowledge_id)
            self.assertEqual((view.document_title, view.document_version), (expected.title, expected.document_version))
            result = tools.search("wave", document_id=expected.document_id, limit=1)
            self.assertEqual(result.snapshot_reference, tools.snapshot_reference)
            self.assertEqual(result.matches[0].unit.document_version, expected.document_version)
        with self.assertRaises(FrozenInstanceError):
            prior.max_page_size = 100

    def test_tools_do_not_require_catalog_discovery_or_read_or_write_stores(self):
        enable_gold_integration_history(self.gold)
        self.rebuild()
        loaded = load_gold_snapshot(self.gold)
        pinned = self.open(loaded=loaded)
        before = files(self.root)
        with ExitStack() as stack:
            for name in (
                "sqlite3.connect", "socket.create_connection", "socket.getaddrinfo",
                "league_knowledge_platform.gold_store._read_selection",
                "league_knowledge_platform.gold_store.publish_gold_snapshot",
                "league_knowledge_platform.retrieval_index.rebuild_retrieval_index",
                "league_knowledge_platform.retrieval_index.synchronize_retrieval_index",
                "league_knowledge_platform.knowledge_catalog.build_knowledge_catalog",
            ):
                stack.enter_context(patch(name, side_effect=AssertionError(name)))
            tools = open_retrieval_tools(loaded, pinned, max_page_size=2)
            result = tools.search("wave", limit=1)
            knowledge_id = result.matches[0].knowledge_id
            tools.get_unit(knowledge_id)
            tools.get_provenance(knowledge_id, limit=1)
            tools.follow_relations(knowledge_id, limit=1)
            self.assertTrue(tools.inspect_context(limit=1).entries)
        self.assertEqual(files(self.root), before)
