"""Deterministic complete structural context, independent of models and indexing."""

from dataclasses import FrozenInstanceError, fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from league_knowledge_platform import GoldEntity, GoldSnapshot
from league_knowledge_platform.gold_store import GoldSnapshotReference, LoadedGoldSnapshot
from league_knowledge_platform.knowledge_catalog import (
    CATALOG_CONTRACT_VERSION, CATALOG_SCHEMA_VERSION, KnowledgeCatalog, KnowledgeCatalogError,
    build_knowledge_catalog, encode_knowledge_catalog, require_catalog_snapshot,
)
from gold_document_fixtures import document, topic
from test_gold_inspection import inspection_snapshot
from test_gold_models import identity, unit


def loaded(snapshot=None, *, number=1):
    return LoadedGoldSnapshot(GoldSnapshotReference(f"{number:032x}", "a" * 64),
                              inspection_snapshot() if snapshot is None else snapshot)


def documents(catalog):
    return {d.document_id: (e.entity, d) for e in catalog.entities for d in e.documents}


class KnowledgeCatalogTests(unittest.TestCase):
    def test_complete_representation_matches_every_canonical_member_and_order(self):
        source = loaded()
        catalog = build_knowledge_catalog(source)
        self.assertEqual(catalog.snapshot_reference, source.reference)
        self.assertIs(catalog.complete, True)
        projected = documents(catalog)
        self.assertEqual(set(projected), {d.document_id for d in source.snapshot.documents})
        for canonical in source.snapshot.documents:
            entity, doc = projected[canonical.document_id]
            self.assertEqual(entity, canonical.entity)
            self.assertEqual((doc.document_version, doc.title, doc.domain_key),
                             (canonical.document_version, canonical.title, canonical.domain_key))
            self.assertEqual(tuple(t.topic_id for t in doc.topics), tuple(t.topic_id for t in canonical.topics))
            for a, b in zip(doc.topics, canonical.topics):
                self.assertEqual((a.title, a.position, a.knowledge_ids),
                                 (b.title, b.position, tuple(p.knowledge_id for p in b.units)))
            self.assertEqual(doc.historical_knowledge_ids,
                             tuple(u.knowledge_id for u in canonical.historical_units))

    def test_topic_collisions_and_duplicate_titles_retain_document_qualified_membership(self):
        a = document(topics=(topic(1, (1,), title="Same title"),), units=(unit(1),))
        b = replace(document(2, topics=(topic(1, (2,), title="Same title"),), units=(unit(2),)), title=a.title)
        catalog = build_knowledge_catalog(loaded(GoldSnapshot((b, a))))
        refs = {(d.document_id, t.topic_id): t.knowledge_ids
                for e in catalog.entities for d in e.documents for t in d.topics}
        self.assertEqual(refs, {(a.document_id, topic().topic_id): (identity(1),),
                                (b.document_id, topic().topic_id): (identity(2),)})

    def test_differing_entity_labels_are_preserved_with_documents(self):
        a = document(topics=(topic(1, (1,)),), units=(unit(1),))
        b = replace(document(2, topics=(topic(2, (2,)),), units=(unit(2),)),
                    entity=GoldEntity("champions", "ahri", "Alternate label"))
        catalog = build_knowledge_catalog(loaded(GoldSnapshot((b, a))))
        self.assertEqual([(e.entity.display_name, tuple(d.document_id for d in e.documents))
                          for e in catalog.entities], [("Ahri", (a.document_id,)), ("Alternate label", (b.document_id,))])

    def test_unrelated_general_document_is_present_without_champion_discovery(self):
        a = document(topics=(topic(1, (1,)),), units=(unit(1),))
        b = replace(document(2, topics=(topic(1, (2,), title="Wave Management"),), units=(unit(2),)),
                    title="Wave Management", entity=GoldEntity("concepts", "waves", "Waves"))
        catalog = build_knowledge_catalog(loaded(GoldSnapshot((a, b))))
        self.assertEqual(documents(catalog)[b.document_id][1].title, "Wave Management")
        self.assertEqual(tuple(t.knowledge_ids for t in documents(catalog)[b.document_id][1].topics), ((identity(2),),))

    def test_exact_unicode_labels_and_noncontiguous_positions_are_retained(self):
        title = '  Cafe\u0301 / 雪 "label" & <heading>  '
        a = replace(document(topics=(topic(1, (1,), title=title, position=9),), units=(unit(1),)),
                    title=title, entity=GoldEntity("concepts", "unicode", title))
        catalog = build_knowledge_catalog(loaded(GoldSnapshot((a,))))
        entity, doc = documents(catalog)[a.document_id]
        self.assertEqual((entity.display_name, doc.title, doc.topics[0].title), (title, title, title))
        self.assertEqual(doc.topics[0].position, 9)
        self.assertIn("Cafe\u0301".encode(), encode_knowledge_catalog(catalog))
        self.assertNotIn("Café".encode(), encode_knowledge_catalog(catalog))

    def test_historical_ids_have_no_fabricated_topic_membership(self):
        catalog = build_knowledge_catalog(loaded())
        active = {i for e in catalog.entities for d in e.documents for t in d.topics for i in t.knowledge_ids}
        historical = {i for e in catalog.entities for d in e.documents for i in d.historical_knowledge_ids}
        self.assertEqual(historical, {identity(6), identity(7)})
        self.assertFalse(active & historical)

    def test_empty_catalog_is_explicit_complete_and_snapshot_bound(self):
        source = loaded(GoldSnapshot())
        catalog = build_knowledge_catalog(source)
        value = json.loads(encode_knowledge_catalog(catalog))
        self.assertEqual(value, {"catalog_schema_version": 1, "catalog_contract_version": 1,
            "complete": True, "snapshot_reference": {"storage_id": source.reference.storage_id,
            "manifest_sha256": source.reference.manifest_sha256}, "entities": []})

    def test_catalog_contains_no_bodies_provenance_or_hidden_loaded_snapshot(self):
        source = loaded()
        catalog = build_knowledge_catalog(source)
        payload = encode_knowledge_catalog(catalog)
        for doc in source.snapshot.documents:
            for u in doc.units + doc.historical_units:
                self.assertNotIn(u.content.encode(), payload)
        self.assertFalse({"content", "provenance", "relations", "snapshot", "_loaded"} &
                         {f.name for f in fields(catalog)})
        def visit(value):
            if isinstance(value, dict):
                self.assertFalse({"content", "provenance", "summary", "description", "relations"} & value.keys())
                for v in value.values(): visit(v)
            elif isinstance(value, list):
                for v in value: visit(v)
        visit(json.loads(payload))

    def test_reordered_canonical_construction_has_identical_bytes_and_digest(self):
        source = loaded()
        alternate = replace(source, snapshot=GoldSnapshot(tuple(reversed(source.snapshot.documents))))
        a, b = build_knowledge_catalog(source), build_knowledge_catalog(alternate)
        self.assertEqual(a, b)
        self.assertEqual(encode_knowledge_catalog(a), encode_knowledge_catalog(b))
        self.assertEqual(a.sha256, b.sha256)

    def test_encoding_is_compact_utf8_json_with_exact_envelope_and_digest(self):
        catalog = build_knowledge_catalog(loaded())
        payload = encode_knowledge_catalog(catalog)
        self.assertEqual(payload[-1:], b"\n")
        self.assertEqual(payload.count(b"\n"), 1)
        self.assertEqual(catalog.byte_length, len(payload))
        self.assertEqual(catalog.sha256, sha256(payload).hexdigest())
        self.assertEqual(set(json.loads(payload)), {"catalog_schema_version", "catalog_contract_version",
                                                   "snapshot_reference", "complete", "entities"})

    def test_repeated_queries_reuse_object_and_bytes_without_loading_building_or_serializing(self):
        source = loaded()
        catalog = build_knowledge_catalog(source)
        payload = encode_knowledge_catalog(catalog)
        with patch("league_knowledge_platform.knowledge_catalog.load_gold_snapshot", side_effect=AssertionError), \
             patch("league_knowledge_platform.knowledge_catalog.validate_gold_snapshot", side_effect=AssertionError), \
             patch("league_knowledge_platform.knowledge_catalog.json.dumps", side_effect=AssertionError), \
             patch("league_knowledge_platform.knowledge_catalog.sha256", side_effect=AssertionError):
            for _ in range(100):
                self.assertIs(require_catalog_snapshot(catalog, source.reference), catalog)
                self.assertIs(encode_knowledge_catalog(catalog), payload)
                self.assertEqual(catalog.byte_length, len(payload))

    def test_reuse_rejects_both_reference_components_independently(self):
        source = loaded()
        catalog = build_knowledge_catalog(source)
        for reference in (replace(source.reference, storage_id="b" * 32),
                          replace(source.reference, manifest_sha256="b" * 64)):
            with self.subTest(reference=reference), self.assertRaises(KnowledgeCatalogError) as caught:
                require_catalog_snapshot(catalog, reference)
            self.assertEqual(caught.exception.code, "SNAPSHOT_MISMATCH")

    def test_public_values_are_deeply_immutable(self):
        catalog = build_knowledge_catalog(loaded())
        for value, name, replacement in ((catalog, "complete", False),
            (catalog.snapshot_reference, "storage_id", "b" * 32),
            (catalog.entities[0].entity, "display_name", "Changed"),
            (catalog.entities[0].documents[0], "title", "Changed"),
            (catalog.entities[0].documents[0].topics[0], "title", "Changed")):
            with self.subTest(name=name), self.assertRaises(FrozenInstanceError):
                setattr(value, name, replacement)
        self.assertIsInstance(catalog.entities, tuple)
        self.assertIsInstance(catalog.entities[0].documents[0].topics[0].knowledge_ids, tuple)

    def test_invalid_inputs_versions_and_incomplete_values_fail_explicitly(self):
        good = build_knowledge_catalog(loaded())
        for changes in ({"catalog_schema_version": True}, {"catalog_schema_version": 2},
            {"catalog_contract_version": 0}, {"complete": False}, {"complete": 1},
            {"snapshot_reference": None}, {"entities": []}, {"entities": ("private-label",)}):
            with self.subTest(changes=changes), self.assertRaises(KnowledgeCatalogError) as caught:
                replace(good, **changes)
            self.assertNotIn("private-label", str(caught.exception))
        for bad in (None, True, GoldSnapshot(), loaded().snapshot):
            with self.subTest(bad=type(bad)), self.assertRaises(KnowledgeCatalogError):
                build_knowledge_catalog(bad)
        with self.assertRaises(KnowledgeCatalogError): require_catalog_snapshot(good, None)
        with self.assertRaises(KnowledgeCatalogError): require_catalog_snapshot(None, loaded().reference)
        with self.assertRaises(KnowledgeCatalogError): encode_knowledge_catalog(None)

    def test_duplicate_coverage_and_empty_containers_cannot_be_claimed_complete(self):
        good = build_knowledge_catalog(loaded())
        group = good.entities[0]
        doc = group.documents[0]
        for groups in ((group, group), (replace(group, documents=()),),
            (replace(group, documents=(doc, doc)),),
            (replace(group, documents=(replace(doc, topics=()),)),),
            (replace(group, documents=(replace(doc, topics=(replace(doc.topics[0], knowledge_ids=()),)),)),)):
            with self.subTest(groups=len(groups)), self.assertRaises(KnowledgeCatalogError):
                replace(good, entities=groups)

    def test_structurally_invalid_snapshot_is_not_partial_or_empty_success(self):
        a = document(topics=(topic(1, (1,)),), units=(unit(1),))
        b = document(2, topics=(topic(2, (1,)),), units=(unit(1),))
        with self.assertRaises(KnowledgeCatalogError) as caught:
            build_knowledge_catalog(loaded(GoldSnapshot((a, b))))
        self.assertEqual(caught.exception.code, "INVALID_SNAPSHOT")

    def test_resource_failure_is_explicit_without_partial_catalog(self):
        with patch("league_knowledge_platform.knowledge_catalog.json.dumps", side_effect=MemoryError):
            with self.assertRaises(KnowledgeCatalogError) as caught:
                build_knowledge_catalog(loaded())
        self.assertEqual(caught.exception.code, "RESOURCE_EXHAUSTED")

    def test_large_hierarchy_is_not_ranked_filtered_or_truncated(self):
        count = 1100
        docs = tuple(replace(document(n, topics=(topic(n, (n,), title="Repeated topic"),), units=(unit(n),)),
                             title="Repeated document") for n in range(1, count + 1))
        catalog = build_knowledge_catalog(loaded(GoldSnapshot(docs)))
        self.assertEqual(len(documents(catalog)), count)
        value = json.loads(encode_knowledge_catalog(catalog))
        self.assertEqual(sum(len(e["documents"]) for e in value["entities"]), count)
        self.assertEqual(sum(len(t["knowledge_ids"]) for e in value["entities"]
                             for d in e["documents"] for t in d["topics"]), count)

    def test_process_hash_randomization_does_not_change_encoding(self):
        script = '''from pathlib import Path
from league_knowledge_platform import decode_gold_document_pair, GoldSnapshot
from league_knowledge_platform.gold_store import LoadedGoldSnapshot, GoldSnapshotReference
from league_knowledge_platform.knowledge_catalog import build_knowledge_catalog
p=Path("tests/fixtures/gold_documents/laning")
d=decode_gold_document_pair(p.with_suffix(".md").read_bytes(),p.with_suffix(".meta.json").read_bytes())
print(build_knowledge_catalog(LoadedGoldSnapshot(GoldSnapshotReference("1"*32,"a"*64),GoldSnapshot((d,)))).sha256)
'''
        results = [subprocess.check_output([sys.executable, "-B", "-c", script],
            cwd=Path(__file__).resolve().parents[1], env={**os.environ, "PYTHONHASHSEED": seed}) for seed in ("1", "42")]
        self.assertEqual(results[0], results[1])

    def test_public_package_exports_catalog_api(self):
        import league_knowledge_platform as package
        for name in ("KnowledgeCatalog", "KnowledgeCatalogError", "CATALOG_SCHEMA_VERSION", "CATALOG_CONTRACT_VERSION",
                     "build_knowledge_catalog", "generate_knowledge_catalog", "encode_knowledge_catalog", "require_catalog_snapshot"):
            self.assertIn(name, package.__all__)
            self.assertTrue(hasattr(package, name))
        self.assertEqual((CATALOG_SCHEMA_VERSION, CATALOG_CONTRACT_VERSION), (1, 1))


if __name__ == "__main__":
    unittest.main()
