"""Canonical read-only generation, snapshot lifetime and explicit storage failure."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    GoldConfig, GoldSnapshot, GoldStorageError, initialize_gold_store,
    load_gold_snapshot, publish_gold_snapshot, stage_gold_snapshot, enable_gold_integration_history,
)
from league_knowledge_platform.knowledge_catalog import (
    KnowledgeCatalogError, build_knowledge_catalog, encode_knowledge_catalog,
    generate_knowledge_catalog, require_catalog_snapshot,
)
from test_gold_inspection import inspection_snapshot


def tree(root):
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class KnowledgeCatalogIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = GoldConfig(self.root / "gold")
        initialize_gold_store(self.config)

    def publish(self, snapshot, **kwargs):
        base = load_gold_snapshot(self.config).reference
        staged = stage_gold_snapshot(snapshot, config=self.config, base=base, **kwargs)
        return publish_gold_snapshot(staged, config=self.config, expected_base=base)

    def test_generation_reads_full_canonical_snapshot_without_mutation_or_provider_calls(self):
        self.publish(inspection_snapshot())
        for name in ("source-knowledge", "silver", "bronze", "index"):
            path = self.root / name
            path.mkdir()
            (path / "sentinel").write_bytes(b"unchanged")
        before = tree(self.root)
        with patch("socket.create_connection", side_effect=AssertionError("No network")), \
             patch("league_knowledge_platform._gold_filesystem.write_exclusive", side_effect=AssertionError("No writes")):
            catalog = generate_knowledge_catalog(self.config)
        self.assertEqual(before, tree(self.root))
        self.assertEqual(len(catalog.entities), 3)

    def test_empty_canonical_store_returns_complete_empty_catalog(self):
        catalog = generate_knowledge_catalog(self.config)
        self.assertIs(catalog.complete, True)
        self.assertEqual(catalog.entities, ())
        self.assertEqual(catalog.snapshot_reference, load_gold_snapshot(self.config).reference)

    def test_missing_selector_or_store_never_initializes_or_becomes_empty(self):
        for name in ("missing", "uninitialized"):
            config = GoldConfig(self.root / name)
            if name == "uninitialized": config.root.mkdir()
            before = tree(self.root)
            with self.subTest(name=name), self.assertRaises(GoldStorageError):
                generate_knowledge_catalog(config)
            self.assertEqual(before, tree(self.root))
        self.assertFalse((self.root / "missing").exists())

    def test_corrupt_pair_manifest_and_unsupported_selector_fail_without_repair(self):
        self.publish(inspection_snapshot())
        targets = [next(self.config.root.rglob("*.meta.json")), next(
            p for p in self.config.root.rglob("manifest.json") if p.parent.name == load_gold_snapshot(self.config).reference.storage_id),
            self.config.root / "CURRENT.json"]
        for path in targets:
            original = path.read_bytes()
            try:
                path.write_bytes(b'{"store_schema_version":999}')
                before = tree(self.root)
                with self.subTest(path=path.name), self.assertRaises(ValueError):
                    generate_knowledge_catalog(self.config)
                self.assertEqual(before, tree(self.root))
            finally:
                path.write_bytes(original)

    def test_held_catalog_and_snapshot_survive_concurrent_publication_without_reload(self):
        snapshot = inspection_snapshot()
        self.publish(snapshot)
        old = load_gold_snapshot(self.config)
        catalog = build_knowledge_catalog(old)
        payload = encode_knowledge_catalog(catalog)
        doc = snapshot.documents[0]
        changed = replace(doc, title="Changed document", version=replace(doc.version, document_version=2))
        self.publish(GoldSnapshot((changed, *snapshot.documents[1:])))
        newer = generate_knowledge_catalog(self.config)
        self.assertNotEqual(newer.snapshot_reference, catalog.snapshot_reference)
        with patch("league_knowledge_platform.knowledge_catalog.load_gold_snapshot", side_effect=AssertionError):
            self.assertIs(require_catalog_snapshot(catalog, old.reference), catalog)
            self.assertIs(encode_knowledge_catalog(catalog), payload)
            with self.assertRaises(KnowledgeCatalogError):
                require_catalog_snapshot(catalog, newer.snapshot_reference)
        self.assertNotIn(b"Changed document", payload)

    def test_physical_relocation_changes_binding_but_not_structural_catalog(self):
        snapshot = inspection_snapshot()
        self.publish(snapshot)
        old = generate_knowledge_catalog(self.config)
        self.publish(snapshot, routes={d.document_id: d.document_id for d in snapshot.documents})
        new = generate_knowledge_catalog(self.config)
        self.assertEqual(new.entities, old.entities)
        self.assertNotEqual(new.snapshot_reference, old.snapshot_reference)
        with self.assertRaises(KnowledgeCatalogError): require_catalog_snapshot(old, new.snapshot_reference)

    def test_validated_held_snapshot_needs_no_files_to_build_or_reuse_catalog(self):
        self.publish(inspection_snapshot())
        held = load_gold_snapshot(self.config)
        with patch("league_knowledge_platform._gold_filesystem.read_bytes", side_effect=AssertionError("No I/O")):
            catalog = build_knowledge_catalog(held)
            self.assertIs(require_catalog_snapshot(catalog, held.reference), catalog)
            self.assertTrue(encode_knowledge_catalog(catalog))

    def test_coordinated_history_is_validated_without_changes_or_bypass(self):
        self.publish(inspection_snapshot())
        enable_gold_integration_history(self.config)
        before = tree(self.root)
        catalog = generate_knowledge_catalog(self.config)
        self.assertTrue(catalog.entities)
        self.assertEqual(before, tree(self.root))
        history = next((self.config.root / "history").glob("*.json"))
        history.write_bytes(b"corrupt")
        before = tree(self.root)
        with self.assertRaises(GoldStorageError):
            generate_knowledge_catalog(self.config)
        self.assertEqual(before, tree(self.root))


if __name__ == "__main__":
    unittest.main()
