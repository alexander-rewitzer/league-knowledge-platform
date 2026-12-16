"""Offline contract coverage for direct source extraction alongside audited Gold."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import league_knowledge_platform as core
from league_knowledge_platform import _bronze_filesystem as fs
from retrieval_fixtures import FakeEmbedding
from section_validation_fixtures import FakeExtractor, response
from segmentation_http_fixtures import bronze_bytes, source as silver_fixture
from test_gold_provenance import source_workspace
from test_simple_gold import ScriptedBlocks, block


class ExtractedSourceKnowledgeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.configs, self.path, _ = source_workspace(self.root / "B", "B", audited=False)
        self.bronze = core.BronzeConfig(self.root / "B" / "bronze")
        self.gold = core.GoldConfig(self.root / "gold")
        core.initialize_gold_integration_store(self.gold)

    def prepare(self, extractor=None):
        return core.prepare_extracted_source_knowledge(
            "B", extraction_capability=extractor, bronze_config=self.bronze, **self.configs)

    def integrate(self, agent=None):
        return core.integrate_source_knowledge("B", agent=agent, gold_config=self.gold,
                                               bronze_config=self.bronze, **self.configs)

    def test_mixed_formats_incremental_index_timestamp_and_fresh_replay(self):
        audited_configs, audited_path, _ = source_workspace(self.root / "A", "A")
        audited_bytes = audited_path.read_bytes()
        idea = "Preserve Charm against Zed."
        first = core.integrate_source_knowledge("A", gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "A" / "bronze"),
            agent=ScriptedBlocks(lambda q: [block(idea, q["items"][0]["id"])], []), **audited_configs)
        baseline = core.load_gold_snapshot(self.gold)
        original, = baseline.snapshot.documents[0].units
        index = core.RetrievalIndexConfig(self.root / "index.sqlite3")
        embedding = FakeEmbedding()
        old_index = core.rebuild_retrieval_index(embedding, gold_config=self.gold, index_config=index)

        same_statement = "Keep the timing and conditions on the source-backed decision."
        extractor = FakeExtractor([response(same_statement, spans=((0, 3),)),
                                   response(same_statement, spans=((6, 9),))])
        with (patch("league_knowledge_platform.section_validation.evaluate_section", side_effect=AssertionError("Judge")),
              patch("league_knowledge_platform.source_audit.evaluate_source_candidate", side_effect=AssertionError("Audit"))):
            prepared = self.prepare(extractor)
        self.assertEqual(len(extractor.calls), 2)
        self.assertTrue(all(call.refinement is None for call in extractor.calls))
        self.assertFalse(self.configs["section_validation_config"].root.exists())
        self.assertEqual(prepared.artifact, core.load_source_knowledge("B", **self.configs))
        items = prepared.artifact.candidate.items
        self.assertEqual([(i.item_id, i.statement, i.derived_from[0].section_id, i.derived_from[0].item_id) for i in items],
                         [("source-item-000001", same_statement, "section-000001", "item-000001"),
                          ("source-item-000002", same_statement, "section-000002", "item-000001")])
        body = json.loads(self.path.read_bytes())
        self.assertEqual(body["preparation_method"], "EXTRACTION_ONLY")
        self.assertFalse({"rounds", "validated_sections", "audit_metadata"} & body.keys())
        before = core.load_gold_history(self.gold)
        with self.assertRaises(core.GoldHistoryError) as malformed:
            self.integrate(ScriptedBlocks(lambda q: [block("Wrong section.", items[1].item_id)]))
        self.assertEqual(malformed.exception.code, "INVALID_SOURCE_REFERENCES")
        self.assertEqual(core.load_gold_history(self.gold), before)

        second = self.integrate(ScriptedBlocks(lambda q: [block(idea, q["items"][0]["id"])],
                            lambda q: [block("Watch the opponent's engage window.", q["items"][0]["id"])]))
        selected = core.load_gold_snapshot(self.gold)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (first.integration, second.integration))
        self.assertEqual([(r.source_reference.schema_version, r.source_reference.audit_contract_version)
                          for r in (first.integration, second.integration)], [(1, 1), (2, 0)])
        supported = next(u for u in selected.snapshot.documents[0].units if u.knowledge_id == original.knowledge_id)
        self.assertEqual(replace(supported, provenance=original.provenance), original)
        self.assertEqual(len(selected.snapshot.documents[0].units), 2)
        self.assertEqual({p.source_knowledge_artifact.source_id for p in supported.provenance}, {"A", "B"})
        self.assertEqual(audited_path.read_bytes(), audited_bytes)

        original_bronze = core.decode_bronze_artifact(core.canonical_bronze_path("B", self.bronze).read_bytes())
        by_index = {x["source_index"]: x["start_seconds"] for x in original_bronze["transcript"]["segments"]}
        self.assertEqual([by_index[i.evidence[0].spans[0].first_source_index] for i in items], ["0", "2"])
        self.assertEqual(core.require_catalog_snapshot(core.build_knowledge_catalog(selected), selected.reference).snapshot_reference,
                         selected.reference)
        synced = core.synchronize_retrieval_index(embedding, gold_config=self.gold, index_config=index)
        self.assertEqual(synced.snapshot_reference, selected.reference)
        self.assertNotEqual(synced.generation, old_index.generation)
        self.assertEqual(core.open_retrieval_index(selected, embedding, index_config=index).snapshot_reference, selected.reference)

        before = {p: p.read_bytes() for p in self.gold.root.rglob("*") if p.is_file()}
        script = """
import sys
from pathlib import Path
import league_knowledge_platform as core
root = Path(sys.argv[1])
for video in ("A", "B"):
    source = root / video
    result = core.integrate_source_knowledge(video, gold_config=core.GoldConfig(root / "gold"),
        bronze_config=core.BronzeConfig(source / "bronze"), silver_config=core.SilverConfig(source / "silver"),
        segmentation_config=core.SegmentationConfig(source / "sections"),
        section_validation_config=core.SectionValidationConfig(source / "validated"),
        config=core.SourceAuditConfig(source / "source-knowledge"))
    assert result.reused
    print(result.integration.integration_id)
"""
        restarted = subprocess.run([sys.executable, "-B", "-c", script, str(self.root)], check=True,
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(restarted.stdout.splitlines(), [first.integration.integration_id, second.integration.integration_id])
        self.assertEqual({p: p.read_bytes() for p in self.gold.root.rglob("*") if p.is_file()}, before)

    def test_late_technical_failure_and_out_of_section_span_publish_neither_source_nor_gold(self):
        before = core.load_gold_history(self.gold)
        for failure, error in ((core.ExtractionCapabilityError("TIMEOUT", retryable=True), core.ExtractionCapabilityError),
                               (response("Wrong section span.", spans=((0, 3),)), core.ExtractionValidationError)):
            with self.subTest(error=error.__name__):
                extractor = FakeExtractor([response("Checked source statement.", spans=((0, 3),)), failure])
                with self.assertRaises(error):
                    self.prepare(extractor)
                self.assertEqual(len(extractor.calls), 2)
                self.assertFalse(self.path.exists())
                self.assertEqual(core.load_gold_history(self.gold), before)

    def test_durable_empty_is_reused_and_has_no_successful_gold_history(self):
        empty = response()
        extractor = FakeExtractor([empty, empty])
        before = core.load_gold_history(self.gold)
        prepared = self.prepare(extractor)
        blob = self.path.read_bytes()
        self.assertEqual(prepared.artifact.outcome, core.SourceKnowledgeOutcome.NO_SOURCE_KNOWLEDGE)
        self.assertEqual(len(extractor.calls), 2)
        unused = FakeExtractor([])
        reused = self.prepare(unused)
        self.assertFalse(reused.created)
        self.assertEqual(unused.calls, [])
        self.assertEqual(reused.artifact, prepared.artifact)
        self.assertEqual(self.path.read_bytes(), blob)
        agent = ScriptedBlocks()
        self.assertIsInstance(self.integrate(agent), core.NoUsefulGoldKnowledge)
        self.assertEqual(agent.requests, [])
        self.assertEqual(core.load_gold_history(self.gold), before)

    def test_original_timestamp_lineage_is_required_before_extraction_and_through_publication(self):
        bronze_path = core.canonical_bronze_path("B", self.bronze)
        original = bronze_path.read_bytes()
        bronze_path.write_bytes(original + b" ")
        extractor = FakeExtractor([])
        with self.assertRaises(core.SourceAuditIntegrityError) as caught:
            self.prepare(extractor)
        self.assertEqual(caught.exception.kind, "INPUT_EVIDENCE_CHANGED")
        self.assertEqual(extractor.calls, [])
        bronze_path.write_bytes(original)

        class ChangedBronze(FakeExtractor):
            def extract(self, request):
                result = super().extract(request)
                if len(self.calls) == 2:
                    bronze_path.write_bytes(original + b" ")
                return result

        extractor = ChangedBronze([response("Checked statement."), response()])
        with self.assertRaises(core.SourceAuditIntegrityError) as caught:
            self.prepare(extractor)
        self.assertEqual(caught.exception.kind, "UPSTREAM_CHANGED")
        self.assertFalse(self.path.exists())
        self.assertEqual(core.load_gold_history(self.gold).integrations, ())

    def test_valid_empty_section_can_coexist_with_useful_sibling(self):
        result = self.prepare(FakeExtractor([response(), response("Checked sibling statement.", spans=((6, 9),))]))
        item, = result.artifact.candidate.items
        self.assertEqual(item.derived_from[0].section_id, "section-000002")
        good = self.integrate(ScriptedBlocks(lambda q: [block("A useful block.", q["items"][0]["id"])]))
        self.assertFalse(good.reused)
        self.assertEqual(len(core.load_gold_history(self.gold).integrations), 1)

    def test_invalid_stored_section_identity_and_spans_fail_closed(self):
        self.prepare(FakeExtractor([response("Checked source statement.", spans=((0, 3),)), response("Checked sibling statement.", spans=((6, 9),))]))
        original = self.path.read_bytes()
        before = core.load_gold_history(self.gold)
        for change in (lambda d: d["sections"][0].update(section_id="section-000003"),
                       lambda d: d["sections"][0]["items"][0]["evidence"][0]["spans"][0].update(last_source_index=6),
                       lambda d: d["sections"].pop(),
                       lambda d: d["source"].update(video_id="A")):
            doc = json.loads(original)
            change(doc)
            tampered = json.dumps(doc).encode()
            self.path.write_bytes(tampered)
            with self.assertRaises(core.SourceKnowledgeContractError):
                self.prepare(FakeExtractor([]))
            with self.assertRaises(core.GoldHistoryError):
                self.integrate(ScriptedBlocks())
            self.assertEqual(self.path.read_bytes(), tampered)
            self.assertEqual(core.load_gold_history(self.gold), before)

    def test_source_stage_failure_does_not_publish_staged_extraction(self):
        with (patch.object(fs, "publish", side_effect=OSError("test boundary")),
              self.assertRaises(core.SourceKnowledgeFilesystemError)):
            self.prepare(FakeExtractor([response("Checked source statement.", spans=((0, 3),)), response()]))
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_visible_source_after_publication_error_requires_durability_before_reuse(self):
        publish = fs.publish

        def visible_then_interrupted(temporary, final):
            publish(temporary, final)
            raise OSError("publication interrupted after file became visible")

        extractor = FakeExtractor([response("A supported statement."), response()])
        with (patch.object(fs, "publish", side_effect=visible_then_interrupted),
              self.assertRaises(core.SourceKnowledgeFilesystemError)):
            self.prepare(extractor)
        content = self.path.read_bytes()
        unused = FakeExtractor([])
        with (patch.object(fs, "confirm_durable", side_effect=OSError("test boundary")) as confirm,
              self.assertRaises(core.SourceKnowledgeFilesystemError) as caught):
            self.prepare(unused)
        self.assertEqual(caught.exception.kind, "ARTIFACT_DURABILITY")
        confirm.assert_called_once_with(self.path)

        with patch.object(fs, "confirm_durable", wraps=fs.confirm_durable) as confirm:
            recovered = self.prepare(unused)
        confirm.assert_called_once_with(self.path)
        self.assertFalse(recovered.created)
        self.assertEqual(unused.calls, [])
        self.assertEqual(self.path.read_bytes(), content)
        self.assertEqual(core.load_gold_history(self.gold).integrations, ())

    def test_new_gold_commit_requires_durable_source_in_both_formats(self):
        confirm_durable = fs.confirm_durable

        def proposal(request):
            return [block("A supported statement.", request["items"][0]["id"])]

        for audited in (False, True):
            with self.subTest(audited=audited):
                root = self.root / ("audited-source" if audited else "extracted-source")
                bronze = core.BronzeConfig(root / "bronze")
                gold = core.GoldConfig(root / "gold")
                core.initialize_gold_integration_store(gold)
                source_path = core.canonical_source_knowledge_path("B", core.SourceAuditConfig(root / "source-knowledge"))

                def fail_source_flush(path):
                    if path == source_path:
                        raise OSError("test boundary")
                    confirm_durable(path)

                with patch.object(fs, "confirm_durable", side_effect=fail_source_flush):
                    if audited:
                        with self.assertRaises(core.SourceKnowledgeFilesystemError):
                            source_workspace(root, "B")
                        # The failed publisher has already written all upstream artifacts.
                        configs = {
                            "silver_config": core.SilverConfig(root / "silver"),
                            "segmentation_config": core.SegmentationConfig(root / "sections"),
                            "section_validation_config": core.SectionValidationConfig(root / "validated"),
                            "config": core.SourceAuditConfig(root / "source-knowledge"),
                        }
                    else:
                        configs, _, _ = source_workspace(root, "B", audited=False)
                        with self.assertRaises(core.SourceKnowledgeFilesystemError):
                            core.prepare_extracted_source_knowledge("B", bronze_config=bronze, **configs,
                                extraction_capability=FakeExtractor([response("A supported statement."), response()]))

                source_bytes = source_path.read_bytes()
                before = core.load_gold_history(gold)
                before_gold = core.load_gold_snapshot(gold)
                prepared = core.prepare_gold_integration("B", agent=ScriptedBlocks(proposal, []),
                                                         gold_config=gold, bronze_config=bronze, **configs)
                self.assertEqual(prepared.source_reference.schema_version, 1 if audited else 2)

                def commit():
                    return core.commit_prepared_integration(prepared, gold_config=gold, bronze_config=bronze, **configs)

                def integrate(agent):
                    return core.integrate_source_knowledge("B", agent=agent, gold_config=gold,
                                                           bronze_config=bronze, **configs)

                for entry, operation in (("prepared", commit), ("direct", lambda: integrate(ScriptedBlocks(proposal, [])))):
                    with self.subTest(entry=entry):
                        with (patch.object(fs, "confirm_durable", side_effect=OSError("test boundary")) as confirm,
                              self.assertRaises(core.GoldHistoryError) as caught):
                            operation()
                        confirm.assert_called_once_with(source_path)
                        self.assertEqual(caught.exception.code, "SOURCE_ARTIFACT_DURABILITY")
                        self.assertEqual(core.load_gold_snapshot(gold), before_gold)
                        self.assertEqual(core.load_gold_history(gold), before)
                        self.assertEqual(source_path.read_bytes(), source_bytes)

                with patch.object(fs, "confirm_durable", wraps=confirm_durable) as confirm:
                    result = commit()
                confirm.assert_called_once_with(source_path)
                selected = core.load_gold_history(gold)
                with patch.object(fs, "confirm_durable", side_effect=AssertionError("Read-only replay")) as confirm:
                    replay = integrate(ScriptedBlocks())
                    prepared_replay = commit()
                confirm.assert_not_called()
                for reused in (replay, prepared_replay):
                    self.assertTrue(reused.reused)
                    self.assertEqual(reused.integration, result.integration)
                self.assertEqual(core.load_gold_history(gold), selected)
                self.assertEqual(source_path.read_bytes(), source_bytes)

    def test_stored_provenance_versions_require_integers_before_gold_commit(self):
        self.prepare(FakeExtractor([response("A supported statement."), response()]))
        source_bytes = self.path.read_bytes()
        before = core.load_gold_history(self.gold)
        version_paths = (
            ("segmentation", "schema_version"), ("silver", "schema_version"), ("bronze", "schema_version"),
            ("segmentation_contract_version",), ("cleaning_rule_version",),
        )
        for field in version_paths:
            for value in (True, 1.0):
                with self.subTest(field=field, value=value):
                    document = json.loads(source_bytes)
                    provenance = document["provenance"]
                    if len(field) == 2:
                        provenance = provenance[field[0]]
                    provenance[field[-1]] = value
                    self.path.write_bytes(json.dumps(document).encode())
                    with self.assertRaises(core.SourceKnowledgeContractError):
                        core.load_source_knowledge("B", **self.configs)
                    with self.assertRaises(core.GoldHistoryError) as caught:
                        self.integrate(ScriptedBlocks())
                    self.assertEqual(caught.exception.code, "EXTRACTED_SOURCE_SCHEMA_OR_EVIDENCE")
                    self.assertEqual(core.load_gold_history(self.gold), before)

    def test_no_segmentable_checkpoint_is_terminal_without_source_publication(self):
        silver = silver_fixture("", "", "")
        video = silver["source"]["video_id"]
        other_silver = core.SilverConfig(self.root / "terminal-silver")
        other_seg = core.SegmentationConfig(self.root / "terminal-seg")
        source_config = core.SourceAuditConfig(self.root / "terminal-source")
        silver_blob = bronze_bytes(silver)
        segmented = core.construct_segmentation_artifact(silver, silver_sha256=sha256(silver_blob).hexdigest())
        for path, data in ((core.canonical_silver_path(video, other_silver), silver_blob),
                           (core.canonical_segmentation_path(video, other_seg), bronze_bytes(segmented))):
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
        unused = FakeExtractor([])
        self.assertIsNone(core.prepare_extracted_source_knowledge(video, extraction_capability=unused,
            silver_config=other_silver, segmentation_config=other_seg, config=source_config))
        self.assertEqual(unused.calls, [])
        self.assertFalse(core.canonical_source_knowledge_path(video, source_config).exists())
