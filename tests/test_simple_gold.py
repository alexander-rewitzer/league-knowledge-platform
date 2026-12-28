"""Offline production path for evidence-backed additive Gold and replay."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import league_knowledge_platform as core
from league_knowledge_platform import _gold_filesystem as fs
from league_knowledge_platform.gold_commit import _GoldWriterSession, _publish_prepared, _source_record
from league_knowledge_platform.gold_history import GoldHistoryReference, coordinated_selector, history_node, history_path
from league_knowledge_platform.gold_history_codec import document as record_document, encode_history
from league_knowledge_platform.retrieval_index import synchronize_retrieval_index, open_retrieval_index
from league_knowledge_platform.retrieval_index_models import RetrievalIndexConfig
from retrieval_fixtures import FakeEmbedding
from selection_http_fixtures import SelectionHTTPAdapter, envelope
from test_gold_provenance import source_workspace


def block(text, *items, placement=None):
    return {"text": text, "source_item_ids": list(items), "placement": placement or {
        "entity": {"namespace": "champion", "key": "ahri", "name": "Ahri"}, "domain": "gameplay", "topic": "Charm"}}


class ScriptedBlocks:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def propose_blocks(self, payload, _):
        self.requests.append(payload)
        step = next(self.steps)
        if callable(step):
            step = step(payload)
        return {"blocks": step}


class SimpleGoldTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.gold = core.GoldConfig(self.root / "gold")
        core.initialize_gold_integration_store(self.gold)
        self.configs = {}
        for source in ("A", "B"):
            self.configs[source], _, _ = source_workspace(self.root / source, source)

    def integrate(self, video, agent=None):
        return core.integrate_source_knowledge(video, agent=agent, gold_config=self.gold,
                                               bronze_config=core.BronzeConfig(self.root / video / "bronze"), **self.configs[video])

    def prepare(self, video, agent):
        return core.prepare_gold_integration(video, agent=agent, gold_config=self.gold,
                                             bronze_config=core.BronzeConfig(self.root / video / "bronze"), **self.configs[video])

    def add(self, text):
        return lambda request: [block(text, request["items"][0]["id"])]

    def test_partial_two_source_reuse_reload_timestamps_and_index(self):
        idea = "Preserve Charm against Zed and avoid wasting it during trades."
        first_agent = ScriptedBlocks(self.add(idea), [])
        first = self.integrate("A", first_agent)
        self.assertIn("Avoid", first_agent.requests[0]["section"].title())
        self.assertEqual(len(first_agent.requests), 2)
        before = core.load_gold_snapshot(self.gold)
        original, = before.snapshot.documents[0].units
        self.assertEqual(original.content, idea)
        self.assertEqual(len(original.provenance), 1)

        def exact_reuse(request):
            observed = request["existing_gold"][0]
            placement = {key: observed[key] for key in ("document_id", "topic_id")}
            return [block(observed["text"], request["items"][0]["id"], placement=placement)]

        second = self.integrate("B", ScriptedBlocks(exact_reuse, self.add("Trade when the opponent cannot engage.")))
        loaded = core.load_gold_snapshot(self.gold)
        doc, = loaded.snapshot.documents
        self.assertEqual(doc.document_id, before.snapshot.documents[0].document_id)
        topic, = doc.topics
        self.assertEqual(topic.units[0].knowledge_id, original.knowledge_id)
        updated = next(unit for unit in doc.units if unit.knowledge_id == original.knowledge_id)
        self.assertEqual(updated.content, original.content)
        self.assertGreater(len(updated.provenance), len(original.provenance))
        self.assertEqual({p.source_knowledge_artifact.source_id for p in updated.provenance}, {"A", "B"})
        self.assertIn(original.knowledge_id, second.integration.affected_knowledge_ids)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (first.integration, second.integration))
        self.assertEqual(core.load_gold_history(self.gold).query_events(), ())

        for reference in updated.provenance:
            video = reference.source_knowledge_artifact.source_id
            config = self.configs[video]
            path = core.canonical_source_knowledge_path(video, config["config"])
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), reference.source_knowledge_artifact.sha256)
            artifact = core.load_source_knowledge(video, **config)
            evidence = next(item.evidence for item in artifact.candidate.items if item.item_id == reference.source_item_id)
            silver = core.decode_silver_artifact(core.canonical_silver_path(video, config["silver_config"]).read_bytes())
            timed = {segment["source_index"]: segment["start_seconds"] for segment in silver["transcript"]["segments"]}
            self.assertEqual(timed[evidence[0].spans[0].first_source_index], "0")

        verified = self.integrate("A")
        self.assertTrue(verified.reused)
        self.assertEqual(verified.integration, first.integration)
        self.assertEqual(verified.gold_reference, loaded.reference)
        self.assertEqual(core.build_knowledge_catalog(loaded).snapshot_reference, loaded.reference)
        index_config = RetrievalIndexConfig(self.root / "index.sqlite3")
        embedding = FakeEmbedding()
        core.rebuild_retrieval_index(embedding, gold_config=self.gold, index_config=index_config)
        self.assertEqual(synchronize_retrieval_index(embedding, gold_config=self.gold, index_config=index_config).snapshot_reference,
                         loaded.reference)
        self.assertEqual(open_retrieval_index(loaded, embedding, index_config=index_config).snapshot_reference, loaded.reference)

    def test_later_section_failure_has_no_gold_or_history_and_is_actionable(self):
        before = core.load_gold_history(self.gold)
        drafts = ((lambda request: [block("Unsupported reference.", "source-item-999999")], "INVALID_SOURCE_REFERENCES"),
                  ([{"unexpected": "private"}], "INVALID_BLOCK_SHAPE"),
                  (lambda request: [block("Invented target", request["items"][0]["id"],
                                          placement={"document_id": "bad", "topic_id": "bad"})],
                   "UNKNOWN_GOLD_PLACEMENT"))
        for bad, code in drafts:
            with self.subTest(code=code), self.assertRaises(core.GoldHistoryError) as caught:
                self.integrate("A", ScriptedBlocks(self.add("Useful first block."), bad))
            self.assertEqual((caught.exception.code, caught.exception.phase, caught.exception.section_id),
                             (code, "AGENT", "section-000002"))
            self.assertEqual(core.load_gold_history(self.gold), before)
        result = self.integrate("A", ScriptedBlocks([], []))
        self.assertIsInstance(result, core.NoUsefulGoldKnowledge)
        self.assertEqual(result.outcome, "NO_USEFUL_KNOWLEDGE")
        self.assertEqual(core.load_gold_history(self.gold), before)

    def test_stale_and_atomic_failure_leave_selected_history_intact(self):
        stale = self.prepare("B", ScriptedBlocks(self.add("A block prepared against old Gold."), []))
        first = self.integrate("A", ScriptedBlocks(self.add("A block committed first."), []))
        before = core.load_gold_history(self.gold)
        with self.assertRaises(core.GoldHistoryError) as caught:
            core.commit_prepared_integration(stale, gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "B" / "bronze"), **self.configs["B"])
        self.assertEqual(caught.exception.code, "STALE_PREPARED_INTEGRATION")
        fresh = self.prepare("B", ScriptedBlocks(self.add("A later block."), []))
        with patch.object(fs, "replace_selector", side_effect=OSError), self.assertRaises(core.GoldHistoryError):
            core.commit_prepared_integration(fresh, gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "B" / "bronze"), **self.configs["B"])
        self.assertEqual(core.load_gold_history(self.gold), before)
        self.assertEqual(before.integrations, (first.integration,))
        core.commit_prepared_integration(fresh, gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "B" / "bronze"), **self.configs["B"])
        self.assertEqual(len(core.load_gold_history(self.gold).integrations), 2)

    def test_writer_session_reloads_changed_selector_and_rejects_stale_candidate(self):
        session = _GoldWriterSession(self.gold)
        self.assertEqual(session.history().integrations, ())
        stale = self.prepare("B", ScriptedBlocks(self.add("A block based on empty Gold."), []))
        first = self.integrate("A", ScriptedBlocks(self.add("First committed block."), []))
        kwargs = dict(gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "B" / "bronze"),
                      source_configs=self.configs["B"], session=session, clock=None)
        with self.assertRaises(core.GoldHistoryError) as caught:
            _publish_prepared(stale, _source_record, **kwargs)
        self.assertEqual(caught.exception.code, "STALE_PREPARED_INTEGRATION")
        self.assertEqual(session.history().integrations, (first.integration,))

        fresh = self.prepare("B", ScriptedBlocks(self.add("Second committed block."), []))
        write = fs.write_exclusive

        def write_corrupt_history(path, content):
            write(path, b"damaged" if path.parent.name == "history" else content)

        with patch.object(fs, "write_exclusive", side_effect=write_corrupt_history):
            with self.assertRaises(core.GoldHistoryError) as caught:
                _publish_prepared(fresh, _source_record, **kwargs)
        self.assertEqual(caught.exception.code, "STAGED_HISTORY")
        self.assertEqual(core.load_gold_history(self.gold), session.history())

        with patch.object(fs, "replace_selector", side_effect=OSError), self.assertRaises(core.GoldHistoryError):
            _publish_prepared(fresh, _source_record, **kwargs)
        self.assertEqual(core.load_gold_history(self.gold), session.history())
        second = _publish_prepared(fresh, _source_record, **kwargs)
        self.assertEqual(core.load_gold_history(self.gold), session.history())
        self.assertEqual(session.history().integrations, (first.integration, second.integration))

    def test_useful_exact_reuse_without_mutation_and_gold_rename_rejected(self):
        prepared = self.prepare("A", ScriptedBlocks(self.add("A grounded block."), []))
        document, = prepared.candidate_snapshot.documents
        invalid = replace(prepared, candidate_snapshot=core.GoldSnapshot((replace(document, title="Injected rename"),)))
        # A newly allocated document may have a meaningful title. Check mutation
        # against a base where existing organization is already canonical.
        independent = core.GoldConfig(self.root / "seeded")
        base = core.initialize_gold_store(independent)
        staged = core.stage_gold_snapshot(prepared.candidate_snapshot, config=independent, base=base)
        reference = core.publish_gold_snapshot(staged, config=independent, expected_base=base)
        core.enable_gold_integration_history(independent)
        renamed = replace(invalid.candidate_snapshot.documents[0],
                          version=replace(document.version, document_version=2))
        replay_candidate = replace(prepared, base_reference=reference, base_snapshot=prepared.candidate_snapshot,
                                   candidate_snapshot=core.GoldSnapshot((renamed,)))
        with self.assertRaises(core.GoldHistoryError) as caught:
            core.commit_prepared_integration(replay_candidate, gold_config=independent, bronze_config=core.BronzeConfig(self.root / "A" / "bronze"), **self.configs["A"])
        self.assertEqual(caught.exception.code, "GOLD_DOCUMENT_CHANGED")
        reused = core.integrate_source_knowledge("A", gold_config=independent,
            agent=ScriptedBlocks(self.add("A grounded block."), []),
            bronze_config=core.BronzeConfig(self.root / "A" / "bronze"), **self.configs["A"])
        self.assertFalse(reused.reused)
        self.assertEqual(reused.integration.outcome, "REUSED_BLOCKS")
        self.assertEqual(reused.gold_reference, reference)
        self.assertEqual(core.load_gold_history(independent).integrations, (reused.integration,))

    def test_missing_or_changed_bronze_fails_before_provider_or_publication(self):
        prepared = self.prepare("A", ScriptedBlocks(self.add("Useful Gold."), []))
        bronze_config = core.BronzeConfig(self.root / "A" / "bronze")
        path = core.canonical_bronze_path("A", bronze_config)
        content = path.read_bytes()
        before = core.load_gold_history(self.gold)
        agent = ScriptedBlocks()
        for code in ("INPUT_EVIDENCE_CHANGED", "BRONZE_LINEAGE"):
            with self.subTest(code=code):
                if code == "INPUT_EVIDENCE_CHANGED":
                    path.write_bytes(content + b" ")
                else:
                    path.unlink()
                for action in (lambda: self.integrate("A", agent), lambda: core.commit_prepared_integration(
                        prepared, gold_config=self.gold, bronze_config=bronze_config, **self.configs["A"])):
                    with self.assertRaises(core.GoldHistoryError) as caught:
                        action()
                    self.assertEqual((caught.exception.code, caught.exception.phase), (code, "INPUT"))
        self.assertEqual(agent.requests, [])
        self.assertEqual(core.load_gold_history(self.gold), before)

    def test_replay_rejects_lost_bronze_without_new_success_or_calls(self):
        first = self.integrate("A", ScriptedBlocks(self.add("Useful Gold."), []))
        bronze = core.BronzeConfig(self.root / "A" / "bronze")
        core.canonical_bronze_path("A", bronze).unlink()
        agent = ScriptedBlocks()
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.integrate("A", agent)
        self.assertEqual(caught.exception.code, "BRONZE_LINEAGE")
        self.assertEqual(agent.requests, [])
        self.assertEqual(core.load_gold_history(self.gold).integrations, (first.integration,))

    def test_empty_proposal_cannot_hide_bronze_change_during_provider_exchange(self):
        bronze = core.BronzeConfig(self.root / "A" / "bronze")
        path = core.canonical_bronze_path("A", bronze)
        before = core.load_gold_history(self.gold)

        def lose_original(_):
            path.unlink()
            return []

        with self.assertRaises(core.GoldHistoryError) as caught:
            self.integrate("A", ScriptedBlocks([], lose_original))
        self.assertEqual((caught.exception.code, caught.exception.phase), ("BRONZE_LINEAGE", "INPUT"))
        self.assertEqual(core.load_gold_history(self.gold), before)

    def test_direct_commit_rejects_new_ambiguous_documents_and_topics(self):
        first = self.integrate("A", ScriptedBlocks(self.add("Useful Gold."), []))
        prepared = self.prepare("B", ScriptedBlocks(self.add("A second contribution."), []))
        original, = prepared.base_snapshot.documents
        updated, = prepared.candidate_snapshot.documents
        old_topic, = original.topics
        new_item = next(u for u in updated.units if u.knowledge_id not in first.integration.affected_knowledge_ids)
        new_member = replace(updated.topics[0].units[-1], position=0)
        duplicate_topic = core.GoldTopic(core.new_topic_id(), " charm ", 1, (new_member,))
        second_document = core.GoldDocument(core.GoldDocumentVersion(core.new_document_id(), 1), original.title,
            original.entity, original.domain_key, (duplicate_topic,), (new_item,))
        same_document_with_duplicate_topic = replace(updated, topics=(old_topic, duplicate_topic))
        before = core.load_gold_history(self.gold)
        for documents, code in (((original, second_document), "AMBIGUOUS_GOLD_DOCUMENT"),
                                ((same_document_with_duplicate_topic,), "AMBIGUOUS_GOLD_TOPIC")):
            with self.subTest(code=code), self.assertRaises(core.GoldHistoryError) as caught:
                core.commit_prepared_integration(replace(prepared, candidate_snapshot=core.GoldSnapshot(documents)),
                    gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "B" / "bronze"), **self.configs["B"])
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(core.load_gold_history(self.gold), before)

    def prepare_ambiguous_scope_candidates(self):
        seed = self.prepare("A", ScriptedBlocks(self.add("Preserve Charm against Zed."), []))
        document, = seed.candidate_snapshot.documents
        topic, = document.topics
        unit, = document.units
        legacy_unit = replace(unit, knowledge_id=core.new_knowledge_id())
        legacy_topic = core.GoldTopic(core.new_topic_id(), "Legacy Charm", 0,
                                     (core.GoldUnitPlacement(legacy_unit.knowledge_id, 0),))
        duplicate = replace(document, version=core.GoldDocumentVersion(core.new_document_id(), 1),
                            topics=(legacy_topic,), units=(legacy_unit,))
        self.gold = core.GoldConfig(self.root / "legacy-ambiguous-scope")
        empty = core.initialize_gold_store(self.gold)
        legacy = core.GoldSnapshot((document, duplicate))
        routes = {doc.document_id: doc.document_id for doc in legacy.documents}
        staged = core.stage_gold_snapshot(legacy, config=self.gold, base=empty, routes=routes)
        core.publish_gold_snapshot(staged, config=self.gold, expected_base=empty)
        core.enable_gold_integration_history(self.gold)

        def propose_in_existing_topic(request):
            observed = next(match for match in request["existing_gold"] if match["document_id"] == document.document_id)
            placement = {key: observed[key] for key in ("document_id", "topic_id")}
            item = request["items"][0]["id"]
            return [block(unit.content, item, placement=placement),
                    block("Hold Charm to prevent an engage.", item, placement=placement)]

        prepared = self.prepare("B", ScriptedBlocks(propose_in_existing_topic, []))
        updated = next(doc for doc in prepared.candidate_snapshot.documents if doc.document_id == document.document_id)
        new_placement = replace(updated.topics[0].units[-1], position=0)
        new_topic = core.GoldTopic(core.new_topic_id(), "Trade planning", 1, (new_placement,))
        altered = replace(updated, topics=(topic, new_topic))
        return prepared, replace(prepared, candidate_snapshot=core.GoldSnapshot((altered, duplicate)))

    def test_direct_commit_rejects_new_topic_in_ambiguous_legacy_scope(self):
        prepared, forged = self.prepare_ambiguous_scope_candidates()
        before = core.load_gold_history(self.gold)
        bronze = core.BronzeConfig(self.root / "B" / "bronze")
        with self.assertRaises(core.GoldHistoryError) as caught:
            core.commit_prepared_integration(forged, gold_config=self.gold, bronze_config=bronze, **self.configs["B"])
        self.assertEqual(caught.exception.code, "AMBIGUOUS_GOLD_DOCUMENT")
        self.assertEqual(core.load_gold_history(self.gold), before)

        committed = core.commit_prepared_integration(prepared, gold_config=self.gold, bronze_config=bronze,
                                                     **self.configs["B"])
        self.assertEqual(len(committed.integration.affected_knowledge_ids), 2)
        self.assertEqual(core.load_gold_snapshot(self.gold).snapshot, prepared.candidate_snapshot)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (committed.integration,))

    def test_selected_history_rejects_new_topic_in_ambiguous_legacy_scope(self):
        _, forged = self.prepare_ambiguous_scope_candidates()
        selector = self.select_unchecked_history(forged)
        with self.assertRaises(core.GoldHistoryError) as caught:
            core.load_gold_history(self.gold)
        self.assertEqual(caught.exception.code, "AMBIGUOUS_GOLD_DOCUMENT")
        self.assertEqual((self.gold.root / "CURRENT.json").read_bytes(), selector)

    def test_provider_reports_sanitized_request_size_limit(self):
        before = core.load_gold_history(self.gold)
        cases = ((413, {}, "REQUEST_SIZE_LIMIT"),
                 (413, "<html>Synthetic private proxy details</html>", "REQUEST_SIZE_LIMIT"),
                 (413, {"error": {"code": "context_length_exceeded"}}, "CONTEXT_LIMIT"),
                 (400, {}, "INVALID_REQUEST"))
        for status, response, code in cases:
            http = SelectionHTTPAdapter([(status, response)])
            with self.subTest(status=status, code=code), core.DeepSeekIntegrationAgent(
                    api_key="fixture", http_adapter=http) as agent:
                with self.assertRaises(core.GoldHistoryError) as caught:
                    self.integrate("A", agent)
                self.assertEqual((caught.exception.code, caught.exception.phase, caught.exception.section_id),
                                 (code, "AGENT", "section-000001"))
                self.assertNotIn("Synthetic private", str(caught.exception))
                self.assertEqual(len(http.calls), 1)
        self.assertEqual(core.load_gold_history(self.gold), before)

    def test_provider_exception_redaction_keeps_phase_section_and_selected_state(self):
        private = "Synthetic private provider detail"

        def unexpected(_):
            raise RuntimeError(private)

        def unrecognized_diagnostic(_):
            raise core.IntegrationOperationalError(private)

        def expected(_):
            raise core.IntegrationOperationalError("RATE_LIMIT")

        before = core.load_gold_history(self.gold)
        for call in (self.prepare, self.integrate):
            for failure, code in ((unexpected, "PROVIDER_FAILURE"), (unrecognized_diagnostic, "PROVIDER_FAILURE"),
                                  (expected, "RATE_LIMIT")):
                with self.subTest(call=call.__name__, failure=failure.__name__):
                    with self.assertRaises((core.IntegrationOperationalError, core.GoldHistoryError)) as caught:
                        call("A", ScriptedBlocks(self.add("Useful first block."), failure))
                    self.assertEqual((caught.exception.code, caught.exception.phase, caught.exception.section_id),
                                     (code, "AGENT", "section-000002"))
                    self.assertNotIn(private, str(caught.exception))
                    self.assertEqual(core.load_gold_history(self.gold), before)

    def test_direct_commit_checks_start_version_and_append_positions(self):
        prepared = self.prepare("A", ScriptedBlocks(self.add("Useful Gold."), []))
        document, = prepared.candidate_snapshot.documents
        topic, = document.topics
        member, = topic.units
        before = core.load_gold_history(self.gold)
        invalid = ((replace(document, version=replace(document.version, document_version=7)), "GOLD_DOCUMENT_VERSION"),
                   (replace(document, topics=(replace(topic, position=5),)), "GOLD_ADDITION_POSITION"),
                   (replace(document, topics=(replace(topic, units=(replace(member, position=9),)),)),
                    "GOLD_ADDITION_POSITION"))
        for mutated, code in invalid:
            with self.subTest(code=code), self.assertRaises(core.GoldHistoryError) as caught:
                core.commit_prepared_integration(replace(prepared, candidate_snapshot=core.GoldSnapshot((mutated,))),
                    gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "A" / "bronze"), **self.configs["A"])
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(core.load_gold_history(self.gold), before)

    def prepared_version_jump(self):
        self.integrate("A", ScriptedBlocks(self.add("Existing Gold."), []))
        prepared = self.prepare("B", ScriptedBlocks(self.add("New evidence-backed block."), []))
        base_document, = prepared.base_snapshot.documents
        candidate_document, = prepared.candidate_snapshot.documents
        self.assertEqual((base_document.document_version, candidate_document.document_version), (1, 2))
        forged = replace(candidate_document, version=replace(candidate_document.version, document_version=97))
        return prepared, replace(prepared, candidate_snapshot=core.GoldSnapshot((forged,)))

    def test_direct_commit_rejects_version_jump_in_existing_document(self):
        prepared, forged = self.prepared_version_jump()
        before = core.load_gold_history(self.gold)
        bronze = core.BronzeConfig(self.root / "B" / "bronze")
        with self.assertRaises(core.GoldHistoryError) as caught:
            core.commit_prepared_integration(forged, gold_config=self.gold, bronze_config=bronze, **self.configs["B"])
        self.assertEqual(caught.exception.code, "GOLD_DOCUMENT_VERSION")
        self.assertEqual(core.load_gold_history(self.gold), before)

        committed = core.commit_prepared_integration(prepared, gold_config=self.gold, bronze_config=bronze,
                                                     **self.configs["B"])
        self.assertEqual(core.load_gold_history(self.gold).integrations, (*before.integrations, committed.integration))
        self.assertEqual(core.load_gold_snapshot(self.gold).snapshot, prepared.candidate_snapshot)

    def select_unchecked_history(self, forged, *, source_reference=None):
        before = core.load_gold_history(self.gold)
        routes = {document.document_id: document.document_id for document in forged.candidate_snapshot.documents}
        target = core.stage_gold_snapshot(forged.candidate_snapshot, config=self.gold, base=forged.base_reference,
                                          routes=routes).reference
        record = _source_record(forged, target, "2026-01-01T00:00:00+00:00")
        encoded = record_document(record)
        if source_reference is not None:
            encoded["source_reference"] = record_document(source_reference)
        identity = "f" * 32
        content = encode_history(history_node(identity, before.reference, forged.base_reference, target,
            record.base_sha256, record.candidate_sha256, encoded))
        fs.write_exclusive(history_path(self.gold, identity), content)
        reference = GoldHistoryReference(identity, sha256(content).hexdigest())
        selector = encode_history(coordinated_selector(target, reference))
        fs.replace_selector(self.gold.root, selector)
        return selector

    def test_selected_history_rejects_rehashed_version_jump(self):
        _, forged = self.prepared_version_jump()
        selector = self.select_unchecked_history(forged)

        with self.assertRaises(core.GoldHistoryError) as caught:
            core.load_gold_history(self.gold)
        self.assertEqual(caught.exception.code, "GOLD_DOCUMENT_VERSION")
        self.assertEqual((self.gold.root / "CURRENT.json").read_bytes(), selector)

    def test_selected_history_rejects_incompatible_v2_source_references_before_replay(self):
        cases = (("schema_version", 99, "HISTORY_VERSION"),
                 ("audit_contract_version", 99, "HISTORY_VERSION"),
                 ("relative_path", "youtube/id-42.json", "SOURCE_PATH"))
        for field, value, code in cases:
            with self.subTest(field=field):
                self.gold = core.GoldConfig(self.root / field)
                core.initialize_gold_integration_store(self.gold)
                prepared = self.prepare("A", ScriptedBlocks(self.add("Preserve Charm against Zed."), []))
                document, = prepared.candidate_snapshot.documents
                unit, = document.units
                provenance, = unit.provenance
                self.assertNotEqual(getattr(prepared.source_reference, field), value)
                incompatible = replace(prepared.source_reference, **{field: value})
                altered = replace(unit, provenance=(replace(provenance, source_knowledge_artifact=incompatible),))
                forged = replace(prepared, candidate_snapshot=core.GoldSnapshot((replace(document, units=(altered,)),)))
                self.select_unchecked_history(forged, source_reference=incompatible)
                before = {path: path.read_bytes() for path in self.gold.root.rglob("*") if path.is_file()}

                with self.assertRaises(core.GoldHistoryError) as caught:
                    core.load_gold_history(self.gold)
                self.assertEqual(caught.exception.code, code)
                agent = ScriptedBlocks(self.add("A second integration for the same source."), [])
                with self.assertRaises(core.GoldHistoryError) as caught:
                    self.integrate("A", agent)
                self.assertEqual(caught.exception.code, code)
                self.assertEqual(agent.requests, [])
                self.assertEqual({path: path.read_bytes() for path in self.gold.root.rglob("*") if path.is_file()}, before)

    def test_direct_commit_requires_exact_reuse_but_preserves_historical_duplicates(self):
        first = self.prepare("A", ScriptedBlocks(self.add("Use  a block."), []))
        document, = first.candidate_snapshot.documents
        topic, = document.topics
        unit, = document.units
        duplicate = replace(unit, knowledge_id=core.new_knowledge_id())
        legacy_topic = replace(topic, units=(*topic.units, core.GoldUnitPlacement(duplicate.knowledge_id, 4)))
        legacy_gold = core.GoldConfig(self.root / "preexisting-duplicates")
        ref = core.initialize_gold_store(legacy_gold)
        old = core.GoldSnapshot((replace(document, topics=(legacy_topic,), units=(unit, duplicate)),))
        staged = core.stage_gold_snapshot(old, config=legacy_gold, base=ref)
        core.publish_gold_snapshot(staged, config=legacy_gold, expected_base=ref)
        core.enable_gold_integration_history(legacy_gold)
        self.gold = legacy_gold
        prepared = self.prepare("B", ScriptedBlocks(self.add("A different block."), []))
        document, = prepared.candidate_snapshot.documents
        created = next(new for new in document.units if new.knowledge_id not in {unit.knowledge_id, duplicate.knowledge_id})
        altered = replace(document, units=tuple(replace(new, content="Use a block.") if new == created else new
                                               for new in document.units))
        before = core.load_gold_history(self.gold)
        with self.assertRaises(core.GoldHistoryError) as caught:
            core.commit_prepared_integration(replace(prepared, candidate_snapshot=core.GoldSnapshot((altered,))),
                gold_config=self.gold, bronze_config=core.BronzeConfig(self.root / "B" / "bronze"), **self.configs["B"])
        self.assertEqual(caught.exception.code, "GOLD_EXACT_REUSE_REQUIRED")
        self.assertEqual(core.load_gold_history(self.gold), before)
        result = self.integrate("B", ScriptedBlocks(self.add("Use a block."), []))
        self.assertEqual(result.integration.affected_knowledge_ids, (unit.knowledge_id,))
        final, = core.load_gold_snapshot(self.gold).snapshot.documents
        self.assertEqual(final.topics[0].units, legacy_topic.units)
        self.assertIn(duplicate, final.units)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (result.integration,))

    def test_missing_source_reports_input_phase(self):
        core.canonical_source_knowledge_path("A", self.configs["A"]["config"]).unlink()
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.integrate("A")
        self.assertEqual((caught.exception.code, caught.exception.phase), ("SOURCE_FILESYSTEM", "INPUT"))

    def test_reload_and_replay_in_a_new_process_does_not_change_gold_files(self):
        first = self.integrate("A", ScriptedBlocks(self.add("Use evidence from the source."), []))
        before = {path.relative_to(self.gold.root): path.read_bytes() for path in self.gold.root.rglob("*") if path.is_file()}
        script = """
from pathlib import Path
from sys import argv
from unittest.mock import patch
import league_knowledge_platform as core
root = Path(argv[1])
with patch('league_knowledge_platform.gold_commit.prepare_gold_integration', side_effect=AssertionError):
    result = core.integrate_source_knowledge('A', gold_config=core.GoldConfig(root / 'gold'),
        bronze_config=core.BronzeConfig(root / 'A' / 'bronze'),
        silver_config=core.SilverConfig(root / 'A' / 'silver'),
        segmentation_config=core.SegmentationConfig(root / 'A' / 'sections'),
        section_validation_config=core.SectionValidationConfig(root / 'A' / 'validated'),
        config=core.SourceAuditConfig(root / 'A' / 'source-knowledge'))
assert result.reused
print(result.integration.integration_id)
"""
        process = subprocess.run([sys.executable, "-B", "-c", script, str(self.root)],
                                 check=True, capture_output=True, text=True, timeout=30)
        self.assertEqual(process.stdout.strip(), first.integration.integration_id)
        after = {path.relative_to(self.gold.root): path.read_bytes() for path in self.gold.root.rglob("*") if path.is_file()}
        self.assertEqual(after, before)

    def test_future_reader_keeps_original_v1_bytes_and_events(self):
        from legacy_gold_integration import integrate_source_knowledge as _integrate_legacy_source
        from gold_integration_fixtures import FakeAgent, FakeValidator, real_create
        old = _integrate_legacy_source("A", agent=FakeAgent([real_create]), validator=FakeValidator(),
                                       gold_config=self.gold, **self.configs["A"])
        old_file = history_path(self.gold, old.history_reference.commit_id)
        old_bytes = old_file.read_bytes()
        new = self.integrate("B", ScriptedBlocks(self.add("A modern contribution."), []))
        view = core.load_gold_history(self.gold)
        self.assertEqual(view.integrations, (old.integration, new.integration))
        self.assertEqual(view.query_events(), old.integration.events)
        self.assertEqual(old_file.read_bytes(), old_bytes)
        self.assertEqual(self.integrate("A").integration, old.integration)


class SimpleGoldHTTPTests(unittest.TestCase):
    def test_strict_envelope_and_sanitized_errors(self):
        class BadContent:
            data = envelope({})
            data["choices"][0]["message"]["content"] = "{invalid-private"

        payload = {"section": "fixture", "items": [], "existing_gold": []}
        for response, code in ((BadContent.data, "MALFORMED_JSON"), (envelope({}, finish="length"), "OUTPUT_TRUNCATED"),
                               ({"choices": []}, "INCOMPLETE_RESPONSE"), ({"choices": {}}, "INVALID_RESPONSE_ENVELOPE")):
            http = SelectionHTTPAdapter([(200, response)])
            with self.subTest(code=code), core.DeepSeekIntegrationAgent(api_key="fixture", http_adapter=http) as agent:
                with self.assertRaises(core.IntegrationOperationalError) as caught:
                    agent.propose_blocks(payload, 200)
                self.assertEqual(caught.exception.code, code)
                self.assertNotIn("invalid-private", str(caught.exception))
                self.assertEqual(len(http.calls), 1)
