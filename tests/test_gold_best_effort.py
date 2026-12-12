"""Provider v5, complete disposition accounting and durable mixed-version replay."""

from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import league_knowledge_platform as core
from league_knowledge_platform.gold_events import derive_gold_events
from league_knowledge_platform.gold_history_codec import decode_integration_record, document, encode_history
from league_knowledge_platform.gold_history import coordinated_selector, history_path
from league_knowledge_platform.gold_integration_input import IntegrationInspection, json_value
from league_knowledge_platform.gold_integration_codec import evaluation_document
from gold_integration_fixtures import BASE, FakeValidator, evaluation, source
from selection_http_fixtures import SelectionHTTPAdapter, envelope, requests
from test_deepseek_integration import compact_create, create_draft, dispositions, request_payload, structure_query


def omit(item):
    return {"item": item, "category": "INSUFFICIENT_CONTEXT",
            "reason": "The advice does not identify the matchup where this condition applies."}


def empty_draft(ledger):
    return {"proposal": {"operations": [], "containers": [], "dispositions": ledger}}


@unittest.skipIf(requests is None, "Install the HTTP fixture dependency")
class BestEffortTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.gold = core.GoldConfig(Path(scratch.name) / "gold")
        core.initialize_gold_integration_store(self.gold)
        self.item, self.other, self.third, self.last = (f"source-item-{n:06}" for n in range(1, 5))

    def seed(self, snapshot):
        self.gold = core.GoldConfig(self.gold.root.parent / "seeded")
        ref = core.initialize_gold_store(self.gold)
        core.publish_gold_snapshot(core.stage_gold_snapshot(snapshot, config=self.gold, base=ref),
                                   config=self.gold, expected_base=ref)
        core.enable_gold_integration_history(self.gold)

    def run_draft(self, incoming, draft, *, validator=None, prefix=(), commit=True, response=None):
        http = SelectionHTTPAdapter([*prefix, (200, response if response is not None else envelope(draft))])
        judge = validator if validator is not None else FakeValidator()
        execute = core.integrate_source_knowledge if commit else core.prepare_gold_integration
        with patch("league_knowledge_platform.gold_integration.load_integration_source", return_value=incoming), \
                patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming), \
                core.DeepSeekIntegrationAgent(api_key="fixture", http_adapter=http) as agent:
            result = execute("B", agent=agent, validator=judge, gold_config=self.gold)
        return result, http, judge

    def test_partial_consolidation_commit_and_replay_through_public_entrypoint(self):
        incoming = source(self.item, self.other, self.third, self.last)
        ledger = dispositions(integrated=[self.item, self.other],
                              redundant=[{"item": self.third, "same_as": [self.other]}], omitted=[omit(self.last)])
        draft = compact_create(incoming, [[self.item, self.other]], ledger)
        result, http, _ = self.run_draft(incoming, draft)
        self.assertEqual(len(http.calls), 1)
        provider_request = json.loads(http.calls[0][0].body)
        instructions = provider_request["messages"][0]["content"]
        self.assertIn('{"namespace": ..., "entity_key": ..., "display_name": ...}', instructions)
        self.assertIn('[a-z0-9][a-z0-9_-]{0,79}', instructions)
        record = result.integration
        receipt = record.coverage
        self.assertEqual((receipt.total, receipt.integrated, receipt.already_represented,
                          receipt.redundant, receipt.omitted), (4, 2, 0, 1, 1))
        self.assertEqual((receipt.represented_coverage, receipt.omission_share), (0.75, 0.25))
        self.assertEqual(receipt.omission_counts, (("INSUFFICIENT_CONTEXT", 1),))
        unit = core.load_gold_snapshot(self.gold).snapshot.documents[0].units[0]
        self.assertEqual({p.source_item_id for p in unit.provenance}, {self.item, self.other})
        self.assertEqual(receipt.integrated_links, ((self.item, "op-1", unit.knowledge_id),
                                                     (self.other, "op-1", unit.knowledge_id)))
        self.assertEqual(core.load_gold_history(self.gold).integrations, (record,))
        with patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming):
            replay = core.integrate_source_knowledge("B", gold_config=self.gold)
        self.assertTrue(replay.reused)
        self.assertEqual(replay.integration, record)

    def test_already_represented_can_succeed_without_operations_or_mutation(self):
        base_gold = core.GoldConfig(self.gold.root.parent / "represented")
        ref = core.initialize_gold_store(base_gold)
        core.publish_gold_snapshot(core.stage_gold_snapshot(BASE, config=base_gold, base=ref),
                                   config=base_gold, expected_base=ref)
        core.enable_gold_integration_history(base_gold)
        self.gold = base_gold
        incoming = source(self.item, self.other)
        target = BASE.documents[0].units[0].knowledge_id
        draft = empty_draft(dispositions(represented=[{"item": self.item, "gold": [target],
                           "reason": "The existing unit gives the same condition and action."}],
                           omitted=[omit(self.other)]))
        jury_http = SelectionHTTPAdapter([(200, envelope(evaluation_document(evaluation())))])
        with core.DeepSeekIntegrationValidator(api_key="fixture", http_adapter=jury_http) as jury:
            result, _, _ = self.run_draft(incoming, draft, validator=jury,
                                          prefix=[(200, envelope(structure_query()))])
        self.assertEqual(result.integration.operations, ())
        self.assertEqual(result.integration.base_reference, result.integration.result_reference)
        event, = result.integration.events
        self.assertEqual((event.event_type.value, event.source_item_ids), ("NO_CHANGE_RECORDED", (self.item,)))
        self.assertEqual(event.affected_knowledge_ids, (target,))
        sent = request_payload(jury_http, 0)
        self.assertEqual(sent["complete_plan"]["dispositions"][0]["references"], [target])
        self.assertIn("get_gold_document", {obs["method"] for obs in sent["inspected_gold"]})

    def test_all_omitted_has_distinct_failure_and_no_success_record(self):
        incoming = source(self.item, self.other)
        before = core.load_gold_history(self.gold)
        judge = FakeValidator()
        ledger = dispositions(omitted=[omit(self.item), omit(self.other)])
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, empty_draft(ledger), validator=judge)
        self.assertEqual(caught.exception.code, "NO_REPRESENTED_SOURCE_ITEMS")
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, compact_create(incoming, [[self.item]], ledger), validator=judge)
        self.assertEqual(caught.exception.code, "OMITTED_CONTRIBUTOR")
        self.assertEqual(judge.calls, [])
        self.assertEqual(core.load_gold_history(self.gold), before)
        self.assertIsNone(before.find_integration(incoming.reference))

    def test_forged_accounting_and_omitted_support_fail(self):
        incoming = source(self.item, self.other)
        good = dispositions(integrated=[self.item], omitted=[omit(self.other)])
        cases = []
        omitted_support = compact_create(incoming, [[self.item, self.other]], good)
        extra_support = compact_create(incoming, [[self.item]], good)
        extra_support["proposal"]["operations"][0]["payload"]["new_unit"]["unit"]["additional_source_item_ids"] = [self.other]
        cases.extend([(omitted_support, "OMITTED_CONTRIBUTOR"), (extra_support, "OMITTED_SUPPORT"),
                      (empty_draft(good), "INTEGRATED_EFFECT")])
        for ledger, code in (
            (dispositions(integrated=[self.item]), "INCOMPLETE_DISPOSITIONS"),
            (dispositions(integrated=[self.item, self.item, self.other]), "DUPLICATE_ASSOCIATION"),
            (dispositions(integrated=[self.item, "source-item-999999"]), "UNKNOWN_ASSOCIATION"),
            (dispositions(integrated=[self.item], redundant=[{"item": self.other, "same_as": [self.other]}]), "REDUNDANCY_CYCLE"),
            (dispositions(redundant=[{"item": self.item, "same_as": [self.other]}], omitted=[omit(self.other)]), "REDUNDANCY_REFERENCE"),
        ):
            cases.append((compact_create(incoming, [[self.item]], ledger), code))
        before = core.load_gold_history(self.gold)
        for draft, code in cases:
            jury = FakeValidator([evaluation("OPERATION_APPROPRIATENESS")])
            with self.subTest(code=code), self.assertRaises(core.GoldHistoryError) as caught:
                self.run_draft(incoming, draft, validator=jury)
            self.assertEqual(caught.exception.code, code)
            self.assertEqual((jury.calls, caught.exception.rounds), ([], ()))
            self.assertEqual(core.load_gold_history(self.gold), before)

    def test_diagnostics_distinguish_malformed_incomplete_limits_and_shape(self):
        incoming = source(self.item)
        malformed = envelope({})
        malformed["choices"][0]["message"]["content"] = "{"
        blank = deepcopy(malformed)
        blank["choices"][0]["message"]["content"] = ""
        for response, code in ((b"{", "MALFORMED_RESPONSE_JSON"), (malformed, "MALFORMED_JSON"), (blank, "INCOMPLETE_RESPONSE"),
                               (envelope({}, finish="length"), "OUTPUT_TRUNCATED"),
                               (envelope({"proposal": {"operations": []}}), "INVALID_PROPOSAL_SHAPE")):
            with self.subTest(code=code), self.assertRaises(core.GoldHistoryError) as caught:
                self.run_draft(incoming, None, response=response)
            self.assertEqual((caught.exception.phase, caught.exception.code, caught.exception.rounds),
                             ("AGENT", code, ()))
            self.assertEqual(caught.exception.diagnostics[0].stage,
                             "PROPOSAL" if code == "INVALID_PROPOSAL_SHAPE" else "RESPONSE")

    def test_complete_167_item_shape_and_strict_durable_receipt(self):
        ids = [f"source-item-{n:06}" for n in range(1, 168)]
        incoming = source(*ids)
        draft = compact_create(incoming, [ids], dispositions(integrated=ids))
        result, http, _ = self.run_draft(incoming, draft)
        record = result.integration
        self.assertEqual(len(request_payload(http, 0)["source"]["items"]), 167)
        self.assertEqual((record.coverage.integrated, record.coverage.represented_coverage), (167, 1))
        encoded = document(record)
        self.assertEqual(decode_integration_record(encoded), record)
        del encoded["coverage"]
        with self.assertRaises(core.GoldHistoryError):
            decode_integration_record(encoded)

    def test_partial_publication_failure_preserves_baseline_and_retry_commits(self):
        incoming = source(self.item, self.other)
        draft = compact_create(incoming, [[self.item]],
                               dispositions(integrated=[self.item], omitted=[omit(self.other)]))
        before = core.load_gold_history(self.gold)
        with patch("league_knowledge_platform.gold_commit.fs.replace_selector", side_effect=OSError):
            with self.assertRaises(core.GoldHistoryError) as fenced:
                self.run_draft(incoming, draft)
        self.assertEqual(fenced.exception.code, "COMMIT_PUBLICATION_FAILED")
        self.assertEqual(core.load_gold_history(self.gold), before)
        result, _, _ = self.run_draft(incoming, draft)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (result.integration,))

    def test_legacy_record_and_empty_source_remain_compatible(self):
        from test_deepseek_integration import DeepSeekIntegrationAgent as LegacyAgent
        from test_gold_models import reference
        incoming = source(self.item)
        response = envelope(create_draft(incoming, [[self.item]]))
        http = SelectionHTTPAdapter([(200, response)])
        with patch("league_knowledge_platform.gold_integration.load_integration_source", return_value=incoming), \
                patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming), \
                LegacyAgent(api_key="fixture", http_adapter=http) as agent:
            with self.assertRaises(core.GoldHistoryError) as caught:
                core.integrate_source_knowledge("B", agent=agent, validator=FakeValidator(), gold_config=self.gold)
            self.assertEqual(caught.exception.code, "PREPARATION_CONTRACT_VERSION")
            self.assertEqual(core.load_gold_history(self.gold).integrations, ())

        draft = compact_create(incoming, [[self.item]], dispositions(integrated=[self.item]))
        prepared, _, _ = self.run_draft(incoming, draft, commit=False)
        old_plan = replace(prepared.plan, schema_version=1, integration_contract_version=1, dispositions=None)
        old_result = replace(prepared, schema_version=1, integration_contract_version=1, plan=old_plan,
                             rounds=(replace(prepared.rounds[0], plan=old_plan),))
        with patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming):
            with self.assertRaises(core.GoldHistoryError) as caught:
                core.commit_prepared_integration(old_result, gold_config=self.gold)
        self.assertEqual(caught.exception.code, "PREPARATION_CONTRACT_VERSION")
        self.assertEqual(core.load_gold_history(self.gold).integrations, ())

        original, _, _ = self.run_draft(incoming, draft)
        old_node = history_path(self.gold, original.history_reference.commit_id)
        node = json.loads(old_node.read_bytes())
        old_document = node["integration"]
        del old_document["coverage"]
        for operation in old_document["operations"]:
            del operation["reused_source_item_ids"]
        for field in ("schema_version", "integration_contract_version",
                      "preparation_schema_version", "preparation_contract_version"):
            old_document[field] = 1
        legacy = decode_integration_record(old_document)
        legacy_bytes = encode_history(node)
        old_node.write_bytes(legacy_bytes)
        ref = core.GoldHistoryReference(original.history_reference.commit_id, sha256(legacy_bytes).hexdigest())
        (self.gold.root / "CURRENT.json").write_bytes(encode_history(coordinated_selector(original.gold_reference, ref)))
        with patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming):
            replay = core.integrate_source_knowledge("B", gold_config=self.gold)
            self.assertTrue(replay.reused)
            self.assertEqual(replay.integration, legacy)
            self.assertIsNone(replay.integration.coverage)
        original_bytes = old_node.read_bytes()
        second = replace(incoming, reference=reference("C"))
        draft = compact_create(second, [[self.item]], dispositions(integrated=[self.item]))
        new, _, _ = self.run_draft(second, draft)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (legacy, new.integration))
        self.assertEqual(old_node.read_bytes(), original_bytes)
        # A separate store runs the new empty-result path with no supplied role.
        from test_gold_commit import SourceValidator, validator_evaluation, workspace
        configs, _ = workspace(self.gold.root.parent / "empty-source", empty=True)
        core.process_source_knowledge("A", validator_capability=SourceValidator([validator_evaluation()]), **configs)
        gold = core.GoldConfig(self.gold.root.parent / "empty")
        core.initialize_gold_integration_store(gold)
        result = core.integrate_source_knowledge("A", gold_config=gold, **configs)
        self.assertEqual(result.integration.outcome, "NO_SOURCE_KNOWLEDGE")
        self.assertEqual(result.integration.coverage.total, 0)
        self.assertIsNone(result.integration.coverage.represented_ratio)

    def test_existing_topic_placement_preserves_pinned_layout_and_explicit_reuse(self):
        gold = core.GoldConfig(self.gold.root.parent / "existing")
        base_ref = core.initialize_gold_store(gold)
        core.publish_gold_snapshot(core.stage_gold_snapshot(BASE, config=gold, base=base_ref),
                                   config=gold, expected_base=base_ref)
        core.enable_gold_integration_history(gold)
        self.gold = gold
        incoming = source(self.item, self.other)
        draft = compact_create(incoming, [[self.item], [self.item]],
                               dispositions(integrated=[self.item], omitted=[omit(self.other)]))
        draft["proposal"]["containers"] = []
        base_doc, = BASE.documents
        topic = base_doc.topics[0]
        for operation in draft["proposal"]["operations"]:
            operation["payload"]["new_unit"]["placement"] = {
                "document_id": base_doc.document_id, "topic_id": topic.topic_id}
        result, _, _ = self.run_draft(incoming, draft, prefix=[(200, envelope(structure_query()))])
        selected, = core.load_gold_snapshot(gold).snapshot.documents
        self.assertEqual(selected.title, base_doc.title)
        self.assertEqual(selected.topics[0].units[:len(topic.units)], topic.units)
        self.assertEqual(len(result.integration.coverage.integrated_links), 2)
        self.assertEqual(result.integration.coverage.integrated, 1)

    def test_semantically_unjustified_omission_cannot_bypass_validator(self):
        incoming = source(self.item, self.other)
        draft = compact_create(incoming, [[self.item]],
                               dispositions(integrated=[self.item], omitted=[omit(self.other)]))
        judge = FakeValidator([evaluation("OPERATION_APPROPRIATENESS",
                                affected_source_item_ids=(self.other,))] * 3)
        before = core.load_gold_history(self.gold)
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, draft, validator=judge, prefix=[(200, envelope(draft))] * 2)
        self.assertEqual(caught.exception.code, "INTEGRATION_VALIDATION_FAILED")
        self.assertEqual(len(judge.calls), 3)
        self.assertEqual(core.load_gold_history(self.gold), before)

    def test_existing_exact_support_qualifies_for_real_content_change(self):
        incoming = source(self.item)
        document, = BASE.documents
        old, other = document.units
        old = replace(old, provenance=(*old.provenance, core.GoldProvenance(incoming.reference, self.item)))
        self.seed(core.GoldSnapshot((replace(document, units=(old, other)),)))
        draft = empty_draft(dispositions(integrated=[self.item]))
        draft["proposal"]["operations"] = [{"kind": "ENRICH", "source_item_ids": [self.item],
            "rationale": "Add the supported reset condition.", "payload": {
                "target_knowledge_id": old.knowledge_id, "resulting_unit": {
                    "knowledge_id": old.knowledge_id, "content": old.content + " Preserve conditions about reset timing.",
                    "relations": [], "additional_source_item_ids": [], "existing_support_refs": []}}}]
        result, _, _ = self.run_draft(incoming, draft, prefix=[(200, envelope(structure_query()))])
        record = result.integration
        self.assertEqual(record.coverage.integrated_links, ((self.item, "op-1", old.knowledge_id),))
        self.assertEqual(tuple(event.event_type.value for event in record.events), ("KNOWLEDGE_ENRICHED",))
        self.assertEqual(core.load_gold_history(self.gold).integrations, (record,))

    def test_explicit_reuse_of_existing_exact_support_is_checked_and_audited(self):
        incoming = source(self.item, self.other)
        document, = BASE.documents
        old, other = document.units
        existing = core.GoldProvenance(incoming.reference, self.other)
        old = replace(old, provenance=(*old.provenance, existing))
        self.seed(core.GoldSnapshot((replace(document, units=(old, other)),)))
        ledger = dispositions(integrated=[self.item], omitted=[omit(self.other)])
        draft = empty_draft(ledger)
        unit = {"knowledge_id": old.knowledge_id, "content": old.content + " Include reset timing.",
                "relations": [], "additional_source_item_ids": [self.other], "existing_support_refs": []}
        draft["proposal"]["operations"] = [{"kind": "ENRICH", "source_item_ids": [self.item],
            "rationale": "Add the supported reset condition.", "payload": {
                "target_knowledge_id": old.knowledge_id, "resulting_unit": unit}}]
        structure = (200, envelope(structure_query()))
        judge = FakeValidator()
        before = core.load_gold_history(self.gold)
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, draft, validator=judge, prefix=[structure])
        self.assertEqual((caught.exception.code, judge.calls), ("OMITTED_SUPPORT", []))
        self.assertEqual(core.load_gold_history(self.gold), before)
        unit["additional_source_item_ids"] = []
        unit["existing_support_refs"] = ["support-" + sha256(json_value(asdict(existing)).encode()).hexdigest()]
        provenance = (200, envelope({"queries": [{"method": "get_gold_provenance", "arguments": {
            "knowledge_id": old.knowledge_id}}]}))
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, draft, validator=judge, prefix=[structure, provenance])
        self.assertEqual((caught.exception.code, judge.calls), ("OMITTED_SUPPORT", []))
        self.assertEqual(core.load_gold_history(self.gold), before)
        draft["proposal"]["dispositions"] = dispositions(integrated=[self.item, self.other])
        result, _, _ = self.run_draft(incoming, draft, prefix=[structure, provenance])
        record = result.integration
        self.assertEqual(record.coverage.integrated_links,
                         tuple((item, "op-1", old.knowledge_id) for item in (self.item, self.other)))
        self.assertEqual(record.operations[0].reused_source_item_ids, (self.other,))
        self.assertNotIn(existing, {row.provenance for row in record.effects.provenance_additions})
        persisted, = core.load_gold_history(self.gold).integrations
        self.assertEqual(persisted, record)
        enriched, = (event for event in persisted.events if event.event_type is core.GoldEventType.KNOWLEDGE_ENRICHED)
        self.assertEqual(enriched.source_item_ids, (self.item, self.other))
        with patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming):
            replay = core.integrate_source_knowledge("B", gold_config=self.gold)
        self.assertTrue(replay.reused)
        self.assertEqual(replay.integration, record)

    def test_content_change_events_record_optional_and_retained_source_support(self):
        incoming = source(self.item, self.other, self.third)
        document, = BASE.documents
        old, retired = document.units
        existing = core.GoldProvenance(incoming.reference, self.other)
        old = replace(old, provenance=(*old.provenance, existing))
        snapshot = core.GoldSnapshot((replace(document, units=(old, retired)),))
        unit = {"knowledge_id": old.knowledge_id, "content": old.content + " Include reset timing.",
                "relations": [], "additional_source_item_ids": [self.other, self.third], "existing_support_refs": []}
        cases = (
            ("REWRITE", "KNOWLEDGE_REWRITTEN", {"target_knowledge_id": old.knowledge_id, "resulting_unit": unit}),
            ("MERGE", "KNOWLEDGE_MERGED", {"target_knowledge_ids": [old.knowledge_id, retired.knowledge_id],
                                            "survivor_unit": unit}),
        )
        for kind, event_type, payload in cases:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as scratch:
                self.gold = core.GoldConfig(Path(scratch) / "unseeded")
                self.seed(snapshot)
                draft = empty_draft(dispositions(integrated=[self.item, self.other, self.third]))
                draft["proposal"]["operations"] = [{"kind": kind, "source_item_ids": [self.item],
                    "rationale": "Incorporate the applicable reset conditions.", "payload": payload}]
                result, _, _ = self.run_draft(incoming, draft, prefix=[(200, envelope(structure_query()))])
                persisted, = core.load_gold_history(self.gold).integrations
                self.assertEqual(persisted, result.integration)
                content_event, = (event for event in persisted.events if event.event_type.value == event_type)
                self.assertEqual(content_event.source_item_ids, (self.item, self.other, self.third))
                self.assertEqual({item for event in persisted.events
                                  if event.event_type is core.GoldEventType.PROVENANCE_ADDED
                                  for item in event.source_item_ids}, {self.item, self.third})

    def test_enrichment_event_attributes_already_represented_support_to_its_target(self):
        incoming = source(self.item, self.other, self.third, self.last)
        document, = BASE.documents
        old, other = document.units
        retained = core.GoldProvenance(incoming.reference, self.other)
        old = replace(old, provenance=(*old.provenance, retained))
        self.seed(core.GoldSnapshot((replace(document, units=(old, other)),)))
        ledger = dispositions(integrated=[self.item, self.last], represented=[
            {"item": item, "gold": [old.knowledge_id], "reason": "Gold already describes the same condition."}
            for item in (self.other, self.third)])
        draft = compact_create(incoming, [[self.last]], ledger)
        draft["proposal"]["operations"].insert(0, {"kind": "ENRICH", "source_item_ids": [self.item],
            "rationale": "Incorporate the applicable reset conditions.", "payload": {
                "target_knowledge_id": old.knowledge_id, "resulting_unit": {
                    "knowledge_id": old.knowledge_id, "content": old.content + " Include reset timing.",
                    "relations": [], "additional_source_item_ids": [self.other, self.third],
                    "existing_support_refs": []}}})
        result, _, _ = self.run_draft(incoming, draft, prefix=[(200, envelope(structure_query()))])
        persisted, = core.load_gold_history(self.gold).integrations
        self.assertEqual(persisted, result.integration)
        enriched, = (e for e in persisted.events if e.event_type is core.GoldEventType.KNOWLEDGE_ENRICHED)
        created, = (e for e in persisted.events if e.event_type is core.GoldEventType.KNOWLEDGE_CREATED)
        self.assertEqual(enriched.source_item_ids, (self.item, self.other, self.third))
        self.assertEqual(created.source_item_ids, (self.last,))
        self.assertNotIn(retained, {row.provenance for row in persisted.effects.provenance_additions})
        with patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming):
            replay = core.integrate_source_knowledge("B", gold_config=self.gold)
        self.assertTrue(replay.reused)
        self.assertEqual(replay.integration, persisted)

    def test_v5_optional_observed_support_and_claim_specific_support(self):
        incoming = source(self.item, self.other, self.third, self.last)
        base_doc, = BASE.documents
        target, other_unit = base_doc.units
        support = target.provenance[0]
        target = replace(target, provenance=(*target.provenance, core.GoldProvenance(incoming.reference, self.last)))
        snapshot = core.GoldSnapshot((replace(base_doc, units=(target, other_unit)),))
        self.seed(snapshot)
        key = "support-" + sha256(json_value(asdict(support)).encode()).hexdigest()
        draft = compact_create(incoming, [[self.item], [self.other]],
                               dispositions(integrated=[self.item, self.other, self.third], represented=[
                                   {"item": self.last, "gold": [target.knowledge_id],
                                    "reason": "Gold already describes the conflicting condition."}]))
        claims = []
        aliases = []
        for operation, item in zip(draft["proposal"]["operations"], (self.item, self.other)):
            claim = operation["payload"]["new_unit"]
            claim["source_item_ids"] = [item]
            alias = claim["unit"]["knowledge_id"]
            aliases.append(alias)
            claims.append(claim)
        claims[0]["unit"]["existing_support_refs"] = [key]
        claims[0]["unit"]["additional_source_item_ids"] = [self.third]
        draft["proposal"]["operations"] = [{"kind": "FLAG_CONFLICT", "source_item_ids": [self.item, self.other, self.last],
            "rationale": "Preserve the incompatible fixture claims.", "payload": {
                "claim_knowledge_ids": [target.knowledge_id, *aliases],
                "new_claims": claims, "provenance_additions": [],
                "conflict_reason": "These claims conflict under the same fixture conditions.",
                "contradictions": [{"source_knowledge_id": alias,
                    "relation": {"kind": "contradicts", "target_knowledge_id": target.knowledge_id}} for alias in aliases]}}]
        seed_query = (200, envelope(structure_query()))
        http = SelectionHTTPAdapter([seed_query, (200, envelope(draft))])
        config = core.IntegrationConfig()
        request = core.IntegrationAgentRequest(incoming, IntegrationInspection(self.gold, config), config)
        with core.DeepSeekIntegrationAgent(api_key="fixture", http_adapter=http) as agent:
            with self.assertRaises(core.IntegrationOperationalError) as caught:
                agent.propose(request)
        self.assertEqual(caught.exception.code, "UNKNOWN_ASSOCIATION")
        provenance_query = {"queries": [{"method": "get_gold_provenance",
                                         "arguments": {"knowledge_id": target.knowledge_id}}]}
        result, _, _ = self.run_draft(incoming, draft, prefix=[seed_query, (200, envelope(provenance_query))])
        persisted, = core.load_gold_history(self.gold).integrations
        self.assertEqual(persisted, result.integration)
        links = persisted.coverage.integrated_links
        self.assertCountEqual([row[0] for row in links], [self.item, self.other, self.third])
        self.assertEqual(len({row[2] for row in links}), 2)
        conflict, = (e for e in persisted.events if e.event_type is core.GoldEventType.CONFLICT_FLAGGED)
        self.assertEqual(conflict.source_item_ids, (self.item, self.other, self.third, self.last))
        expected = {claim: (*tuple(item for item, _, target in links if target == claim), self.last)
                    for _, _, claim in links}
        events = {persisted.effects.relation_additions[e.effect_index].source_knowledge_id: e.source_item_ids
                  for e in persisted.events if e.event_type is core.GoldEventType.RELATION_ADDED}
        self.assertEqual(events, expected)
        legacy = replace(persisted, schema_version=1, integration_contract_version=1,
                         preparation_schema_version=1, preparation_contract_version=1, coverage=None)
        legacy_events = derive_gold_events(legacy, snapshot, core.load_gold_snapshot(self.gold).snapshot)
        self.assertEqual([e.source_item_ids for e in legacy_events if e.event_type in
                          (core.GoldEventType.CONFLICT_FLAGGED, core.GoldEventType.RELATION_ADDED)],
                         [(self.item, self.other, self.last)] * 3)
        with patch("league_knowledge_platform.gold_commit.load_integration_source", return_value=incoming):
            replay = core.integrate_source_knowledge("B", gold_config=self.gold)
        self.assertTrue(replay.reused)
        self.assertEqual(replay.integration, persisted)

    def test_v5_observed_topic_id_cannot_be_used_in_the_wrong_document(self):
        from test_gold_inspection import inspection_snapshot
        snapshot = inspection_snapshot()
        self.seed(snapshot)
        first, *_, last = snapshot.documents
        other_topics = {topic.topic_id for topic in last.topics}
        topic = next(topic for topic in first.topics if topic.topic_id not in other_topics)
        incoming = source(self.item)
        draft = compact_create(incoming, [[self.item]], dispositions(integrated=[self.item]))
        draft["proposal"]["containers"] = []
        operation = draft["proposal"]["operations"][0]
        operation["payload"]["new_unit"]["placement"] = {
            "document_id": last.document_id, "topic_id": topic.topic_id}
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, draft, prefix=[(200, envelope(structure_query()))])
        self.assertEqual((caught.exception.code, caught.exception.phase), ("UNOBSERVED_GOLD_TOPIC", "AGENT"))
