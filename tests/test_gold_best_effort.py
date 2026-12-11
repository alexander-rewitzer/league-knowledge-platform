"""Provider v5, complete disposition accounting and durable mixed-version replay."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import league_knowledge_platform as core
from league_knowledge_platform.gold_history_codec import decode_integration_record, document
from league_knowledge_platform.gold_history import history_path
from league_knowledge_platform.gold_integration_codec import evaluation_document
from gold_integration_fixtures import BASE, FakeValidator, evaluation, source
from selection_http_fixtures import SelectionHTTPAdapter, envelope, requests
from test_deepseek_integration import create_draft, request_payload, structure_query


def compact_create(incoming, groups, dispositions):
    draft = create_draft(incoming, groups)["proposal"]
    containers = draft.pop("layouts")
    for container in containers:
        for topic in container["topics"]:
            del topic["position"], topic["units"]
    for operation in draft["operations"]:
        intent = operation["payload"]["new_unit"]
        del intent["unit"]["status"], intent["unit"]["merged_into"], intent["placement"]["position"]
    return {"proposal": {**draft, "containers": containers, "dispositions": dispositions}}


def dispositions(*, integrated=(), represented=(), redundant=(), omitted=()):
    return {name: list(entries) for name, entries in locals().items()}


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
        with self.assertRaises(core.GoldHistoryError) as caught:
            self.run_draft(incoming, empty_draft(dispositions(omitted=[omit(self.item), omit(self.other)])),
                           validator=judge)
        self.assertEqual(caught.exception.code, "NO_REPRESENTED_SOURCE_ITEMS")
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
            with self.subTest(code=code), self.assertRaises(core.GoldHistoryError) as caught:
                self.run_draft(incoming, draft)
            self.assertEqual(caught.exception.code, code)
            self.assertEqual(core.load_gold_history(self.gold), before)

    def test_diagnostics_distinguish_malformed_incomplete_limits_and_shape(self):
        incoming = source(self.item)
        malformed = envelope({})
        malformed["choices"][0]["message"]["content"] = "{"
        blank = deepcopy(malformed)
        blank["choices"][0]["message"]["content"] = ""
        for response, code in ((malformed, "MALFORMED_JSON"), (blank, "INCOMPLETE_RESPONSE"),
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
            old = core.integrate_source_knowledge("B", agent=agent, validator=FakeValidator(), gold_config=self.gold)
            self.assertEqual(old.integration.schema_version, 1)
            self.assertNotIn("coverage", document(old.integration))
            self.assertEqual(core.integrate_source_knowledge("B", gold_config=self.gold).integration, old.integration)
        old_node = history_path(self.gold, old.history_reference.commit_id)
        original_bytes = old_node.read_bytes()
        second = replace(incoming, reference=reference("C"))
        draft = compact_create(second, [[self.item]], dispositions(integrated=[self.item]))
        new, _, _ = self.run_draft(second, draft)
        self.assertEqual(core.load_gold_history(self.gold).integrations, (old.integration, new.integration))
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
