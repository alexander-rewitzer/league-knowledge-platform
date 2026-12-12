"""Offline provenance projection, strict association and diagnostic regressions."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from league_knowledge_platform import *
from league_knowledge_platform.gold_governance import gold_operation_document
from league_knowledge_platform.gold_integration_input import IntegrationInspection, json_value
from gold_document_fixtures import layout, topic
from gold_integration_fixtures import BASE, FakeAgent, FakeValidator, fixture_dispositions, source, plan, evaluation
from test_gold_governance_models import examples, operation, SUPPORT
from test_gold_models import identity, unit
from selection_http_fixtures import SelectionHTTPAdapter, envelope, requests
from test_deepseek_integration import DeepSeekIntegrationAgent


def unit_draft(value):
    value = json.loads(json.dumps(asdict(value)))
    value.pop('provenance')
    return {**value, 'additional_source_item_ids': [], 'existing_support_refs': []}


def operation_draft(index):
    original = examples()[index]
    value = gold_operation_document(original)
    value = {name: value[name] for name in ('kind', 'rationale', 'payload')}
    value['source_item_ids'] = [ref.source_item_id for ref in original.source_refs]
    payload = value['payload']
    if index == 1:
        payload['new_unit']['unit'] = unit_draft(original.payload.new_unit.unit)
    elif index in (2, 3):
        payload['resulting_unit'] = unit_draft(original.payload.resulting_unit)
    elif index == 4:
        payload['survivor_unit'] = unit_draft(original.payload.survivor_unit)
    elif index == 6:
        payload['new_claims'][0]['unit'] = unit_draft(original.payload.new_claims[0].unit)
        payload['new_claims'][0]['source_item_ids'] = value['source_item_ids'].copy()
    layouts = []
    if index in (1, 6):
        original_layout = layout(topics=(topic(ids=(1, 2, 3)),))
        value_layout = json.loads(json.dumps(asdict(original_layout)))
        value_layout.pop('version')
        value_layout['document_id'] = original_layout.document_id
        layouts = [value_layout]

    def aliases(value):
        if isinstance(value, list):
            return [aliases(member) for member in value]
        if isinstance(value, dict):
            return {key: aliases(member) for key, member in value.items()}
        return 'new-unit-1' if value == identity(3) else value

    return {'proposal': aliases({'operations': [value], 'layouts': layouts})}


@unittest.skipIf(requests is None, 'Install requirements-transcripts.txt for offline HTTP fixtures')
class IntegrationProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.gold = GoldConfig(Path(self.directory.name) / 'gold')
        ref = initialize_gold_store(self.gold)
        publish_gold_snapshot(stage_gold_snapshot(BASE, config=self.gold, base=ref), config=self.gold, expected_base=ref)
        enable_gold_integration_history(self.gold)
        self.inspection = IntegrationInspection(self.gold, IntegrationConfig())
        self.inspection.query('get_gold_document', document_id=BASE.documents[0].document_id)
        self.request = IntegrationAgentRequest(source(), self.inspection, IntegrationConfig())

    def propose(self, draft, request=None, script=None):
        http = SelectionHTTPAdapter(script or [(200, envelope(draft))])
        with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent:
            result = agent.propose(request or self.request)
        return result, http

    def test_v4_create_constructs_required_provenance_from_declared_associations(self):
        result, _ = self.propose(operation_draft(1))
        self.assertEqual(result.operations[0].payload.new_unit.unit.provenance, (SUPPORT,))
        self.assertEqual(result.operations[0].source_refs, (SUPPORT,))
        self.assertEqual(result.metadata.prompt_version, 'gold-preparation-agent-v4')

    def test_all_seven_operations_preserve_their_canonical_provenance_contract(self):
        from league_knowledge_platform.gold_application import validate_integration_plan
        for index in range(7):
            with self.subTest(index=index):
                result, _ = self.propose(operation_draft(index))
                validate_integration_plan(result, base=BASE, source_reference=self.request.source.reference,
                    source_item_ids=self.request.source.item_ids, base_reference=self.inspection.reference)
                payload = result.operations[0].payload
                if index in (2, 3):
                    self.assertEqual(set(payload.resulting_unit.provenance), set(unit().provenance) | {SUPPORT})
                if index == 4:
                    self.assertEqual(set(payload.survivor_unit.provenance),
                                     {p for u in BASE.documents[0].units for p in u.provenance} | {SUPPORT})
                if index in (0, 6):
                    self.assertEqual(payload.provenance_additions, ())

    def test_unknown_duplicate_missing_and_legacy_associations_are_rejected(self):
        for variant in ('unknown', 'duplicate', 'missing', 'empty', 'legacy', 'extra-unknown', 'extra-duplicate', 'support-unknown'):
            with self.subTest(variant=variant):
                draft = operation_draft(1)
                entry = draft['proposal']['operations'][0]
                proposed = entry['payload']['new_unit']['unit']
                if variant == 'unknown': entry['source_item_ids'] = ['unknown']
                if variant == 'duplicate': entry['source_item_ids'] *= 2
                if variant == 'missing': del entry['source_item_ids']
                if variant == 'empty': entry['source_item_ids'] = []
                if variant == 'legacy': proposed['provenance'] = [asdict(SUPPORT)]
                if variant == 'extra-unknown': proposed['additional_source_item_ids'] = ['unknown']
                if variant == 'extra-duplicate': proposed['additional_source_item_ids'] = [SUPPORT.source_item_id] * 2
                if variant == 'support-unknown': proposed['existing_support_refs'] = ['support-' + 'f' * 64]
                with self.assertRaises(GoldContractError):
                    self.propose(draft)

    def test_optional_incoming_and_observed_support_remain_available(self):
        incoming = source('source-item-000001', 'source-item-000002')
        draft = operation_draft(1)
        proposed = draft['proposal']['operations'][0]['payload']['new_unit']['unit']
        proposed['additional_source_item_ids'] = ['source-item-000002']
        old = BASE.documents[0].units[0].provenance[0]
        support_key = 'support-' + sha256(json_value(asdict(old)).encode()).hexdigest()
        proposed['existing_support_refs'] = [support_key]
        result, http = self.propose(draft, replace(self.request, source=incoming))
        expected = {SUPPORT, GoldProvenance(incoming.reference, 'source-item-000002'), old}
        self.assertEqual(set(result.operations[0].payload.new_unit.unit.provenance), expected)
        body = json.loads(json.loads(http.calls[0][0].body)['messages'][1]['content'])
        self.assertEqual(body['available_supports'][support_key], json.loads(json_value(asdict(old))))
        for variant in ('undisclosed', 'duplicate'):
            with self.subTest(variant=variant):
                inspection = self.inspection if variant == 'duplicate' else IntegrationInspection(self.gold, IntegrationConfig())
                if variant == 'undisclosed': inspection.query('inspect_gold_structure')
                if variant == 'duplicate': proposed['existing_support_refs'] *= 2
                with self.assertRaises(GoldContractError):
                    self.propose(draft, replace(self.request, source=incoming, inspection=inspection))

    def test_invalid_associations_abort_every_operation_without_partial_success(self):
        before = load_gold_history(self.gold)
        for index in range(7):
            for invalid in ([], ['unknown'], ['source-item-000001'] * 2):
                with self.subTest(index=index, invalid=invalid):
                    draft = operation_draft(index)
                    draft['proposal']['operations'][0]['source_item_ids'] = invalid
                    http = SelectionHTTPAdapter([(200, envelope(draft))])
                    validator = FakeValidator()
                    with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent, \
                            patch('league_knowledge_platform.gold_integration.load_integration_source', return_value=self.request.source):
                        with self.assertRaises(IntegrationOperationalError) as caught:
                            prepare_gold_integration('B', agent=agent, validator=validator, gold_config=self.gold)
                    self.assertEqual((caught.exception.phase, caught.exception.rounds), ('AGENT', ()))
                    self.assertEqual((len(http.calls), len(validator.calls)), (1, 0))
                    self.assertEqual(load_gold_history(self.gold), before)

    def test_array_payloads_including_duplicate_pairs_fail_for_every_operation(self):
        for index in range(7):
            for duplicate in (False, True):
                with self.subTest(index=index, duplicate=duplicate):
                    draft = operation_draft(index)
                    entry = draft['proposal']['operations'][0]
                    pairs = list(entry['payload'].items())
                    entry['payload'] = pairs + pairs[:1] if duplicate else pairs
                    http = SelectionHTTPAdapter([(200, envelope(draft))])
                    with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent:
                        with self.assertRaises(IntegrationOperationalError) as caught:
                            agent.propose(self.request)
                    self.assertEqual(caught.exception.code, 'INVALID_OUTPUT')
                    self.assertEqual(len(http.calls), 1)

    def test_array_payload_cannot_authorize_an_undisclosed_target(self):
        inspection = IntegrationInspection(self.gold, IntegrationConfig())
        self.assertEqual(inspection.observations, ())
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                draft = operation_draft(0)
                entry = draft['proposal']['operations'][0]
                pairs = list(entry['payload'].items())
                entry['payload'] = pairs + pairs[:1] if duplicate else pairs
                with self.assertRaises(IntegrationOperationalError):
                    self.propose(draft, replace(self.request, inspection=inspection))

    def test_array_payload_aborts_before_validator_or_durable_success(self):
        baseline = load_gold_history(self.gold)
        with patch('league_knowledge_platform.gold_integration.load_integration_source', return_value=self.request.source), \
                patch('league_knowledge_platform.gold_commit.load_integration_source', return_value=self.request.source):
            for call in (prepare_gold_integration, integrate_source_knowledge):
                with self.subTest(call=call.__name__):
                    draft = operation_draft(0)
                    entry = draft['proposal']['operations'][0]
                    entry['payload'] = list(entry['payload'].items())
                    http = SelectionHTTPAdapter([(200, envelope(draft))])
                    validator = FakeValidator()
                    with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent:
                        with self.assertRaises(GoldContractError) as caught:
                            call('B', agent=agent, validator=validator, gold_config=self.gold)
                    error = caught.exception
                    self.assertEqual((error.code, error.phase, error.rounds), ('INVALID_OUTPUT', 'AGENT', ()))
                    self.assertEqual((len(http.calls), len(validator.calls)), (1, 0))
                    self.assertEqual(load_gold_history(self.gold), baseline)

    def test_no_change_support_requires_explicit_target_item_association(self):
        draft = operation_draft(0)
        draft['proposal']['operations'][0]['payload']['provenance_additions'] = [
            {'knowledge_id': identity(), 'source_item_id': 'source-item-000001'}]
        result, _ = self.propose(draft)
        self.assertEqual(result.operations[0].payload.provenance_additions, (GoldProvenanceAddition(identity(), SUPPORT),))
        for additions in ([{'knowledge_id': identity(), 'source_item_id': 'unknown'}],
                          draft['proposal']['operations'][0]['payload']['provenance_additions'] * 2):
            draft['proposal']['operations'][0]['payload']['provenance_additions'] = additions
            with self.assertRaises(GoldContractError):
                self.propose(draft)

    def test_merge_preserves_distinct_provenance_from_both_originals(self):
        from league_knowledge_platform.gold_application import validate_integration_plan
        from test_gold_models import reference
        second = replace(BASE.documents[0].units[1], provenance=(GoldProvenance(reference('C'), 'old-second'),))
        snapshot = GoldSnapshot((replace(BASE.documents[0], units=(BASE.documents[0].units[0], second)),))
        gold = GoldConfig(Path(self.directory.name) / 'merge-gold')
        ref = initialize_gold_store(gold)
        publish_gold_snapshot(stage_gold_snapshot(snapshot, config=gold, base=ref), config=gold, expected_base=ref)
        inspection = IntegrationInspection(gold, IntegrationConfig())
        inspection.query('get_gold_document', document_id=snapshot.documents[0].document_id)
        request = replace(self.request, inspection=inspection)
        result, _ = self.propose(operation_draft(4), request)
        expected = {SUPPORT, *BASE.documents[0].units[0].provenance, *second.provenance}
        self.assertEqual(set(result.operations[0].payload.survivor_unit.provenance), expected)
        validate_integration_plan(result, base=snapshot, source_reference=request.source.reference,
                                  source_item_ids=request.source.item_ids, base_reference=inspection.reference)

    def test_optional_support_does_not_replace_operation_accounting(self):
        incoming = source('source-item-000001', 'source-item-000002')
        draft = operation_draft(1)
        draft['proposal']['operations'][0]['payload']['new_unit']['unit']['additional_source_item_ids'] = ['source-item-000002']
        http = SelectionHTTPAdapter([(200, envelope(draft))])
        validator = FakeValidator()
        with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent, \
                patch('league_knowledge_platform.gold_integration.load_integration_source', return_value=incoming):
            with self.assertRaises(IntegrationOperationalError) as caught:
                typed_fixture = SimpleNamespace(propose=lambda request: fixture_dispositions(agent.propose(request), request))
                prepare_gold_integration('B', agent=typed_fixture, validator=validator, gold_config=self.gold)
        self.assertEqual((caught.exception.code, caught.exception.phase), ('DISPOSITION_COVERAGE', 'PLAN'))
        self.assertEqual(validator.calls, [])

    def test_semantic_rejection_is_required_even_with_complete_constructed_references(self):
        draft = operation_draft(1)
        http = SelectionHTTPAdapter([(200, envelope(draft))] * 3)
        validator = FakeValidator([evaluation('PROVENANCE_COMPLETENESS')] * 3)
        with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent, \
                patch('league_knowledge_platform.gold_integration.load_integration_source', return_value=self.request.source):
            with self.assertRaises(IntegrationValidationFailed) as caught:
                typed_fixture = SimpleNamespace(propose=lambda request: fixture_dispositions(agent.propose(request), request))
                prepare_gold_integration('B', agent=typed_fixture, validator=validator, gold_config=self.gold)
        self.assertEqual(len(caught.exception.rounds), 3)
        self.assertEqual((len(http.calls), len(validator.calls)), (3, 3))
        self.assertEqual(load_gold_snapshot(self.gold).snapshot, BASE)

    def test_support_catalog_capacity_is_explicit_and_checked_before_provider_call(self):
        observations = [json.loads(value) for value in self.inspection.observations]
        size_without_supports = len(json_value({'inspected_gold': observations, 'available_supports': {}}).encode())
        config = replace(self.request.config, max_inspection_bytes=size_without_supports)
        http = SelectionHTTPAdapter([])
        with DeepSeekIntegrationAgent(api_key='offline-fixture', http_adapter=http) as agent:
            with self.assertRaises(IntegrationOperationalError) as caught:
                agent.propose(replace(self.request, config=config))
        self.assertEqual((caught.exception.code, caught.exception.phase), ('INSPECTION_LIMIT', 'INSPECTION'))
        self.assertEqual(http.calls, [])

    def test_conflict_claims_keep_disjoint_support(self):
        from league_knowledge_platform.gold_application import validate_integration_plan
        incoming = source('source-item-000001', 'source-item-000002')
        draft = operation_draft(6)
        entry = draft['proposal']['operations'][0]
        entry['source_item_ids'] = sorted(incoming.item_ids)
        first = entry['payload']['new_claims'][0]
        second = json.loads(json.dumps(first))
        second['unit']['knowledge_id'] = 'new-unit-2'
        second['source_item_ids'] = ['source-item-000002']
        second['placement']['position'] = 3
        entry['payload']['new_claims'].append(second)
        entry['payload']['claim_knowledge_ids'].append('new-unit-2')
        entry['payload']['contradictions'].append({'source_knowledge_id': 'new-unit-2',
            'relation': {'kind': 'contradicts', 'target_knowledge_id': identity()}})
        draft['proposal']['layouts'][0]['topics'][0]['units'].append({'knowledge_id': 'new-unit-2', 'position': 3})
        result, _ = self.propose(draft, replace(self.request, source=incoming))
        validate_integration_plan(result, base=BASE, source_reference=incoming.reference,
            source_item_ids=incoming.item_ids, base_reference=self.inspection.reference)
        claims = result.operations[0].payload.new_claims
        self.assertCountEqual([tuple(p.source_item_id for p in c.unit.provenance) for c in claims],
                              [('source-item-000001',), ('source-item-000002',)])
        for invalid in ([], ['unknown'], ['source-item-000001'] * 2, ['source-item-000003']):
            first['source_item_ids'] = invalid
            with self.assertRaises(GoldContractError):
                self.propose(draft, replace(self.request, source=source(*sorted(incoming.item_ids), 'source-item-000003')))

    def test_direct_replacements_cannot_drop_required_prior_support(self):
        from league_knowledge_platform.gold_application import validate_integration_plan
        for index in (2, 3, 4):
            with self.subTest(index=index):
                op = examples()[index]
                field = 'survivor_unit' if index == 4 else 'resulting_unit'
                proposed = replace(getattr(op.payload, field), provenance=(SUPPORT,))
                op = replace(op, payload=replace(op.payload, **{field: proposed}))
                invalid = plan(index, operations=(op,), base_reference=self.inspection.reference)
                with self.assertRaises(GoldGovernanceError) as caught:
                    validate_integration_plan(invalid, base=BASE, source_reference=self.request.source.reference,
                        source_item_ids=self.request.source.item_ids, base_reference=self.inspection.reference)
                self.assertEqual(caught.exception.code, 'PROVENANCE_PRESERVATION')
                diagnostic = caught.exception.diagnostics[0]
                self.assertEqual((diagnostic.operation_kind, diagnostic.missing_count), (op.kind.value, 1))

    def test_typed_omission_still_fails_with_bounded_sanitized_diagnostics(self):
        from league_knowledge_platform.gold_application import validate_integration_plan
        incoming = source(*(f'source-item-{i:06}' for i in range(1, 31)))
        refs = tuple(GoldProvenance(incoming.reference, i) for i in sorted(incoming.item_ids))
        op = examples()[1]
        op = replace(op, operation_id='private-operation-text', source_refs=refs,
            payload=replace(op.payload, new_unit=replace(op.payload.new_unit,
                unit=replace(op.payload.new_unit.unit, content='private-unit-content', provenance=(refs[0],)))))
        invalid = plan(1, operations=(op,), source_reference=incoming.reference, base_reference=self.inspection.reference)
        with self.assertRaises(GoldGovernanceError) as caught:
            validate_integration_plan(invalid, base=BASE, source_reference=incoming.reference,
                                      source_item_ids=incoming.item_ids, base_reference=self.inspection.reference)
        error = caught.exception
        self.assertEqual(error.code, 'PROVENANCE_PRESERVATION')
        diagnostic = error.diagnostics[0]
        self.assertEqual((diagnostic.operation_index, diagnostic.operation_kind, diagnostic.missing_count), (1, 'CREATE', 29))
        self.assertEqual(len(diagnostic.missing_reference_hashes), 20)
        self.assertEqual(diagnostic.omitted_count, 9)
        self.assertEqual(diagnostic.operation_id_hash, sha256(op.operation_id.encode()).hexdigest())
        encoded = json.dumps(asdict(diagnostic))
        self.assertNotIn(op.operation_id, encoded)
        self.assertNotIn(op.payload.new_unit.unit.content, encoded)

    def test_diagnostics_survive_preparation_and_history_wrappers(self):
        incoming = source('source-item-000001', 'source-item-000002')
        refs = tuple(GoldProvenance(incoming.reference, i) for i in sorted(incoming.item_ids))
        bad = replace(examples()[1], source_refs=refs)
        def propose(request):
            return plan(1, operations=(bad,), source_reference=request.source.reference,
                        base_reference=request.inspection.reference)
        baseline = load_gold_history(self.gold)
        with patch('league_knowledge_platform.gold_integration.load_integration_source', return_value=incoming), \
                patch('league_knowledge_platform.gold_commit.load_integration_source', return_value=incoming):
            for wrapped in (False, True):
                validator = FakeValidator()
                call = integrate_source_knowledge if wrapped else prepare_gold_integration
                with self.assertRaises(GoldContractError) as caught:
                    call('B', agent=FakeAgent([propose]), validator=validator, gold_config=self.gold)
                error = caught.exception
                self.assertEqual((error.code, error.phase, error.rounds), ('PROVENANCE_PRESERVATION', 'PLAN', ()))
                self.assertEqual(error.diagnostics[0].missing_count, 1)
                self.assertEqual(validator.calls, [])
        self.assertEqual(load_gold_history(self.gold), baseline)

    def test_unvalidated_diagnostic_payloads_are_not_forwarded(self):
        from league_knowledge_platform.gold_history import history_errors
        error = IntegrationOperationalError('INVALID_OUTPUT', diagnostics=({'content': 'private'},))
        self.assertEqual(error.diagnostics, ())
        with self.assertRaises(GoldHistoryError) as caught:
            with history_errors():
                error.diagnostics = ({'provider_response': 'private'},)
                raise error
        self.assertEqual(caught.exception.diagnostics, ())
