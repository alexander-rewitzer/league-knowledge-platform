"""Canonical input, portable routing and replay membership regressions, offline only."""

from legacy_gold_integration import prepare_gold_integration
from legacy_gold_integration import commit_prepared_integration
from legacy_gold_integration import integrate_source_knowledge

from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    GoldConfig, GoldHistoryError, GoldNoChangePayload, GoldProvenance, GoldSnapshot,
    SourceAuditConfig, enable_gold_integration_history,
    initialize_gold_integration_store, initialize_gold_store, load_gold_history, load_gold_snapshot, process_source_knowledge, publish_gold_snapshot, stage_gold_snapshot,
)
from league_knowledge_platform import _gold_filesystem as filesystem
from league_knowledge_platform.gold_events import derive_gold_events
from league_knowledge_platform.gold_history_codec import document as record_document, encode_history
from league_knowledge_platform.gold_integration_input import load_integration_source
from gold_integration_fixtures import BASE, FakeAgent, FakeValidator, plan, real_create
from source_audit_fixtures import (
    workspace, FakeAudit, FakeValidator as SourceValidator, audit_response, validator_evaluation,
)
from test_gold_governance_models import operation
from test_gold_models import identity
from test_gold_provenance import source_workspace


@contextmanager
def working_directory(directory):
    original = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(original)


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob('*') if p.is_file()}


def no_change(request):
    support = tuple(GoldProvenance(request.source.reference, item) for item in sorted(request.source.item_ids))
    intent = operation(GoldNoChangePayload((identity(),)), refs=support)
    return plan(operations=(intent,), source_reference=request.source.reference, base_reference=request.inspection.reference)


class GoldCommitCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.configs, self.source_path, _ = source_workspace(self.root / 'data', 'B')
        self.gold = GoldConfig(self.root / 'gold')
        baseline = initialize_gold_store(self.gold)
        staged = stage_gold_snapshot(BASE, config=self.gold, base=baseline)
        publish_gold_snapshot(staged, config=self.gold, expected_base=baseline)
        enable_gold_integration_history(self.gold)

    def prepare(self):
        return prepare_gold_integration('B', gold_config=self.gold, agent=FakeAgent([no_change]),
                                        validator=FakeValidator(), **self.configs)

    def seed_inconsistent_empty_success(self):
        """Create real empty success, then make its hashes valid for a wrong source."""
        configs, _ = workspace(self.root / 'empty', empty=True)
        process_source_knowledge('A', validator_capability=SourceValidator([validator_evaluation()]), **configs)
        initial = integrate_source_knowledge('A', gold_config=self.gold, **configs)
        incoming = load_integration_source('B', **self.configs)
        record = replace(initial.integration, source_reference=incoming.reference, events=())
        snapshot = load_gold_snapshot(self.gold).snapshot
        record = replace(record, events=derive_gold_events(record, snapshot, snapshot))
        self.select_rehashed(record)
        # This is the observed gap: stored consistency alone admits the record.
        self.assertEqual(load_gold_history(self.gold).integrations, (record,))
        return record

    def select_rehashed(self, record):
        selector_path = self.gold.root / 'CURRENT.json'
        selector = json.loads(selector_path.read_bytes())
        history_path = self.gold.root / 'history' / (selector['integration_history']['commit_id'] + '.json')
        history = json.loads(history_path.read_bytes())
        history['integration'] = record_document(record)
        encoded = encode_history(history)
        history_path.write_bytes(encoded)
        selector['integration_history']['sha256'] = sha256(encoded).hexdigest()
        selector_path.write_bytes(encode_history(selector))

    def test_default_source_root_commits_and_replays_the_canonical_source(self):
        configs = {name: value for name, value in self.configs.items() if name != 'config'}
        upstream = files(self.root / 'data')
        gold = GoldConfig(self.root / 'new-gold')
        initialize_gold_integration_store(gold)
        agent, validator = FakeAgent([real_create]), FakeValidator()
        with patch('league_knowledge_platform.gold_integration_input.DEFAULT_SOURCE_AUDIT_CONFIG',
                   self.configs['config']), patch('league_knowledge_platform.gold_commit.DEFAULT_SOURCE_AUDIT_CONFIG',
                                                  self.configs['config']), working_directory(self.root):
            first = integrate_source_knowledge('B', gold_config=gold, agent=agent, validator=validator, **configs)
            replay = integrate_source_knowledge('B', gold_config=gold, **configs)
        self.assertTrue(replay.reused)
        self.assertEqual(replay.integration, first.integration)
        self.assertEqual(first.integration.source_reference.relative_path, 'youtube/id-42.json')
        self.assertEqual((len(agent.calls), len(validator.calls)), (1, 1))
        self.assertEqual(files(self.root / 'data'), upstream)

    def test_relative_roots_and_absolute_replay_from_another_working_directory(self):
        relative = {**self.configs, 'config': SourceAuditConfig(Path('data/source-knowledge'))}
        gold = GoldConfig(self.root / 'new-gold')
        initialize_gold_integration_store(gold)
        with working_directory(self.root):
            first = integrate_source_knowledge('B', gold_config=gold, agent=FakeAgent([real_create]),
                                               validator=FakeValidator(), **relative)
        before = files(gold.root)
        elsewhere = self.root / 'elsewhere'
        elsewhere.mkdir()
        with working_directory(elsewhere), patch('socket.create_connection', side_effect=AssertionError):
            absolute = integrate_source_knowledge('B', gold_config=gold, **self.configs)
            parent_relative = {**self.configs, 'config': SourceAuditConfig('../data/source-knowledge')}
            replay = integrate_source_knowledge('B', gold_config=gold, **parent_relative)
        self.assertTrue(absolute.reused and replay.reused)
        self.assertEqual(absolute.integration, first.integration)
        self.assertEqual(replay.integration, first.integration)
        self.assertEqual(files(gold.root), before)

    def test_invalid_relative_source_does_not_fall_back_to_another_canonical_root(self):
        elsewhere = self.root / 'elsewhere'
        elsewhere.mkdir()
        before = files(self.gold.root)
        with working_directory(elsewhere), patch('socket.create_connection', side_effect=AssertionError):
            with self.assertRaises(GoldHistoryError):
                integrate_source_knowledge('B', gold_config=self.gold,
                    **{**self.configs, 'config': SourceAuditConfig('data/source-knowledge')})
        self.assertEqual(files(self.gold.root), before)

    def test_expanded_source_root_matches_the_absolute_canonical_locator(self):
        with patch.dict(os.environ, {'USERPROFILE': str(self.root), 'HOME': str(self.root)}):
            expanded = load_integration_source('B', **{**self.configs, 'config': SourceAuditConfig('~/data/source-knowledge')})
        absolute = load_integration_source('B', **self.configs)
        self.assertEqual(expanded, absolute)

    def test_default_empty_source_replays_without_semantic_calls(self):
        configs, _ = workspace(self.root / 'data-empty' / 'data', empty=True)
        process_source_knowledge('A', validator_capability=SourceValidator([validator_evaluation()]), **configs)
        source = configs.pop('config')
        with patch('league_knowledge_platform.gold_integration_input.DEFAULT_SOURCE_AUDIT_CONFIG', source), \
                patch('league_knowledge_platform.gold_commit.DEFAULT_SOURCE_AUDIT_CONFIG', source), \
                working_directory(self.root / 'data-empty'), \
                patch('legacy_gold_integration.prepare_gold_integration', wraps=prepare_gold_integration) as prepare:
            first = integrate_source_knowledge('A', gold_config=self.gold, **configs)
            before = files(self.gold.root)
            replay = integrate_source_knowledge('A', gold_config=self.gold, **configs)
        self.assertEqual(first.integration.outcome, 'NO_SOURCE_KNOWLEDGE')
        self.assertTrue(replay.reused)
        self.assertEqual(replay.integration, first.integration)
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(first.integration.rounds, ())
        self.assertEqual(files(self.gold.root), before)

    def test_changed_commit_accepts_valid_semantic_keys_with_legacy_safe_routes(self):
        for key in ('con', 'aux', 'com1', 'lpt9', 'nul', 'a' * 80):
            with self.subTest(key=key):
                gold = GoldConfig(self.root / ('gold-' + key[:5]))
                baseline = initialize_gold_store(gold)
                logical = replace(BASE.documents[0], domain_key=key,
                                  entity=replace(BASE.documents[0].entity, namespace=key, entity_key=key))
                snapshot = GoldSnapshot((logical,))
                staged = stage_gold_snapshot(snapshot, config=gold, base=baseline,
                                              routes={logical.document_id: 'legacy/valid-route'})
                publish_gold_snapshot(staged, config=gold, expected_base=baseline)
                enable_gold_integration_history(gold)
                old_files = files(gold.root)

                def create(request):
                    proposal = real_create(request)
                    new_layout = proposal.proposed_layout[0]
                    new_layout = replace(new_layout, title=logical.title, domain_key=key, entity=logical.entity,
                                         topics=(replace(logical.topics[0], units=logical.topics[0].units +
                                                 (replace(new_layout.topics[0].units[0], position=2),)),))
                    op = proposal.operations[0]
                    op = replace(op, payload=replace(op.payload, new_unit=replace(op.payload.new_unit,
                         placement=replace(op.payload.new_unit.placement, position=2))))
                    return replace(proposal, operations=(op,), proposed_layout=(new_layout,))

                prepared = prepare_gold_integration('B', gold_config=gold, agent=FakeAgent([create]),
                                                    validator=FakeValidator(), **self.configs)
                committed = commit_prepared_integration(prepared, gold_config=gold, **self.configs)
                self.assertTrue(prepared.would_change_gold)
                self.assertEqual(load_gold_snapshot(gold).snapshot, prepared.candidate_snapshot)
                after = load_gold_snapshot(gold).snapshot.documents[0]
                self.assertEqual((after.entity.namespace, after.entity.entity_key, after.domain_key), (key, key, key))
                for path, content in old_files.items():
                    if path != 'CURRENT.json':
                        self.assertEqual((gold.root / path).read_bytes(), content)
                self.assertEqual(load_gold_history(gold).integrations, (committed.integration,))
                replay = integrate_source_knowledge('B', gold_config=gold, **self.configs)
                self.assertEqual(replay.integration, committed.integration)
                self.assertTrue(replay.reused)

    def test_replay_rejects_rehashed_empty_success_for_a_nonempty_canonical_source(self):
        self.seed_inconsistent_empty_success()
        before = files(self.gold.root)
        with patch('legacy_gold_integration.prepare_gold_integration', side_effect=AssertionError):
            with self.assertRaises(GoldHistoryError) as caught:
                integrate_source_knowledge('B', gold_config=self.gold, **self.configs)
        self.assertEqual(caught.exception.code, 'SOURCE_COMPATIBILITY')
        self.assertEqual(files(self.gold.root), before)

    def test_prepared_replay_rejects_the_same_inconsistent_success(self):
        prepared = self.prepare()
        self.seed_inconsistent_empty_success()
        before = files(self.gold.root)
        with self.assertRaises(GoldHistoryError) as caught:
            commit_prepared_integration(prepared, gold_config=self.gold, **self.configs)
        self.assertEqual(caught.exception.code, 'SOURCE_COMPATIBILITY')
        self.assertEqual(files(self.gold.root), before)

    def test_guarded_replay_rejects_an_inconsistent_success_selected_after_initial_check(self):
        prepared = self.prepare()
        selector_path = self.gold.root / 'CURRENT.json'
        baseline = selector_path.read_bytes()
        record = self.seed_inconsistent_empty_success()
        conflicting = selector_path.read_bytes()
        selector_path.write_bytes(baseline)
        publication_guard = filesystem.publication_guard

        @contextmanager
        def concurrent_selection(root):
            selector_path.write_bytes(conflicting)
            with publication_guard(root):
                yield

        with patch.object(filesystem, 'publication_guard', concurrent_selection):
            with self.assertRaises(GoldHistoryError) as caught:
                commit_prepared_integration(prepared, gold_config=self.gold, **self.configs)
        self.assertEqual(caught.exception.code, 'SOURCE_COMPATIBILITY')
        self.assertEqual(selector_path.read_bytes(), conflicting)
        self.assertEqual(load_gold_history(self.gold).integrations, (record,))

    def test_guarded_replay_reloads_the_canonical_source_before_returning_success(self):
        prepared = self.prepare()
        selector_path = self.gold.root / 'CURRENT.json'
        baseline = selector_path.read_bytes()
        committed = commit_prepared_integration(prepared, gold_config=self.gold, **self.configs)
        concurrent_selector = selector_path.read_bytes()
        selector_path.write_bytes(baseline)
        original_source = self.source_path.read_bytes()
        publication_guard = filesystem.publication_guard

        @contextmanager
        def change_before_guard(root):
            selector_path.write_bytes(concurrent_selector)
            # Still valid JSON and the same canonical items, but a different exact artifact hash.
            self.source_path.write_bytes(original_source + b' ')
            with publication_guard(root):
                yield

        with patch.object(filesystem, 'publication_guard', change_before_guard):
            with self.assertRaises(GoldHistoryError) as caught:
                commit_prepared_integration(prepared, gold_config=self.gold, **self.configs)
        self.assertEqual(caught.exception.code, 'SOURCE_COMPATIBILITY')
        self.assertEqual(selector_path.read_bytes(), concurrent_selector)
        self.assertEqual(load_gold_history(self.gold).integrations, (committed.integration,))

    def test_replay_rejects_unknown_item_in_otherwise_consistent_nonempty_history(self):
        committed = commit_prepared_integration(self.prepare(), gold_config=self.gold, **self.configs)
        record = committed.integration
        unknown = 'source-item-999999'
        altered = replace(record, source_item_ids=(unknown,),
            operations=(replace(record.operations[0], source_item_ids=(unknown,)),),
            effects=replace(record.effects, source_item_accounting=((unknown, ('op-1',)),)), events=())
        snapshot = load_gold_snapshot(self.gold).snapshot
        altered = replace(altered, events=derive_gold_events(altered, snapshot, snapshot))
        self.select_rehashed(altered)
        self.assertEqual(load_gold_history(self.gold).integrations, (altered,))
        before = files(self.gold.root)
        with self.assertRaises(GoldHistoryError) as caught:
            integrate_source_knowledge('B', gold_config=self.gold, **self.configs)
        self.assertEqual(caught.exception.code, 'SOURCE_COMPATIBILITY')
        self.assertEqual(files(self.gold.root), before)

    def test_replay_rejects_history_that_omits_a_canonical_source_item(self):
        configs, _ = workspace(self.root / 'two-items')
        process_source_knowledge('A', audit_capability=FakeAudit([audit_response(
            ('Preserve Charm.', ('input-000001',)), ('Missing it creates an engage window.', ('input-000002',)))]),
            validator_capability=SourceValidator([validator_evaluation()]), **configs)
        first = integrate_source_knowledge('A', gold_config=self.gold, agent=FakeAgent([no_change]),
                                           validator=FakeValidator(), **configs)
        record = first.integration
        self.assertEqual(len(record.source_item_ids), 2)
        kept = record.source_item_ids[0]
        altered = replace(record, source_item_ids=(kept,),
            operations=(replace(record.operations[0], source_item_ids=(kept,)),),
            effects=replace(record.effects, source_item_accounting=((kept, ('op-1',)),)), events=())
        snapshot = load_gold_snapshot(self.gold).snapshot
        altered = replace(altered, events=derive_gold_events(altered, snapshot, snapshot))
        self.select_rehashed(altered)
        self.assertEqual(load_gold_history(self.gold).integrations, (altered,))
        before = files(self.gold.root)
        with patch('legacy_gold_integration.prepare_gold_integration', side_effect=AssertionError):
            with self.assertRaises(GoldHistoryError) as caught:
                integrate_source_knowledge('A', gold_config=self.gold, **configs)
        self.assertEqual(caught.exception.code, 'SOURCE_COMPATIBILITY')
        self.assertEqual(files(self.gold.root), before)


if __name__ == '__main__':
    unittest.main()
