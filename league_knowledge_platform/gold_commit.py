"""Durable commit/replay of existing preparation, with one canonical selector."""

from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from uuid import uuid4

from . import _corpus_trace as trace
from . import _bronze_filesystem as source_fs, _gold_filesystem as fs
from .gold_document_models import GoldConfig
from .gold_store import (
    LoadedGoldSnapshot, _manifest, _read_selection, _read_selector, _stage_gold_snapshot, stage_gold_snapshot,
)
from .gold_integration import prepare_gold_integration
from .bronze import DEFAULT_BRONZE_CONFIG
from .silver import DEFAULT_SILVER_CONFIG
from .gold_application import logical_gold_hash
from .gold_blocks import NoUsefulGoldKnowledge, PreparedGoldBlocks, _prepare_blocks, validate_add_reuse, verify_bronze_lineage
from .gold_integration_input import load_integration_source
from .gold_integration_models import IntegrationConfig, IntegrationOperationalError
from .gold_models import GoldContractError
from .source_audit_input import read_source_file
from .source_audit_models import DEFAULT_SOURCE_AUDIT_CONFIG, SourceAuditError
from .source_knowledge import canonical_source_knowledge_path
from .gold_history import (
    history_errors, load_gold_history, read_selected_history, history_node, history_path, coordinated_selector,
)
from .gold_history_models import (
    GoldCommitError, GoldHistoryReference, GoldCommitResult,
    GoldSourceIntegrationRecord, check,
)
from .gold_history_codec import document, encode_history


class _GoldWriterSession:
    """Keep a validated history only while its canonical selector is unchanged."""

    def __init__(self, config):
        self.config = config
        self.selector = None
        self.view = None
        self.loaded = None

    def history(self, selector=None, loaded=None):
        with history_errors():
            if selector is None:
                selector = _read_selector(self.config)
            if selector != self.selector:
                if loaded is None:
                    selector, loaded = _read_selection(self.config)
                self.view = read_selected_history(self.config, selector, loaded)
                self.selector = selector
                self.loaded = loaded
            return self.view

    def load_snapshot(self, config):
        check(config == self.config, "SESSION_CONFIG")
        self.history()
        return self.loaded

    def integrate(self, video_id, *, agent, bronze_config, **source_configs):
        return _integrate_source_knowledge(
            video_id, gold_config=self.config, bronze_config=bronze_config, agent=agent,
            integration_config=IntegrationConfig(), clock=None, source_configs=source_configs, session=self,
        )

    def accept(self, selector, reference, record, snapshot):
        check(_read_selector(self.config) == selector, "POST_PUBLICATION_INTEGRITY")
        self.view = replace(self.view, reference=reference, gold_reference=record.result_reference,
                            integrations=(*self.view.integrations, record))
        self.loaded = LoadedGoldSnapshot(record.result_reference, snapshot)
        self.selector = selector
        return self.view


def _validate_source_match(result, source):
    check(source.reference == result.source_reference, "SOURCE_COMPATIBILITY")
    if isinstance(result, GoldSourceIntegrationRecord):
        check(bool(source.item_ids), "SOURCE_OUTCOME")
        return
    if isinstance(result, PreparedGoldBlocks):
        validate_add_reuse(result.base_snapshot, result.candidate_snapshot, result.source_reference,
                           result.affected_knowledge_ids, check, source_ids=source.item_ids)
        return
    check(source.item_ids == frozenset(result.source_item_ids), "SOURCE_COMPATIBILITY")
    check((source.artifact.outcome.value == "NO_SOURCE_KNOWLEDGE") == (result.outcome == "NO_SOURCE_KNOWLEDGE"), "SOURCE_OUTCOME")


def _admit_source(video_id, source_configs):
    try:
        return load_integration_source(video_id, **source_configs)
    except GoldContractError as error:
        raise IntegrationOperationalError(error.code, phase="INPUT") from None
    except SourceAuditError as error:
        raise IntegrationOperationalError(error.kind, phase="INPUT") from None
    except OSError:
        raise IntegrationOperationalError("SOURCE_FILESYSTEM", phase="INPUT") from None


def _source_matches(result, source_configs, bronze_config):
    source = _admit_source(result.source_reference.source_id, source_configs)
    _validate_source_match(result, source)
    if isinstance(result, PreparedGoldBlocks):
        verify_bronze_lineage(source, bronze_config, source_configs.get("silver_config", DEFAULT_SILVER_CONFIG))
    return source


def _reused(view, record, source, gold_config=None, *, bronze_config=DEFAULT_BRONZE_CONFIG,
            silver_config=DEFAULT_SILVER_CONFIG):
    _validate_source_match(record, source)
    if isinstance(record, GoldSourceIntegrationRecord):
        verify_bronze_lineage(source, bronze_config, silver_config)
        _, snapshot = _manifest(gold_config, record.result_reference)
        units = {unit.knowledge_id: unit for document in snapshot.documents for unit in document.units}
        for identity in record.affected_knowledge_ids:
            items = {ref.source_item_id for ref in units[identity].provenance
                     if ref.source_knowledge_artifact == source.reference}
            check(bool(items) and items <= source.item_ids, "GOLD_SOURCE_REFERENCE")
    return GoldCommitResult(record, view.gold_reference, view.reference, True)


def _publish_prepared(result, record_builder, *, gold_config, clock, source_configs,
                      bronze_config=DEFAULT_BRONZE_CONFIG, session=None):
    """Publish a validated prepared result without additional semantic work.

    History must be enabled explicitly. A successful replay returns the prior ID,
    even after legitimate later audited evolution. A new stale proposal fails.
    """
    with history_errors():
        source = _source_matches(result, source_configs, bronze_config)
        view = session.history() if session is not None else load_gold_history(gold_config)
        prior = view.find_integration(result.source_reference)
        if prior is not None:
            return _reused(view, prior, source, gold_config, bronze_config=bronze_config,
                           silver_config=source_configs.get("silver_config", DEFAULT_SILVER_CONFIG))
        check(view.gold_reference == result.base_reference, "STALE_PREPARED_INTEGRATION")
        target = result.base_reference
        if result.would_change_gold:
            routes = {d.document_id: d.document_id
                      for d in result.candidate_snapshot.documents}
            if session is None:
                target = stage_gold_snapshot(result.candidate_snapshot, config=gold_config,
                                             base=result.base_reference, routes=routes).reference
            else:
                target = _stage_gold_snapshot(result.candidate_snapshot, config=gold_config,
                                              base=result.base_reference, routes=routes,
                                              loaded_gold=session.loaded).reference
        with fs.publication_guard(gold_config.root):
            selector, loaded = _read_selection(gold_config)
            view = (session.history(selector, loaded) if session is not None
                    else read_selected_history(gold_config, selector, loaded))
            source = _source_matches(result, source_configs, bronze_config)
            prior = view.find_integration(result.source_reference)
            if prior is not None:
                return _reused(view, prior, source, gold_config, bronze_config=bronze_config,
                           silver_config=source_configs.get("silver_config", DEFAULT_SILVER_CONFIG))
            check(loaded.reference == result.base_reference and loaded.snapshot == result.base_snapshot,
                  "STALE_PREPARED_INTEGRATION")
            check(_manifest(gold_config, target)[1] == result.candidate_snapshot, "STAGED_GOLD")
            # A failed source publication can leave its canonical file visible before it is durable.
            config = source_configs.get("config", DEFAULT_SOURCE_AUDIT_CONFIG)
            path = canonical_source_knowledge_path(source.reference.source_id, config)
            try:
                source_fs.confirm_durable(path)
                content = read_source_file(path, config.root)
            except OSError:
                raise GoldCommitError("SOURCE_ARTIFACT_DURABILITY", phase="PERSISTENCE") from None
            check(sha256(content).hexdigest() == source.reference.sha256, "SOURCE_CHANGED")
            timestamp = datetime.now(timezone.utc) if clock is None else clock()
            if isinstance(timestamp, datetime):
                timestamp = timestamp.isoformat()
            record = record_builder(result, target, timestamp)
            if session is not None:
                check(type(record) is GoldSourceIntegrationRecord, "SESSION_RECORD")
                check(all(old.integration_id != record.integration_id for old in view.integrations),
                      "DUPLICATE_INTEGRATION")
            identity = uuid4().hex
            content = encode_history(history_node(identity, view.reference, result.base_reference, target,
                record.base_sha256, record.candidate_sha256, document(record)))
            fs.write_exclusive(history_path(gold_config, identity), content)
            reference = GoldHistoryReference(identity, sha256(content).hexdigest())
            proposed = coordinated_selector(target, reference)
            if session is None:
                read_selected_history(gold_config, proposed, LoadedGoldSnapshot(target, result.candidate_snapshot))
            else:
                stored = fs.read_bytes(history_path(gold_config, identity))
                check(stored == content, "STAGED_HISTORY")
            check(_read_selector(gold_config) == selector, "COMMIT_SELECTION_CHANGED")
            try:
                fs.replace_selector(gold_config.root, encode_history(proposed))
            except OSError:
                # The atomic replacement may already have happened. Confirm only
                # a fully validated visible success; never repair or half-rollback.
                confirmed = load_gold_history(gold_config)
                found = confirmed.find_integration(result.source_reference)
                if found is None or found.integration_id != record.integration_id:
                    raise GoldCommitError("COMMIT_PUBLICATION_FAILED") from None
                return GoldCommitResult(found, confirmed.gold_reference, confirmed.reference, False)
            confirmed = (session.accept(proposed, reference, record, result.candidate_snapshot) if session is not None
                         else load_gold_history(gold_config))
            check(confirmed.reference == reference and confirmed.get_integration(record.integration_id) == record,
                  "POST_PUBLICATION_INTEGRITY")
            return GoldCommitResult(record, confirmed.gold_reference, confirmed.reference, False)


def _source_record(result, target, timestamp):
    return GoldSourceIntegrationRecord(2, 2, "integration-" + uuid4().hex, timestamp, result.source_reference,
        result.base_reference, target, logical_gold_hash(result.base_snapshot), logical_gold_hash(result.candidate_snapshot),
        "ADDED_OR_SUPPORTED" if result.would_change_gold else "REUSED_BLOCKS", result.affected_knowledge_ids)


def commit_prepared_integration(result, *, gold_config=GoldConfig(), bronze_config=DEFAULT_BRONZE_CONFIG,
                                clock=None, **source_configs):
    """Publish the validated additive candidate through the existing atomic selector."""
    with history_errors():
        check(type(result) is PreparedGoldBlocks, "PREPARED_GOLD_BLOCKS")
        return _publish_prepared(result, _source_record, gold_config=gold_config, clock=clock,
                                 bronze_config=bronze_config, source_configs=source_configs)


def integrate_source_knowledge(video_id, *, gold_config=GoldConfig(), bronze_config=DEFAULT_BRONZE_CONFIG, agent=None,
                               integration_config=IntegrationConfig(), clock=None, **source_configs):
    """Return a compatible recorded success, a new durable success, or a valid empty result."""
    return _integrate_source_knowledge(video_id, gold_config=gold_config, bronze_config=bronze_config,
                                       agent=agent, integration_config=integration_config, clock=clock,
                                       source_configs=source_configs)


def _integrate_source_knowledge(video_id, *, gold_config, bronze_config, agent, integration_config, clock,
                                source_configs, session=None):
    with history_errors():
        source = _admit_source(video_id, source_configs)
        view = session.history() if session is not None else load_gold_history(gold_config)
        prior = view.find_integration(source.reference)
        if prior is not None:
            return _reused(view, prior, source, gold_config, bronze_config=bronze_config,
                           silver_config=source_configs.get("silver_config", DEFAULT_SILVER_CONFIG))
        if session is not None:
            with trace.step("gold_planning") as timing:
                prepared = _prepare_blocks(video_id, load_integration_source, agent=agent, gold_config=gold_config,
                                           bronze_config=bronze_config, integration_config=integration_config,
                                           source_configs=source_configs, loaded_gold=session.loaded)
                if isinstance(prepared, NoUsefulGoldKnowledge):
                    timing["outcome"] = "no_useful_knowledge"
        else:
            prepared = prepare_gold_integration(video_id, agent=agent, gold_config=gold_config,
                                               bronze_config=bronze_config, integration_config=integration_config,
                                               **source_configs)
        check(prepared.source_reference == source.reference, "SOURCE_CHANGED")
        if isinstance(prepared, NoUsefulGoldKnowledge):
            return prepared
        if session is not None:
            check(type(prepared) is PreparedGoldBlocks, "PREPARED_GOLD_BLOCKS")
            with trace.step("gold_commit") as timing:
                result = _publish_prepared(prepared, _source_record, gold_config=gold_config, clock=clock,
                                           source_configs=source_configs, bronze_config=bronze_config,
                                           session=session)
                timing.update(integration_id=result.integration.integration_id,
                              gold_manifest=result.gold_reference.manifest_sha256,
                              outcome="reused" if result.reused else "committed")
                return result
        return commit_prepared_integration(prepared, gold_config=gold_config, bronze_config=bronze_config,
                                           clock=clock, **source_configs)
