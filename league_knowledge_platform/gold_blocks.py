"""Prepare additive Gold blocks using immutable section and source evidence."""

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import re
import unicodedata

from .bronze import BronzeContractError, canonical_bronze_path, decode_bronze_artifact
from .gold_application import _versioned_candidate, document_layout
from .gold_document_models import GoldConfig, GoldDocumentLayout, GoldEntity, GoldSnapshot, GoldTopic, GoldUnitPlacement, new_topic_id
from .gold_documents import (decode_gold_document_pair, encode_gold_document_metadata, normalize_gold_structure,
                             render_gold_document, validate_document_transition, validate_gold_snapshot)
from .gold_inspection import open_gold_inspection
from .gold_integration_input import json_value
from .gold_integration_models import IntegrationConfig, IntegrationOperationalError, require
from .gold_models import (GoldContractError, GoldContractState, GoldDocumentVersion, GoldKnowledgeUnit,
                          GoldProvenance, GoldSourceArtifactReference, GoldStatus, new_document_id, new_knowledge_id, _text)
from .gold_store import GoldSnapshotReference
from .silver import DEFAULT_SILVER_CONFIG, SilverError, canonical_silver_path, decode_silver_artifact, validate_silver_against_bronze
from .source_audit_input import load_source_audit_input, read_source_file, resolved_source_path
from .source_audit_models import SourceAuditError


@dataclass(frozen=True, slots=True)
class NoUsefulGoldKnowledge:
    source_reference: GoldSourceArtifactReference
    outcome: str = field(default="NO_USEFUL_KNOWLEDGE", init=False)


@dataclass(frozen=True, slots=True)
class PreparedGoldBlocks:
    source_reference: GoldSourceArtifactReference
    base_reference: GoldSnapshotReference
    base_snapshot: GoldSnapshot = field(repr=False)
    candidate_snapshot: GoldSnapshot = field(repr=False)
    affected_knowledge_ids: tuple[str, ...]

    @property
    def would_change_gold(self):
        return self.candidate_snapshot != self.base_snapshot


def _normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def _fields(value, *names):
    require(type(value) is dict and value.keys() == set(names), "INVALID_BLOCK_SHAPE")


def _routing_key(value):
    _text(value)
    name = _normalized(value).casefold()
    if len(name) <= 80 and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        return name
    stem = re.sub(r"[^a-z0-9]+", "-", name).strip("-")[:60].strip("-") or "label"
    return stem + "-" + sha256(name.encode("utf-8")).hexdigest()[:16]


def _document_scope(document):
    return document.entity.namespace, document.entity.entity_key, document.domain_key


def _topic_name(title):
    return _normalized(title).casefold()


def _next_position(members):
    return max((member.position for member in members), default=-1) + 1


def _validate_append_positions(previous, appended, check):
    start = _next_position(previous)
    check(all(member.position == index for index, member in enumerate(appended, start)), "GOLD_ADDITION_POSITION")


_PROVIDER_DIAGNOSTICS = frozenset({
    "AUTHENTICATION", "AUTHORIZATION", "BALANCE", "CONFIGURATION", "CONTEXT_LIMIT", "INCOMPLETE_RESPONSE",
    "INVALID_OUTPUT", "INVALID_REQUEST", "INVALID_RESPONSE_ENVELOPE", "MALFORMED_JSON", "MALFORMED_RESPONSE_JSON",
    "NETWORK", "OUTPUT_LIMIT", "OUTPUT_TRUNCATED", "PROVIDER_CONTRACT", "RATE_LIMIT", "REQUEST_SIZE_LIMIT",
    "RESPONSE_SIZE_LIMIT", "SERVICE", "TIMEOUT",
})


def _propose(agent, payload, output_limit):
    try:
        propose = getattr(agent, "propose_blocks", None)
        if not callable(propose):
            raise IntegrationOperationalError("CONFIGURATION")
        return propose(payload, output_limit)
    except IntegrationOperationalError as error:
        if type(error.code) is str and error.code in _PROVIDER_DIAGNOSTICS:
            raise
    except Exception:
        pass
    raise IntegrationOperationalError("PROVIDER_FAILURE") from None


def _block(value, source, allowed, observed, layouts, units):
    _fields(value, "text", "source_item_ids", "placement")
    text = value["text"]
    _text(text)
    ids = value["source_item_ids"]
    require(type(ids) is list and bool(ids) and all(type(item) is str for item in ids)
            and len(set(ids)) == len(ids), "INVALID_SOURCE_REFERENCES")
    require(set(ids) <= allowed, "INVALID_SOURCE_REFERENCES")
    provenance = {GoldProvenance(source, item) for item in ids}
    placement = value["placement"]
    if type(placement) is dict and "document_id" in placement:
        _fields(placement, "document_id", "topic_id")
        pair = placement["document_id"], placement["topic_id"]
        require(all(type(v) is str for v in pair) and pair in observed, "UNKNOWN_GOLD_PLACEMENT")
        layout = layouts[pair[0]]
        topic = next(t for t in layout.topics if t.topic_id == pair[1])
    else:
        _fields(placement, "entity", "domain", "topic")
        entity = placement["entity"]
        _fields(entity, "namespace", "key", "name")
        entity = GoldEntity(_routing_key(entity["namespace"]), _routing_key(entity["key"]), entity["name"])
        domain, title = _routing_key(placement["domain"]), placement["topic"]
        _text(title)
        matches = [d for d in layouts.values() if _document_scope(d) == (entity.namespace, entity.entity_key, domain)]
        require(len(matches) <= 1, "AMBIGUOUS_GOLD_DOCUMENT")
        layout = matches[0] if matches else GoldDocumentLayout(
            GoldDocumentVersion(new_document_id(), 1), entity.display_name, entity, domain)
        topics = [t for t in layout.topics if _topic_name(t.title) == _topic_name(title)]
        require(len(topics) <= 1, "AMBIGUOUS_GOLD_TOPIC")
        topic = topics[0] if topics else GoldTopic(new_topic_id(), title, _next_position(layout.topics))

    for member in topic.units:
        old = units[member.knowledge_id]
        if _normalized(old.content) == _normalized(text):
            units[old.knowledge_id] = replace(old, provenance=tuple(set(old.provenance) | provenance))
            return old.knowledge_id
    identity = new_knowledge_id()
    units[identity] = GoldKnowledgeUnit(identity, text, tuple(provenance), GoldStatus.ACTIVE)
    position = _next_position(topic.units)
    topic = replace(topic, units=(*topic.units, GoldUnitPlacement(identity, position)))
    layouts[layout.document_id] = replace(layout, topics=(*[t for t in layout.topics if t.topic_id != topic.topic_id], topic))
    return identity


def validate_add_reuse(before, after, source, affected, check, *, source_ids=None):
    """Validate the same additive boundary for prepared and persisted candidates."""
    validate_gold_snapshot(before)
    validate_gold_snapshot(after)
    validate_document_transition(before, after)
    check(after == _versioned_candidate(after, before), "GOLD_DOCUMENT_VERSION")
    original = {d.document_id: d for d in before.documents}
    final = {d.document_id: d for d in after.documents}
    check(original.keys() <= final.keys(), "GOLD_DOCUMENT_REMOVED")
    primary = {u.knowledge_id: u for d in after.documents for u in d.units}
    check(type(affected) is tuple and all(type(i) is str for i in affected) and bool(affected)
          and affected == tuple(sorted(set(affected))) and set(affected) <= primary.keys(), "GOLD_AFFECTED_IDS")
    changed = set()
    scopes = Counter(_document_scope(doc) for doc in after.documents)
    for doc in after.documents:
        prior = original.get(doc.document_id)
        retained = {u.knowledge_id: u for u in prior.units} if prior else {}
        previous_topics = prior.topics if prior else ()
        existing_topics = {topic.topic_id: topic for topic in previous_topics}
        topic_names = Counter(_topic_name(topic.title) for topic in doc.topics)
        new_topics = doc.topics[len(previous_topics):]
        if new_topics:
            # A new topic uses named routing. Existing topics can be resolved by ID.
            check(scopes[_document_scope(doc)] == 1, "AMBIGUOUS_GOLD_DOCUMENT")
        _validate_append_positions(previous_topics, new_topics, check)
        for topic in doc.topics:
            previous_topic = existing_topics.get(topic.topic_id)
            if previous_topic is None:
                check(topic_names[_topic_name(topic.title)] == 1, "AMBIGUOUS_GOLD_TOPIC")
            previous_members = previous_topic.units if previous_topic else ()
            new_members = topic.units[len(previous_members):]
            _validate_append_positions(previous_members, new_members, check)
            # Compare only additions. Historical identical blocks remain valid.
            seen = {_normalized(retained[member.knowledge_id].content) for member in previous_members}
            for member in new_members:
                content = _normalized(primary[member.knowledge_id].content)
                check(content not in seen, "GOLD_EXACT_REUSE_REQUIRED")
                seen.add(content)
        after_units = {u.knowledge_id: u for u in doc.units}
        check(retained.keys() <= after_units.keys(), "GOLD_UNIT_REMOVED")
        if prior:
            check((doc.title, doc.entity, doc.domain_key, doc.historical_units)
                  == (prior.title, prior.entity, prior.domain_key, prior.historical_units), "GOLD_DOCUMENT_CHANGED")
            topics = {t.topic_id: t for t in doc.topics}
            check(tuple(t.topic_id for t in doc.topics[:len(prior.topics)]) == tuple(t.topic_id for t in prior.topics),
                  "GOLD_PLACEMENT_CHANGED")
            for old_topic in prior.topics:
                new_topic = topics[old_topic.topic_id]
                check((new_topic.title, new_topic.position) == (old_topic.title, old_topic.position)
                      and new_topic.units[:len(old_topic.units)] == old_topic.units, "GOLD_PLACEMENT_CHANGED")
        else:
            check(not doc.historical_units, "GOLD_HISTORY_CHANGED")
        for identity, unit in after_units.items():
            old = retained.get(identity)
            if old:
                check(set(old.provenance) <= set(unit.provenance)
                      and replace(unit, provenance=old.provenance) == old, "GOLD_UNIT_CHANGED")
                added = set(unit.provenance) - set(old.provenance)
            else:
                check(not unit.relations, "GOLD_RELATION_CHANGED")
                added = unit.provenance
            if added:
                changed.add(identity)
                check(all(ref.source_knowledge_artifact == source for ref in added), "FOREIGN_GOLD_SUPPORT")
    check(changed <= set(affected), "GOLD_UNACCOUNTED_CHANGE")
    for identity in affected:
        items = {ref.source_item_id for ref in primary[identity].provenance if ref.source_knowledge_artifact == source}
        check(bool(items) and (source_ids is None or items <= source_ids), "GOLD_SOURCE_REFERENCE")


def verify_bronze_lineage(source, bronze_config, silver_config=DEFAULT_SILVER_CONFIG):
    """Verify the existing original bytes and timings. Never reacquire or clean."""
    video_id = source.reference.source_id
    provenance = source.artifact.provenance
    bronze_path = canonical_bronze_path(video_id, bronze_config)
    silver_path = canonical_silver_path(video_id, silver_config)
    try:
        bronze = read_source_file(bronze_path, bronze_config.root)
        silver = read_source_file(silver_path, silver_config.root)
        expected = ((bronze_path, bronze_config.root, bronze, provenance.bronze),
                    (silver_path, silver_config.root, silver, provenance.silver))
        for path, root, content, reference in expected:
            if (path.relative_to(resolved_source_path(root)).as_posix() != reference.relative_path
                    or sha256(content).hexdigest() != reference.sha256):
                raise IntegrationOperationalError("INPUT_EVIDENCE_CHANGED", phase="INPUT")
        validate_silver_against_bronze(decode_silver_artifact(silver), decode_bronze_artifact(bronze),
                                      bronze_sha256=provenance.bronze.sha256)
    except (OSError, SourceAuditError, SilverError, BronzeContractError):
        raise IntegrationOperationalError("BRONZE_LINEAGE", phase="INPUT") from None


def prepare_blocks(video_id, load_source, *, bronze_config, agent=None, gold_config=GoldConfig(),
                   integration_config=IntegrationConfig(), **source_configs):
    phase, section_id = "INPUT", None
    try:
        require(type(integration_config) is IntegrationConfig, "CONFIGURATION")
        source = load_source(video_id, **source_configs)
        silver_config = source_configs.get("silver_config", DEFAULT_SILVER_CONFIG)
        verify_bronze_lineage(source, bronze_config, silver_config)
        if not source.item_ids:
            return NoUsefulGoldKnowledge(source.reference)
        evidence = load_source_audit_input(video_id, **{k: v for k, v in source_configs.items() if k != "config"})
        require(evidence.provenance == source.artifact.provenance
                and evidence.validated_sections == source.artifact.validated_sections, "SOURCE_CHANGED")
        phase = "INSPECTION"
        inspection = open_gold_inspection(gold_config)
        base = inspection._loaded.snapshot
        layouts = {d.document_id: document_layout(d) for d in base.documents}
        units = {u.knowledge_id: u for u in validate_gold_snapshot(base).units}
        affected = set()
        # Use the pinned lexical inspection for bounded context. No model tool loop.
        by_section = {}
        for item in source.artifact.candidate.items:
            for section in {e.section_id for e in item.evidence}:
                by_section.setdefault(section, []).append({"id": item.item_id, "text": item.statement})
        for section in evidence.sections:
            section_id = section.section_id
            items = by_section.get(section_id)
            if not items:
                continue
            phase = "INSPECTION"
            matches = inspection.search_gold(" ".join(item["text"] for item in items), limit=5, status=GoldStatus.ACTIVE)
            observed = set()
            observation = []
            for match in matches.matches:
                view = match.unit
                observed.add((view.document_id, view.topic.topic_id))
                observation.append({"document_id": view.document_id, "topic_id": view.topic.topic_id,
                                    "entity": asdict(view.entity), "domain": view.domain_key,
                                    "topic": view.topic.title, "text": view.unit.content})
            require(len(json_value(observation).encode("utf-8")) <= integration_config.max_inspection_bytes,
                    "INSPECTION_LIMIT")
            phase = "AGENT"
            draft = _propose(agent, {"section": section.text, "items": items, "existing_gold": observation},
                             integration_config.agent_output_limit)
            _fields(draft, "blocks")
            require(type(draft["blocks"]) is list, "INVALID_BLOCK_SHAPE")
            allowed = {item["id"] for item in items}
            for block in draft["blocks"]:
                affected.add(_block(block, source.reference, allowed, observed, layouts, units))
        phase, section_id = "INPUT", None
        require(load_source(video_id, **source_configs) == source, "SOURCE_CHANGED")
        verify_bronze_lineage(source, bronze_config, silver_config)
        if not affected:
            return NoUsefulGoldKnowledge(source.reference)
        phase = "APPLICATION"
        candidate = _versioned_candidate(normalize_gold_structure(
            GoldContractState(1, 1, tuple(units.values())), tuple(layouts.values())), base)
        ids = tuple(sorted(affected))
        validate_add_reuse(base, candidate, source.reference, ids, require, source_ids=source.item_ids)
        for document in candidate.documents:
            require(decode_gold_document_pair(render_gold_document(document), encode_gold_document_metadata(document))
                    == document, "CANDIDATE_PAIR")
        return PreparedGoldBlocks(source.reference, inspection.reference, base, candidate, ids)
    except SourceAuditError as error:
        raise IntegrationOperationalError(error.kind, phase=phase, section_id=section_id) from None
    except GoldContractError as error:
        raise IntegrationOperationalError(error.code, phase=phase, section_id=section_id) from None
    except OSError:
        raise IntegrationOperationalError("FILESYSTEM", phase=phase, section_id=section_id) from None
