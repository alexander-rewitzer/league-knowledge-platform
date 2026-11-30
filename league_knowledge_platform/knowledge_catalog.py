"""Complete, reusable structural discovery context from one validated Gold selection."""

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json

from .gold_document_models import GoldConfig
from .gold_documents import validate_gold_snapshot
from .gold_inspection_models import (
    GoldDocumentStructure, GoldEntityStructure, GoldStructureView, GoldTopicStructure,
)
from .gold_models import GoldContractError
from .gold_store import GoldSnapshotReference, LoadedGoldSnapshot, load_gold_snapshot

CATALOG_SCHEMA_VERSION = 1
CATALOG_CONTRACT_VERSION = 1


class KnowledgeCatalogError(GoldContractError):
    """Invalid catalog/input or mismatched reuse; never includes source text."""


def _require(condition, code):
    if not condition:
        raise KnowledgeCatalogError(code)


def _entity_key(group):
    entity = group.entity
    return entity.namespace, entity.entity_key, entity.display_name


def _validate_structure(entities):
    GoldStructureView(entities)  # Revalidate existing immutable projection values.
    keys = tuple(_entity_key(e) for e in entities)
    _require(keys == tuple(sorted(set(keys))), "ENTITY_ORDER")
    documents, active, historical = set(), set(), set()
    for group in entities:
        _require(bool(group.documents), "EMPTY_ENTITY")
        ids = tuple(d.document_id for d in group.documents)
        _require(ids == tuple(sorted(set(ids))), "DOCUMENT_ORDER")
        for document in group.documents:
            _require(document.document_id not in documents, "DUPLICATE_DOCUMENT")
            documents.add(document.document_id)
            _require(bool(document.topics), "EMPTY_DOCUMENT")
            topic_ids, positions = set(), []
            for topic in document.topics:
                _require(topic.topic_id not in topic_ids, "DUPLICATE_TOPIC")
                topic_ids.add(topic.topic_id)  # IDs are local to this document.
                positions.append(topic.position)
                _require(bool(topic.knowledge_ids), "EMPTY_TOPIC")
                for identity in topic.knowledge_ids:
                    _require(identity not in active, "DUPLICATE_KNOWLEDGE")
                    active.add(identity)
            _require(tuple(positions) == tuple(sorted(set(positions))), "TOPIC_ORDER")
            ids = document.historical_knowledge_ids
            _require(ids == tuple(sorted(set(ids))), "HISTORICAL_ORDER")
            _require(not historical.intersection(ids), "DUPLICATE_KNOWLEDGE")
            historical.update(ids)
    _require(not active.intersection(historical), "DUPLICATE_KNOWLEDGE")


@dataclass(frozen=True, slots=True)
class KnowledgeCatalog:
    """Validated immutable projection; encoding/digest are computed once.

    Use build_knowledge_catalog with a handle from the canonical loader. This
    value contains no unit bodies or loaded snapshot, and is not factual evidence.
    Neither construction nor reuse establishes that CURRENT still selects it.
    """

    snapshot_reference: GoldSnapshotReference
    entities: tuple[GoldEntityStructure, ...] = field(repr=False)
    catalog_schema_version: int = CATALOG_SCHEMA_VERSION
    catalog_contract_version: int = CATALOG_CONTRACT_VERSION
    complete: bool = True
    _encoded: bytes = field(init=False, repr=False, compare=False)
    _sha256: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        try:
            _require(type(self.catalog_schema_version) is int
                     and self.catalog_schema_version == CATALOG_SCHEMA_VERSION
                     and type(self.catalog_contract_version) is int
                     and self.catalog_contract_version == CATALOG_CONTRACT_VERSION, "VERSION")
            _require(self.complete is True, "INCOMPLETE")
            _require(type(self.snapshot_reference) is GoldSnapshotReference, "SNAPSHOT_REFERENCE")
            replace(self.snapshot_reference)
            _validate_structure(self.entities)
            value = {"catalog_schema_version": self.catalog_schema_version,
                     "catalog_contract_version": self.catalog_contract_version,
                     "snapshot_reference": asdict(self.snapshot_reference), "complete": self.complete,
                     "entities": asdict(GoldStructureView(self.entities))["entities"]}
            encoded = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                                  separators=(",", ":")) + "\n").encode("utf-8")
            object.__setattr__(self, "_encoded", encoded)
            object.__setattr__(self, "_sha256", sha256(encoded).hexdigest())
        except KnowledgeCatalogError:
            raise
        except MemoryError:
            raise KnowledgeCatalogError("RESOURCE_EXHAUSTED") from None
        except (ValueError, TypeError, AttributeError, RecursionError):
            raise KnowledgeCatalogError("INVALID_STRUCTURE") from None

    @property
    def sha256(self) -> str:
        return self._sha256

    @property
    def byte_length(self) -> int:
        return len(self._encoded)


def build_knowledge_catalog(loaded_gold: LoadedGoldSnapshot) -> KnowledgeCatalog:
    """Validate/project an application-held canonical load once, without I/O.

    LoadedGoldSnapshot must come from load_gold_snapshot: structural validation
    cannot authenticate an arbitrary caller-authored snapshot/reference pairing.
    """
    try:
        _require(type(loaded_gold) is LoadedGoldSnapshot, "LOADED_SNAPSHOT")
        _require(type(loaded_gold.reference) is GoldSnapshotReference, "SNAPSHOT_REFERENCE")
        replace(loaded_gold.reference)
        validate_gold_snapshot(loaded_gold.snapshot)
        groups = {}
        for document in sorted(loaded_gold.snapshot.documents, key=lambda d: d.document_id):
            topics = tuple(GoldTopicStructure(t.topic_id, t.title, t.position,
                tuple(p.knowledge_id for p in sorted(t.units, key=lambda p: p.position)))
                for t in sorted(document.topics, key=lambda t: t.position))
            view = GoldDocumentStructure(document.document_id, document.document_version, document.title,
                document.domain_key, topics, tuple(sorted(u.knowledge_id for u in document.historical_units)))
            entity = document.entity
            key = entity.namespace, entity.entity_key, entity.display_name
            if key not in groups:
                groups[key] = (entity, [])
            groups[key][1].append(view)
        entities = tuple(GoldEntityStructure(entity, tuple(documents))
                         for _, (entity, documents) in sorted(groups.items()))
        return KnowledgeCatalog(loaded_gold.reference, entities)
    except KnowledgeCatalogError:
        raise
    except MemoryError:
        raise KnowledgeCatalogError("RESOURCE_EXHAUSTED") from None
    except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
        raise KnowledgeCatalogError("INVALID_SNAPSHOT") from None


def generate_knowledge_catalog(gold_config=GoldConfig()) -> KnowledgeCatalog:
    """Open/validate canonical Gold explicitly; never initialize or repair it."""
    return build_knowledge_catalog(load_gold_snapshot(gold_config))


def require_catalog_snapshot(catalog: KnowledgeCatalog, reference: GoldSnapshotReference) -> KnowledgeCatalog:
    """Return the same validated object for a matching pinned reference, with no I/O.

    Reuse assumes the normally constructed immutable value; this does not defend
    against Python code deliberately bypassing frozen dataclass protections.
    """
    _require(type(catalog) is KnowledgeCatalog, "CATALOG")
    _require(type(reference) is GoldSnapshotReference, "SNAPSHOT_REFERENCE")
    try:
        replace(reference)
    except (ValueError, TypeError):
        raise KnowledgeCatalogError("SNAPSHOT_REFERENCE") from None
    _require(catalog.snapshot_reference == reference, "SNAPSHOT_MISMATCH")
    return catalog


def encode_knowledge_catalog(catalog: KnowledgeCatalog) -> bytes:
    """Return the complete cached UTF-8 representation; no cutoff or regeneration."""
    _require(type(catalog) is KnowledgeCatalog, "CATALOG")
    return catalog._encoded
