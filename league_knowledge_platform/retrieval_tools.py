"""Bounded read-only tools over one validated Gold snapshot and its ready Index."""

from dataclasses import dataclass, field
from typing import Generic, Literal, TypeVar

from .gold_document_models import GoldDocument, GoldEntity, GoldTopic, GoldUnitPlacement, _key
from .gold_inspection_models import GoldUnitView
from .gold_models import GoldContractError, GoldProvenance, GoldRelationKind, GoldStatus, _identity
from .gold_store import GoldSnapshotReference, LoadedGoldSnapshot
from .retrieval_index import PinnedRetrievalIndex, RetrievalSearchResult
from .retrieval_index_models import RetrievalIndexError, require


T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class RetrievalToolPage(Generic[T]):
    snapshot_reference: GoldSnapshotReference
    generation: str
    profile_sha256: str
    entries: tuple[T, ...] = field(repr=False)
    offset: int
    limit: int
    has_more: bool


@dataclass(frozen=True, slots=True)
class RetrievalDocumentReference:
    document_id: str
    document_version: int
    title: str
    entity: GoldEntity
    domain_key: str


@dataclass(frozen=True, slots=True)
class RetrievalTopicReference:
    document_id: str
    topic_id: str
    title: str
    position: int


@dataclass(frozen=True, slots=True)
class RetrievalRelationTarget:
    kind: GoldRelationKind | Literal["merged_into"]
    target_knowledge_id: str
    status: GoldStatus


@dataclass(frozen=True, slots=True)
class RetrievalToolSession:
    """Hold canonical context and a matching Index without rereading CURRENT."""

    _gold: LoadedGoldSnapshot = field(repr=False)
    _index: PinnedRetrievalIndex = field(repr=False)
    max_page_size: int

    def __post_init__(self):
        require(type(self._gold) is LoadedGoldSnapshot, "INVALID_GOLD_SNAPSHOT")
        require(type(self._index) is PinnedRetrievalIndex, "INVALID_RETRIEVAL_INDEX")
        require(self._gold.reference == self._index.snapshot_reference, "SNAPSHOT_MISMATCH")
        require(type(self.max_page_size) is int and self.max_page_size > 0, "INVALID_PAGE_SIZE")

    @property
    def snapshot_reference(self) -> GoldSnapshotReference:
        return self._gold.reference

    @property
    def generation(self) -> str:
        return self._index.generation

    @property
    def profile_sha256(self) -> str:
        return self._index.profile.fingerprint

    def _check_page(self, limit, offset=0):
        require(type(limit) is int and 1 <= limit <= self.max_page_size, "INVALID_LIMIT")
        require(type(offset) is int and offset >= 0, "INVALID_OFFSET")

    def _page(self, entries, limit, offset, *, total):
        return RetrievalToolPage(self.snapshot_reference, self.generation, self.profile_sha256,
                                 entries, offset, limit, offset + len(entries) < total)

    def _scope(self, entity_namespace, entity_key, domain_key, document_id, topic_id
               ) -> tuple[tuple[GoldDocument, ...], GoldTopic | None]:
        try:
            for value in (entity_namespace, entity_key, domain_key):
                if value is not None:
                    _key(value)
            if document_id is not None:
                _identity(document_id, "gdoc")
            if topic_id is not None:
                _identity(topic_id, "topic")
        except GoldContractError:
            raise RetrievalIndexError("INVALID_FILTER") from None
        require(topic_id is None or document_id is not None, "TOPIC_REQUIRES_DOCUMENT")

        documents = self._gold.snapshot.documents
        scoped = documents
        if entity_namespace is not None or entity_key is not None:
            scoped = tuple(doc for doc in documents
                           if (entity_namespace is None or doc.entity.namespace == entity_namespace)
                           and (entity_key is None or doc.entity.entity_key == entity_key))
            require(bool(scoped), "UNKNOWN_ENTITY")
        if domain_key is not None:
            require(any(doc.domain_key == domain_key for doc in documents), "UNKNOWN_DOMAIN")
            scoped = tuple(doc for doc in scoped if doc.domain_key == domain_key)
        if document_id is None:
            return scoped, None
        document = next((doc for doc in documents if doc.document_id == document_id), None)
        require(document is not None, "UNKNOWN_DOCUMENT")
        require(any(doc is document for doc in scoped), "SCOPE_MISMATCH")
        if topic_id is None:
            return (document,), None
        topic = next((topic for topic in document.topics if topic.topic_id == topic_id), None)
        require(topic is not None, "UNKNOWN_TOPIC")
        return (document,), topic

    def search(self, query: str, *, limit: int, entity_namespace: str | None = None,
               entity_key: str | None = None, domain_key: str | None = None,
               document_id: str | None = None, topic_id: str | None = None) -> RetrievalSearchResult:
        """Search ACTIVE knowledge through the existing pinned vector Index."""
        self._check_page(limit)
        self._scope(entity_namespace, entity_key, domain_key, document_id, topic_id)
        return self._index.search(query, limit=limit, entity_namespace=entity_namespace,
                                  entity_key=entity_key, domain_key=domain_key,
                                  document_id=document_id, topic_id=topic_id)

    def get_unit(self, knowledge_id: str) -> GoldUnitView:
        """Read the exact canonical unit, including its status and provenance."""
        return self._index.get_gold_unit(knowledge_id)

    def inspect_context(self, *, limit: int, offset: int = 0, entity_namespace: str | None = None,
                        entity_key: str | None = None, domain_key: str | None = None,
                        document_id: str | None = None, topic_id: str | None = None
                        ) -> RetrievalToolPage[
                            GoldEntity | RetrievalDocumentReference | RetrievalTopicReference | GoldUnitPlacement
                        ]:
        """Page entities, scoped documents, one document's topics or one topic's member IDs."""
        self._check_page(limit, offset)
        documents, topic = self._scope(entity_namespace, entity_key, domain_key, document_id, topic_id)
        window = slice(offset, offset + limit)
        if topic is not None:
            return self._page(topic.units[window], limit, offset, total=len(topic.units))
        if document_id is not None:
            topics = documents[0].topics
            entries = tuple(RetrievalTopicReference(document_id, topic.topic_id, topic.title, topic.position)
                            for topic in topics[window])
            return self._page(entries, limit, offset, total=len(topics))
        if any(value is not None for value in (entity_namespace, entity_key, domain_key)):
            entries = tuple(RetrievalDocumentReference(doc.document_id, doc.document_version, doc.title,
                                                        doc.entity, doc.domain_key)
                            for doc in documents[window])
            return self._page(entries, limit, offset, total=len(documents))
        entities = tuple(dict.fromkeys(doc.entity for doc in documents))
        return self._page(entities[window], limit, offset, total=len(entities))

    def follow_relations(self, knowledge_id: str, *, limit: int,
                         offset: int = 0) -> RetrievalToolPage[RetrievalRelationTarget]:
        """Resolve one page of canonical edges without walking the relation graph."""
        self._check_page(limit, offset)
        source = self.get_unit(knowledge_id).unit
        entries = []
        has_successor = source.merged_into is not None
        if has_successor and offset == 0:
            successor = self.get_unit(source.merged_into).unit
            entries.append(RetrievalRelationTarget("merged_into", successor.knowledge_id, successor.status))
        relation_start = max(0, offset - has_successor)
        relation_stop = relation_start + limit - len(entries)
        entries.extend(RetrievalRelationTarget(relation.kind, relation.target_knowledge_id,
                                               self.get_unit(relation.target_knowledge_id).unit.status)
                       for relation in source.relations[relation_start:relation_stop])
        return self._page(tuple(entries), limit, offset, total=len(source.relations) + has_successor)

    def get_provenance(self, knowledge_id: str, *, limit: int,
                       offset: int = 0) -> RetrievalToolPage[GoldProvenance]:
        """Page original canonical source artifact and source-item references."""
        self._check_page(limit, offset)
        provenance = self.get_unit(knowledge_id).unit.provenance
        return self._page(provenance[offset:offset + limit], limit, offset, total=len(provenance))


def open_retrieval_tools(loaded_gold: LoadedGoldSnapshot, pinned_index: PinnedRetrievalIndex, *,
                         max_page_size: int) -> RetrievalToolSession:
    """Bind the canonical loader's snapshot and the Index already opened for it."""
    return RetrievalToolSession(loaded_gold, pinned_index, max_page_size)
