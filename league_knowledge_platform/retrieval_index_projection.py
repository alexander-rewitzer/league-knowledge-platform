"""Pure canonical-to-derived mapping and complete tokenizer-aware windows."""

from dataclasses import asdict, dataclass
from hashlib import sha256

from .gold_documents import encode_gold_document_metadata, render_gold_document, validate_gold_snapshot
from .gold_inspection_models import GoldTopicContext, GoldUnitView
from .gold_store import LoadedGoldSnapshot
from .retrieval_index_models import EmbeddingProfile, RetrievalIndexError, json_text, require


@dataclass(frozen=True, slots=True)
class ProjectedUnit:
    view: GoldUnitView
    payload: str
    text: str


@dataclass(frozen=True, slots=True)
class ProjectedDocument:
    document_id: str
    payload: str
    units: tuple[ProjectedUnit, ...]


def project_gold(loaded):
    """Consume a trusted handle from load_gold_snapshot; no private loader bypass."""
    require(type(loaded) is LoadedGoldSnapshot, "GOLD_INPUT")
    validate_gold_snapshot(loaded.snapshot)
    loaded.reference.__post_init__()
    result = []
    for doc in loaded.snapshot.documents:
        fingerprint = sha256(json_text({"markdown": sha256(render_gold_document(doc)).hexdigest(),
            "metadata": sha256(encode_gold_document_metadata(doc)).hexdigest()}).encode()).hexdigest()
        payload = json_text({"document_version": doc.document_version, "title": doc.title,
            "entity": asdict(doc.entity), "domain_key": doc.domain_key, "fingerprint": fingerprint})
        units = {u.knowledge_id: u for u in doc.units}
        projected = []
        for topic in doc.topics:
            for placement in topic.units:
                unit = units[placement.knowledge_id]
                context = json_text({"entity": asdict(doc.entity), "document_title": doc.title,
                                     "domain_key": doc.domain_key, "topic_title": topic.title})
                content = context + "\n" + unit.content
                view = GoldUnitView(unit, doc.document_id, doc.document_version, doc.title, doc.entity,
                    doc.domain_key, GoldTopicContext(topic.topic_id, topic.title, topic.position, placement.position))
                data = json_text({"topic_id": topic.topic_id, "topic_title": topic.title,
                    "topic_position": topic.position, "unit_position": placement.position,
                    "content_sha256": sha256(unit.content.encode()).hexdigest(),
                    "input_sha256": sha256(content.encode()).hexdigest()})
                projected.append(ProjectedUnit(view, data, content))
        result.append(ProjectedDocument(doc.document_id, payload,
            tuple(sorted(projected, key=lambda u: u.view.unit.knowledge_id))))
    return tuple(sorted(result, key=lambda d: d.document_id))


def check_capability(capability):
    require(type(getattr(capability, "profile", None)) is EmbeddingProfile, "EMBEDDING_PROFILE")
    return capability.profile


def count_tokens(capability, value, *, query):
    try:
        count = capability.token_count(value, query=query)
        require(type(count) is int and count >= 0, "TOKENIZER_CONTRACT")
        return count
    except RetrievalIndexError: raise
    except Exception: raise RetrievalIndexError("TOKENIZER_FAILED") from None


def passage_windows(value, capability):
    """Cover all Unicode characters; each final window is checked with prefixes.

    Token length need not be strictly monotonic under subword tokenization: the
    search chooses a fitting boundary, then independently verifies it. It need
    not choose the largest possible fitting window. No text is normalized/lost.
    """
    profile = check_capability(capability)
    require(type(value) is str and bool(value), "PASSAGE")
    start, result = 0, []
    while start < len(value):
        if count_tokens(capability, value[start:], query=False) <= profile.max_tokens:
            end = len(value)
        else:
            low, high, end = start + 1, len(value), start
            while low <= high:
                middle = (low + high) // 2
                if count_tokens(capability, value[start:middle], query=False) <= profile.max_tokens:
                    end, low = middle, middle + 1
                else:
                    high = middle - 1
            require(end > start, "PASSAGE_CAPACITY")
        chunk = value[start:end]
        require(count_tokens(capability, chunk, query=False) <= profile.max_tokens, "PASSAGE_CAPACITY")
        result.append((start, end, chunk))
        start = end
    return tuple(result)
