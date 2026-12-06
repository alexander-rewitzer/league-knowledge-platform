"""Controlled vectors test mechanics only, never model relevance or speed."""

from dataclasses import replace
from hashlib import sha256
import re

from league_knowledge_platform.retrieval_index_models import EmbeddingProfile


def profile(**changes):
    return EmbeddingProfile(**({"model_id": "offline-contract-double", "revision": "fixture-v1",
        "dimensions": 16, "max_tokens": 96, "query_prefix": "query: ", "passage_prefix": "passage: ",
        "pooling": "fixture", "assets": (), "runtime_versions": ()} | changes))


class FakeEmbedding:
    def __init__(self, spec=None):
        self.profile = profile() if spec is None else spec
        self.passages, self.queries = [], []
        self.fail = False

    def prepare(self):return self

    def token_count(self, text, *, query):
        return len(text) + len(self.profile.query_prefix if query else self.profile.passage_prefix) + 2

    def _vector(self, value):
        result = [0.0] * self.profile.dimensions
        for word in re.findall(r"\w+", value.casefold()):
            result[sha256(word.encode()).digest()[0] % len(result)] += 1.0
        if not any(result): result[0] = 1.0
        return tuple(result)

    def embed_passages(self, values):
        self.passages.extend(values)
        if self.fail: raise RuntimeError("private-passage")
        return tuple(self._vector(v) for v in values)

    def embed_queries(self, values):
        self.queries.extend(values)
        if self.fail: raise RuntimeError("private-query")
        return tuple(self._vector(v) for v in values)


def qualification_snapshot():
    """Agent-authored synthetic draft. No game-advice/real-source validation claim."""
    from league_knowledge_platform import GoldEntity, GoldSnapshot
    from gold_document_fixtures import document, topic
    from test_gold_models import unit
    from test_gold_inspection import inspection_snapshot
    matchup=replace(document(4,topics=(topic(1,(8,),title="Positioning"),),units=(unit(8,
        content="Synthetic A versus B: wave positioning changes the room available to an opponent chasing an engage."),)),
        title="Synthetic Champion A — Matchups",entity=GoldEntity("champions","champion-a","Champion A"),domain_key="matchups")
    general=replace(document(5,topics=(topic(1,(9,),title="Positioning"),),units=(unit(9,
        content="Synthetic Wave Management: holding the wave near the allied side reduces exposure to a long chase."),)),
        title="Wave Management",entity=GoldEntity("concepts","waves","Waves"),domain_key="wave-management")
    long=replace(document(6,topics=(topic(1,(10,),title="Positioning"),),units=(unit(10,
        content="Synthetic contextual setup. "*120+"Late support: preserve a retreat corridor before committing to an engage."),)),
        title="General Retreat Concepts",entity=GoldEntity("concepts","retreat","Retreat"),domain_key="tempo")
    return GoldSnapshot((*inspection_snapshot().documents,matchup,general,long))
