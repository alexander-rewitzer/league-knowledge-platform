"""Explicit SQLite projection maintenance and reusable read-only exact search."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import math
import re
import sqlite3
import struct
from time import perf_counter_ns
from types import MappingProxyType
from uuid import uuid4

from ._deepseek_json import strict_json
from . import _retrieval_index_filesystem as fs
from .gold_document_models import GoldConfig, _key
from .gold_inspection_models import GoldUnitView
from .gold_models import _identity
from .gold_store import GoldSnapshotReference, load_gold_snapshot
from .retrieval_index_models import (
    RetrievalIndexConfig, RetrievalIndexError, cosine_score, decode_embedding_profile,
    json_text, normalize_vector, profile_document, require,
)
from .retrieval_index_projection import check_capability, count_tokens, passage_windows, project_gold

_COLUMNS = {
    "index_metadata": ("singleton", "payload"),
    "documents": ("document_id", "payload"),
    "units": ("knowledge_id", "document_id", "payload"),
    "chunks": ("knowledge_id", "ordinal", "start", "end", "text", "vector"),
}
_SCHEMA = (
    "CREATE TABLE index_metadata(singleton INTEGER PRIMARY KEY CHECK(singleton=1),payload TEXT NOT NULL)",
    "CREATE TABLE documents(document_id TEXT PRIMARY KEY COLLATE BINARY,payload TEXT NOT NULL) WITHOUT ROWID",
    "CREATE TABLE units(knowledge_id TEXT PRIMARY KEY COLLATE BINARY,document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,payload TEXT NOT NULL) WITHOUT ROWID",
    "CREATE TABLE chunks(knowledge_id TEXT NOT NULL REFERENCES units(knowledge_id) ON DELETE CASCADE,ordinal INTEGER NOT NULL,start INTEGER NOT NULL,end INTEGER NOT NULL,text TEXT NOT NULL,vector BLOB NOT NULL,PRIMARY KEY(knowledge_id,ordinal)) WITHOUT ROWID",
)


@contextmanager
def _errors():
    try:
        yield
    except RetrievalIndexError: raise
    except MemoryError: raise RetrievalIndexError("RESOURCE_EXHAUSTED") from None
    except sqlite3.OperationalError as error:
        if getattr(error, "sqlite_errorcode", 0) & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise RetrievalIndexError("INDEX_BUSY") from None
        raise RetrievalIndexError("INDEX_DATABASE") from None
    except sqlite3.Error: raise RetrievalIndexError("INDEX_DATABASE") from None
    except OSError: raise RetrievalIndexError("INDEX_FILESYSTEM") from None
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, struct.error):
        raise RetrievalIndexError("INDEX_INTEGRITY") from None


def _config(config):
    if config is None: config = RetrievalIndexConfig()
    require(type(config) is RetrievalIndexConfig, "CONFIG")
    fs.check_path(config.path)
    return config


def _rows(connection):
    return (tuple(connection.execute("SELECT * FROM documents ORDER BY document_id")),
            tuple(connection.execute("SELECT * FROM units ORDER BY knowledge_id")),
            tuple(connection.execute("SELECT * FROM chunks ORDER BY knowledge_id,ordinal")))


def _rows_digest(rows):
    h = sha256()
    for table in rows:
        for row in table:
            h.update(json_text([v.hex() if type(v) is bytes else v for v in row]).encode())
            h.update(b"\n")
        h.update(b"\n")
    return h.hexdigest()


@contextmanager
def _connection(path, config, *, writable=False):
    fs.check_path(path)
    connection = sqlite3.connect(path.as_uri() + ("?mode=rw" if writable else "?mode=ro"),
        uri=True, isolation_level=None, timeout=config.timeout_seconds)
    try:
        if writable:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
        else: connection.execute("PRAGMA query_only=ON")
        yield connection
    finally:
        if connection.in_transaction: connection.rollback()
        connection.close()


def _read_database(path, config):
    require(path.is_file(), "INDEX_MISSING")
    with _connection(path, config) as connection:
        connection.execute("BEGIN")
        require(connection.execute("PRAGMA journal_mode").fetchone()[0] == "delete", "INDEX_SCHEMA")
        require(connection.execute("PRAGMA user_version").fetchone()[0] == 1, "INDEX_SCHEMA")
        require(connection.execute("PRAGMA quick_check").fetchall() == [("ok",)], "INDEX_INTEGRITY")
        require(not connection.execute("PRAGMA foreign_key_check").fetchall(), "INDEX_INTEGRITY")
        schema = connection.execute("SELECT type,name,sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        require({(kind, name) for kind, name, _ in schema} == {("table", name) for name in _COLUMNS}, "INDEX_SCHEMA")
        expected = {sql.split("(", 1)[0].split()[-1]: sql for sql in _SCHEMA}
        for kind, name, sql in schema:
            require(sql == expected[name], "INDEX_SCHEMA")
            require(tuple(row[1] for row in connection.execute(f"PRAGMA table_info({name})")) == _COLUMNS[name], "INDEX_SCHEMA")
        meta_rows = connection.execute("SELECT * FROM index_metadata").fetchall()
        require(len(meta_rows) == 1 and meta_rows[0][0] == 1, "INDEX_NOT_READY")
        meta = strict_json(meta_rows[0][1])
        require(type(meta) is dict and set(meta) == {"schema_version", "profile", "profile_sha256",
            "snapshot_reference", "generation", "rows_sha256", "document_count", "unit_count", "chunk_count"}, "INDEX_SCHEMA")
        require(type(meta["schema_version"]) is int and meta["schema_version"] == 1, "INDEX_SCHEMA")
        profile = decode_embedding_profile(meta["profile"])
        require(meta["profile_sha256"] == profile.fingerprint, "PROFILE_MISMATCH")
        reference = GoldSnapshotReference(**meta["snapshot_reference"])
        require(type(meta["generation"]) is str and re.fullmatch("[0-9a-f]{32}", meta["generation"]), "INDEX_INTEGRITY")
        rows = _rows(connection)
        for key, table in zip(("document_count", "unit_count", "chunk_count"), rows):
            require(type(meta[key]) is int and meta[key] == len(table), "INDEX_INTEGRITY")
        require(meta["rows_sha256"] == _rows_digest(rows), "INDEX_INTEGRITY")
        for row in rows[2]:
            identity, ordinal, start, end, content, blob = row
            _identity(identity)
            require(all(type(v) is int for v in (ordinal, start, end)) and ordinal >= 0
                    and 0 <= start < end and type(content) is str and type(blob) is bytes, "INDEX_INTEGRITY")
            vector = struct.unpack(f"<{profile.dimensions}d", blob)
            require(all(math.isfinite(v) for v in vector) and math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-6), "VECTOR")
        connection.commit()
    return meta, profile, reference, rows


def _check_projection(rows, projected):
    expected_documents = tuple((d.document_id, d.payload) for d in projected)
    expected_units = tuple(sorted((u.view.unit.knowledge_id, d.document_id, u.payload)
                                 for d in projected for u in d.units))
    require(rows[0] == expected_documents and rows[1] == expected_units, "INDEX_MAPPING")
    by_id = {u.view.unit.knowledge_id: u for d in projected for u in d.units}
    grouped = {identity: [] for identity in by_id}
    for row in rows[2]:
        require(row[0] in grouped, "INDEX_MAPPING")
        grouped[row[0]].append(row)
    for identity, chunks in grouped.items():
        require(bool(chunks), "INDEX_COVERAGE")
        end = 0
        for ordinal, row in enumerate(chunks):
            _, actual_ordinal, start, stop, content, _ = row
            require(actual_ordinal == ordinal and start == end and content == by_id[identity].text[start:stop], "INDEX_COVERAGE")
            end = stop
        require(end == len(by_id[identity].text), "INDEX_COVERAGE")
    return grouped


def _embed(capability, values, *, query=False):
    profile = check_capability(capability)
    try:
        result = capability.embed_queries(values) if query else capability.embed_passages(values)
        require(len(result) == len(values), "EMBEDDING_CONTRACT")
        require(check_capability(capability) == profile, "PROFILE_MISMATCH")
        return tuple(normalize_vector(v, profile.dimensions) for v in result)
    except RetrievalIndexError: raise
    except Exception: raise RetrievalIndexError("EMBEDDING_FAILED") from None


def _prepare_documents(projected, capability):
    documents, units, chunks = [], [], []
    profile = check_capability(capability)
    for doc in projected:
        documents.append((doc.document_id, doc.payload))
        for unit in doc.units:
            identity = unit.view.unit.knowledge_id
            units.append((identity, doc.document_id, unit.payload))
            windows = passage_windows(unit.text, capability)
            vectors = _embed(capability, tuple(w[2] for w in windows))
            for ordinal, ((start, end, content), vector) in enumerate(zip(windows, vectors)):
                chunks.append((identity, ordinal, start, end, content, struct.pack(f"<{profile.dimensions}d", *vector)))
    return tuple(documents), tuple(sorted(units)), tuple(sorted(chunks))


def _write_changes(connection, prepared, remove_ids):
    for identity in sorted(remove_ids): connection.execute("DELETE FROM documents WHERE document_id=?", (identity,))
    connection.executemany("INSERT INTO documents VALUES(?,?)", prepared[0])
    connection.executemany("INSERT INTO units VALUES(?,?,?)", prepared[1])
    connection.executemany("INSERT INTO chunks VALUES(?,?,?,?,?,?)", prepared[2])


def _write_metadata(connection, loaded, profile):
    rows = _rows(connection)
    value = {"schema_version": 1, "profile": profile_document(profile), "profile_sha256": profile.fingerprint,
        "snapshot_reference": asdict(loaded.reference), "generation": uuid4().hex, "rows_sha256": _rows_digest(rows),
        "document_count": len(rows[0]), "unit_count": len(rows[1]), "chunk_count": len(rows[2])}
    connection.execute("INSERT OR REPLACE INTO index_metadata VALUES(1,?)", (json_text(value),))
    return value["generation"]


@dataclass(frozen=True, slots=True)
class RetrievalSyncResult:
    snapshot_reference: GoldSnapshotReference
    profile_sha256: str
    generation: str
    changed_documents: tuple[str, ...]
    removed_documents: tuple[str, ...]
    rebuilt: bool


def _maintenance_input(capability, gold_config, index_config, load_gold):
    config = _config(index_config)
    require(type(gold_config) is GoldConfig and not config.path.is_relative_to(gold_config.root), "INDEX_PATH")
    profile = check_capability(capability)
    try:
        loaded = load_gold(gold_config)
        projected = project_gold(loaded)
    except (ValueError, OSError): raise RetrievalIndexError("GOLD_INPUT") from None
    return config, profile, loaded, projected


def _recover_journal(config):
    """Only explicit maintenance may ask SQLite to recover its own hot journal."""
    journal = config.path.with_name(config.path.name + "-journal")
    for suffix in ("-wal", "-shm"):
        require(not config.path.with_name(config.path.name + suffix).exists(), "INDEX_RECOVERY_REQUIRED")
    if journal.exists():
        fs.check_path(journal)
        require(config.path.is_file(), "INDEX_RECOVERY_REQUIRED")
        with _connection(config.path, config, writable=True) as connection:
            connection.execute("BEGIN IMMEDIATE")
            require(connection.execute("PRAGMA quick_check").fetchall() == [("ok",)], "INDEX_RECOVERY_REQUIRED")
            connection.commit()
        # With no live writer under our guard, a surviving cold journal is not
        # needed. Never leave an old rollback sidecar next to a replacement DB.
        if journal.exists(): journal.unlink()


def rebuild_retrieval_index(embedding, *, gold_config=GoldConfig(), index_config=None):
    """Explicit initialization/recovery/profile replacement, never a query side effect."""
    return _rebuild_retrieval_index(embedding, gold_config=gold_config, index_config=index_config,
                                    load_gold=load_gold_snapshot)


def _rebuild_retrieval_index(embedding, *, gold_config, index_config, load_gold):
    with _errors():
        config, profile, loaded, projected = _maintenance_input(embedding, gold_config, index_config, load_gold)
        with fs.maintenance_guard(config.path):
            journal = config.path.with_name(config.path.name + "-journal")
            unrecoverable = False
            try:
                _recover_journal(config)
            except (sqlite3.Error, RetrievalIndexError):
                # Explicit rebuild must also work when both derived DB and its
                # rollback journal are corrupt. Do not discard either until the
                # replacement is complete and validated; never do this in sync.
                require(not any(config.path.with_name(config.path.name + s).exists()
                        for s in ("-wal", "-shm")), "INDEX_RECOVERY_REQUIRED")
                # SQLite may already have discarded a cold journal while trying
                # to recover the corrupt database. Only quarantine a survivor.
                if journal.exists():
                    fs.check_path(journal)
                    unrecoverable = True
            temporary = config.path.with_name(f".index-{uuid4().hex}.sqlite3.tmp")
            retired = temporary.with_name(temporary.name + ".retired-journal")
            try:
                prepared = _prepare_documents(projected, embedding)
                require(check_capability(embedding) == profile, "PROFILE_MISMATCH")
                connection = sqlite3.connect(temporary, isolation_level=None)
                try:
                    connection.execute("PRAGMA journal_mode=DELETE")
                    connection.execute("PRAGMA synchronous=FULL")
                    connection.execute("PRAGMA foreign_keys=ON")
                    connection.execute("BEGIN IMMEDIATE")
                    for sql in _SCHEMA: connection.execute(sql)
                    connection.execute("PRAGMA user_version=1")
                    _write_changes(connection, prepared, ())
                    generation = _write_metadata(connection, loaded, profile)
                    _check_projection(_rows(connection), projected)
                    connection.commit()
                finally: connection.close()
                state = _read_database(temporary, config)
                _check_projection(state[3], projected)
                if unrecoverable: journal.rename(retired)
                try:
                    fs.replace_database(temporary, config.path)
                except BaseException:
                    if temporary.exists() and retired.exists(): retired.rename(journal)
                    raise
                visible = _read_database(config.path, config)
                require(visible[0]["generation"] == generation, "COMMIT_UNCONFIRMED")
            finally:
                for path in (temporary, temporary.with_name(temporary.name + "-journal"), retired):
                    if path.exists(): path.unlink()  # Only this invocation's owned files.
        return RetrievalSyncResult(loaded.reference, profile.fingerprint, generation,
                                   tuple(d.document_id for d in projected), (), True)


def synchronize_retrieval_index(embedding, *, gold_config=GoldConfig(), index_config=None):
    """Incremental document replacement, with one atomic rows/ready-state commit."""
    return _synchronize_retrieval_index(embedding, gold_config=gold_config, index_config=index_config,
                                        load_gold=load_gold_snapshot)


def _synchronize_retrieval_index(embedding, *, gold_config, index_config, load_gold):
    with _errors():
        config, profile, loaded, projected = _maintenance_input(embedding, gold_config, index_config, load_gold)
        with fs.maintenance_guard(config.path):
            _recover_journal(config)
            meta, old_profile, old_reference, rows = _read_database(config.path, config)
            require(old_profile == profile, "PROFILE_MISMATCH")
            old = dict(rows[0])
            new = {d.document_id: d.payload for d in projected}
            changed = tuple(d for d in projected if old.get(d.document_id) != d.payload)
            removed = tuple(sorted(old.keys() - new.keys()))
            if not changed and not removed and old_reference == loaded.reference:
                _check_projection(rows, projected)
                return RetrievalSyncResult(loaded.reference, profile.fingerprint, meta["generation"], (), (), False)
            prepared = _prepare_documents(changed, embedding)
            require(check_capability(embedding) == profile, "PROFILE_MISMATCH")
            with _connection(config.path, config, writable=True) as connection:
                connection.execute("BEGIN IMMEDIATE")
                current = strict_json(connection.execute("SELECT payload FROM index_metadata WHERE singleton=1").fetchone()[0])
                require(current == meta, "INDEX_STALE_BASE")
                _write_changes(connection, prepared, set(removed) | {d.document_id for d in changed})
                _check_projection(_rows(connection), projected)
                generation = _write_metadata(connection, loaded, profile)
                connection.commit()
            visible = _read_database(config.path, config)
            require(visible[0]["generation"] == generation, "COMMIT_UNCONFIRMED")
        return RetrievalSyncResult(loaded.reference, profile.fingerprint, generation,
                                   tuple(d.document_id for d in changed), removed, False)


@dataclass(frozen=True, slots=True)
class RetrievalMatch:
    score: float
    unit: GoldUnitView = field(repr=False)

    @property
    def knowledge_id(self): return self.unit.unit.knowledge_id


@dataclass(frozen=True, slots=True)
class RetrievalSearchResult:
    snapshot_reference: GoldSnapshotReference
    profile_sha256: str
    generation: str
    matches: tuple[RetrievalMatch, ...]
    query_embedding_ns: int
    search_ns: int
    resolution_ns: int


@dataclass(frozen=True, slots=True, init=False)
class PinnedRetrievalIndex:
    snapshot_reference: GoldSnapshotReference
    profile: object
    generation: str
    _rows: tuple = field(repr=False)
    _views: object = field(repr=False)
    _embedding: object = field(repr=False)

    def get_gold_unit(self, knowledge_id):
        try: _identity(knowledge_id)
        except ValueError: raise RetrievalIndexError("INVALID_REFERENCE") from None
        require(knowledge_id in self._views, "UNKNOWN_REFERENCE")
        return self._views[knowledge_id]

    def search(self, query, *, limit, entity_namespace=None, entity_key=None, domain_key=None,
               document_id=None, topic_id=None):
        with _errors():
            require(type(query) is str and bool(query.strip()), "INVALID_QUERY")
            try: query.encode("utf-8")
            except UnicodeError: raise RetrievalIndexError("INVALID_QUERY") from None
            require(type(limit) is int and limit > 0, "INVALID_LIMIT")
            try:
                for value in (entity_namespace, entity_key, domain_key):
                    if value is not None: _key(value)
                if document_id is not None: _identity(document_id, "gdoc")
                if topic_id is not None:
                    _identity(topic_id, "topic")
                    require(document_id is not None, "TOPIC_REQUIRES_DOCUMENT")
            except ValueError: raise RetrievalIndexError("INVALID_FILTER") from None
            require(check_capability(self._embedding) == self.profile, "PROFILE_MISMATCH")
            rows = tuple((view, vectors) for view, vectors in self._rows
                if (entity_namespace is None or view.entity.namespace == entity_namespace)
                and (entity_key is None or view.entity.entity_key == entity_key)
                and (domain_key is None or view.domain_key == domain_key)
                and (document_id is None or view.document_id == document_id)
                and (topic_id is None or view.topic.topic_id == topic_id))
            if not rows:
                return RetrievalSearchResult(self.snapshot_reference, self.profile.fingerprint, self.generation, (), 0, 0, 0)
            start = perf_counter_ns()
            require(count_tokens(self._embedding, query, query=True) <= self.profile.max_tokens, "QUERY_CAPACITY")
            vector = _embed(self._embedding, (query,), query=True)[0]
            require(check_capability(self._embedding) == self.profile, "PROFILE_MISMATCH")
            embedded = perf_counter_ns()
            scores = sorted(((max(cosine_score(vector, v) for v in vectors), view.unit.knowledge_id)
                             for view, vectors in rows), key=lambda x: (-x[0], x[1]))[:limit]
            searched = perf_counter_ns()
            matches = tuple(RetrievalMatch(score, self._views[identity]) for score, identity in scores)
            resolved = perf_counter_ns()
            return RetrievalSearchResult(self.snapshot_reference, self.profile.fingerprint, self.generation, matches,
                                          embedded - start, searched - embedded, resolved - searched)


def open_retrieval_index(loaded_gold, embedding, *, index_config=None):
    """Validate/capture once; repeated queries need no SQLite or canonical reads."""
    with _errors():
        config = _config(index_config)
        profile = check_capability(embedding)
        projected = project_gold(loaded_gold)
        meta, stored_profile, reference, rows = _read_database(config.path, config)
        require(stored_profile == profile, "PROFILE_MISMATCH")
        require(reference == loaded_gold.reference, "SNAPSHOT_MISMATCH")
        grouped = _check_projection(rows, projected)
        views = {u.view.unit.knowledge_id: u.view for d in projected for u in d.units}
        for doc in loaded_gold.snapshot.documents:
            for unit in doc.historical_units:
                views[unit.knowledge_id] = GoldUnitView(unit, doc.document_id, doc.document_version,
                                                        doc.title, doc.entity, doc.domain_key, None)
        captured = tuple((views[identity], tuple(struct.unpack(f"<{profile.dimensions}d", c[5]) for c in chunks))
                         for identity, chunks in sorted(grouped.items()))
        session = object.__new__(PinnedRetrievalIndex)
        for key, value in (("snapshot_reference", reference), ("profile", profile), ("generation", meta["generation"]),
                           ("_rows", captured), ("_views", MappingProxyType(views)), ("_embedding", embedding)):
            object.__setattr__(session, key, value)
        return session
