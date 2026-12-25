"""Versioned derived-index configuration and immutable embedding identity."""

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re

from . import defaults


class RetrievalIndexError(RuntimeError):
    """Sanitized technical failure; never includes query, knowledge or paths."""

    def __init__(self, code):
        self.code = code
        super().__init__(f"Retrieval index failure ({code})")


def require(condition, code):
    if not condition:
        raise RetrievalIndexError(code)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "HASH")


def text(value):
    require(type(value) is str and bool(value.strip()), "PROFILE")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise RetrievalIndexError("PROFILE") from None


@dataclass(frozen=True, slots=True)
class EmbeddingAsset:
    relative_path: str
    sha256: str

    def __post_init__(self):
        text(self.relative_path)
        p = PurePosixPath(self.relative_path)
        require(not p.is_absolute() and str(p) == self.relative_path
                and all(v not in ("", ".", "..") for v in self.relative_path.split("/"))
                and not any(c in self.relative_path for c in ("\\", ":", "\0")), "ASSET_PATH")
        digest(self.sha256)


@dataclass(frozen=True, slots=True)
class EmbeddingProfile:
    """No default model. Operator supplies an explicitly qualified immutable profile."""

    model_id: str
    revision: str
    dimensions: int
    max_tokens: int
    query_prefix: str
    passage_prefix: str
    pooling: str
    assets: tuple[EmbeddingAsset, ...]
    runtime_versions: tuple[tuple[str, str], ...]
    schema_version: int = 1
    projection_version: int = 1
    window_version: int = 1
    preprocessing_version: int = 1
    dtype: str = "float32"
    normalize: bool = True
    metric: str = "cosine"
    _fingerprint: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        for value in (self.model_id, self.revision, self.pooling): text(value)
        require(self.revision not in ("main", "master", "latest"), "PROFILE_REVISION")
        for v in (self.schema_version, self.projection_version, self.window_version, self.preprocessing_version):
            require(type(v) is int and v == 1, "PROFILE_VERSION")
        for v in (self.dimensions, self.max_tokens):
            require(type(v) is int and v > 0, "PROFILE")
        require(self.dtype == "float32" and self.normalize is True and self.metric == "cosine", "PROFILE")
        for prefix in (self.query_prefix, self.passage_prefix):
            require(type(prefix) is str, "PROFILE")
            try: prefix.encode("utf-8")
            except UnicodeError: raise RetrievalIndexError("PROFILE") from None
        require(type(self.assets) is tuple and all(type(a) is EmbeddingAsset for a in self.assets), "PROFILE")
        for asset in self.assets: asset.__post_init__()
        require(len({a.relative_path for a in self.assets}) == len(self.assets), "PROFILE")
        require(type(self.runtime_versions) is tuple, "PROFILE")
        for item in self.runtime_versions:
            require(type(item) is tuple and len(item) == 2, "PROFILE")
            for v in item: text(v)
        require(len({v[0] for v in self.runtime_versions}) == len(self.runtime_versions), "PROFILE")
        object.__setattr__(self, "assets", tuple(sorted(self.assets, key=lambda a: a.relative_path)))
        object.__setattr__(self, "runtime_versions", tuple(sorted(self.runtime_versions)))
        object.__setattr__(self, "_fingerprint", sha256(json_text(profile_document(self)).encode()).hexdigest())

    @property
    def fingerprint(self):
        return self._fingerprint


def profile_document(profile):
    return {f: getattr(profile, f) for f in ("model_id", "revision", "dimensions", "max_tokens",
        "query_prefix", "passage_prefix", "pooling", "schema_version", "projection_version", "window_version", "preprocessing_version",
        "dtype", "normalize", "metric")} | {"assets": [asdict(a) for a in profile.assets],
        "runtime_versions": [list(v) for v in profile.runtime_versions]}


def decode_embedding_profile(value):
    try:
        names = {f for f, d in EmbeddingProfile.__dataclass_fields__.items() if d.init}
        require(type(value) is dict and set(value) == names, "PROFILE_FIELDS")
        require(type(value["assets"]) is list and type(value["runtime_versions"]) is list, "PROFILE")
        require(all(type(v) is list and len(v) == 2 for v in value["runtime_versions"]), "PROFILE")
        return EmbeddingProfile(**{**value, "assets": tuple(EmbeddingAsset(**v) for v in value["assets"]),
            "runtime_versions": tuple(tuple(v) for v in value["runtime_versions"])})
    except RetrievalIndexError: raise
    except (ValueError, TypeError, KeyError): raise RetrievalIndexError("PROFILE") from None


@dataclass(frozen=True, slots=True)
class RetrievalIndexConfig:
    path: Path = defaults.PROJECT_ROOT / defaults.RETRIEVAL_INDEX_PATH
    timeout_seconds: float = 5.0

    def __post_init__(self):
        p = Path(self.path).expanduser().absolute()
        require(p.suffix == ".sqlite3" and ".." not in p.parts, "INDEX_PATH")
        require(type(self.timeout_seconds) in (int, float) and math.isfinite(self.timeout_seconds)
                and self.timeout_seconds > 0, "CONFIG")
        object.__setattr__(self, "path", p)


def normalize_vector(vector, dimensions):
    try:
        require(len(vector) == dimensions, "VECTOR_DIMENSION")
        require(all(type(x) in (int, float) and math.isfinite(x) for x in vector), "VECTOR")
        norm = math.hypot(*vector)
        require(math.isfinite(norm) and norm > 0, "VECTOR")
        return tuple(float(x / norm) for x in vector)
    except RetrievalIndexError: raise
    except (TypeError, ValueError, OverflowError): raise RetrievalIndexError("VECTOR") from None


def cosine_score(query, passage):
    """Exact dot product of validated normalized vectors; independent of Gold."""
    require(len(query) == len(passage), "VECTOR_DIMENSION")
    return math.fsum(a * b for a, b in zip(query, passage))
