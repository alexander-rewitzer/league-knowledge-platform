"""Optional local-only Sentence Transformers adapter; never provisions assets."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from ._retrieval_index_filesystem import check_path
from .retrieval_index_models import (
    EmbeddingProfile, RetrievalIndexError, json_text, normalize_vector, require,
)


class LocalSentenceTransformerEmbedding:
    """Lazy CPU runtime bound to an operator-supplied immutable local profile.

    Pooling identity is SHA-256 of compact JSON of ordered non-Transformer modules' config
    dictionaries (modules without get_config_dict contribute their class name).
    The complete bundle inventory, including module/weight/tokenizer configs,
    must match assets. A model name alone never authorizes Hub access.
    """

    def __init__(self, model_path, profile):
        require(type(profile) is EmbeddingProfile, "EMBEDDING_PROFILE")
        self._profile = profile
        self._path = Path(model_path).expanduser().absolute()
        self._model = None

    @property
    def profile(self):
        return self._profile

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            require(self._path.is_dir() and bool(self.profile.assets), "MODEL_ASSETS_UNAVAILABLE")
            check_path(self._path)
            actual = {}
            for p in self._path.rglob("*"):
                check_path(p)
                if p.is_file(): actual[p.relative_to(self._path).as_posix()] = sha256(p.read_bytes()).hexdigest()
            require(actual == {a.relative_path: a.sha256 for a in self.profile.assets}, "MODEL_ASSET_MISMATCH")
            versions = dict(self.profile.runtime_versions)
            require({"sentence-transformers", "transformers", "torch", "tokenizers"} <= versions.keys(), "RUNTIME_PROFILE")
            require(all(version(name) == expected for name, expected in versions.items()), "RUNTIME_PROFILE")
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(str(self._path), device="cpu", local_files_only=True,
                trust_remote_code=False, model_kwargs={"use_safetensors": True, "torch_dtype": "float32"})
            require(model.get_embedding_dimension() == self.profile.dimensions
                    and type(model.max_seq_length) is int and model.max_seq_length >= self.profile.max_tokens,
                    "MODEL_PROFILE_MISMATCH")
            pooling = [(m.__class__.__name__, m.get_config_dict() if hasattr(m, "get_config_dict") else None)
                       for m in model if m.__class__.__name__ != "Transformer"]
            require(sha256(json_text(pooling).encode()).hexdigest() == self.profile.pooling, "POOLING_PROFILE")
            require(str(next(model.parameters()).dtype) == "torch.float32", "MODEL_PROFILE_MISMATCH")
            model.eval()
            self._model = model
            return model
        except RetrievalIndexError: raise
        except (ImportError, ModuleNotFoundError): raise RetrievalIndexError("EMBEDDING_RUNTIME_UNAVAILABLE") from None
        except Exception: raise RetrievalIndexError("MODEL_LOAD_FAILED") from None

    def token_count(self, value, *, query):
        prefix = self.profile.query_prefix if query else self.profile.passage_prefix
        try:
            ids = self._load().tokenizer(prefix + value, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
            require(type(ids) is list and all(type(x) is int for x in ids), "TOKENIZER_CONTRACT")
            return len(ids)
        except RetrievalIndexError: raise
        except Exception: raise RetrievalIndexError("TOKENIZER_FAILED") from None

    def prepare(self):
        """Explicitly validate/load approved local assets, for cold-start measurement."""
        self._load()
        return self

    @property
    def runtime_settings(self):
        self._load()
        import torch
        return {"device":"cpu", "torch_threads":torch.get_num_threads(),
                "torch_interop_threads":torch.get_num_interop_threads()}

    def _embed(self, values, *, query):
        require(type(values) is tuple and all(type(v) is str and bool(v) for v in values), "EMBEDDING_INPUT")
        if not values: return ()
        for value in values:
            require(self.token_count(value, query=query) <= self.profile.max_tokens, "QUERY_CAPACITY" if query else "PASSAGE_CAPACITY")
        prefix = self.profile.query_prefix if query else self.profile.passage_prefix
        try:
            # Explicit empty prompt overrides a bundle's default prompt; prefix is
            # already applied once. Final lengths were checked without truncation.
            result = self._load().encode([prefix + v for v in values], prompt="", normalize_embeddings=False,
                                        convert_to_numpy=True, show_progress_bar=False)
            require(len(result) == len(values), "EMBEDDING_CONTRACT")
            return tuple(normalize_vector(tuple(float(x) for x in row), self.profile.dimensions) for row in result)
        except RetrievalIndexError: raise
        except Exception: raise RetrievalIndexError("EMBEDDING_FAILED") from None

    def embed_queries(self, values):
        return self._embed(values, query=True)

    def embed_passages(self, values):
        return self._embed(values, query=False)
