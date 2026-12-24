import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from league_knowledge_platform import (
    BronzeConfig, GoldConfig, RetrievalIndexConfig, canonical_bronze_path, construct_bronze_artifact,
)
from league_knowledge_platform import defaults
from league_knowledge_platform.bronze import BronzeIntegrityError
from scripts.prepare_corpus import _admit, _inputs
from test_bronze import NOW, selected_source


class PrepareCorpusTests(unittest.TestCase):
    def test_defaults_are_checkout_anchored(self):
        self.assertEqual(GoldConfig().root, defaults.PROJECT_ROOT / defaults.GOLD_ROOT)
        self.assertEqual(RetrievalIndexConfig().path, defaults.PROJECT_ROOT / defaults.RETRIEVAL_INDEX_PATH)

    def test_multiple_inputs_keep_one_canonical_copy_per_video(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first, second = root / "first", root / "second"
            canonical = BronzeConfig(root / "canonical")
            for input_root, video in ((first, "A"), (second, "A"), (second, "B")):
                path = canonical_bronze_path(video, BronzeConfig(input_root))
                path.parent.mkdir(parents=True, exist_ok=True)
                artifact = construct_bronze_artifact(selected_source(video), created_at_utc=NOW)
                path.write_text(json.dumps(artifact), encoding="utf-8")
            gathered = _inputs((first, second), canonical)
            self.assertEqual(tuple(gathered), ("A", "B"))
            for video, (path, artifact) in gathered.items():
                _admit(video, path, artifact, canonical)
                _admit(video, path, artifact, canonical)
                self.assertEqual(canonical_bronze_path(video, canonical).read_bytes(), path.read_bytes())
            duplicate = canonical_bronze_path("A", BronzeConfig(second))
            artifact = json.loads(duplicate.read_bytes())
            artifact["transcript"]["language_code"] = "en-GB"
            duplicate.write_text(json.dumps(artifact), encoding="utf-8")
            with self.assertRaises(BronzeIntegrityError):
                _inputs((first, second), canonical)
