from contextlib import nullcontext
import json
from pathlib import Path
from shutil import copytree
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    BronzeConfig, GoldConfig, RetrievalIndexConfig, canonical_bronze_path, construct_bronze_artifact,
    initialize_gold_store, load_gold_history, load_gold_snapshot, open_retrieval_index, profile_document,
)
from league_knowledge_platform import defaults
from league_knowledge_platform.bronze import BronzeIntegrityError
from scripts import prepare_corpus
from scripts.prepare_corpus import _admit, _inputs
from retrieval_fixtures import FakeEmbedding
from test_bronze import NOW, selected_source
from test_gold_provenance import source_workspace
from test_simple_gold import ScriptedBlocks, block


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
            for video, (path, artifact, witness) in gathered.items():
                _admit(video, path, artifact, witness, canonical)
                _admit(video, path, artifact, witness, canonical)
                self.assertEqual(canonical_bronze_path(video, canonical).read_bytes(), path.read_bytes())
            duplicate = canonical_bronze_path("A", BronzeConfig(second))
            artifact = json.loads(duplicate.read_bytes())
            artifact["transcript"]["language_code"] = "en-GB"
            duplicate.write_text(json.dumps(artifact), encoding="utf-8")
            with self.assertRaises(BronzeIntegrityError):
                _inputs((first, second), canonical)

    def test_conflicting_track_published_after_scan_is_rejected(self):
        for race in ("before_admission", "during_publication"):
            with self.subTest(race=race), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                video = "A"
                first, second = root / "first", root / "second"
                canonical = BronzeConfig(root / "canonical")
                artifact = construct_bronze_artifact(selected_source(video), created_at_utc=NOW)
                for input_root, track in ((first, None), (second, "known-track")):
                    path = canonical_bronze_path(video, BronzeConfig(input_root))
                    path.parent.mkdir(parents=True)
                    artifact["transcript"]["source_track_id"] = track
                    path.write_text(json.dumps(artifact), encoding="utf-8")
                batch = _inputs((first, second), canonical)
                artifact["transcript"]["source_track_id"] = "conflicting-track"
                competing = json.dumps(artifact).encode()
                final = canonical_bronze_path(video, canonical)

                def publish_competing(_temporary, path):
                    path.write_bytes(competing)
                    raise FileExistsError

                if race == "before_admission":
                    final.parent.mkdir(parents=True)
                    final.write_bytes(competing)
                with patch.object(prepare_corpus, "publish", side_effect=publish_competing) as publisher:
                    with self.assertRaises(BronzeIntegrityError):
                        _admit(video, *batch[video], canonical)
                self.assertEqual(publisher.call_count, int(race == "during_publication"))
                self.assertEqual(final.read_bytes(), competing)

    def test_worker_starts_with_fresh_gold_and_validates_batch_before_writing(self):
        for state in ("fresh", "conflict", "legacy"):
            with self.subTest(state=state), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                gold = GoldConfig(root / "gold")
                index = RetrievalIndexConfig(root / "index.sqlite3")
                embedding = FakeEmbedding()
                profile = root / "profile.json"
                profile.write_text(json.dumps(profile_document(embedding.profile)), encoding="utf-8")
                arguments = ["prepare_corpus", "--embedding-model", str(root),
                             "--embedding-profile", str(profile)]
                if state == "legacy":
                    initialize_gold_store(gold)
                    selector = gold.root / "CURRENT.json"
                    original = selector.read_bytes()
                if state == "conflict":
                    for folder, track in ((defaults.BRONZE_ROOT, None), ("one", "track-one"), ("two", "track-two")):
                        path = canonical_bronze_path("A", BronzeConfig(root / folder))
                        path.parent.mkdir(parents=True, exist_ok=True)
                        artifact = construct_bronze_artifact(selected_source("A"), created_at_utc=NOW)
                        artifact["transcript"]["source_track_id"] = track
                        path.write_text(json.dumps(artifact), encoding="utf-8")
                    arguments += ["--bronze-input", str(root / "one"), "--bronze-input", str(root / "two")]
                with (
                    patch.object(sys, "argv", arguments),
                    patch.object(prepare_corpus, "ROOT", root),
                    patch.object(prepare_corpus.core, "GoldConfig", return_value=gold),
                    patch.object(prepare_corpus.core, "RetrievalIndexConfig", return_value=index),
                    patch.object(prepare_corpus.core, "LocalSentenceTransformerEmbedding", return_value=embedding),
                    patch.object(prepare_corpus.core, "DeepSeekSegmentationAdapter", nullcontext),
                    patch.object(prepare_corpus.core, "DeepSeekExtractionAdapter", nullcontext),
                    patch.object(prepare_corpus.core, "DeepSeekIntegrationAgent", nullcontext),
                ):
                    if state == "conflict":
                        with self.assertRaises(BronzeIntegrityError):
                            prepare_corpus.main()
                        self.assertFalse(gold.root.exists())
                        self.assertFalse(index.path.exists())
                    elif state == "legacy":
                        with self.assertRaises(prepare_corpus.core.GoldHistoryError) as error:
                            prepare_corpus.main()
                        self.assertEqual(error.exception.code, "HISTORY_NOT_ENABLED")
                        self.assertEqual(selector.read_bytes(), original)
                        self.assertFalse(index.path.exists())
                    else:
                        prepare_corpus.main()
                        self.assertEqual(load_gold_snapshot(gold).snapshot.documents, ())
                        self.assertTrue(index.path.is_file())

    def test_worker_integrates_two_bronze_inputs_and_replays_audited_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            gold = GoldConfig(root / "gold")
            index = RetrievalIndexConfig(root / "index.sqlite3")
            embedding = FakeEmbedding()
            profile = root / "profile.json"
            profile.write_text(json.dumps(profile_document(embedding.profile)), encoding="utf-8")
            arguments = ["prepare_corpus", "--embedding-model", str(root), "--embedding-profile", str(profile)]
            for video in ("A", "B"):
                fixture, _, bronze_path = source_workspace(root / video, video)
                arguments += ["--bronze-input", str(bronze_path.parents[1])]
                for key, destination in (
                    ("silver_config", defaults.SILVER_ROOT),
                    ("segmentation_config", defaults.SEGMENTATION_ROOT),
                    ("section_validation_config", defaults.SECTION_KNOWLEDGE_ROOT),
                    ("config", defaults.SOURCE_KNOWLEDGE_ROOT),
                ):
                    copytree(fixture[key].root, root / destination, dirs_exist_ok=True)

            agent = ScriptedBlocks(
                lambda q: [block("Save Charm for an opening.", q["items"][0]["id"])], [],
                lambda q: [block("Respect the engage window.", q["items"][0]["id"])], [],
            )
            with (
                patch.object(sys, "argv", arguments),
                patch.object(prepare_corpus, "ROOT", root),
                patch.object(prepare_corpus.core, "GoldConfig", return_value=gold),
                patch.object(prepare_corpus.core, "RetrievalIndexConfig", return_value=index),
                patch.object(prepare_corpus.core, "LocalSentenceTransformerEmbedding", return_value=embedding),
                patch.object(prepare_corpus.core, "DeepSeekSegmentationAdapter", nullcontext),
                patch.object(prepare_corpus.core, "DeepSeekExtractionAdapter", nullcontext),
                patch.object(prepare_corpus.core, "DeepSeekIntegrationAgent", lambda: nullcontext(agent)),
            ):
                prepare_corpus.main()
                snapshot = load_gold_snapshot(gold)
                self.assertEqual(len(snapshot.snapshot.documents), 1)
                self.assertEqual(len(snapshot.snapshot.documents[0].units), 2)
                history = load_gold_history(gold)
                self.assertEqual(len(history.integrations), 2)
                self.assertEqual(open_retrieval_index(snapshot, embedding, index_config=index).snapshot_reference,
                                 snapshot.reference)
                prepare_corpus.main()
                self.assertEqual(load_gold_history(gold), history)
                self.assertEqual(len(agent.requests), 4)
