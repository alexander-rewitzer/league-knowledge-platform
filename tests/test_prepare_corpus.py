from contextlib import nullcontext
import json
import os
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
from league_knowledge_platform import gold_commit
from league_knowledge_platform import gold_history
from scripts import prepare_corpus
from scripts.prepare_corpus import _bronze_videos
from scripts.report_corpus_trace import _events
from retrieval_fixtures import FakeEmbedding
from test_bronze import NOW, selected_source
from test_gold_provenance import source_workspace
from test_simple_gold import ScriptedBlocks, block


class PrepareCorpusTests(unittest.TestCase):
    def test_defaults_are_checkout_anchored(self):
        self.assertEqual(GoldConfig().root, defaults.PROJECT_ROOT / defaults.GOLD_ROOT)
        self.assertEqual(RetrievalIndexConfig().path, defaults.PROJECT_ROOT / defaults.RETRIEVAL_INDEX_PATH)

    def test_scan_skips_unpublished_and_already_processed_files(self):
        with TemporaryDirectory() as directory:
            bronze = BronzeConfig(Path(directory).resolve())
            path = canonical_bronze_path("A", bronze)
            path.parent.mkdir(parents=True)
            path.with_name(".bronze-tmp-in-progress.tmp").write_bytes(b"partial")
            self.assertEqual(list(_bronze_videos(bronze, set())), [])
            artifact = construct_bronze_artifact(selected_source("A"), created_at_utc=NOW)
            path.write_text(json.dumps(artifact), encoding="utf-8")
            self.assertEqual(list(_bronze_videos(bronze, set())), [(path, "A")])
            self.assertEqual(list(_bronze_videos(bronze, {path})), [])

    def test_worker_starts_fresh_and_preserves_legacy_selector(self):
        for state in ("fresh", "legacy"):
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
                    if state == "legacy":
                        with self.assertRaises(prepare_corpus.core.GoldHistoryError) as error:
                            prepare_corpus.main()
                        self.assertEqual(error.exception.code, "HISTORY_NOT_ENABLED")
                        self.assertEqual(selector.read_bytes(), original)
                        self.assertFalse(index.path.exists())
                    else:
                        prepare_corpus.main()
                        self.assertEqual(load_gold_snapshot(gold).snapshot.documents, ())
                        self.assertTrue(index.path.is_file())

    def test_worker_integrates_two_sources_and_replays_audited_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            gold = GoldConfig(root / "gold")
            index = RetrievalIndexConfig(root / "index.sqlite3")
            embedding = FakeEmbedding()
            profile = root / "profile.json"
            profile.write_text(json.dumps(profile_document(embedding.profile)), encoding="utf-8")
            arguments = ["prepare_corpus", "--embedding-model", str(root), "--embedding-profile", str(profile)]
            bronze = BronzeConfig(root / defaults.BRONZE_ROOT)
            staged = []
            for video in ("A", "B"):
                fixture, _, bronze_path = source_workspace(root / video, video)
                target = canonical_bronze_path(video, bronze)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(".tmp")
                temporary.write_bytes(bronze_path.read_bytes())
                staged.append((temporary, target))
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
                patch.object(gold_commit, "read_selected_history", wraps=gold_commit.read_selected_history) as validate,
                patch.object(gold_history, "read_selected_history", wraps=gold_history.read_selected_history) as other_reads,
                patch.object(prepare_corpus, "_synchronize_retrieval_index",
                             wraps=prepare_corpus._synchronize_retrieval_index) as sync,
            ):
                def publish_next(_interval):
                    if not staged:
                        raise KeyboardInterrupt
                    while staged:
                        temporary, target = staged.pop()
                        os.replace(temporary, target)

                arguments.append("--watch")
                with patch.object(prepare_corpus, "sleep", side_effect=publish_next):
                    with self.assertRaises(KeyboardInterrupt):
                        prepare_corpus.main()
                arguments.pop()
                self.assertEqual(validate.call_count, 1)
                self.assertEqual(other_reads.call_count, 1)  # Initial empty history publication only.
                self.assertEqual(sync.call_count, 1)
                snapshot = load_gold_snapshot(gold)
                self.assertEqual(len(snapshot.snapshot.documents), 1)
                self.assertEqual(len(snapshot.snapshot.documents[0].units), 2)
                history = load_gold_history(gold)
                self.assertEqual(len(history.integrations), 2)
                self.assertEqual(open_retrieval_index(snapshot, embedding, index_config=index).snapshot_reference,
                                 snapshot.reference)
                with patch.object(prepare_corpus.core, "clean_bronze_source", side_effect=AssertionError):
                    prepare_corpus.main()
                self.assertEqual(validate.call_count, 2)
                self.assertEqual(load_gold_history(gold), history)
                self.assertEqual(len(agent.requests), 4)
                events = list(_events(root / defaults.CORPUS_TRACE_ROOT / "preparation.jsonl"))
                for video in ("A", "B"):
                    progress = {event["stage"]: event for event in events if event.get("video_id") == video}
                    self.assertEqual(progress["silver_cleaning"]["outcome"], "reused")
                    self.assertTrue(progress["segmentation"]["reused"])
                    self.assertEqual(progress["source_artifact"]["outcome"], "reused")

                fixture, _, bronze_path = source_workspace(root / "C", "C")
                for key, destination in (
                    ("silver_config", defaults.SILVER_ROOT),
                    ("segmentation_config", defaults.SEGMENTATION_ROOT),
                    ("section_validation_config", defaults.SECTION_KNOWLEDGE_ROOT),
                    ("config", defaults.SOURCE_KNOWLEDGE_ROOT),
                ):
                    copytree(fixture[key].root, root / destination, dirs_exist_ok=True)
                    fixture[key] = type(fixture[key])(root / destination)
                external_path = canonical_bronze_path("C", bronze)

                def external_commit(_interval):
                    if external_path.exists():
                        raise KeyboardInterrupt
                    external_path.write_bytes(bronze_path.read_bytes())
                    external = ScriptedBlocks(lambda q: [block("Keep an escape route.", q["items"][0]["id"])], [])
                    prepare_corpus.core.integrate_source_knowledge(
                        "C", agent=external, gold_config=gold, bronze_config=bronze, **fixture,
                    )

                arguments.append("--watch")
                with patch.object(prepare_corpus, "sleep", side_effect=external_commit):
                    with self.assertRaises(KeyboardInterrupt):
                        prepare_corpus.main()
                snapshot = load_gold_snapshot(gold)
                self.assertEqual(len(load_gold_history(gold).integrations), 3)
                self.assertEqual(open_retrieval_index(snapshot, embedding, index_config=index).snapshot_reference,
                                 snapshot.reference)
