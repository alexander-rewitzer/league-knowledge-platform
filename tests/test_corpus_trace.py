from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    AcquisitionRunService, BronzeConfig, GoldConfig, RetrievalIndexConfig, profile_document,
    initialize_run_repository, initialize_source_catalog,
)
from league_knowledge_platform import _deepseek_json, defaults
from league_knowledge_platform._corpus_trace import capture, scope, step
from scripts import prepare_corpus
from scripts.report_corpus_trace import _events, report
from retrieval_fixtures import FakeEmbedding
from run_fixtures import CHAMPIONS, Captions, Discovery, Selection, write_catalog
from section_validation_fixtures import FakeExtractor, response
from segmentation_http_fixtures import FakeSegmentation, proposal
from selection_http_fixtures import SelectionHTTPAdapter, envelope, requests
from test_simple_gold import ScriptedBlocks, block


class CorpusTraceTests(unittest.TestCase):
    def test_acquisition_preparation_and_batch_join_across_invocations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            corpus = root / defaults.CORPUS_ROOT
            bronze = BronzeConfig(root / defaults.BRONZE_ROOT)
            trace = root / defaults.CORPUS_TRACE_ROOT
            catalog = write_catalog(root / "catalog.json", champions=CHAMPIONS[:2])
            runs = initialize_run_repository(root / defaults.ACQUISITION_RUN_PATH)
            source_catalog = initialize_source_catalog(root / defaults.SOURCE_CATALOG_PATH)
            service = AcquisitionRunService(
                runs, discovery=Discovery(), caption_provider=Captions(), selection_capability=Selection(),
                catalog_reader=source_catalog, bronze_config=bronze,
            )
            register = type(source_catalog).register_integrated

            def registration_interrupted(catalog, video):
                if video == "AhriVideo":
                    raise OSError("synthetic registration interruption")
                return register(catalog, video)

            with (capture(trace / "acquisition.jsonl", "acquisition"),
                  patch.object(type(source_catalog), "register_integrated", registration_interrupted)):
                run = service.start_new_run(catalog)
            self.assertEqual(run.integrated, 1)
            waiting = report(corpus, run.run_id)
            self.assertEqual(waiting["indexed_sources_as_observed"], 0)
            self.assertEqual(waiting["acquisition_status_counts"], {"FAILED": 1, "INTEGRATED": 1})
            self.assertEqual([row["outcome"] for row in waiting["targets"][0]["trace"]
                              if row["stage"] == "bronze_publication"], ["ok"])

            embedding = FakeEmbedding()
            profile = root / "profile.json"
            profile.write_text(json.dumps(profile_document(embedding.profile)), encoding="utf-8")
            arguments = ["prepare_corpus", "--embedding-model", str(root), "--embedding-profile", str(profile)]
            segmenter = FakeSegmentation([proposal((0, 0, "CONTENT"))] * 2)
            extractor = FakeExtractor([response("Use the opening.", spans=((0, 0),))] * 2)
            agent = ScriptedBlocks(*[lambda q: [block("Use the opening.", q["items"][0]["id"])]] * 2)
            synchronize = prepare_corpus._synchronize_retrieval_index

            def interrupt_first_batch(embedding, *, gold_config, index_config, load_gold):
                load_gold(gold_config)
                raise KeyboardInterrupt

            with (
                patch.object(sys, "argv", arguments),
                patch.object(prepare_corpus, "ROOT", root),
                patch.object(prepare_corpus.core, "GoldConfig", return_value=GoldConfig(root / defaults.GOLD_ROOT)),
                patch.object(prepare_corpus.core, "RetrievalIndexConfig",
                             return_value=RetrievalIndexConfig(root / defaults.RETRIEVAL_INDEX_PATH)),
                patch.object(prepare_corpus.core, "LocalSentenceTransformerEmbedding", return_value=embedding),
                patch.object(prepare_corpus.core, "DeepSeekSegmentationAdapter", lambda: nullcontext(segmenter)),
                patch.object(prepare_corpus.core, "DeepSeekExtractionAdapter", lambda: nullcontext(extractor)),
                patch.object(prepare_corpus.core, "DeepSeekIntegrationAgent", lambda: nullcontext(agent)),
            ):
                with patch.object(prepare_corpus, "_synchronize_retrieval_index", interrupt_first_batch):
                    with self.assertRaises(KeyboardInterrupt):
                        prepare_corpus.main()
                interrupted = report(corpus, run.run_id)
                self.assertEqual(interrupted["indexed_sources_as_observed"], 0)
                self.assertEqual(interrupted["summary"]["outcomes_by_phase"]["index_sync"], {"interrupted": 1})
                with patch.object(prepare_corpus, "_synchronize_retrieval_index", wraps=synchronize) as retry:
                    prepare_corpus.main()
                    self.assertEqual(retry.call_count, 1)
                prepare_corpus.main()  # A later no-op startup cannot inflate this run.
            before = report(corpus, run.run_id)
            self.assertEqual(len(before["preparation_startups"]), 2)
            with capture(trace / "acquisition.jsonl", "acquisition"):
                second = service.start_new_run(catalog)
            other = report(corpus, second.run_id, "Ahri")
            self.assertEqual(other["targets"][0]["index_attribution"], "coverage_only")
            self.assertEqual(other["targets"][0]["index_attempts"], [])
            self.assertIsNone(other["targets"][0]["elapsed_seconds"]["discovery_to_index_observation"])
            with capture(trace / "acquisition.jsonl", "acquisition"):
                service.resume_run(run.run_id)
            complete = report(corpus, run.run_id)
            self.assertEqual(complete["indexed_sources_as_observed"], 2)
            self.assertEqual(complete["summary"]["outcomes_by_phase"]["index_sync"], {"interrupted": 1, "ok": 1})
            self.assertEqual(complete["elapsed_distributions"]["silver_to_gold"]["count"], 2)
            self.assertEqual(len(complete["acquisition_invocations"]), 2)
            self.assertEqual(complete["summary"]["phases"]["acquisition_attempt"]["count"], 2)
            for target in complete["targets"]:
                self.assertEqual([event["outcome"] for event in target["trace"]
                                  if event["stage"] == "gold_commit"], ["committed"])
                self.assertIsNone(target["elapsed_seconds"]["gold_to_index_wait"])
                self.assertIsNotNone(target["elapsed_seconds"]["bronze_to_preparation_wait"])
                self.assertEqual([event["stage"] for event in target["trace"]
                                  if event["stage"] in ("extraction", "source_artifact")],
                                 ["extraction", "source_artifact"])
                self.assertEqual(target["index_attempts"][0]["pending_commits"], 2)
                self.assertTrue(target["index_attempts"][1]["startup"])
            one = report(corpus, run.run_id, "Ahri")
            self.assertEqual([row["champion_id"] for row in one["targets"]], ["Ahri"])
            self.assertEqual(one["summary"]["phases"]["gold_commit"]["count"], 1)

    @unittest.skipIf(requests is None, "requests is not installed")
    def test_http_usage_is_captured_before_invalid_model_output_and_only_as_scalars(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            exchange = envelope({"private": "do not log"}, finish="length")
            exchange["usage"] = {"prompt_tokens": 40, "completion_tokens": 12,
                                 "prompt_cache_hit_tokens": True, "private": "do not log"}
            adapter = SelectionHTTPAdapter([(200, exchange)])
            session = requests.Session()
            session.mount("https://", adapter)
            with capture(path, "preparation"), scope(video_id="sample"):
                with self.assertRaises(RuntimeError), step("extraction"):
                    _deepseek_json.complete_json(
                        session, "https://api.deepseek.com/chat/completions", {"private": "do not log"}, "fixture-secret", 1,
                        read=lambda response: response.content, on_http_failure=lambda *_: None,
                        error=lambda kind, _: RuntimeError(kind),
                    )
            events = list(_events(path))
            self.assertEqual([event["stage"] for event in events], ["llm_request", "extraction"])
            usage = events[0]
            self.assertEqual((usage["parent_stage"], usage["input_tokens"], usage["output_tokens"], usage["outcome"]),
                             ("extraction", 40, 12, "error"))
            self.assertNotIn("cached_input_tokens", usage)
            logs = path.read_text(encoding="utf-8")
            for private in ("do not log", "fixture-secret"):
                self.assertNotIn(private, logs)
