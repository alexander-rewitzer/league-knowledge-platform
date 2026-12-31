from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    AcquisitionRunService, BronzeConfig, CandidateVideo, CaptionProviderError, DiscoveryPage, GoldConfig,
    RetrievalIndexConfig, TargetFailureKind, TranscriptFailureKind,
    load_gold_history, profile_document,
    initialize_run_repository, initialize_source_catalog,
)
from league_knowledge_platform import _deepseek_json, defaults
from league_knowledge_platform._corpus_trace import capture, scope, step
from scripts import prepare_corpus
from scripts.report_corpus_trace import _events, report
from retrieval_fixtures import FakeEmbedding
from run_fixtures import CHAMPIONS, NOW, Captions, Discovery, Selection, write_catalog
from section_validation_fixtures import FakeExtractor, response
from segmentation_http_fixtures import FakeSegmentation, proposal
from selection_http_fixtures import SelectionHTTPAdapter, envelope, requests
from test_simple_gold import ScriptedBlocks, block
from legacy_gold_integration import integrate_source_knowledge
from source_audit_fixtures import FakeValidator, validator_evaluation, workspace


@contextmanager
def preparation_worker(root, sources):
    embedding = FakeEmbedding()
    profile = root / "profile.json"
    profile.write_text(json.dumps(profile_document(embedding.profile)), encoding="utf-8")
    arguments = ["prepare_corpus", "--embedding-model", str(root), "--embedding-profile", str(profile)]
    segmenter = FakeSegmentation([proposal((0, 0, "CONTENT"))] * sources)
    extractor = FakeExtractor([response("Use the opening.", spans=((0, 0),))] * sources)
    agent = ScriptedBlocks(*[lambda q: [block("Use the opening.", q["items"][0]["id"])]] * sources)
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
        yield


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

            gold = GoldConfig(root / defaults.GOLD_ROOT)
            prepare_corpus.core.initialize_gold_integration_store(gold)
            empty, _ = workspace(root / "legacy-empty", empty=True)
            prepare_corpus.core.process_source_knowledge(
                "A", validator_capability=FakeValidator([validator_evaluation()]), **empty,
            )
            legacy = integrate_source_knowledge("A", gold_config=gold, **empty)
            self.assertEqual(legacy.integration.outcome, "NO_SOURCE_KNOWLEDGE")

            synchronize = prepare_corpus._synchronize_retrieval_index

            def interrupt_first_batch(embedding, *, gold_config, index_config, load_gold):
                load_gold(gold_config)
                raise KeyboardInterrupt

            with preparation_worker(root, sources=2):
                with patch.object(prepare_corpus, "_synchronize_retrieval_index", interrupt_first_batch):
                    with self.assertRaises(KeyboardInterrupt):
                        prepare_corpus.main()
                interrupted = report(corpus, run.run_id)
                self.assertEqual(interrupted["indexed_sources_as_observed"], 0)
                self.assertEqual(interrupted["summary"]["outcomes_by_phase"]["index_sync"], {"interrupted": 1})
                for target in interrupted["targets"]:
                    self.assertIsNotNone(target["elapsed_seconds"]["gold_to_index_wait"])
                    self.assertIsNone(target["elapsed_seconds"]["gold_to_successful_index_batch_wait"])
                    self.assertIsNone(target["index_observed_at"])
                with patch.object(prepare_corpus, "_synchronize_retrieval_index", wraps=synchronize) as retry:
                    prepare_corpus.main()
                    self.assertEqual(retry.call_count, 1)
                prepare_corpus.main()  # A later no-op startup cannot inflate this run.
            index_events = list(_events(trace / "preparation.jsonl"))
            self.assertFalse(any((legacy.integration.integration_id, "A") == tuple(pair)
                                 for event in index_events for pair in event.get("integrations", ())))
            before = report(corpus, run.run_id)
            self.assertEqual(len(before["preparation_startups"]), 2)
            unrelated_startup = [event for event in index_events if event["stage"] == "gold_startup"][-1]
            self.assertLess(before["last_attributable_activity_at"], unrelated_startup["started_at"])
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
                gold_finished = datetime.fromisoformat(next(
                    event["finished_at"] for event in target["trace"] if event["stage"] == "gold_commit"
                ))
                first, catch_up = target["index_attempts"]
                for key, batch in (("gold_to_index_wait", first), ("gold_to_successful_index_batch_wait", catch_up)):
                    started = datetime.fromisoformat(batch["started_at"])
                    self.assertEqual(target["elapsed_seconds"][key], round((started - gold_finished).total_seconds(), 6))
                self.assertEqual(first["outcome"], "interrupted")
                self.assertGreater(catch_up["changed_documents"], 0)
                self.assertIsNotNone(target["elapsed_seconds"]["bronze_to_preparation_wait"])
                self.assertEqual([event["stage"] for event in target["trace"]
                                  if event["stage"] in ("extraction", "source_artifact")],
                                 ["extraction", "source_artifact"])
                self.assertEqual(target["index_attempts"][0]["pending_commits"], 2)
                self.assertTrue(target["index_attempts"][1]["startup"])
            one = report(corpus, run.run_id, "Ahri")
            self.assertEqual([row["champion_id"] for row in one["targets"]], ["Ahri"])
            self.assertEqual(one["summary"]["phases"]["gold_commit"]["count"], 1)

            # A startup check can be the only available observation if older
            # index trace entries were lost. It does not show when indexing ran.
            check = [event for event in index_events if event["stage"] == "index_sync"][-1]
            self.assertEqual(check["changed_documents"], 0)
            self.assertFalse(check["rebuilt"])
            without_index_history = [event for event in index_events if event["stage"] != "index_sync"]
            (trace / "preparation.jsonl").write_text(
                "".join(json.dumps(event) + "\n" for event in [*without_index_history, check]),
                encoding="utf-8",
            )
            observed = report(corpus, run.run_id, "Ahri")["targets"][0]
            self.assertEqual(observed["index_observed_at"], check["finished_at"])
            self.assertIsNone(observed["elapsed_seconds"]["gold_to_index_wait"])
            self.assertIsNone(observed["elapsed_seconds"]["gold_to_successful_index_batch_wait"])

    def test_discovery_milestones_include_time_before_first_attempt_quota_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            corpus = root / defaults.CORPUS_ROOT
            trace = root / defaults.CORPUS_TRACE_ROOT / "acquisition.jsonl"
            catalog = write_catalog(root / "catalog.json", champions=CHAMPIONS[:1])
            runs = initialize_run_repository(root / defaults.ACQUISITION_RUN_PATH)
            current = NOW
            primary = Captions(failure=CaptionProviderError(
                TranscriptFailureKind.RATE_LIMIT, retry_at_utc=NOW + timedelta(hours=1),
            ))
            fallback = Captions(failure=CaptionProviderError(
                TranscriptFailureKind.QUOTA, retry_at_utc=NOW + timedelta(hours=2),
            ))
            service = AcquisitionRunService(
                runs, discovery=Discovery(), caption_provider=primary, fallback_caption_provider=fallback,
                selection_capability=Selection(),
                catalog_reader=initialize_source_catalog(root / defaults.SOURCE_CATALOG_PATH),
                bronze_config=BronzeConfig(root / defaults.BRONZE_ROOT), clock=lambda: current,
            )
            with capture(trace, "acquisition"), patch(
                "league_knowledge_platform._corpus_trace._utc", side_effect=lambda: current.isoformat(),
            ):
                paused = service.start_new_run(catalog)
                self.assertEqual(paused.caption_stop_reason, TargetFailureKind.QUOTA)
                target, = runs.list_targets(paused.run_id)
                self.assertIsNone(target.first_started_at_utc)
                self.assertEqual(target.attempt_count, 0)
                current += timedelta(hours=2)
                primary.failure = None
                fallback.failure = None
                self.assertEqual(service.resume_run(paused.run_id).integrated, 1)

            current += timedelta(minutes=5)
            with preparation_worker(root, sources=1), patch(
                "league_knowledge_platform._corpus_trace._utc", side_effect=lambda: current.isoformat(),
            ):
                prepare_corpus.main()

            result = report(corpus, paused.run_id, "Ahri")["targets"][0]
            self.assertEqual(result["first_started_at_utc"], (NOW + timedelta(hours=2)).isoformat())
            self.assertEqual(result["elapsed_seconds"]["discovery_to_bronze_publication"], 7200)
            self.assertEqual(result["elapsed_seconds"]["discovery_to_bronze"], 7200)
            self.assertEqual(result["elapsed_seconds"]["discovery_to_index_observation"], 7500)

    def test_champion_timing_excludes_later_champion_and_whole_invocation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            corpus = root / defaults.CORPUS_ROOT
            trace = root / defaults.CORPUS_TRACE_ROOT / "acquisition.jsonl"
            catalog = write_catalog(root / "catalog.json", champions=CHAMPIONS[:2])
            current = NOW

            def advance(target):
                nonlocal current
                current = NOW + (timedelta(minutes=1) if target.id == "Ahri" else timedelta(hours=1))

            service = AcquisitionRunService(
                initialize_run_repository(root / defaults.ACQUISITION_RUN_PATH),
                discovery=Discovery(hook=advance), caption_provider=Captions(), selection_capability=Selection(),
                catalog_reader=initialize_source_catalog(root / defaults.SOURCE_CATALOG_PATH),
                bronze_config=BronzeConfig(root / defaults.BRONZE_ROOT), clock=lambda: current,
            )
            with capture(trace, "acquisition"), patch(
                "league_knowledge_platform._corpus_trace._utc", side_effect=lambda: current.isoformat(),
            ):
                run = service.start_new_run(catalog)
            early = report(corpus, run.run_id, "Ahri")
            late = report(corpus, run.run_id, "Aatrox")
            whole = report(corpus, run.run_id)
            self.assertEqual(early["last_attributable_activity_at"], (NOW + timedelta(minutes=1)).isoformat())
            self.assertEqual(early["elapsed_to_last_activity_seconds"], 60)
            self.assertEqual(early["elapsed_to_last_observation_seconds"], 60)
            self.assertEqual(late["elapsed_started_at"], (NOW + timedelta(minutes=1)).isoformat())
            self.assertEqual(late["elapsed_to_last_activity_seconds"], 3540)
            self.assertEqual(whole["elapsed_to_last_activity_seconds"], 3600)

    def test_indexed_total_counts_shared_video_once_after_registration_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            corpus = root / defaults.CORPUS_ROOT
            trace = root / defaults.CORPUS_TRACE_ROOT / "acquisition.jsonl"
            catalog = write_catalog(root / "catalog.json", champions=CHAMPIONS[:2])
            source_catalog = initialize_source_catalog(root / defaults.SOURCE_CATALOG_PATH)
            original_register = type(source_catalog).register_integrated
            first_registration = True

            def register_after_interruption(store, video):
                nonlocal first_registration
                if first_registration:
                    first_registration = False
                    raise OSError("synthetic registration interruption")
                return original_register(store, video)

            pages = {champion["id"]: [DiscoveryPage(champion["id"], (
                CandidateVideo(champion["id"], "SharedVideo", "Guide", "Fixture", NOW, 1000, 600),
            ), None, True)] for champion in CHAMPIONS[:2]}
            service = AcquisitionRunService(
                initialize_run_repository(root / defaults.ACQUISITION_RUN_PATH),
                discovery=Discovery(pages), caption_provider=Captions(), selection_capability=Selection(),
                catalog_reader=source_catalog, bronze_config=BronzeConfig(root / defaults.BRONZE_ROOT),
            )
            with capture(trace, "acquisition"), patch.object(
                type(source_catalog), "register_integrated", register_after_interruption,
            ):
                run = service.start_new_run(catalog)
                self.assertEqual(run.integrated, 1)
                resumed = service.resume_run(run.run_id)
                self.assertEqual(resumed.integrated, 2)
            with preparation_worker(root, sources=1):
                prepare_corpus.main()
            history = load_gold_history(GoldConfig(root / defaults.GOLD_ROOT))
            self.assertEqual([record.source_reference.source_id for record in history.integrations], ["SharedVideo"])
            result = report(corpus, run.run_id)
            self.assertEqual([row["selected_video_id"] for row in result["targets"]], ["SharedVideo", "SharedVideo"])
            self.assertTrue(all(row["indexed_as_observed"] for row in result["targets"]))
            self.assertEqual(result["indexed_sources_as_observed"], 1)

    @unittest.skipIf(requests is None, "requests is not installed")
    def test_http_usage_is_captured_before_invalid_model_output_and_only_as_scalars(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.jsonl"
            exchange = envelope({"private": "do not log"}, finish="length")
            exchange["usage"] = {"prompt_tokens": 40, "completion_tokens": 12,
                                 "prompt_cache_hit_tokens": True, "private": "do not log"}
            success = envelope({"private": "do not log"}, model=None, usage={"prompt_tokens": 0})
            adapter = SelectionHTTPAdapter([(429, {}), (200, exchange), (200, success)])
            session = requests.Session()
            session.mount("https://", adapter)
            def send():
                def fail_http(*_):
                    raise RuntimeError("http error")
                return _deepseek_json.complete_json(
                    session, "https://api.deepseek.com/chat/completions",
                    {"model": "fixture-model", "private": "do not log"}, "fixture-secret", 1,
                    read=lambda response: response.content, on_http_failure=fail_http,
                    error=lambda kind, _: RuntimeError(kind),
                )

            with capture(path, "preparation"), scope(video_id="sample"), step("extraction"):
                with self.assertRaises(RuntimeError):
                    send()
                with self.assertRaises(RuntimeError):
                    send()
                send()
            calls = [event for event in _events(path) if event["stage"] == "llm_request"]
            self.assertEqual([(event["parent_stage"], event["model"], event["outcome"]) for event in calls],
                             [("extraction", "fixture-model", outcome) for outcome in ("error", "error", "ok")])
            self.assertNotIn("input_tokens", calls[0])
            self.assertEqual((calls[1]["input_tokens"], calls[1]["output_tokens"], calls[2]["input_tokens"]),
                             (40, 12, 0))
            self.assertNotIn("cached_input_tokens", calls[1])
            logs = path.read_text(encoding="utf-8")
            for private in ("do not log", "fixture-secret"):
                self.assertNotIn(private, logs)
