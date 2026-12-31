"""Sequential orchestration, isolation, immutable resume inputs, and retry layers."""

from pathlib import Path
from contextlib import closing
from datetime import timedelta
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from league_knowledge_platform import (
    BronzeConfig, AcquisitionRunService, CandidateVideo, CaptionProviderError, DiscoveryError, DiscoveryFailureKind,
    DiscoveryPage, RunBusyError, RunConfigurationError, RunNotFoundError, RunStage,
    RunStateError, RunStatus, RunTargetStatus, SelectionConfig, SourceCatalogError,
    SQLiteSourceCatalog, TargetFailure, TargetFailureKind, TranscriptFailureKind,
    initialize_run_repository, initialize_source_catalog, load_catalog,
)
from league_knowledge_platform.source_selection import select_source
from league_knowledge_platform._corpus_trace import capture
from scripts.report_corpus_trace import _events
from run_fixtures import CHAMPIONS, NOW, Captions, Discovery, Selection, write_catalog
from test_transcripts import FakeProvider, track


class AcquisitionRunTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.path = write_catalog(self.root / "catalog.json")
        self.repository = initialize_run_repository(self.root / "runs.sqlite3")
        self.sources = initialize_source_catalog(self.root / "sources.sqlite3")

    def service(self, **overrides):
        values = dict(discovery=Discovery(), catalog_reader=self.sources,
                      bronze_config=BronzeConfig(self.root / "bronze"),
                      caption_provider=Captions(), selection_capability=Selection(),
                      selection_config=SelectionConfig(retry_delays_seconds=(0, 0)), clock=lambda: NOW)
        values.update(overrides)
        return AcquisitionRunService(self.repository, **values)

    def test_new_runs_are_distinct_and_completed_resume_skips_all_providers(self):
        service = self.service()
        first = service.start_new_run(self.path)
        second = service.start_new_run(self.path)
        self.assertNotEqual(first.run_id, second.run_id)
        self.assertEqual((first.status, first.integrated, first.total_targets), (RunStatus.COMPLETED, 3, 3))
        # Completed integrations are excluded globally on the next new run.
        self.assertEqual((second.integrated, second.no_selection), (0, 3))
        self.assertEqual(len(service.discovery.calls), 6)
        resumed = service.resume_run(first.run_id)
        self.assertEqual(resumed, first)
        self.assertEqual(len(service.discovery.calls), 6)
        self.assertEqual(len(self.sources.load_integrated_ids()), 3)

    def test_caption_switch_during_list_or_fetch_reuses_completed_transcripts_in_order(self):
        ids = ("AhriFirst", "AhriSecond", "AhriThird")
        for phase in ("list", "fetch"):
            with self.subTest(phase=phase):
                video_ids = tuple(video_id + phase for video_id in ids)
                tracks = [track(video_id) for video_id in video_ids]
                rate_limit = CaptionProviderError(TranscriptFailureKind.RATE_LIMIT)
                primary = FakeProvider(
                    {video_ids[0]: (tracks[0],),
                     video_ids[1]: rate_limit if phase == "list" else (tracks[1],)},
                    {tracks[1].provider_key: rate_limit},
                )
                fallback = Captions()
                discovery = Discovery({"Ahri": [DiscoveryPage("Ahri", tuple(
                    CandidateVideo("Ahri", video_id, "Guide", "Fixture", None, None, 600)
                    for video_id in video_ids
                ), None, True)]})
                service = self.service(discovery=discovery, caption_provider=primary,
                                       fallback_caption_provider=fallback)
                with patch("league_knowledge_platform.acquisition_runs.select_source", wraps=select_source) as selector:
                    summary = service.start_new_run(self.path)
                self.assertEqual(summary.status, RunStatus.COMPLETED)
                self.assertIsNone(summary.caption_stop_reason)
                self.assertEqual([call for call in primary.calls if call[0] == "list"], [
                    ("list", video_ids[0]), ("list", video_ids[1]),
                ])
                # Earlier targets integrated during the first subtest deduplicate in the next run.
                later = ["AatroxVideo", "AniviaVideo"] if phase == "list" else []
                self.assertEqual(fallback.calls, [*video_ids[1:], *later])
                self.assertEqual([target.id for target, _ in discovery.calls], ["Ahri", "Aatrox", "Anivia"])
                acquired = selector.call_args_list[0].args[1].transcripts
                self.assertEqual([item.track.video_id for item in acquired], list(video_ids))
                self.assertEqual([item.shortlist_position for item in acquired], [0, 1, 2])
                self.assertIs(acquired[0].track, tracks[0])
                self.assertEqual([item.track.provider_name for item in acquired],
                                 ["fake-caption-provider", "fake", "fake"])
                self.assertTrue(self.sources.is_integrated(video_ids[0]))

    def test_only_primary_caption_rate_limit_enables_fallback(self):
        for failure, expected in (
            (None, None),
            (TranscriptFailureKind.BLOCKED, TargetFailureKind.BLOCKED),
            (TranscriptFailureKind.AUTHORIZATION, TargetFailureKind.AUTHORIZATION),
            (TranscriptFailureKind.SERVICE, TargetFailureKind.SERVICE),
            (TranscriptFailureKind.RATE_LIMIT, TargetFailureKind.RATE_LIMIT),
        ):
            with self.subTest(failure=failure):
                # The last case has no fallback configured and retains the old target failure.
                fallback = None if failure is TranscriptFailureKind.RATE_LIMIT else Captions()
                primary = Captions(
                    unavailable=("AhriVideo", "AatroxVideo", "AniviaVideo"),
                    failure=CaptionProviderError(failure) if failure is not None else None,
                )
                summary = self.service(caption_provider=primary, fallback_caption_provider=fallback).start_new_run(self.path)
                self.assertIsNone(summary.caption_stop_reason)
                self.assertEqual(len(primary.calls), 3)
                if fallback is not None:
                    self.assertEqual(fallback.calls, [])
                for target in self.repository.list_targets(summary.run_id):
                    self.assertEqual(target.attempt_count, 1)
                    self.assertEqual(target.failure.kind if target.failure else None, expected)

    def test_fallback_credit_pause_restores_third_attempt_and_committed_sources(self):
        run_id = "credit-stop"
        self.repository.create_run(run_id, load_catalog(self.path), NOW)
        self.repository.activate_run(run_id, NOW)
        previous_failure = TargetFailure(RunStage.DISCOVERY, TargetFailureKind.TIMEOUT)
        for attempt in (1, 2):
            self.repository.begin_attempt(run_id, "Aatrox", NOW)
            self.repository.finish_attempt(run_id, "Aatrox", attempt, NOW,
                                           status=RunTargetStatus.FAILED, failure=previous_failure)
        self.repository.finish_invocation(run_id, NOW)

        primary_retry = NOW + timedelta(hours=2)
        fallback_retry = NOW + timedelta(hours=1)
        primary = FakeProvider({
            "AhriVideo": (track("AhriVideo"),),
            "AatroxVideo": CaptionProviderError(TranscriptFailureKind.RATE_LIMIT, retry_at_utc=primary_retry),
        })
        fallback = Captions(failure=CaptionProviderError(TranscriptFailureKind.QUOTA, retry_at_utc=fallback_retry))
        service = self.service(caption_provider=primary, fallback_caption_provider=fallback)
        log = self.root / "trace.jsonl"
        with capture(log, "acquisition"):
            summary = service.resume_run(run_id)
        aatrox_trace = [event for event in _events(log) if event.get("champion_id") == "Aatrox"]
        self.assertEqual([(event["provider"], event["error"]) for event in aatrox_trace
                          if event["stage"] == "caption_video"],
                         [("FakeProvider", "rate_limit"), ("Captions", "quota")])
        self.assertEqual([event["reason"] for event in aatrox_trace if event["stage"] == "caption_fallback"],
                         ["rate_limit"])
        self.assertEqual([(event["attempt"], event["outcome"], event["reason"]) for event in aatrox_trace
                          if event["stage"] == "acquisition_attempt"], [(3, "paused", "QUOTA")])
        self.assertEqual((summary.status, summary.integrated, summary.caption_stop_reason),
                         (RunStatus.RESUMABLE, 1, TargetFailureKind.QUOTA))
        ahri, aatrox, anivia = self.repository.list_targets(run_id)
        self.assertEqual(aatrox.attempt_count, 2)
        self.assertEqual((aatrox.status, aatrox.failure), (RunTargetStatus.FAILED, previous_failure))
        self.assertEqual((anivia.status, anivia.attempt_count), (RunTargetStatus.PENDING, 0))
        self.assertEqual([target.id for target, _ in service.discovery.calls], ["Ahri", "Aatrox"])
        self.assertEqual([request.target_id for request in service.selection_capability.quality_calls], ["Ahri"])
        self.assertEqual(self.sources.load_integrated_ids(), frozenset({"AhriVideo"}))

        current = NOW
        service = self.service(
            caption_provider=primary, fallback_caption_provider=fallback, clock=lambda: current,
            primary_caption_retry_at_utc=summary.primary_caption_retry_at_utc,
            fallback_caption_retry_at_utc=summary.fallback_caption_retry_at_utc,
            fallback_caption_stop_reason=summary.caption_stop_reason,
        )
        self.assertEqual(service.resume_run(run_id), summary)
        self.assertEqual(service.discovery.calls, [])
        current = primary_retry
        primary.tracks.update({"AatroxVideo": (track("AatroxVideo"),), "AniviaVideo": (track("AniviaVideo"),)})
        resumed = service.resume_run(run_id)
        self.assertEqual((resumed.run_id, resumed.status, resumed.integrated), (run_id, RunStatus.COMPLETED, 3))
        self.assertEqual(self.repository.list_targets(run_id)[0], ahri)
        self.assertEqual(self.repository.list_targets(run_id)[1].attempt_count, 3)
        self.assertEqual(fallback.calls, ["AatroxVideo"])

    def test_registration_recovery_emits_its_own_claimed_attempt(self):
        log = self.root / "trace.jsonl"
        service = self.service()
        register = type(self.sources).register_integrated

        def fail_first(catalog, video_id):
            if video_id == "AhriVideo":
                raise OSError("offline registration failure")
            return register(catalog, video_id)

        with (capture(log, "acquisition"),
              patch.object(type(self.sources), "register_integrated", fail_first)):
            run = service.start_new_run(self.path)
        with capture(log, "acquisition"):
            resumed = service.resume_run(run.run_id)
        self.assertEqual((resumed.integrated, len(service.discovery.calls)), (3, 3))
        events = [event for event in _events(log) if event.get("champion_id") == "Ahri"]
        self.assertEqual([(event["attempt"], event["outcome"], event.get("mode")) for event in events
                          if event["stage"] == "acquisition_attempt"],
                         [(1, "FAILED", None), (2, "INTEGRATED", "registration_only")])
        self.assertEqual([event["attempt"] for event in events if event["stage"] == "bronze"], [1, 2])
        self.assertEqual([event["attempt"] for event in events if event["stage"] == "bronze_publication"], [1])

    def test_retry_after_prevents_caption_retries_until_the_provider_is_available(self):
        current = NOW
        primary_retry = NOW + timedelta(hours=2)
        fallback_retry = NOW + timedelta(hours=1)
        primary = Captions(failure=CaptionProviderError(
            TranscriptFailureKind.RATE_LIMIT, retry_at_utc=primary_retry,
        ))
        fallback = Captions(failure=CaptionProviderError(
            TranscriptFailureKind.RATE_LIMIT, retry_at_utc=fallback_retry,
        ))
        service = self.service(caption_provider=primary, fallback_caption_provider=fallback, clock=lambda: current)
        first = service.start_new_run(self.path)
        self.assertEqual((first.status, first.caption_stop_reason), (RunStatus.RESUMABLE, TargetFailureKind.RATE_LIMIT))
        self.assertEqual((first.primary_caption_retry_at_utc, first.fallback_caption_retry_at_utc),
                         (primary_retry, fallback_retry))
        self.assertEqual([t.attempt_count for t in self.repository.list_targets(first.run_id)], [0, 0, 0])
        blocked = service.resume_run(first.run_id)
        self.assertEqual(blocked, first)
        self.assertEqual(len(service.discovery.calls), 1)
        self.assertEqual((primary.calls, fallback.calls), (["AhriVideo"], ["AhriVideo"]))
        # A caller in a fresh process can carry known deadlines without changing SQLite.
        service = self.service(
            caption_provider=primary, fallback_caption_provider=fallback, clock=lambda: current,
            primary_caption_retry_at_utc=first.primary_caption_retry_at_utc,
            fallback_caption_retry_at_utc=first.fallback_caption_retry_at_utc,
        )
        current = fallback_retry
        fallback.failure = None
        self.assertEqual(service.resume_run(first.run_id).integrated, 3)
        self.assertEqual(primary.calls, ["AhriVideo"])
        self.assertEqual(fallback.calls, ["AhriVideo", "AhriVideo", "AatroxVideo", "AniviaVideo"])
        # A later invocation is primary-first again once its deadline has passed.
        primary.failure = None
        current = primary_retry
        service.discovery.scripts["Ahri"] = [DiscoveryPage("Ahri", (
            CandidateVideo("Ahri", "OtherVideo", "Guide", "Fixture", None, None, 600),
        ), None, True)]
        self.assertEqual(service.start_new_run(self.path).integrated, 1)
        self.assertEqual(primary.calls, ["AhriVideo", "OtherVideo"])

    def test_primary_only_resume_honors_a_caller_supplied_cooldown(self):
        run_id = "primary-cooldown"
        self.repository.create_run(run_id, load_catalog(self.path), NOW)
        current = NOW
        deadline = NOW + timedelta(hours=1)
        service = self.service(clock=lambda: current, primary_caption_retry_at_utc=deadline)

        paused = service.resume_run(run_id)
        self.assertEqual((paused.status, paused.caption_stop_reason),
                         (RunStatus.RESUMABLE, TargetFailureKind.RATE_LIMIT))
        self.assertEqual(paused.primary_caption_retry_at_utc, deadline)
        self.assertEqual(service.discovery.calls, [])
        self.assertEqual(service.caption_provider.calls, [])
        self.assertEqual([t.attempt_count for t in self.repository.list_targets(run_id)], [0, 0, 0])

        current = deadline
        self.assertEqual(service.resume_run(run_id).integrated, 3)

    def test_completed_noop_resumes_preserve_original_finalization(self):
        current = NOW
        service = self.service(clock=lambda: current)
        original = service.start_new_run(self.path)
        finished = self.repository.get_run(original.run_id).finished_at_utc
        targets = self.repository.list_targets(original.run_id)
        self.assertEqual(finished, NOW)
        provider_calls = len(service.discovery.calls)

        for hours in (1, 2):
            current = NOW + timedelta(hours=hours)
            self.assertEqual(service.resume_run(original.run_id), original)
            self.assertEqual(self.repository.get_run(original.run_id).finished_at_utc, finished)
            self.assertEqual(self.repository.list_targets(original.run_id), targets)
        current = NOW + timedelta(hours=3)
        self.assertEqual(service.inspect_run(original.run_id), original)
        self.assertEqual(self.repository.get_run(original.run_id).finished_at_utc, finished)
        self.assertEqual(len(service.discovery.calls), provider_calls)

    def test_completed_with_failures_noop_resumes_preserve_original_finalization(self):
        discovery = Discovery({"Ahri": [DiscoveryError(DiscoveryFailureKind.TIMEOUT, "fixture timeout")] * 3})
        current = NOW
        service = self.service(discovery=discovery, clock=lambda: current)
        first = service.start_new_run(self.path)
        self.assertEqual(first.status, RunStatus.RESUMABLE)
        for hours in (1, 2):
            current = NOW + timedelta(hours=hours)
            final = service.resume_run(first.run_id)
        self.assertEqual(final.status, RunStatus.COMPLETED_WITH_FAILURES)
        finished = self.repository.get_run(first.run_id).finished_at_utc
        targets = self.repository.list_targets(first.run_id)
        self.assertEqual(finished, NOW + timedelta(hours=2))
        provider_calls = len(discovery.calls)

        for hours in (3, 4):
            current = NOW + timedelta(hours=hours)
            self.assertEqual(service.resume_run(first.run_id), final)
            self.assertEqual(self.repository.get_run(first.run_id).finished_at_utc, finished)
            self.assertEqual(self.repository.list_targets(first.run_id), targets)
        self.assertEqual(len(discovery.calls), provider_calls)

    def test_explicit_unknown_resume_never_creates_or_loads_a_catalog(self):
        service = self.service()
        with patch("league_knowledge_platform.acquisition_runs.load_catalog",
                   side_effect=AssertionError("Resume must not read catalogs")):
            with self.assertRaises(RunNotFoundError):
                service.resume_run("unknown")
        self.assertFalse(service.discovery.calls)
        with self.assertRaises(ValueError):
            service.resume_run("")

    def test_no_selection_domains_are_terminal_without_technical_failure(self):
        empty = DiscoveryPage("Ahri", (), None, True)
        service = self.service(discovery=Discovery({"Ahri": [empty]}),
                               caption_provider=Captions(unavailable=("AatroxVideo",)),
                               selection_capability=Selection(rejected=("AniviaVideo",)))
        summary = service.start_new_run(self.path)
        targets = self.repository.list_targets(summary.run_id)
        self.assertEqual((summary.status, summary.no_selection, summary.failed), (RunStatus.COMPLETED, 3, 0))
        self.assertEqual([t.no_selection_reason.value for t in targets],
                         ["NO_TRANSCRIPTS", "NO_TRANSCRIPTS", "ALL_REJECTED"])
        service.resume_run(summary.run_id)
        self.assertEqual(len(service.discovery.calls), 3)

    def test_failure_isolation_three_resumes_and_exhausted_skip(self):
        discovery = Discovery({"Ahri": [DiscoveryError(DiscoveryFailureKind.TIMEOUT, "secret-token")] * 3})
        service = self.service(discovery=discovery)
        first = service.start_new_run(self.path)
        self.assertEqual((first.status, first.failed, first.integrated, first.retryable_targets),
                         (RunStatus.RESUMABLE, 1, 2, 1))
        self.assertEqual([t.id for t, _ in discovery.calls], ["Ahri", "Aatrox", "Anivia"])
        second = service.resume_run(first.run_id)
        self.assertEqual((second.status, second.failed), (RunStatus.RESUMABLE, 1))
        third = service.resume_run(first.run_id)
        self.assertEqual((third.status, third.failed, third.integrated),
                         (RunStatus.COMPLETED_WITH_FAILURES, 1, 2))
        before = self.repository.list_targets(first.run_id)
        self.assertEqual([t.attempt_count for t in before], [3, 1, 1])
        self.assertEqual(before[0].failure.stage, RunStage.DISCOVERY)
        self.assertEqual(before[0].failure.kind, TargetFailureKind.TIMEOUT)
        self.assertEqual(service.resume_run(first.run_id), third)
        self.assertEqual(self.repository.list_targets(first.run_id), before)
        self.assertEqual(len(discovery.calls), 5)
        self.assertNotIn(b"secret-token", self.repository.path.read_bytes())

    def test_component_retries_count_once_and_do_not_restart_other_components(self):
        capability = Selection(fail_targets=("Ahri",))
        service = self.service(selection_capability=capability)
        summary = service.start_new_run(self.path)
        first = self.repository.list_targets(summary.run_id)[0]
        self.assertEqual(first.attempt_count, 1)
        self.assertEqual((first.failure.stage, first.failure.kind),
                         (RunStage.QUALITY, TargetFailureKind.TIMEOUT))
        self.assertEqual(sum(r.target_id == "Ahri" for r in capability.quality_calls), 3)
        self.assertEqual(sum(t.id == "Ahri" for t, _ in service.discovery.calls), 1)
        self.assertEqual(service.caption_provider.calls.count("AhriVideo"), 1)
        self.assertEqual(summary.integrated, 2)

    def test_transcript_and_unexpected_target_errors_are_sanitized_and_isolated(self):
        for captions, discovery, stage, kind in (
            (Captions(failure=CaptionProviderError(TranscriptFailureKind.NETWORK)), Discovery(),
             RunStage.TRANSCRIPTS, TargetFailureKind.NETWORK),
            (Captions(), Discovery({"Ahri": [RuntimeError("raw-request-secret")]}),
             RunStage.COLLECTION, TargetFailureKind.UNEXPECTED_COMPONENT_EXCEPTION),
        ):
            with self.subTest(stage=stage):
                service = self.service(caption_provider=captions, discovery=discovery)
                summary = service.start_new_run(self.path)
                first = self.repository.list_targets(summary.run_id)[0]
                self.assertEqual((first.failure.stage, first.failure.kind), (stage, kind))
                self.assertEqual(len(discovery.calls), 3)
                self.assertNotIn(b"raw-request-secret", self.repository.path.read_bytes())

    def test_catalog_state_failure_aborts_globally_and_is_recoverable(self):
        service = self.service(id_factory=lambda: "global-failure")
        with patch.object(self.sources, "load_integrated_ids", side_effect=SourceCatalogError("corrupt")):
            with self.assertRaises(RunStateError):
                service.start_new_run(self.path)
        self.assertFalse(service.discovery.calls)
        self.assertEqual(self.repository.list_targets("global-failure")[0].status, RunTargetStatus.RUNNING)
        inspected = service.inspect_run("global-failure")
        self.assertEqual((inspected.status, inspected.failed, inspected.pending), (RunStatus.RESUMABLE, 1, 2))
        self.assertEqual(service.resume_run("global-failure").status, RunStatus.COMPLETED)

    def test_result_storage_failure_never_becomes_target_failure_or_continues(self):
        service = self.service(id_factory=lambda: "storage-failure")
        with patch.object(self.repository, "finish_attempt", side_effect=RunStateError("cannot commit")):
            with self.assertRaises(RunStateError):
                service.start_new_run(self.path)
        self.assertEqual(len(service.discovery.calls), 1)
        targets = self.repository.list_targets("storage-failure")
        self.assertEqual([t.status for t in targets],
                         [RunTargetStatus.RUNNING, RunTargetStatus.PENDING, RunTargetStatus.PENDING])

    def test_resume_uses_original_membership_metadata_and_totals_after_catalog_replacement(self):
        failures = {t["id"]: [DiscoveryError(DiscoveryFailureKind.SERVICE, "fixture")] for t in CHAMPIONS}
        old = self.service(discovery=Discovery(failures)).start_new_run(self.path)
        original = self.repository.get_run(old.run_id).catalog
        changed = [dict(CHAMPIONS[0], name="New display name", key="999"), CHAMPIONS[1],
                   {"id": "Brand", "key": "63", "name": "Brand"}]
        write_catalog(self.path, changed, "16.21.1")
        service = self.service()
        with patch("league_knowledge_platform.acquisition_runs.load_catalog",
                   side_effect=AssertionError("Resume read the current catalog")):
            resumed = service.resume_run(old.run_id)
        self.assertEqual(resumed.total_targets, 3)
        self.assertEqual([target for target, _ in service.discovery.calls], list(original.targets))
        self.assertEqual(self.repository.get_run(old.run_id).catalog, original)
        newer = service.start_new_run(self.path)
        self.assertEqual([t.target.name for t in self.repository.list_targets(newer.run_id)],
                         [t["name"] for t in changed])
        self.assertEqual(self.repository.get_run(newer.run_id).catalog.roster_version, "16.21.1")
        self.assertEqual(self.repository.get_run(old.run_id).catalog, original)

    def test_resume_requires_no_catalog_file_and_handles_noncontiguous_terminal_targets(self):
        service = self.service()
        run_id = "mixed"
        from league_knowledge_platform import NoSelectionReason, SelectionMethod, load_catalog
        self.repository.create_run(run_id, load_catalog(self.path), NOW)
        self.repository.activate_run(run_id, NOW)
        self.repository.begin_attempt(run_id, "Ahri", NOW)
        self.repository.finish_attempt(run_id, "Ahri", 1, NOW, status=RunTargetStatus.SELECTED,
                                       selected_video_id="selected", selection_method=SelectionMethod.ONLY_PASSING_CANDIDATE)
        self.repository.finish_integration(run_id, "Ahri", 1, "selected", NOW)
        self.repository.begin_attempt(run_id, "Anivia", NOW)
        self.repository.finish_attempt(run_id, "Anivia", 1, NOW, status=RunTargetStatus.NO_SELECTION,
                                       no_selection_reason=NoSelectionReason.ALL_REJECTED)
        self.repository.finish_invocation(run_id, NOW)
        self.path.unlink()
        resumed = service.resume_run(run_id)
        self.assertEqual(resumed.status, RunStatus.COMPLETED)
        self.assertEqual([t.id for t, _ in service.discovery.calls], ["Aatrox"])

    def test_catalog_addition_and_removal_change_only_subsequent_new_run_totals(self):
        for changed in (
            (*CHAMPIONS, {"id": "Brand", "key": "63", "name": "Brand"}),
            CHAMPIONS[:2],
        ):
            with self.subTest(new_count=len(changed)):
                write_catalog(self.path)
                failures = {t["id"]: [DiscoveryError(DiscoveryFailureKind.TIMEOUT, "fixture")]
                            for t in CHAMPIONS}
                old = self.service(discovery=Discovery(failures)).start_new_run(self.path)
                write_catalog(self.path, changed, "16.21.1")
                service = self.service()
                resumed = service.resume_run(old.run_id)
                newer = service.start_new_run(self.path)
                self.assertEqual((resumed.total_targets, resumed.integrated + resumed.no_selection), (3, 3))
                self.assertEqual((newer.total_targets, newer.integrated + newer.no_selection), (len(changed), len(changed)))
                self.assertEqual([t.target.id for t in self.repository.list_targets(old.run_id)],
                                 [t["id"] for t in CHAMPIONS])

    def test_only_new_winners_are_registered_and_transcripts_stay_out_of_run_state(self):
        with closing(sqlite3.connect(self.sources.path)) as connection, connection:
            connection.execute("INSERT INTO integrated_sources VALUES (?,?)", ("AhriVideo", NOW.isoformat()))
        before = self.sources.path.read_bytes()
        service = self.service()
        with patch.object(self.sources, "register_integrated", wraps=self.sources.register_integrated) as registration:
            summary = service.start_new_run(self.path)
        self.assertEqual((summary.integrated, summary.no_selection), (2, 1))
        self.assertEqual([call.args[0] for call in registration.call_args_list], ["AatroxVideo", "AniviaVideo"])
        self.assertNotEqual(self.sources.path.read_bytes(), before)
        self.assertNotIn(b"Synthetic complete transcript", self.repository.path.read_bytes())
        self.assertEqual({p.name for p in self.root.iterdir()},
                         {"catalog.json", "runs.sqlite3", "runs.sqlite3.lock", "sources.sqlite3", "bronze"})

    def test_invalid_catalog_and_configuration_fail_before_run_creation(self):
        self.path.write_text("broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.service().start_new_run(self.path)
        with closing(sqlite3.connect(self.repository.path)) as connection, connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM acquisition_runs").fetchone()[0], 0)
        with self.assertRaises(RunConfigurationError):
            self.service(caption_provider=object())
        with self.assertRaises(RunConfigurationError):
            self.service(catalog_reader=SQLiteSourceCatalog(self.repository.path))
        with self.repository.execution_guard():
            with self.assertRaises(RunBusyError):
                self.service().resume_run("any")


if __name__ == "__main__":
    unittest.main()
