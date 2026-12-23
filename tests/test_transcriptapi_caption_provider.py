"""The TranscriptAPI adapter uses only scripted HTTP in these tests."""

from datetime import datetime, timezone
from decimal import Decimal
import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from caption_http_fixtures import SyntheticHTTPAdapter, VIDEO, requests
from test_transcripts import shortlist

from league_knowledge_platform import (
    CaptionKind, CaptionProviderError, TranscriptAcquisitionError, TranscriptAPICaptionProvider,
    TranscriptFailureKind, TranscriptUnavailableReason, acquire_transcripts,
)

KEY = "synthetic-caption-secret"
URL = "https://transcriptapi.com/api/v2/youtube/"
MANUAL = {"code": "en-GB", "kind": "manual"}
AUTO = {"code": "asr-en", "kind": "auto"}
TRANSCRIPT = (
    '{"video_id":"fixture0001","language":"en","transcript":['
    '{"text":"  First caption. ","start":0.123456789123456789,"duration":1.250},'
    '{"text":"Second caption.","start":1.2,"duration":2}]}'
)


class CaptionHTTPFixture(SyntheticHTTPAdapter):
    def __init__(self, script, headers=None):
        super().__init__(script)
        self.headers = headers or {}
        self.prepared_requests = []

    def send(self, request, **kwargs):
        self.prepared_requests.append(request)
        response = super().send(request, **kwargs)
        response._content_consumed = True
        response.headers.update(self.headers)
        return response


def info(*languages):
    return "GET", URL + "info?", {"video_id": VIDEO, "available_languages": list(languages)}, 200


def transcript(body=TRANSCRIPT, status=200):
    return "GET", URL + "transcript?", body, status


@unittest.skipIf(requests is None, "Install requirements-transcripts.txt for HTTP adapter tests")
class TranscriptAPICaptionProviderTests(unittest.TestCase):
    def test_explicit_manual_first_with_exact_timing_and_bearer_authentication(self):
        adapter = CaptionHTTPFixture([info(AUTO, MANUAL, {"code": "en-US", "kind": "manual"}), transcript()])
        with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
            result = acquire_transcripts(shortlist(VIDEO), provider=provider)
        selected = result.transcripts[0]
        self.assertEqual(selected.track.kind, CaptionKind.MANUAL)
        self.assertEqual(selected.track.language_code, "en")
        self.assertEqual((selected.track.video_id, selected.track.provider_name, selected.track.provider_version),
                         (VIDEO, "transcriptapi", "v2"))
        self.assertIsNone(selected.track.source_track_id)
        self.assertEqual([s.source_index for s in selected.segments], [0, 1])
        self.assertEqual(selected.segments[0].source_text, "  First caption. ")
        self.assertEqual(selected.segments[0].start_seconds, Decimal("0.123456789123456789"))
        self.assertEqual(selected.segments[0].duration_seconds, Decimal("1.250"))
        request_info, request_transcript = adapter.prepared_requests
        self.assertEqual(parse_qs(urlsplit(request_info.url).query), {"video_url": [VIDEO]})
        self.assertEqual(parse_qs(urlsplit(request_transcript.url).query), {
            "video_url": [VIDEO], "format": ["json"], "include_timestamp": ["true"],
            "language": ["en"], "language_fallback": ["false"],
        })
        for request in adapter.prepared_requests:
            self.assertEqual(request.headers["Authorization"], f"Bearer {KEY}")
            self.assertNotIn(KEY, request.url)
        self.assertTrue(adapter.closed)

    def test_manual_track_disappearance_uses_explicit_auto_english(self):
        no_track = {"code": "no_transcript_for_requested_languages"}
        script = [info({"code": "fr", "kind": "manual"}, MANUAL, {"code": "en", "kind": "auto"}),
                  transcript(no_track, 404),
                  transcript(TRANSCRIPT.replace('"language":"en"', '"language":"asr-en"'))]
        adapter = CaptionHTTPFixture(script)
        with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
            result = acquire_transcripts(shortlist(VIDEO), provider=provider)
        self.assertEqual(result.transcripts[0].track.kind, CaptionKind.AUTO_GENERATED)
        self.assertEqual(parse_qs(urlsplit(adapter.prepared_requests[2].url).query)["language"], ["asr-en"])

    def test_confirmed_absence_and_non_english_never_make_transcript_requests(self):
        for step, expected in (
            (info({"code": "de", "kind": "manual"}), TranscriptUnavailableReason.NO_ENGLISH),
            (info(), TranscriptUnavailableReason.NO_CAPTIONS),
            (("GET", URL + "info?", {"code": "no_captions"}, 404), TranscriptUnavailableReason.NO_CAPTIONS),
        ):
            with self.subTest(expected=expected):
                adapter = CaptionHTTPFixture([step])
                with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
                    result = acquire_transcripts(shortlist(VIDEO), provider=provider)
                self.assertEqual(result.outcomes[0].unavailable_reason, expected)
                self.assertEqual(len(adapter.calls), 1)

    def test_a_scheduled_video_without_captions_does_not_block_the_next_candidate(self):
        next_video = "fixture0002"
        adapter = CaptionHTTPFixture([
            info(MANUAL),
            transcript({"code": "live_not_started"}, 404),
            ("GET", URL + "info?", {"video_id": next_video, "available_languages": [MANUAL]}, 200),
            transcript(TRANSCRIPT.replace(VIDEO, next_video)),
        ])
        with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
            result = acquire_transcripts(shortlist(VIDEO, next_video), provider=provider)
        self.assertEqual(result.outcomes[0].unavailable_reason, TranscriptUnavailableReason.NO_CAPTIONS)
        self.assertEqual([item.track.video_id for item in result.transcripts], [next_video])
        self.assertEqual([item.shortlist_position for item in result.transcripts], [1])
        self.assertFalse(adapter.script)

    def test_malformed_and_mismatched_response_is_technical_without_another_request(self):
        for body, expected in (
            ("invalid JSON", TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.encode().replace(b"First", b"\xffirst"), TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace(VIDEO, "wrongvideo1"), TranscriptFailureKind.CONTRACT),
            (TRANSCRIPT.replace('"video_id":', '"video_id":"wrongvideo1","video_id":'),
             TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace('"language":"en"', '"language":"asr-en"'), TranscriptFailureKind.CONTRACT),
            (TRANSCRIPT.replace('"language":"en"', '"language":"es"'), TranscriptFailureKind.CONTRACT),
            (TRANSCRIPT.replace(',"duration":2', ''), TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace('"start":1.2', '"start":98,"start":1.2'), TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace('"duration":2', '"duration":-2'), TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace('"duration":2', '"duration":true'), TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace('"duration":2', '"duration":"2"'), TranscriptFailureKind.MALFORMED_RESPONSE),
            (TRANSCRIPT.replace('"duration":2', '"duration":1e999999999999999999999'), TranscriptFailureKind.MALFORMED_RESPONSE),
        ):
            with self.subTest(expected=expected, body=body):
                adapter = CaptionHTTPFixture([info(MANUAL, AUTO), transcript(body)])
                with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
                    with self.assertRaises(TranscriptAcquisitionError) as error:
                        acquire_transcripts(shortlist(VIDEO), provider=provider)
                self.assertEqual(error.exception.kind, expected)
                self.assertEqual(error.exception.phase, "fetch")
                self.assertEqual(len(adapter.calls), 2)

    def test_http_errors_are_typed_and_do_not_disclose_provider_payload_or_redirect(self):
        for status, error_code, expected in (
            (206, None, TranscriptFailureKind.MALFORMED_RESPONSE),
            (302, None, TranscriptFailureKind.SERVICE),
            (401, None, TranscriptFailureKind.AUTHENTICATION),
            (402, None, TranscriptFailureKind.QUOTA),
            (403, None, TranscriptFailureKind.AUTHORIZATION),
            (404, "age_restricted", TranscriptFailureKind.AUTHORIZATION),
            (404, "video_unavailable", TranscriptFailureKind.AUTHORIZATION),
            (404, "unrecognized", TranscriptFailureKind.SERVICE),
            (408, None, TranscriptFailureKind.TIMEOUT),
            (429, None, TranscriptFailureKind.RATE_LIMIT),
            (500, None, TranscriptFailureKind.SERVICE),
        ):
            with self.subTest(status=status, error_code=error_code):
                adapter = CaptionHTTPFixture([
                    ("GET", URL + "info?", {"detail": KEY, "code": error_code}, status),
                ], headers={"Location": "https://example.invalid/", "Retry-After": "Wed, 21 Oct 2037 07:28:00 GMT"})
                with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
                    with self.assertRaises(CaptionProviderError) as error:
                        provider.list_tracks(VIDEO)
                self.assertEqual(error.exception.kind, expected)
                self.assertNotIn(KEY, repr(error.exception))
                self.assertEqual(len(adapter.calls), 1)
                self.assertEqual(error.exception.retry_at_utc,
                                 datetime(2037, 10, 21, 7, 28, tzinfo=timezone.utc) if status == 429 else None)

    def test_info_credit_cap_carries_reset_time_without_raw_error_details(self):
        adapter = CaptionHTTPFixture([
            ("GET", URL + "info?", {"detail": {
                "message": KEY, "reason": "free_info_daily_limit", "resets_at": "2027-01-03T00:00:00Z",
            }}, 402),
        ])
        with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
            with self.assertRaises(TranscriptAcquisitionError) as error:
                acquire_transcripts(shortlist(VIDEO), provider=provider)
        self.assertEqual(error.exception.kind, TranscriptFailureKind.QUOTA)
        self.assertEqual(error.exception.retry_at_utc, datetime(2027, 1, 3, tzinfo=timezone.utc))
        self.assertNotIn(KEY, repr(error.exception))

    def test_quota_and_rate_limit_status_survive_a_broken_response_body(self):
        from urllib3.exceptions import ProtocolError

        class BrokenBody:
            reads = 0
            closed = False

            def stream(self, *args, **kwargs):
                self.reads += 1
                raise ProtocolError(KEY)

            def close(self):
                self.closed = True

        for status, expected, reads in (
            (402, TranscriptFailureKind.QUOTA, 1), (429, TranscriptFailureKind.RATE_LIMIT, 0),
        ):
            with self.subTest(status=status):
                raw = BrokenBody()

                class BrokenBodyAdapter(CaptionHTTPFixture):
                    def send(self, request, **kwargs):
                        response = super().send(request, **kwargs)
                        response._content = False
                        response._content_consumed = False
                        response.raw = raw
                        return response

                adapter = BrokenBodyAdapter([("GET", URL + "info?", b"", status)],
                                            headers={"Retry-After": "Wed, 21 Oct 2037 07:28:00 GMT"})
                with TranscriptAPICaptionProvider(KEY, http_adapter=adapter) as provider:
                    with self.assertRaises(TranscriptAcquisitionError) as error:
                        acquire_transcripts(shortlist(VIDEO), provider=provider)
                self.assertEqual(error.exception.kind, expected)
                self.assertEqual(error.exception.retry_at_utc,
                                 datetime(2037, 10, 21, 7, 28, tzinfo=timezone.utc) if status == 429 else None)
                self.assertNotIn(KEY, repr(error.exception))
                self.assertEqual(raw.reads, reads)
                self.assertTrue(raw.closed)
                self.assertEqual(len(adapter.calls), 1)

    def test_environment_configuration_is_optional_and_validated(self):
        with patch.dict(os.environ, {"TRANSCRIPTAPI_API_KEY": ""}):
            self.assertIsNone(TranscriptAPICaptionProvider.from_environment())
        with patch.dict(os.environ, {"TRANSCRIPTAPI_API_KEY": "invalid\nkey"}):
            with self.assertRaises(CaptionProviderError) as error:
                TranscriptAPICaptionProvider.from_environment()
        self.assertEqual(error.exception.kind, TranscriptFailureKind.CONFIGURATION)
        self.assertNotIn("invalid", repr(error.exception))
