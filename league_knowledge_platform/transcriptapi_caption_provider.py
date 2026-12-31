"""Read existing public English captions through the documented TranscriptAPI v2 API."""

from datetime import datetime, timezone
from decimal import Decimal, DecimalException
import json
import os
import re

from . import _corpus_trace as trace
from .models import _require_video_id
from .transcript_models import (
    CaptionKind, CaptionSegment, CaptionTrack, ProviderTranscript, TranscriptUnavailableReason,
)
from .transcripts import (
    CaptionProviderError, CaptionUnavailable, TranscriptFailureKind, _locale, _retry_after_at,
)
from .youtube_caption_provider import DEFAULT_TRANSCRIPT_CONFIG

_BASE_URL = "https://transcriptapi.com/api/v2/youtube"
_PROVIDER = "transcriptapi"
_VERSION = "v2"
_LANGUAGE_CODE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")


class TranscriptAPICaptionProvider:
    """Optional alternate caption route using the existing transcript contract."""

    def __init__(self, api_key: str, *, http_adapter=None):
        if not isinstance(api_key, str) or re.fullmatch(r"[!-~]+", api_key) is None:
            raise CaptionProviderError(TranscriptFailureKind.CONFIGURATION)
        try:
            import requests
        except ImportError:
            raise CaptionProviderError(TranscriptFailureKind.CONFIGURATION) from None

        self._requests = requests
        self._session = requests.Session()
        self._session.trust_env = False
        self._session.headers["Authorization"] = f"Bearer {api_key}"
        self._session.headers["Accept"] = "application/json"
        if http_adapter is not None:
            self._session.mount("https://", http_adapter)
        self._closed = False

    @classmethod
    def from_environment(cls):
        """Return the optional provider, or None when no fallback key is configured."""
        key = os.environ.get("TRANSCRIPTAPI_API_KEY")
        return cls(key) if key else None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._session.close()
        self._session.headers.pop("Authorization", None)
        self._closed = True

    def list_tracks(self, video_id: str) -> tuple[CaptionTrack, ...]:
        _require_video_id(video_id)
        payload = self._get("info", video_id)
        languages = payload.get("available_languages")
        if not isinstance(languages, list):
            raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE)
        tracks = {}
        for entry in languages:
            if not isinstance(entry, dict):
                raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE)
            code, kind = entry.get("code"), entry.get("kind")
            if not isinstance(code, str) or kind not in ("manual", "auto"):
                raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE)
            code = _locale(code)
            language = code.removeprefix("asr-")
            if (_LANGUAGE_CODE.fullmatch(language) is None or language == "asr"
                    or code.startswith("asr-") and kind != "auto"):
                raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE)

            # The endpoint ignores regions. Advertised aliases resolve to one
            # addressable track per base language and kind, with no regional claim.
            language = language.split("-", 1)[0]
            is_auto = kind == "auto"
            request_code = f"asr-{language}" if is_auto else language
            tracks[request_code] = CaptionTrack(
                video_id, language, CaptionKind.AUTO_GENERATED if is_auto else CaptionKind.MANUAL,
                request_code, _PROVIDER, _VERSION,
            )
        return tuple(tracks.values())

    def fetch_track(self, track: CaptionTrack) -> ProviderTranscript:
        if (not isinstance(track, CaptionTrack) or track.provider_name != _PROVIDER
                or track.provider_version != _VERSION or track.language_code != "en"):
            raise CaptionProviderError(TranscriptFailureKind.CONTRACT)
        code = "asr-en" if track.kind is CaptionKind.AUTO_GENERATED else "en"
        if track.provider_key != code or track.source_track_id is not None:
            raise CaptionProviderError(TranscriptFailureKind.CONTRACT)
        payload = self._get("transcript", track.video_id, format="json", include_timestamp="true",
                            language=code, language_fallback="false")
        if payload.get("language") != code:
            raise CaptionProviderError(TranscriptFailureKind.CONTRACT)
        rows = payload.get("transcript")
        if not isinstance(rows, list):
            raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE)

        segments = []
        for index, row in enumerate(rows):
            try:
                start, duration = row["start"], row["duration"]
                if type(start) not in (int, Decimal) or type(duration) not in (int, Decimal):
                    raise ValueError
                segments.append(CaptionSegment(index, row["text"], Decimal(start), Decimal(duration)))
            except (KeyError, TypeError, ValueError):
                raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE) from None
        return ProviderTranscript(track, tuple(segments))

    def _get(self, operation: str, video_id: str, **params) -> dict:
        if self._closed:
            raise CaptionProviderError(TranscriptFailureKind.CONFIGURATION)
        with trace.step("caption_request", provider="transcriptapi", operation=operation) as timing:
            try:
                with self._session.get(
                    f"{_BASE_URL}/{operation}", params={"video_url": video_id, **params},
                    timeout=(DEFAULT_TRANSCRIPT_CONFIG.connect_timeout_seconds,
                             DEFAULT_TRANSCRIPT_CONFIG.read_timeout_seconds),
                    allow_redirects=False, stream=True,
                ) as response:
                    timing["http_status"] = response.status_code
                    return self._read_response(response, video_id)
            except self._requests.exceptions.Timeout:
                raise CaptionProviderError(TranscriptFailureKind.TIMEOUT) from None
            except (self._requests.exceptions.ChunkedEncodingError,
                    self._requests.exceptions.ContentDecodingError):
                raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE) from None
            except self._requests.exceptions.RequestException:
                raise CaptionProviderError(TranscriptFailureKind.NETWORK) from None

    def _read_response(self, response, video_id: str) -> dict:
        status = response.status_code
        if status == 429:
            raise CaptionProviderError(
                TranscriptFailureKind.RATE_LIMIT,
                retry_at_utc=_retry_after_at(response.headers.get("Retry-After")),
            )
        if status == 402:
            # The status is authoritative even when optional reset details cannot be read.
            try:
                retry_at = _quota_reset(response)
            except self._requests.exceptions.RequestException:
                retry_at = None
            raise CaptionProviderError(TranscriptFailureKind.QUOTA, retry_at_utc=retry_at)
        if status == 404:
            code = _response_object(response).get("code")
            if code in ("no_captions", "live_not_started"):
                raise CaptionUnavailable(TranscriptUnavailableReason.NO_CAPTIONS)
            if code == "no_transcript_for_requested_languages":
                raise CaptionUnavailable(TranscriptUnavailableReason.NO_ENGLISH)
            if code in ("age_restricted", "video_unavailable"):
                raise CaptionProviderError(TranscriptFailureKind.AUTHORIZATION)
        if status != 200:
            kind = {
                206: TranscriptFailureKind.MALFORMED_RESPONSE,
                400: TranscriptFailureKind.CONTRACT,
                401: TranscriptFailureKind.AUTHENTICATION,
                403: TranscriptFailureKind.AUTHORIZATION,
                408: TranscriptFailureKind.TIMEOUT,
                422: TranscriptFailureKind.CONTRACT,
            }.get(status, TranscriptFailureKind.SERVICE)
            raise CaptionProviderError(kind)

        payload = _response_object(response)
        if payload.get("video_id") != video_id:
            raise CaptionProviderError(TranscriptFailureKind.CONTRACT)
        return payload


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys")
        result[key] = value
    return result


def _response_object(response) -> dict:
    try:
        payload = json.loads(
            response.content.decode("utf-8-sig"), parse_float=Decimal, object_pairs_hook=_unique_object,
        )
    except (ValueError, DecimalException, RecursionError):
        raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE) from None
    if not isinstance(payload, dict):
        raise CaptionProviderError(TranscriptFailureKind.MALFORMED_RESPONSE)
    return payload


def _quota_reset(response) -> datetime | None:
    try:
        detail = _response_object(response).get("detail")
        if isinstance(detail, dict) and detail.get("reason") == "free_info_daily_limit":
            reset = detail.get("resets_at")
            if isinstance(reset, str):
                parsed = datetime.fromisoformat(reset.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    return parsed.astimezone(timezone.utc)
    except (CaptionProviderError, ValueError, OverflowError):
        pass
    return None
