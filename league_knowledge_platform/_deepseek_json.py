"""Private bounded JSON transport shared by independent semantic adapters; no retries."""

import json

from . import _corpus_trace as trace


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys")
        result[key] = value
    return result


def invalid_constant(_):
    raise ValueError("Non-finite JSON constant")


def strict_json(content):
    try:
        return json.loads(content, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    except RecursionError:
        raise ValueError("JSON nesting exceeds the parser's supported depth") from None


def read_bounded(response, limit, error, *, check_deadline=None):
    content = bytearray()
    if check_deadline is not None:
        check_deadline()
    for chunk in response.iter_content(chunk_size=4096):
        if check_deadline is not None:
            check_deadline()
        if len(content) + len(chunk) > limit:
            raise error("INVALID_OUTPUT", True)
        content.extend(chunk)
    if check_deadline is not None:
        check_deadline()
    return bytes(content)


def http_failure(status, content, error, *, detailed_errors=False):
    if status in (408, 429, 500, 502, 503, 504):
        kind = "TIMEOUT" if status == 408 else "RATE_LIMIT" if status == 429 else "SERVICE"
        raise error(kind, True)
    if status in (400, 413, 422):
        code = None
        try:
            document = strict_json(content.decode("utf-8"))
            code = document.get("error", {}).get("code")
        except (ValueError, AttributeError, UnicodeError):
            pass
        if code in ("context_length_exceeded", "context_limit_exceeded"):
            kind = "CONTEXT_LIMIT"
        elif detailed_errors and status == 413:
            kind = "REQUEST_SIZE_LIMIT"
        else:
            kind = "INVALID_REQUEST"
    else:
        kind = {401: "AUTHENTICATION", 402: "BALANCE", 403: "AUTHORIZATION"}.get(status, "PROVIDER_CONTRACT")
    raise error(kind, False)


def complete_json(session, url, body, api_key, timeout, *, read, on_http_failure,
                  error, length_kind="INVALID_OUTPUT", detailed_errors=False, on_metadata=None):
    if not trace.enabled():
        return _complete_json(session, url, body, api_key, timeout, read=read,
                              on_http_failure=on_http_failure, error=error, length_kind=length_kind,
                              detailed_errors=detailed_errors, on_metadata=on_metadata)
    with trace.step("llm_request", provider="deepseek") as timing:
        trace.model_usage(timing, body.get("model"), None)
        def collect_metadata(model, usage):
            trace.model_usage(timing, model, usage)
            if on_metadata is not None:
                on_metadata(model, usage)

        return _complete_json(session, url, body, api_key, timeout, read=read,
                              on_http_failure=on_http_failure, error=error, length_kind=length_kind,
                              detailed_errors=detailed_errors, on_metadata=collect_metadata)


def _complete_json(session, url, body, api_key, timeout, *, read, on_http_failure,
                   error, length_kind, detailed_errors, on_metadata):
    # Callers retain session/key lifecycle, payload projection and exception mapping.
    with session.post(url, json=body, headers={"Authorization": "Bearer " + api_key},
                      timeout=timeout, allow_redirects=False, stream=True) as response:
        content = read(response)
        if response.status_code != 200:
            on_http_failure(response.status_code, content)
    def decode(text, malformed_kind):
        try:
            return strict_json(text)
        except ValueError:
            if detailed_errors:
                raise error(malformed_kind, False) from None
            raise

    def incomplete():
        raise error("INCOMPLETE_RESPONSE" if detailed_errors else "INVALID_OUTPUT", True)

    try:
        document = decode(content.decode("utf-8"), "MALFORMED_RESPONSE_JSON")
    except UnicodeError:
        if detailed_errors:
            raise error("MALFORMED_RESPONSE_JSON", False) from None
        raise
    if on_metadata is not None and type(document) is dict:
        on_metadata(document.get("model"), document.get("usage"))
    if detailed_errors and (type(document) is not dict or type(document.get("choices")) is not list):
        raise error("INVALID_RESPONSE_ENVELOPE", False)
    choices = document["choices"]
    if not isinstance(choices, list) or len(choices) != 1:
        if detailed_errors:
            incomplete()
        raise ValueError("Expected one completed response")
    choice = choices[0]
    if detailed_errors and type(choice) is not dict:
        raise error("INVALID_RESPONSE_ENVELOPE", False)
    if detailed_errors and choice.get("finish_reason") is None:
        incomplete()
    finish = choice["finish_reason"]
    if finish in ("aborted", "insufficient_system_resource"):
        raise error("SERVICE", True)
    if finish == "content_filter":
        raise error("PROVIDER_CONTRACT", False)
    if finish != "stop":
        raise error(length_kind if finish == "length" else
                    "INCOMPLETE_RESPONSE" if detailed_errors else "INVALID_OUTPUT", True)
    if detailed_errors and type(choice.get("message")) is not dict:
        incomplete()
    message = choice["message"]
    if message["role"] != "assistant" or message.get("tool_calls") or message.get("reasoning_content"):
        raise error("PROVIDER_CONTRACT", False)
    if not isinstance(message.get("content") if detailed_errors else message["content"], str) or not message["content"].strip():
        incomplete()
    return decode(message["content"], "MALFORMED_JSON"), document.get("model")
