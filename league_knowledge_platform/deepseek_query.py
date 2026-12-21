"""DeepSeek JSON action adapter for the stateless query path."""

from . import _deepseek_json as transport, defaults
from .deepseek_integration import DeepSeekIntegrationConfig, _IntegrationJSONAdapter
from .gold_integration_models import IntegrationOperationalError
from .query import QueryError


# https://api-docs.deepseek.com/quick_start/pricing/
_CONTEXT_WINDOWS = {
    "deepseek-flash": 1_048_576,
    "deepseek-v4-pro": 1_048_576,
    "deepseek-v4-flash": 1_048_576,
    "deepseek-v4-flash-vision-exp": 1_048_576,
}


class DeepSeekQueryProvider(_IntegrationJSONAdapter):
    """Use the existing session/key lifecycle and bounded JSON transport."""

    def __init__(self, *, model="deepseek-flash", api_key=None, http_adapter=None):
        super().__init__(config=DeepSeekIntegrationConfig(model=model), api_key=api_key, http_adapter=http_adapter)

    @property
    def model(self):
        return self.config.model

    @property
    def context_window_tokens(self):
        return _CONTEXT_WINDOWS.get(self.model)

    def complete(self, messages, *, max_tokens, timeout, response_bytes, check_deadline, on_metadata):
        try:
            self._ensure_client()
        except IntegrationOperationalError:
            raise QueryError("PROVIDER_CONFIGURATION") from None
        check_deadline()
        body = {"model": self.model, "messages": messages, "temperature": 0,
                "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
                "max_tokens": max_tokens, "stream": False}

        def error(code, retryable=False):
            return QueryError(code)

        def read(response):
            return transport.read_bounded(response, response_bytes, error, check_deadline=check_deadline)

        try:
            action, _ = transport.complete_json(
                self._session, defaults.SELECTION_API_BASE + "/chat/completions", body, self._api_key,
                (min(timeout, self.config.connect_timeout_seconds), min(timeout, self.config.read_timeout_seconds)),
                read=read, on_http_failure=lambda status, content: transport.http_failure(
                    status, content, error, detailed_errors=True),
                error=error, length_kind="OUTPUT_TRUNCATED", detailed_errors=True, on_metadata=on_metadata,
            )
            return action
        except QueryError:
            raise
        except self._requests.exceptions.Timeout:
            raise QueryError("TIMEOUT") from None
        except self._requests.exceptions.RequestException:
            raise QueryError("NETWORK") from None
        except (ValueError, TypeError, KeyError, AttributeError, UnicodeError, RecursionError):
            raise QueryError("INVALID_RESPONSE_ENVELOPE") from None
