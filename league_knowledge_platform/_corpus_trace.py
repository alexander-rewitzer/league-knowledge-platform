"""Optional local corpus telemetry. Canonical progress never depends on the sink."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from enum import Enum
import json
import sys
from time import perf_counter

_active = ContextVar("corpus_trace", default=None)
_fields = ContextVar("corpus_trace_fields", default=None)


def _utc():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def capture(path, worker):
    """Enable append-only telemetry for this worker invocation."""
    warned = False

    def write(event):
        nonlocal warned
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                # Leading separator keeps a previous interrupted append isolated.
                file.write("\n" + json.dumps({"worker": worker, **event}, separators=(",", ":")) + "\n")
        except OSError:
            if not warned:
                warned = True
                print("Corpus trace could not be written", file=sys.stderr)

    token = _active.set(write)
    try:
        yield
    finally:
        _active.reset(token)


@contextmanager
def scope(**fields):
    token = _fields.set({**(_fields.get() or {}), **fields})
    try:
        yield
    finally:
        _fields.reset(token)


@contextmanager
def step(stage, **fields):
    """Emit one completed operation with allowlisted fields supplied by its caller."""
    event = {"stage": stage, "outcome": "ok", **fields}
    sink = _active.get()
    if sink is None:
        yield event
        return
    context = _fields.get() or {}
    event["started_at"] = _utc()
    started = perf_counter()
    try:
        with scope(parent_stage=stage):
            yield event
    except BaseException as error:
        event["outcome"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        kind = getattr(error, "kind", None)
        event["error"] = kind.value if isinstance(kind, Enum) else type(error).__name__
        raise
    finally:
        event["seconds"] = round(perf_counter() - started, 6)
        event["finished_at"] = _utc()
        sink({**context, **event})


def enabled():
    return _active.get() is not None


def model_usage(event, model, usage):
    """Record only safe provider usage scalars, including usage on rejected output."""
    if isinstance(model, str) and len(model) <= 80 and all(c.isascii() and (c.isalnum() or c in "-_./") for c in model):
        event["model"] = model
    if isinstance(usage, dict):
        for name, key in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                          ("cached_input_tokens", "prompt_cache_hit_tokens")):
            value = usage.get(key)
            if type(value) is int and value >= 0:
                event[name] = value
