"""Report local corpus timings and provider usage for one acquisition run."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
import json
from math import ceil
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from league_knowledge_platform import defaults


TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens")
REQUEST_STAGES = ("llm_request", "youtube_search", "youtube_video_details", "caption_request")


def _events(path):
    if not path.exists():
        return
    with path.open(encoding="utf-8") as file:
        for line in file:
            # A concurrent reader or interrupted writer may leave an incomplete line.
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and {"stage", "started_at", "finished_at", "seconds"} <= event.keys():
                yield event


def _elapsed(start, finish):
    if not start or not finish:
        return None
    elapsed = (datetime.fromisoformat(finish) - datetime.fromisoformat(start)).total_seconds()
    return round(elapsed, 6) if elapsed >= 0 else None


def _index_batch_work(batch):
    # A failed sync reached the selected Gold snapshot without confirming a write.
    # An unchanged check only proves coverage as of its observation.
    return batch["stage"] == "index_sync" and (
        batch["outcome"] != "ok"
        or batch.get("rebuilt", False)
        or batch.get("changed_documents", 0) > 0
        or batch.get("removed_documents", 0) > 0
    )


def _distribution(values):
    ordered = sorted(values)
    return {"count": len(ordered), "total_seconds": round(sum(ordered), 6),
            "p50_seconds": ordered[ceil(len(ordered) * .5) - 1],
            "p95_seconds": ordered[ceil(len(ordered) * .95) - 1]}


def _stats(events):
    phases = defaultdict(list)
    requests = Counter()
    outcomes = defaultdict(Counter)
    models = defaultdict(list)
    for event in events:
        stage = event["stage"]
        phases[stage].append(event["seconds"])
        outcomes[stage][event.get("outcome", "unknown")] += 1
        if stage in REQUEST_STAGES:
            requests[f"{event.get('provider', 'unknown')}/{stage}"] += 1
        if stage == "llm_request":
            models[event.get("parent_stage", "unknown"), event.get("model", "unknown")].append(event)
    usage = []
    for (phase, model), calls in sorted(models.items()):
        totals = {"phase": phase, "model": model, "calls": len(calls)}
        for field in TOKEN_FIELDS:
            known = [call[field] for call in calls if field in call]
            totals[field] = sum(known) if known else None
            totals[field + "_reported_calls"] = len(known)
        usage.append(totals)
    tokens = {}
    for field in TOKEN_FIELDS:
        known = [row[field] for row in usage if row[field] is not None]
        tokens[field] = sum(known) if known else None
        tokens[field + "_reported_calls"] = sum(row[field + "_reported_calls"] for row in usage)
    tokens["calls"] = sum(row["calls"] for row in usage)
    return {
        "phases": {name: _distribution(values) for name, values in sorted(phases.items())},
        "outcomes_by_phase": dict(outcomes),
        "provider_operations": dict(requests),
        "llm_usage": usage,
        "llm_totals": tokens,
    }


def _rows(root, run_id, champion):
    db = (root / defaults.ACQUISITION_RUN_PATH.name).resolve()
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        run = conn.execute("SELECT run_id,status,started_at_utc,updated_at_utc,finished_at_utc "
                           "FROM acquisition_runs WHERE run_id=?", (run_id,)).fetchone()
        targets = conn.execute(
            "SELECT champion_id,status,attempt_count,selected_video_id,failure_stage,failure_kind,"
            "first_started_at_utc,updated_at_utc,finished_at_utc FROM acquisition_run_targets WHERE run_id=? "
            "AND (? IS NULL OR champion_id=?) ORDER BY ordinal", (run_id, champion, champion),
        ).fetchall()
    if run is None:
        raise ValueError(f"Unknown acquisition run: {run_id}")
    if champion is not None and not targets:
        raise ValueError(f"Unknown Champion in this run: {champion}")
    return dict(run), [dict(row) for row in targets]


def report(root, run_id, champion=None):
    run, targets = _rows(root, run_id, champion)
    trace = root / defaults.CORPUS_TRACE_ROOT.name
    by_champion = defaultdict(list)
    invocations = []
    batches = defaultdict(list)
    observed_videos = {}
    startups = {}
    for filename in ("acquisition.jsonl", "preparation.jsonl"):
        for event in _events(trace / filename):
            if event["stage"] in ("index_sync", "index_ready"):
                for integration, video in event.get("integrations", ()):
                    batches[integration].append(event)
                    if event["outcome"] == "ok":
                        observed_videos.setdefault(video, event)
            elif event["stage"] == "gold_startup":
                if event.get("invocation_id"):
                    startups[event["invocation_id"]] = event
            elif event.get("run_id") == run_id and event["stage"] == "acquisition_invocation":
                invocations.append(event)
            elif event.get("run_id") == run_id:
                by_champion[event.get("champion_id")].append(event)

    all_events = []
    used_batches = {}
    intervals = defaultdict(list)
    observed_at = []
    for target in targets:
        events = sorted(by_champion[target["champion_id"]], key=lambda event: event["started_at"])
        source = target["selected_video_id"]
        preparation = [event for event in events if event["stage"] == "preparation_video"
                       and event.get("video_id") == source]
        commit = next((event for event in events if event["stage"] == "gold_commit"
                       and event.get("video_id") == source and event["outcome"] == "committed"), None)
        integration_id = (commit or next((event for event in preparation if event.get("integration_id")), {}))
        integration_id = integration_id.get("integration_id")
        index_attempts = []
        first_batch = None
        for batch in batches.get(integration_id, ()):
            index_attempts.append(batch)
            used_batches[batch["started_at"], batch["finished_at"]] = batch
            if batch["outcome"] == "ok":
                first_batch = batch
                break
        observed = first_batch or observed_videos.get(source)
        if observed:
            observed_at.append(observed["finished_at"])
        first_preparation = next(iter(preparation), None)
        publication = next((event for event in events if event["stage"] == "bronze_publication"
                            and event.get("video_id") == source and event["outcome"] == "ok"), None)
        bronze_available = publication["finished_at"] if publication else None
        silver = next((event for event in events if event["stage"] == "silver_cleaning"
                       and event.get("video_id") == source and event["outcome"] in ("created", "reused")), None)
        bronze_wait = _elapsed(bronze_available, first_preparation["started_at"]) if first_preparation else None
        discovery_started = next((event["started_at"] for event in events if event["stage"] == "discovery_page"),
                                 target["first_started_at_utc"])
        first_index_work = next((batch for batch in index_attempts if _index_batch_work(batch)), None)
        index_wait = (_elapsed(commit["finished_at"], first_index_work["started_at"])
                      if commit and first_index_work else None)
        successful_batch_wait = (_elapsed(commit["finished_at"], first_batch["started_at"])
                                 if commit and first_batch and _index_batch_work(first_batch) else None)
        elapsed = {
            "discovery_to_bronze": _elapsed(discovery_started, target["finished_at_utc"])
            if target["status"] == "INTEGRATED" else None,
            "discovery_to_bronze_publication": _elapsed(discovery_started, bronze_available),
            "bronze_to_preparation_wait": bronze_wait,
            "bronze_to_silver": _elapsed(bronze_available, silver["finished_at"]) if silver else None,
            "silver_to_gold": _elapsed(silver["finished_at"], commit["finished_at"]) if silver and commit else None,
            "gold_to_index_wait": index_wait,
            "gold_to_successful_index_batch_wait": successful_batch_wait,
            "gold_to_index_observation": _elapsed(commit["finished_at"], first_batch["finished_at"])
            if commit and first_batch else None,
            "discovery_to_index_observation": _elapsed(discovery_started, first_batch["finished_at"])
            if first_batch else None,
        }
        for name, seconds in elapsed.items():
            if seconds is not None:
                intervals[name].append(seconds)
        target.update(
            indexed_as_observed=observed is not None,
            index_attribution=("traced_integration" if first_batch else "coverage_only") if observed else None,
            index_attempts=[{key: value for key, value in batch.items() if key != "integrations"}
                            for batch in index_attempts],
            index_observed_at=observed["finished_at"] if observed else None,
            coverage_startup=startups.get(observed.get("invocation_id")) if observed and not first_batch else None,
            elapsed_seconds=elapsed,
            trace=events,
            summary=_stats(events),
        )
        all_events.extend(events)
    all_events.extend(used_batches.values())
    preparation_invocations = {event.get("invocation_id") for event in all_events if event["worker"] == "preparation"}
    all_events.extend(startup for identity, startup in startups.items() if identity in preparation_invocations)
    activity_ends = [event["finished_at"] for event in all_events]
    if champion is None:
        acquisition_invocations = {event.get("invocation_id") for event in all_events
                                   if event["worker"] == "acquisition"}
        activity_ends.extend(event["finished_at"] for event in invocations
                             if event.get("invocation_id") in acquisition_invocations)
        activity_ends.append(run["updated_at_utc"])
        elapsed_start = run["started_at_utc"]
        all_events.extend(invocations)
        observed_at.extend(event["finished_at"] for event in invocations)
    else:
        target = targets[0]
        attempt_starts = [event["started_at"] for event in target["trace"] if event["worker"] == "acquisition"]
        if target["first_started_at_utc"] is not None:
            attempt_starts.append(target["first_started_at_utc"])
            activity_ends.append(target["updated_at_utc"])
        elapsed_start = min(attempt_starts, default=None)
    last_activity = max(activity_ends, default=None)
    if last_activity is not None:
        observed_at.append(last_activity)
    last_observed = max(observed_at, default=None)
    indexed_videos = {target["selected_video_id"] for target in targets if target["indexed_as_observed"]}
    return {"run": run, "champion_filter": champion, "last_observed_at": last_observed,
            "last_attributable_activity_at": last_activity, "elapsed_started_at": elapsed_start,
            "elapsed_to_last_activity_seconds": _elapsed(elapsed_start, last_activity),
            "elapsed_to_last_observation_seconds": _elapsed(elapsed_start, last_observed),
            "indexed_sources_as_observed": len(indexed_videos),
            "acquisition_status_counts": dict(Counter(target["status"] for target in targets)),
            "acquisition_invocations": invocations if champion is None else [],
            "preparation_startups": [startup for identity, startup in startups.items()
                                     if identity in preparation_invocations],
            "elapsed_distributions": {name: _distribution(values) for name, values in sorted(intervals.items())},
            "summary": _stats(all_events), "targets": targets}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Acquisition run ID")
    parser.add_argument("--champion", help="Limit to one case-sensitive Champion ID")
    parser.add_argument("--corpus-root", type=Path, default=defaults.PROJECT_ROOT / defaults.CORPUS_ROOT)
    args = parser.parse_args()
    try:
        result = report(args.corpus_root, args.run, args.champion)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Corpus trace report failed: {error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
