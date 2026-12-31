"""Prepare published Bronze sources in the checkout's shared research corpus."""

import argparse
from contextlib import ExitStack
from functools import cache
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import league_knowledge_platform as core
from league_knowledge_platform import defaults
from league_knowledge_platform import _corpus_trace as trace
from league_knowledge_platform.bronze import decode_bronze_artifact
from league_knowledge_platform.gold_commit import _GoldWriterSession
from league_knowledge_platform.retrieval_index import _rebuild_retrieval_index, _synchronize_retrieval_index
from league_knowledge_platform.run_lock import execution_guard


def _bronze_videos(bronze, prepared, *, include_acquisition=False):
    """Read only final canonical files, never the producer's staging files."""
    for path in sorted((Path(bronze.root) / "youtube").glob("id-*.json")):
        if path in prepared:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid Bronze file: {path.name}")
        artifact = decode_bronze_artifact(path.read_bytes())
        video = artifact["source"]["video_id"]
        if path != core.canonical_bronze_path(video, bronze):
            raise ValueError(f"Invalid Bronze path for {video}")
        yield (path, video, artifact["acquisition"]) if include_acquisition else (path, video)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--embedding-profile", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="Continue processing newly published Bronze files")
    args = parser.parse_args()
    bronze = core.BronzeConfig(ROOT / defaults.BRONZE_ROOT)
    silver = core.SilverConfig(ROOT / defaults.SILVER_ROOT)
    segmentation = core.SegmentationConfig(ROOT / defaults.SEGMENTATION_ROOT)
    validated = core.SectionValidationConfig(ROOT / defaults.SECTION_KNOWLEDGE_ROOT)
    source = core.SourceAuditConfig(ROOT / defaults.SOURCE_KNOWLEDGE_ROOT)
    gold = core.GoldConfig()
    index = core.RetrievalIndexConfig()
    profile = core.decode_embedding_profile(json.loads(args.embedding_profile.read_bytes()))
    embedding = core.LocalSentenceTransformerEmbedding(args.embedding_model.expanduser().resolve(), profile)
    configs = dict(silver_config=silver, segmentation_config=segmentation,
                   section_validation_config=validated, config=source)
    prepared = set()
    with (execution_guard(index.path.with_suffix(".preparation")), ExitStack() as stack,
          trace.capture(ROOT / defaults.CORPUS_TRACE_ROOT / "preparation.jsonl", "preparation"),
          trace.scope(invocation_id=uuid4().hex)):
        with trace.step("gold_startup"):
            selector = gold.root / "CURRENT.json"
            if not selector.exists() and not selector.is_symlink():
                core.initialize_gold_integration_store(gold)
            writer = _GoldWriterSession(gold)
            writer.history()
        segmenter = stack.enter_context(core.DeepSeekSegmentationAdapter())
        extractor = stack.enter_context(core.DeepSeekExtractionAdapter())
        integrator = stack.enter_context(core.DeepSeekIntegrationAgent())

        pending = 0
        last_synced = None
        syncing = False
        observed_integrations = set()

        def sync():
            nonlocal pending, last_synced, syncing
            started = perf_counter()
            syncing = True
            operation = _synchronize_retrieval_index if index.path.exists() else _rebuild_retrieval_index
            with trace.step("index_sync", pending_commits=pending, startup=last_synced is None) as timing:
                def load_gold(config):
                    loaded = writer.load_snapshot(config)
                    timing["gold_manifest"] = loaded.reference.manifest_sha256
                    # Active document units are the units projected into this index.
                    represented_sources = {ref.source_knowledge_artifact for doc in loaded.snapshot.documents
                                           for unit in doc.units for ref in unit.provenance}
                    timing["integrations"] = [(record.integration_id, record.source_reference.source_id)
                                              for record in writer.view.integrations
                                              if record.integration_id not in observed_integrations
                                              and record.source_reference in represented_sources]
                    return loaded

                result = operation(embedding, gold_config=gold, index_config=index, load_gold=load_gold)
                observed_integrations.update(identity for identity, _ in timing["integrations"])
                timing.update(changed_documents=len(result.changed_documents),
                              removed_documents=len(result.removed_documents), rebuilt=result.rebuilt)
            last_synced = result.snapshot_reference
            pending = 0
            syncing = False
            print(f"Index synchronized in {perf_counter() - started:.2f}s", flush=True)

        known_history = None
        integrated = set()

        @cache
        def bronze_path(video_id):
            return core.canonical_bronze_path(video_id, bronze)

        def completed_paths():
            nonlocal known_history, integrated
            history = writer.history()
            if history.reference != known_history:
                integrated = {bronze_path(record.source_reference.source_id) for record in history.integrations}
                known_history = history.reference
            return integrated

        sync()
        try:
            while True:
                queue = _bronze_videos(bronze, prepared | completed_paths(), include_acquisition=True)
                for path, video, acquisition in queue:
                    if path in completed_paths():
                        continue
                    started = perf_counter()
                    with trace.scope(run_id=acquisition["run_id"], champion_id=acquisition["target_id"],
                                     video_id=video):
                        with trace.step("preparation_video") as timing:
                            with trace.step("silver_cleaning") as cleaning:
                                cleaned = core.clean_bronze_source(video, bronze_config=bronze, silver_config=silver)
                                cleaning["outcome"] = "created" if cleaned.created else "reused"
                            with trace.step("segmentation") as segmentation_trace:
                                segmented = core.segment_silver_source(video, capability=segmenter, bronze_config=bronze,
                                                                       silver_config=silver, config=segmentation)
                                segmentation_trace.update(outcome=segmented.outcome.value,
                                                          reused=not segmented.created)
                            with trace.step("source_knowledge") as source_trace:
                                source_artifact = core.prepare_extracted_source_knowledge(
                                    video, extraction_capability=extractor, bronze_config=bronze, **configs,
                                )
                                source_trace["outcome"] = ("no_segmentable_content" if source_artifact is None
                                                           else "created" if source_artifact.created else "reused")
                            print(f"Prepared {video} in {perf_counter() - started:.2f}s", flush=True)
                            if source_artifact is None:
                                timing["outcome"] = "no_segmentable_content"
                            else:
                                started = perf_counter()
                                result = writer.integrate(video, agent=integrator, bronze_config=bronze, **configs)
                                if isinstance(result, core.NoUsefulGoldKnowledge):
                                    timing["outcome"] = "no_useful_knowledge"
                                else:
                                    timing.update(integration_id=result.integration.integration_id,
                                                  outcome="reused" if result.reused else "committed")
                                    if not result.reused:
                                        pending += 1
                                        if result.gold_reference == last_synced:
                                            # History-only success keeps the indexed Gold snapshot.
                                            association = (result.integration.integration_id, video)
                                            with trace.step("index_ready", integrations=[association],
                                                            gold_manifest=last_synced.manifest_sha256):
                                                observed_integrations.add(association[0])
                                print(f"Gold processed {video} in {perf_counter() - started:.2f}s", flush=True)
                    prepared.add(path)
                    if pending >= defaults.PREPARATION_INDEX_BATCH_SIZE:
                        sync()
                if writer.history().gold_reference != last_synced:
                    sync()
                if not args.watch:
                    return
                sleep(3)
        finally:
            if not syncing and writer.history().gold_reference != last_synced:
                sync()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
