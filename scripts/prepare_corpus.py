"""Prepare published Bronze sources in the checkout's shared research corpus."""

import argparse
from contextlib import ExitStack
from functools import cache
import json
from pathlib import Path
import sys
from time import perf_counter, sleep

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import league_knowledge_platform as core
from league_knowledge_platform import defaults
from league_knowledge_platform.bronze import decode_bronze_artifact
from league_knowledge_platform.gold_commit import _GoldWriterSession
from league_knowledge_platform.retrieval_index import _rebuild_retrieval_index, _synchronize_retrieval_index
from league_knowledge_platform.run_lock import execution_guard


def _bronze_videos(bronze, prepared):
    """Read only final canonical files, never the producer's staging files."""
    for path in sorted((Path(bronze.root) / "youtube").glob("id-*.json")):
        if path in prepared:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Invalid Bronze file: {path.name}")
        video = decode_bronze_artifact(path.read_bytes())["source"]["video_id"]
        if path != core.canonical_bronze_path(video, bronze):
            raise ValueError(f"Invalid Bronze path for {video}")
        yield path, video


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
    with execution_guard(index.path.with_suffix(".preparation")), ExitStack() as stack:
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

        def sync():
            nonlocal pending, last_synced, syncing
            started = perf_counter()
            syncing = True
            operation = _synchronize_retrieval_index if index.path.exists() else _rebuild_retrieval_index
            result = operation(embedding, gold_config=gold, index_config=index, load_gold=writer.load_snapshot)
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
                for path, video in _bronze_videos(bronze, prepared | completed_paths()):
                    if path in completed_paths():
                        continue
                    started = perf_counter()
                    core.clean_bronze_source(video, bronze_config=bronze, silver_config=silver)
                    core.segment_silver_source(video, capability=segmenter, bronze_config=bronze,
                                               silver_config=silver, config=segmentation)
                    source_artifact = core.prepare_extracted_source_knowledge(
                        video, extraction_capability=extractor, bronze_config=bronze, **configs,
                    )
                    print(f"Prepared {video} in {perf_counter() - started:.2f}s", flush=True)
                    if source_artifact is not None:
                        started = perf_counter()
                        result = writer.integrate(video, agent=integrator, bronze_config=bronze, **configs)
                        if not isinstance(result, core.NoUsefulGoldKnowledge) and not result.reused:
                            pending += 1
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
