"""Prepare Bronze inputs in the checkout's shared research corpus."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import league_knowledge_platform as core
from league_knowledge_platform import defaults
from league_knowledge_platform._bronze_filesystem import confirm_durable, publish
from league_knowledge_platform.bronze import _read_canonical, _require_compatible, decode_bronze_artifact
from league_knowledge_platform.run_lock import execution_guard


def _inputs(roots, canonical):
    """Validate all inputs and reject conflicting identities before publication."""
    selected = {}
    for root in (Path(canonical.root), *roots):
        config = core.BronzeConfig(root)
        for path in sorted((root / "youtube").glob("id-*.json")):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid Bronze file: {path.name}")
            artifact = decode_bronze_artifact(path.read_bytes())
            video = artifact["source"]["video_id"]
            if path != core.canonical_bronze_path(video, config):
                raise ValueError(f"Invalid Bronze path for {video}")
            if video in selected:
                original_path, original, witness = selected[video]
                _require_compatible(witness, artifact, video)
                if artifact["transcript"]["source_track_id"] is not None:
                    selected[video] = original_path, original, artifact
            else:
                selected[video] = path, artifact, artifact
    return selected


def _admit(video, source, artifact, witness, canonical):
    final = core.canonical_bronze_path(video, canonical)
    if final.exists() or final.is_symlink():
        _read_canonical(final, witness, video)
        return
    content = source.read_bytes()
    incoming = decode_bronze_artifact(content)
    _require_compatible(artifact, incoming, video)
    _require_compatible(witness, incoming, video)
    final.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=final.parent, prefix=".corpus-intake-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            publish(temporary, final)
        except FileExistsError:
            _read_canonical(final, witness, video)
        confirm_durable(final)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bronze-input", type=Path, action="append", default=[])
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--embedding-profile", type=Path, required=True)
    parser.add_argument("--watch", action="store_true", help="Continue processing newly published Bronze files")
    args = parser.parse_args()
    roots = tuple(path.expanduser().resolve() for path in args.bronze_input)
    bronze = core.BronzeConfig(ROOT / defaults.BRONZE_ROOT)
    silver = core.SilverConfig(ROOT / defaults.SILVER_ROOT)
    segmentation = core.SegmentationConfig(ROOT / defaults.SEGMENTATION_ROOT)
    validated = core.SectionValidationConfig(ROOT / defaults.SECTION_KNOWLEDGE_ROOT)
    source = core.SourceAuditConfig(ROOT / defaults.SOURCE_KNOWLEDGE_ROOT)
    gold = core.GoldConfig()
    index = core.RetrievalIndexConfig()
    profile = core.decode_embedding_profile(json.loads(args.embedding_profile.read_bytes()))
    embedding = core.LocalSentenceTransformerEmbedding(args.embedding_model, profile)
    configs = dict(silver_config=silver, segmentation_config=segmentation,
                   section_validation_config=validated, config=source)
    prepared = set()
    with execution_guard(index.path.with_suffix(".preparation")), ExitStack() as stack:
        batch = _inputs(roots, bronze)
        selector = gold.root / "CURRENT.json"
        if selector.exists() or selector.is_symlink():
            core.load_gold_history(gold)
        else:
            core.initialize_gold_integration_store(gold)
        segmenter = stack.enter_context(core.DeepSeekSegmentationAdapter())
        extractor = stack.enter_context(core.DeepSeekExtractionAdapter())
        integrator = stack.enter_context(core.DeepSeekIntegrationAgent())

        def sync():
            operation = core.synchronize_retrieval_index if index.path.exists() else core.rebuild_retrieval_index
            operation(embedding, gold_config=gold, index_config=index)

        sync()
        while True:
            for video, (path, artifact, witness) in batch.items():
                if video in prepared:
                    continue
                _admit(video, path, artifact, witness, bronze)
                core.clean_bronze_source(video, bronze_config=bronze, silver_config=silver)
                core.segment_silver_source(video, capability=segmenter, bronze_config=bronze,
                                           silver_config=silver, config=segmentation)
                if core.prepare_extracted_source_knowledge(
                    video, extraction_capability=extractor, bronze_config=bronze, **configs
                ) is not None:
                    result = core.integrate_source_knowledge(
                        video, agent=integrator, gold_config=gold, bronze_config=bronze, **configs,
                    )
                    if not isinstance(result, core.NoUsefulGoldKnowledge) and not result.reused:
                        sync()
                prepared.add(video)
                print(f"Processed {video}", flush=True)
            if not args.watch:
                return
            sleep(3)
            batch = _inputs(roots, bronze)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
