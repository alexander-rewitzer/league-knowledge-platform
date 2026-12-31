"""Publish acquired sources to the shared research corpus."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import league_knowledge_platform as core
from league_knowledge_platform import defaults
from league_knowledge_platform._corpus_trace import capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", metavar="RUN_ID", help="Resume a recorded run rather than creating one")
    args = parser.parse_args()
    root = defaults.PROJECT_ROOT
    run_path = root / defaults.ACQUISITION_RUN_PATH
    catalog_path = root / defaults.SOURCE_CATALOG_PATH
    if args.resume is None:
        repository = core.initialize_run_repository(run_path)
        catalog = core.initialize_source_catalog(catalog_path)
    else:
        repository = core.SQLiteRunRepository(run_path)
        catalog = core.SQLiteSourceCatalog(catalog_path)
    with ExitStack() as stack:
        primary = stack.enter_context(core.YouTubeCaptionProvider())
        fallback = core.TranscriptAPICaptionProvider.from_environment()
        if fallback is not None:
            stack.enter_context(fallback)
        selection = stack.enter_context(core.DeepSeekSelectionAdapter())
        service = core.AcquisitionRunService(
            repository, discovery=core.YouTubeDiscovery(), catalog_reader=catalog,
            caption_provider=primary, fallback_caption_provider=fallback,
            selection_capability=selection, bronze_config=core.BronzeConfig(root / defaults.BRONZE_ROOT),
        )
        with capture(root / defaults.CORPUS_TRACE_ROOT / "acquisition.jsonl", "acquisition"):
            summary = service.resume_run(args.resume) if args.resume is not None else service.start_new_run()
        print(summary)


if __name__ == "__main__":
    main()
