# Local offline getting started

Use Python 3.10 or newer, a local checkout, and a shell whose working directory is the repository root. Select your preferred Python environment first; the commands below use its `python` executable. No package installation, API credentials, `.env` loading or network access is needed for these offline steps. The package is imported directly from the checkout.

```sh
python --version
python scripts/champion_targets.py --help
```

## Load local targets and reuse a Knowledge Catalog

Start `python` in the repository root and run this example. It reads the committed Champion target catalog and creates a new empty Gold/history store inside an automatically removed temporary directory. It never initializes or changes your `.state/corpus/gold` store.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from league_knowledge_platform import (
    GoldConfig, build_knowledge_catalog, encode_knowledge_catalog,
    initialize_gold_integration_store, load_gold_snapshot,
    load_targets, require_catalog_snapshot,
)

targets = load_targets()
with TemporaryDirectory(prefix="lkp-offline-") as directory:
    config = GoldConfig(Path(directory) / "gold")
    initialize_gold_integration_store(config)
    loaded = load_gold_snapshot(config)
    catalog = build_knowledge_catalog(loaded)
    encoded = encode_knowledge_catalog(catalog)
    assert catalog.complete and catalog.entities == ()
    assert require_catalog_snapshot(catalog, loaded.reference) is catalog
    assert encode_knowledge_catalog(catalog) is encoded
    print("targets:", len(targets), "complete:", catalog.complete,
          "entities:", len(catalog.entities))
```

The target count follows the committed roster; the remaining output is `complete: True entities: 0`. Empty Gold is valid. This demonstrates local initialization, validated loading, complete Catalog generation and immutable reuse, not semantic preparation, retrieval quality or live Core acceptance. Keep the same pinned snapshot for reuse; a mismatched reference fails rather than refreshing the Catalog silently.

## Exercise existing offline fixtures

Exit the interpreter and run these commands from the repository root:

```sh
python -m unittest discover -s tests -p "test_knowledge_catalog*.py" -v
python -m unittest discover -s tests -p "test_extracted_source_knowledge.py" -v
```

The Catalog tests cover snapshot binding and reuse. The extraction-only tests use synthetic sources to exercise active Core preparation, both source lineages, incremental indexing and durable replay. The two commands need only the standard library and use temporary local state. For historical seven-operation Gold compatibility, run `python -m unittest discover -s tests -p "test_core_e2e.py" -v`.

For the full test command and adapter dependencies, see the [development workflow](development-workflow.md#4-validate-and-self-review) and [caption testing instructions](api-reference.md#transient-english-caption-acquisition). Optional dependencies are needed for the corresponding SDK/HTTP adapter coverage; installing them may require network access. The two focused commands above do not require those dependencies.

### Test answering with a scripted provider

The answering tests use scripted model replies and a synthetic HTTP adapter. Install the optional [HTTP transport dependencies](../requirements-selection.txt) first. Running the tests requires no credentials or embedding model weights.

```sh
python -m unittest discover -s tests -p "test_query.py" -v
```

## Champion catalog maintenance (online)

The existing CLI maintains the versioned Champion target artifact. It is separate from the offline walkthrough and from runtime target loading:

```sh
python scripts/champion_targets.py generate
python scripts/champion_targets.py check
```

- `generate` fetches the latest Data Dragon roster/version and writes `data/champion_targets.json`, replacing the selected output through the script's publication logic. Review a generated change before committing it.
- `check` reads that file and fetches its **recorded roster version** from Data Dragon for an exact comparison. It can fail for network/service errors as well as a mismatched catalog. It does not update the artifact or check whether that recorded version is the newest release.
- `--output` selects the file written by `generate` or read by `check`; both default to `data/champion_targets.json` relative to the checkout, independent of the shell's working directory.

To use a separate file:

```sh
python scripts/champion_targets.py generate --output .state/champion-targets.json
python scripts/champion_targets.py check --output .state/champion-targets.json
```

These maintenance commands use public Data Dragon HTTP endpoints and do not require `YOUTUBE_API_KEY`. In contrast, the offline `load_targets()` call validates the committed local artifact without a Riot request. New acquisition runs use the current target catalog; existing runs retain their original immutable target snapshot. See [run/resume semantics](api-reference.md#resumable-acquisition-runs).

## Deliberately enable live components later

Follow the relevant [API examples](api-reference.md) only when you intend to make source/provider calls. Caption and semantic adapters have separate optional requirements files and runtime credentials. `.env.example` lists the environment variables; APIs do not automatically load `.env`, so the launcher must provide them. The offline examples above do not acquire captions, call an LLM, synchronize an index or invoke the answering agent.
