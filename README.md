# Agentic Knowledge Preparation for Multi-Hop Retrieval

This project investigates whether purpose-built knowledge preparation and retrieval can improve answer quality and/or end-to-end query-time latency compared with strong out-of-the-box AI systems and conventional fixed-size transcript retrieval.

## Problem

Complex multi-hop questions often require an agent to repeatedly retrieve information and reconstruct relationships between separate pieces of knowledge at query time. This flexibility comes at the cost of increased latency, tool usage and reasoning complexity.

The underlying problem in agentic retrieval over large knowledge bases is therefore not only **how to retrieve relevant information**, but also **how much knowledge organization should happen before a query ever arrives** and **whether that preparation improves the complete answering system**. Whether a specialized preparation harness is necessary is a later, conditional investigation.

## Research Questions

1. **RQ1 — Build vs. Out-of-the-Box:** Does our purpose-built Knowledge Preparation and Retrieval system achieve better answer quality and/or lower query-time latency than strong out-of-the-box major AI-lab systems?
2. **RQ2 — Agentic Preparation vs. Fixed-Size Chunking:** Does purpose-built agentic knowledge preparation outperform conventional fixed-size transcript chunking in answer quality and/or query-time latency?
3. **RQ3 — Custom vs. Generic Preparation Harness (Deferred):** If RQ1/RQ2 establish a meaningful advantage, can a strong generic preparation harness achieve similar results without our specialized contracts?

RQ1 is a practical end-to-end systems comparison, not a controlled preparation ablation. Gemini with Google Search and relevant YouTube capabilities is an example candidate; the product, available tools and model version are not finalized. Differences in accessible information, freshness and native tools must be recorded rather than attributed solely to preparation.

RQ2 uses the same frozen source corpus and evaluation questions, comparable retrieval/answering agent logic and preferably the same foundation model. The prepared **Knowledge Catalog is part of our preparation-system treatment**, not a component that must be removed or copied into the baseline to make the initial comparison.

RQ3 is conditional and outside the current development phase. Hermes is a candidate generic harness, not a selected dependency or an active implementation track. No research advantage or completed retrieval benchmark is claimed.

## Experimental Domain

To investigate these questions, League of Legends was selected as the experimental domain. It provides a complex and continuously evolving body of knowledge with many interconnected concepts, while a large part of the available expertise exists in unstructured public sources such as educational videos.

This makes the domain useful for studying knowledge preparation: relevant information may be distributed across different sources, multiple sources may cover the same Champion or concept, and new sources may add details without replacing what is already known. Multi-hop questions may require connecting Champion mechanics, situational context, and strategic decisions across these sources.

League of Legends therefore serves as the experimental domain rather than the primary technical purpose of the project.

## Approach

The project does not start from a pre-structured knowledge base. Its preparation pipeline is intended to build and evolve knowledge from public unstructured source material, moving some interpretation and relationship-building work upstream. A structured target catalog identifies what to acquire; it is not the knowledge corpus.

The **Core Knowledge Preparation** path is implemented from Source Acquisition through durable canonical Gold integration, with semantic validation, source provenance, append-only integration history, Change Events and idempotent replay. **Core V1 is not yet live-E2E accepted**; implementation and offline tests do not establish successful live acceptance.

Retrieval & Answering V1 development proceeds **in parallel with Core closure**, using the existing Gold contracts. Deterministic Knowledge Catalog generation and immutable snapshot-bound reuse are implemented. The Retrieval Index, automatic agent-context injection/preflight and stateless multi-hop answering remain planned. The next research experiments are the RQ1 out-of-the-box systems benchmark and RQ2 fixed-size preparation comparison; generic preparation is deferred. See [Experimental Evaluation](#experimental-evaluation).
Retrieval & Answering V1 development proceeds **in parallel with Core closure**, using the existing Gold contracts. Its derived Knowledge Catalog and incremental Retrieval Index are implemented; the stateless multi-hop agent remains planned. The next research experiments are the RQ1 out-of-the-box systems benchmark and RQ2 fixed-size preparation comparison; generic preparation is deferred. See [Experimental Evaluation](#experimental-evaluation).

### Data Sources

| Source | Role |
| --- | --- |
| **Riot Games Data Dragon** | Establishes the authoritative Champion target catalog / target universe. The versioned catalog is committed locally and loaded without a runtime Riot request. It is structured target data, not the main knowledge corpus. |
| **YouTube** | V1 public source pool for educational knowledge contained primarily in unstructured video/transcript content. Discovery also supplies structured video metadata used for candidate collection and ranking. |

### Source Acquisition

```mermaid
flowchart TD
    T["Knowledge Target: Champion"] --> D["YouTube Source Discovery"]
    D --> U["Unseen Candidate Filtering and Refill"]
    C["Integrated-source Catalog"] -. "Read-only snapshot" .-> U
    U --> R["Duration Eligibility and Metadata Ranking"]
    R --> A["Transient Transcript Acquisition"]
    A --> Z{"Successful transcripts available?"}
    Z -- "No" --> N["NO_SELECTION"]
    Z -- "Yes" --> Q["Stage 1: Absolute Semantic Quality Assessment"]
    Q --> S["Validated Structured Quality Assessments"]
    S --> G["Deterministic Quality Gate"]
    G --> P{"Passing candidates"}
    P -- "0 PASS" --> N
    P -- "1 PASS: direct selection" --> W["Selected Source"]
    P -- "2–3 PASS" --> L["Stage 2: Separate Comparative LLM Selection"]
    L -- "Validated winner" --> W
    Q -. "Technical failure after allowed attempts" .-> F["SELECTION_FAILED"]
    L -. "Technical failure after allowed attempts" .-> F
    W --> PS["Persist SELECTED"]
    PS --> B["Durable validated Bronze"]
    B --> IC["Integrated-source registration"]
    IC --> IT["Persist INTEGRATED"]
```

Stage 1 assesses each available transcript independently against an absolute minimum standard. The flow is **LLM semantic judgement → structured assessment → deterministic application rules → PASS / REJECT**. Application code derives PASS only when `target_relevant`, `educational_substance`, and `transcript_usable` are true and `noise_dominates` is false. The LLM does not return the final gate decision.

Zero passing candidates produces normal `NO_SELECTION`. One is selected directly, without a comparative call. Two or three invoke a separate relative comparison to select the strongest passing source. Stage 2 receives no Stage-1 assessments, booleans, reason codes, or rationales. Neither semantic stage receives popularity, recency, ranking scores, discovery order, or original shortlist rank; explicit request allowlists preserve this boundary.

Selection uses full available transcript text and retains the original candidate identity and segment timing/provenance internally. An empty acquired set produces `NO_SELECTION` without an LLM call. A technical selection failure produces `SELECTION_FAILED`, never a fallback winner or normal no-selection. Technical caption-acquisition failures abort before source selection. The run service passes only a successfully selected source to the [Bronze integration API](#selected-source-bronze-integration), then records successful integration.

Automated discovery refers to callable components. A manually invoked [run service](#resumable-acquisition-runs) now composes them sequentially with persistent progress. Scheduling remains outside V1.

### Incremental Source Acquisition

Repeated acquisition is intended to find additional previously unseen sources for the same Champion. Integrated-source filtering and resumable acquisition through Bronze persistence and registration are implemented; knowledge curation is available through separate explicit APIs, outside acquisition-run orchestration. The run service performs the integration in the following example:

| Logical run | Example |
| --- | --- |
| Run 1 | Source A is selected, then successfully persisted to Bronze and registered as integrated. |
| Run 2 | Integrated Source A is excluded; Source B may be selected and later registered after successful Bronze persistence. |
| Run 3 | Integrated Sources A and B are excluded; Source C may be selected. |

**Selected does not mean integrated.** Discovery, ranking, quality assessment, and selection do not register sources. The run service invokes Bronze integration after persisting selection; the Bronze API registers the source only after successful durable persistence. Unselected or rejected candidates are not added to the catalog by acquisition.

An additional source does not necessarily contribute useful new knowledge. Explicit curation can create knowledge, enrich existing knowledge, find overlap, flag conflicts, or make `NO_CHANGE`. It evolves the existing Gold knowledge rather than rebuild an independent knowledge base for every source. Reusable concepts may emerge from Champion sources; systematic concept-target acquisition remains future scope.

## Current Implementation

The repository implements Source Acquisition through durable Bronze and source registration, plus explicit preparation stages from Silver cleaning through canonical Gold integration:

| Implemented capability | Repository evidence |
| --- | --- |
| Versioned Champion target catalog and local validation/loading | [Catalog](data/champion_targets.json), [target loader](league_knowledge_platform/targets.py) |
| Automated YouTube candidate discovery with metadata and continuation cursors | [Discovery](league_knowledge_platform/youtube.py) |
| Persistent SQLite lookup and idempotent registration of successfully integrated source IDs | [Source catalog](league_knowledge_platform/source_catalog.py) |
| Immutable selected-source Bronze JSON, exact segment timing, original provenance and post-persistence registration | [Bronze integration](league_knowledge_platform/bronze.py), [local publication](league_knowledge_platform/_bronze_filesystem.py) |
| Deterministic NFC/whitespace transcript cleaning, versioned canonical Silver, exact Bronze provenance and atomic publication | [Silver cleaning](league_knowledge_platform/silver.py), [API](#silver-transcript-cleaning) |
| Semantic boundary proposals, deterministic partition validation, bounded correction and durable logical-section/empty outcomes | [Segmentation](league_knowledge_platform/segmentation.py), [provider](league_knowledge_platform/deepseek_segmentation.py), [API](#semantic-silver-segmentation) |
| Single-section transient KnowledgeItem proposals, application-owned identity and current-section evidence validation | [Extraction](league_knowledge_platform/extraction.py), [provider](league_knowledge_platform/deepseek_extraction.py), [API](#transient-knowledge-extraction) |
| Five-gate section Judge, full-proposal refinement and atomic reusable validated-section checkpoints | [Validation](league_knowledge_platform/section_validation.py), [checkpoints](league_knowledge_platform/section_knowledge.py), [API](#section-level-semantic-validation) |
| One-source consolidation, exact input accounting, seven-gate validation and reusable canonical source knowledge | [Audit](league_knowledge_platform/source_audit.py), [artifacts](league_knowledge_platform/source_knowledge.py), [API](#source-level-audit-and-refinement) |
| Immutable Gold units, stable identities, source-item references, historical merge links and a strict in-memory codec | [Models](league_knowledge_platform/gold_models.py), [validation](league_knowledge_platform/gold_contract.py), [API](#versioned-gold-contract) |
| Canonical Gold Markdown/metadata pairs, bounded layouts, structural pruning and atomic local snapshot publication | [Documents](league_knowledge_platform/gold_documents.py), [store](league_knowledge_platform/gold_store.py), [API](#canonical-gold-documents) |
| Seven immutable integration operation contracts, pure structural validation and transient interchange | [Governance](league_knowledge_platform/gold_governance.py), [models](league_knowledge_platform/gold_governance_models.py), [API](#gold-integration-governance) |
| Validated semantic Gold preparation with complete source-item accounting, eight-gate refinement and deterministic candidate-state construction | [Preparation](league_knowledge_platform/gold_integration.py), [API](#gold-integration-preparation) |
| Durable integration identity, exact replay, eight Change Event types and coordinated Gold/history publication | [Commit](league_knowledge_platform/gold_commit.py), [history](league_knowledge_platform/gold_history.py), [API](#durable-gold-integration) |
| Snapshot-bound read-only Gold unit/document/topic/provenance inspection and bounded lexical search | [Inspection](league_knowledge_platform/gold_inspection.py), [API](#read-only-gold-inspection) |
| Complete deterministic in-memory Gold hierarchy catalog, reusable against its pinned snapshot | [Catalog](league_knowledge_platform/knowledge_catalog.py), [API](#knowledge-catalog) |
| Incremental SQLite vector projection, explicit rebuild and immutable exact-search sessions | [Index](league_knowledge_platform/retrieval_index.py), [API](#derived-retrieval-index) |
| Unseen-source filtering, refill, immutable integrated-ID snapshot, and cross-page deduplication preserving first-seen order | [Collection](league_knowledge_platform/unseen.py) |
| Deterministic popularity/recency ranking, explicit reference time, and configurable duration eligibility through central defaults | [Ranking](league_knowledge_platform/ranking.py), [defaults](league_knowledge_platform/defaults.py) |
| Transient acquisition of timestamped English YouTube captions, manual-English preference, and provider failure handling | [Acquisition](league_knowledge_platform/transcripts.py), [provider adapter](league_knowledge_platform/youtube_caption_provider.py) |
| Absolute semantic quality assessment, deterministic PASS / REJECT, direct or comparative selection, and explicit no-selection/technical-failure outcomes | [Selection service](league_knowledge_platform/source_selection.py), [domain contracts](league_knowledge_platform/selection_models.py) |
| Separate allowlisted semantic requests, configurable DeepSeek adapter, and at most three attempts per semantic stage | [DeepSeek adapter](league_knowledge_platform/deepseek_selection.py), [versioned prompts](league_knowledge_platform/selection_prompts.py) |
| Explicit new/resume operations through Bronze, immutable target snapshots, shared three-attempt budgets, and reconciliation | [Run service](league_knowledge_platform/acquisition_runs.py), [SQLite run state](league_knowledge_platform/run_repository.py), [run contracts](league_knowledge_platform/run_models.py) |
| Centralized non-secret service defaults and offline unit/integration tests using fakes and synthetic HTTP fixtures | [Defaults](league_knowledge_platform/defaults.py), [tests](tests/) |

Collection returns at most 20 unique unseen candidates. Duration is an eligibility filter only; popularity and recency determine ranking. The shortlist contains 0–3 candidates. Caption unavailability is candidate-level and non-fatal; technical provider failures fail the operation without returning a successful partial transcript set.

The run service invokes the Bronze integration API with the original in-memory selected source. Bronze persistence and validation precede catalog registration and the final run-state commit. Discovery, ranking, transcript acquisition and semantic selection do not persist their transient candidates.

The platform as a whole remains in development. Standalone extraction produces transient proposals; section-level validation publishes durable checkpoints, and source audit consolidates them into canonical knowledge for one source. Gold provides model/identity contracts, canonical Markdown/metadata pairs and local snapshot storage. Semantic preparation, the deterministic durable writer/commit boundary and reusable Knowledge Catalog generation are implemented. Retrieval indexing, initial agent-context injection/preflight and query-time answering remain planned while Retrieval development proceeds in parallel. Core V1 live-E2E acceptance is still pending. Knowledge preparation stages are explicit operations outside acquisition-run orchestration. Neither the RQ1 benchmark nor the RQ2 fixed-size baseline/comparison is complete; RQ3 generic-harness work is deferred. Offline tests do not demonstrate live provider availability, semantic model quality or a research advantage.
The platform as a whole remains in development. Standalone extraction produces transient proposals; section-level validation publishes durable checkpoints, and source audit consolidates them into canonical knowledge for one source. Gold provides model/identity contracts, canonical Markdown/metadata pairs and local snapshot storage. Semantic preparation and the deterministic durable writer/commit boundary are implemented. The derived Knowledge Catalog and retrieval index are implemented; the query-time answering path remains planned while Retrieval development proceeds in parallel. Core V1 live-E2E acceptance is still pending. Knowledge preparation stages are explicit operations outside acquisition-run orchestration. Neither the RQ1 benchmark nor the RQ2 fixed-size baseline/comparison is complete; RQ3 generic-harness work is deferred. Offline tests do not demonstrate live provider availability, semantic model quality or a research advantage.

## Agentic Knowledge Curation

The curator has two logical AI stages, **Knowledge Extraction** and **Knowledge Integration**, followed by a **Deterministic Writer**. Standalone extraction, section-level validation/refinement, source audit, Gold preparation and durable commit are implemented as explicit APIs within the accepted Knowledge Platform architecture. Automatic acquisition-to-curation orchestration is not implemented.

Its downstream architecture is **Bronze → deterministic Silver Cleaning → semantic logical segmentation → Knowledge Extraction proposals → section-level semantic validation/checkpoints → Source-Level Audit → SourceKnowledgeArtifact → Existing-Knowledge Inspection → validated Gold preparation → durable Gold/history commit → Updated Structured Knowledge Base**. Bronze retains the selected raw source. Silver segmentation is the single semantic SEGMENT stage; extraction consumes validated CONTENT sections without segmenting again. Source audit produces one-source knowledge; read-only Gold inspection, semantic preparation and durable integration are available independently. See the separate [curation architecture](docs/architecture.md#knowledge-layers-and-curator).

The standalone [Knowledge Extraction API](#transient-knowledge-extraction) implements EXTRACT and returns transient proposals. The preparation flow includes implemented EXTRACT, section-level VALIDATE and source-wide audit/refinement:

`EXTRACT → VALIDATE → AUDIT/REFINE → VALIDATE → Knowledge Items`

The governing principle is **Agent → Artifact → External Validation → Feedback → Agent**:

```mermaid
flowchart LR
    A["Agent"] --> B["Structured Artifact"]
    B --> V["External Validation"]
    V -- "Fail: structured feedback" --> F["Feedback"]
    F --> A
    V -- "Pass" --> N["Progress to next stage"]
```

Agents produce structured intermediate artifacts. Explicit validators outside the generating agent's decision determine stage pass/fail. Failed validation returns structured feedback for corrective iteration; progression occurs only after validation succeeds. Validation is a control mechanism, not a guarantee of factual correctness.

Knowledge Integration preparation inspects relevant existing Gold knowledge and propose governed changes while preserving provenance and contradictions. The implemented [governance contracts](#gold-integration-governance) define `NO_CHANGE`, `CREATE`, `ENRICH`, `REWRITE`, `MERGE`, `LINK`, and `FLAG_CONFLICT`; semantic planning, eight-gate validation and deterministic candidate construction are now available through [Gold integration preparation](#gold-integration-preparation). The prepared result stays in memory until the separate durable commit API validates and publishes it. V1 excludes autonomous destructive deletion. The [Gold contract](#versioned-gold-contract) defines valid structural state and [document storage](#canonical-gold-documents) provides paired persistence; the separate durable layer supplies integration identity, replay/history, Change Events and atomic Gold/history publication.

## Experimental Evaluation

The two core experiments remain planned, with no comparative quality or latency results. They assess different questions and must not be interpreted as interchangeable evidence:

| Experiment | Systems and controls | What it can establish |
| --- | --- | --- |
| RQ1 — Build vs. Out-of-the-Box | Complete purpose-built preparation/retrieval system versus a strong major-lab product with its relevant native capabilities. Gemini is a candidate, subject to later configuration and capability verification. | Practical end-to-end quality/latency trade-offs. Different information universes and tools prevent interpreting it as a controlled preparation ablation. |
| RQ2 — Agentic Preparation vs. Fixed-Size Chunking | Our complete preparation system versus conventional transcript chunks and indexing/retrieval, using the same frozen sources/questions, comparable query-agent logic and the same foundation model wherever feasible. | The value of the preparation-system treatment, including its Knowledge Catalog. Unavoidable differences must be documented. |
| RQ3 — Deferred | A generic preparation harness such as Hermes, only if the core experiments establish a meaningful advantage and the follow-up is prioritized. | A possible later investigation of whether specialized preparation contracts are necessary; no current generic-harness planning or implementation. |

The prepared system's Catalog remains part of RQ2. Comparable agent logic does not require identical initial structural context or automatically reproducing the specialized Catalog for Fixed-Size RAG. Component ablations may follow later, but are not prerequisites for the two core experiments.

### Primary evaluation dimensions

| Dimension | Evaluation focus |
| --- | --- |
| Answer correctness | Are the claims correct? |
| Answer completeness | Does the answer cover the question's required information? |
| Groundedness and evidence support | Do the collected sources support the answer's claims and qualifications? |
| End-to-end query-time latency | Time through answer completion, including query-time Catalog/context preparation, retrieval and synthesis; report p50 and p95. |
| Quality–latency trade-offs | How does answer quality vary with observed query-time latency? |

Retrieval calls, LLM calls and evidence coverage are explanatory metrics. Cost and offline preparation efficiency are **not primary research objectives** at this stage. Existing token/cost observability and raw knowledge-change requirements remain useful instrumentation; they do not redefine the research priorities. No metric thresholds, weighting or aggregate quality–latency score are fixed here.

### Exploratory RQ2 analysis: Knowledge Accumulation

An optional later analysis asks how incremental Gold integration compares with fixed-size chunking as the corpus grows. It would evaluate cumulative checkpoints from a documented source sequence, with exactly the same cumulative sources in both systems and comparable query agents/models. A stable question subset whose required evidence is present at every compared checkpoint would help distinguish integration effects from additional source coverage; source order and evaluation leakage must be controlled.

More sources may improve, degrade or leave answer quality unchanged. Consolidation can introduce errors or obscure distinctions, and incremental integration does not guarantee recovery of previously lost knowledge. Identical successfully integrated artifacts replay idempotently rather than being automatically semantically reprocessed. This is an exploratory RQ2 analysis, not a new primary question or mandatory V1 milestone.

The later experiment freeze will specify the corpus/questions and required evidence, scoring and repetitions, timing/percentile protocol, baseline chunk size/overlap, models, embedding/index/reranker choices and resource limits. No baseline technology or generic-harness design is selected here. See [scope](docs/scope.md#future-comparative-evaluation) and [architecture](docs/architecture.md#planned-comparative-evaluation) for the comparison boundaries; the implementation architecture and its history remain unchanged.

## Planned Retrieval & Answering V1

The planned query-time system is a **stateless, fully agentic multi-hop retriever and answerer**. Each query starts with an automatically supplied compact Knowledge Catalog describing the available Entities, Documents and Topics with valid lookup references. General concepts are discoverable independently of Champion Guides, without an initial model-controlled discovery call or invented semantic links. KnowledgeUnit contents are obtained through retrieval rather than loaded wholesale into the initial prompt.

Catalog generation and immutable reuse are implemented through the [Knowledge Catalog API](#knowledge-catalog). The planned incrementally maintained Retrieval Index is a separate rebuildable projection; future query context must bind it, the Catalog and canonical evidence to the same pinned snapshot. Planned bounded read-only tools retrieve units, context and provenance for evidence-grounded synthesis. Application code validates references; LLMs never create authoritative technical IDs. Current Gold inspection provides preparation-time lookup and lexical search, not a completed query-time Retrieval system.

V1 requires the complete compact Catalog or an explicit failure before the first LLM call if the full initial context and execution reserves cannot fit. No silent truncation or automatic alternative strategy is planned. Catalog overhead belongs in query-time measurement. These are planned capabilities, not delivered answering behavior or evidence of benchmark performance; exact index/model/reranker and numerical resource settings remain open.

## Architecture Principles

- **Local-first V1:** Local artifacts and stores, with external source/search and LLM APIs where required. Azure remains a possible future deployment target.
- **Traceable medallion layers:** Bronze retains selected raw sources; Silver remains source-faithful; Gold is the canonical, adaptive Markdown Knowledge Wiki with provenance and visible contradictions.
- **Derived retrieval:** Implemented Knowledge Catalog generation and the planned local Retrieval Index are separate projections of Gold; index synchronization will be incremental. Query context and evidence must identify the same pinned Gold state. A relation-aware representation does not require a new graph database or fixed Gold ontology.
- **Derived retrieval:** The Knowledge Catalog and local Retrieval Index are derived from Gold; index synchronization is incremental. Query context and evidence must identify the same pinned Gold state. A relation-aware representation does not require a new graph database or fixed Gold ontology.
- **Controlled integration:** Transient candidates remain unpersisted; Gold preparation validates proposed changes before deterministic candidate construction, followed by a separate durable commit with exact-base and history checks.
- **Human-supervised development:** Versioned plans, human design approval, validation, and human PR review/merge follow the [development workflow](docs/development-workflow.md).

See [V1 scope](docs/scope.md), [architecture](docs/architecture.md), and the [architecture decisions](docs/adr/001-medallion-architecture.md) for the accepted design and its history.

## Roadmap / Status

| Status | Work |
| --- | --- |
| Implemented | Champion targets, discovery, integrated-source lookup, unseen collection, ranking, transient transcripts, absolute quality assessment, deterministic gating, conditional comparison, and resumable acquisition runs with offline tests |
| Implemented | Selected-source Bronze persistence, post-persistence registration, run integration and offline crash-recovery tests |
| Implemented | Deterministic source-faithful Silver cleaning with durable versioned artifacts |
| Implemented | Semantic logical segmentation, exactly-once structural validation and durable source-faithful processing results |
| Implemented | Independently callable LLM extraction from one validated CONTENT section into transient KnowledgeItem proposals |
| Implemented | Whole-section five-gate semantic validation, bounded full-proposal refinement and reusable validated-section checkpoints |
| Implemented | Source-level audit/refinement, seven-gate validation and canonical SourceKnowledgeArtifact |
| Implemented | Pure versioned Gold models, source-item provenance, historical identity resolution and deterministic serialization |
| Implemented | Canonical Gold document pairs, bounded structure and atomic local snapshot storage |
| Implemented | Integration governance contracts and pure operation validation; no semantic operation selection or execution |
| Implemented | Read-only canonical Gold inspection and lexical candidate search bound to one validated snapshot |
| Implemented | Adaptive Gold integration preparation, eight-gate validation/refinement and deterministic candidate Gold |
| Implemented | Durable canonical Gold commit, append-only integration history, Change Events and replay |
| Pending — Core acceptance | Final live-E2E acceptance of the implemented Core Knowledge Preparation path; Core V1 is not yet accepted |
| Implemented — Retrieval foundation | Deterministic full Knowledge Catalog generation, immutable encoding and snapshot-bound reuse |
| Parallel development — Retrieval V1 | Planned incremental Retrieval Index, automatic initial Catalog injection/preflight and stateless multi-hop retrieval/answering over stable Gold contracts |
| Parallel development — Retrieval V1 | Implemented derived Knowledge Catalog and incremental Retrieval Index; stateless multi-hop retrieval/answering remains planned over stable Gold contracts |
| Planned instrumentation | Raw knowledge-change metrics and query-time observability, including Catalog overhead |
| Planned — RQ1 | Practical comparison against a strong out-of-the-box major-lab system |
| Planned — RQ2 | Same-corpus fixed-size baseline comparison, primarily measuring answer quality and end-to-end query latency |
| Optional later RQ2 analysis | Knowledge Accumulation at matched cumulative corpus checkpoints |
| Deferred — RQ3 | Generic preparation harness only after a meaningful RQ1/RQ2 advantage and later prioritization |

| Workstream | Priority and scope |
| --- | --- |
| A — Core Knowledge System | Technical implementation through durable canonical Gold and append-only integration history. Live-E2E closure remains open. |
| B — Retrieval / Answering | Development proceeds in parallel with Core closure. Catalog generation/reuse is implemented; index, context injection and answering remain planned. No completed retrieval benchmark exists. |
| B — Retrieval / Answering | Development proceeds in parallel with Core closure. Catalog and index are implemented; stateless multi-hop answering remains planned. No completed retrieval benchmark exists. |
| C — Core experiments | Next priorities: RQ1 practical out-of-the-box comparison, then RQ2 same-corpus Fixed-Size RAG comparison. No baseline implementation begins with this roadmap update. |
| D — Experimental Evaluation | Later: questions and required evidence → configuration freeze → comparative runs → quality/latency analysis. RQ3 remains conditional and deferred. |

The accepted V1 design calls for manually initiated, resumable runs across the Champion catalog, integrating at most one newly selected source per target per logical run. No Champion is permanently complete. Role-specific and reusable knowledge may emerge from sources; a Champion × Role matrix is not required. Dedicated Matchup targets and persistent cross-game user memory remain outside initial V1 scope. A separate League AI Coach may later consume the prepared knowledge.

## Usage and Development

Start with the [local offline getting-started walkthrough](docs/getting-started.md) for setup, temporary Gold/Catalog reuse and existing offline tests without credentials. The API reference below covers implemented acquisition and preparation components. Examples perform live source access only where explicitly indicated; offline tests use injected responses.

## Champion target loading and YouTube discovery

The committed `data/champion_targets.json` catalog is loaded locally with `load_targets()`. Loading validates the complete catalog and raises `TargetLoadError` if it cannot be used. No Riot request is needed at runtime.

For deliberate roster maintenance, the existing [Champion catalog CLI](docs/getting-started.md#champion-catalog-maintenance-online) provides `generate`, `check` and `--output`. Both maintenance operations access Data Dragon; `check` is an online comparison against the catalog's recorded roster version, not the offline `load_targets()` validation.

Set `YOUTUBE_API_KEY` in the environment before discovery. Keep the key out of repository files and logs. Python 3.10 or newer is required. The discovery API returns one search page per call, including normalized video metadata and a target-bound continuation cursor:

```python
from league_knowledge_platform import YouTubeDiscovery, load_targets

target = load_targets()[0]
discovery = YouTubeDiscovery()
page = discovery.discover_page(target)
# A caller may pass page.next_cursor to discover_page for a later page.
```

Each page enriches its search results with available video metadata. Missing optional fields remain `None`; an upstream failure raises `DiscoveryError` rather than returning a successful page. The separate collector below filters integrated sources and decides whether to request another page. Ranking and transcript evaluation remain outside the discovery and collection components.

## Local source catalog and unseen collection

The source catalog stores only globally integrated YouTube video IDs. A selected source qualifies as integrated after its raw material has been successfully persisted to Bronze and registered. Discovery, collection, ranking, and rejection do not register sources. The Bronze integration API invokes `catalog.register_integrated(video_id)` only after persistence succeeds; repeating that registration is safe and preserves the first registration timestamp. The catalog does not perform or verify Bronze writes itself.

Use SQLite 3.24 or newer with Python's standard-library `sqlite3`. Explicit initialization creates schema version 1; construction and reads never create or migrate a catalog. The database path is caller-controlled; `.state/knowledge_platform.sqlite3` is a suggested local path excluded from Git.

```python
from pathlib import Path
from league_knowledge_platform import (
    YouTubeDiscovery,
    collect_unseen_candidates,
    initialize_source_catalog,
    load_targets,
)

# Explicit setup, separate from read-only collection.
catalog = initialize_source_catalog(Path(".state/knowledge_platform.sqlite3"))
target = load_targets()[0]
result = collect_unseen_candidates(
    target,
    discovery=YouTubeDiscovery(),  # Requires YOUTUBE_API_KEY; performs live discovery.
    catalog_reader=catalog,
)
# result is the input for deterministic ranking, not an ingestion decision.
```

Each collection reads one immutable integrated-ID snapshot before requesting its first page. It excludes integrated IDs, deduplicates across all fetched pages, retains the first candidate's metadata and discovery order, and stops at 20 unique unseen candidates. Overflow is discarded in discovery order. Empty, duplicate-only, or fully integrated pages still trigger refill when a continuation cursor exists. No heuristic page limit or quality threshold is applied.

`UnseenCandidateSet` contains `target_id`, an immutable `candidates` tuple, and `exhausted`; `target_reached` indicates exactly 20 candidates. Normal search exhaustion returns any smaller available set, including an empty set, successfully. Exhaustion means the last successful page had no continuation; it can also be true when the target of 20 is reached.

A discovery failure, including on a later refill page, raises `UnseenCollectionError` rather than returning a successful partial pool. Its `kind`, optional `discovery_failure_kind`, and exception cause distinguish discovery, catalog, and contract failures. Collection does not retry discovery automatically, initialize missing databases, register candidates, or write any persistent state. Missing/corrupt catalogs and unsupported schema versions fail explicitly.

The snapshot is fixed for one collection; it is not a reservation against concurrent source integration. Registration uses short atomic SQL transactions and an idempotent video-ID primary key. The separate Bronze API recovers between durable writes and registration; callers serialize integration operations. Ranking, transcripts, source selection, Bronze/Silver/Gold processing, run state, and scheduling are not implemented by this collector.

Run offline tests with `python -m unittest discover -s tests -v`. They use injected responses and require neither a YouTube key nor network access.

## Deterministic candidate ranking

`rank_candidates()` consumes a completed `UnseenCandidateSet` and returns an immutable `RankedCandidateSet`. Known durations below 3 minutes or above 30 minutes are excluded before ranking; both boundaries are eligible. Unknown duration remains eligible. Duration has no score contribution: a 10-minute and a 25-minute video with otherwise identical ranking metadata receive identical scores.

```python
from datetime import datetime, timezone
from league_knowledge_platform import rank_candidates

# Use one explicit reference time for reproducible evaluation of this collection.
reference_time = datetime(2026, 10, 13, tzinfo=timezone.utc)
shortlist = rank_candidates(result, reference_time=reference_time)
for entry in shortlist.candidates:
    original_video = entry.candidate
    print(original_video.video_id, entry.score)
```

For eligible candidates, popularity is `ln(1 + views) / ln(1 + maximum eligible views)`. All known counts being zero yields zero popularity. Recency is `2 ** (-age_days / 365)`, where age is calculated against the supplied timezone-aware reference time and capped at zero for a future publication date. Reference times are normalized to UTC; a reference time without a timezone is rejected.

The score is 70% popularity plus 30% recency, rounded to 12 decimal places. Missing views or publication dates remain absent and contribute zero; the other signal's weight is not increased. Equal final scores preserve the original collection/discovery order. This is a metadata funnel, not a judgment of educational or semantic quality.

The output contains exactly `min(3, eligible_count)` entries, including none when every video is excluded. Each entry retains the original `CandidateVideo` object, discovery index, both normalized signals, their contributions, and final score. The set records the UTC reference time, immutable scoring configuration, input and eligible counts, and `input_exhausted` from collection. An empty shortlist does not imply search exhaustion or cause discovery/refill. The ranker makes no network, filesystem, or database calls, and does not register sources or persist candidates. Transcript acquisition and semantic source selection are separate downstream components, described below.

Non-secret tunable defaults are centrally discoverable in `league_knowledge_platform/defaults.py`: duration bounds, Top-K, scoring weights, recency half-life, score precision, the existing unseen limit, and discovery page size/timeout. `RankingConfig` consumes the scoring defaults and can be supplied explicitly for reproducible evaluation; it requires positive weights summing to one with popularity stronger than recency. Eligibility limits and Top-K come from the central service defaults. Existing discovery settings retain their established values and override behavior. Secrets such as `YOUTUBE_API_KEY` remain environment/runtime configuration and never belong in the defaults module.

## Transient English caption acquisition

Install the optional provider dependencies in your Python environment:

```shell
python -m pip install -r requirements-transcripts.txt
```

`acquire_transcripts()` consumes the completed `RankedCandidateSet` without changing ranking, identity, metadata, or relative order. It uses our replaceable `CaptionProvider` protocol. `YouTubeCaptionProvider` wraps the pinned `youtube-transcript-api==1.2.4` public SDK and retrieves existing public caption tracks without a YouTube Data API key. It does not translate captions, download audio, or run speech recognition.

```python
from league_knowledge_platform import YouTubeCaptionProvider, acquire_transcripts

# This explicitly performs live caption requests for the supplied shortlist.
# Offline tests inject a fake provider or synthetic HTTP adapter instead.
with YouTubeCaptionProvider() as provider:
    transcripts = acquire_transcripts(shortlist, provider=provider)

for outcome in transcripts.outcomes:
    print(outcome.ranked_candidate.candidate.video_id, outcome.status.value)
# transcripts.transcripts contains only successful transient acquisitions.
```

Manual English captions are preferred over auto-generated English captions across all accepted English locales. Within each caption type the stable preference is `en`, `en-US`, `en-GB`, then other English variants. Matching is case-insensitive and accepts `_` as a locale separator; original language metadata is retained. A valid but empty manual track may fall back to another existing English track. A technical manual-track failure aborts acquisition rather than being hidden by an automatic-track fallback.

Each acquired transcript references the original `RankedCandidate` and retains ordered segments with source position, decoded source text, whitespace-normalized text, and exact `Decimal` start/duration seconds. Empty segments may be removed; substantive content, repeated captions, overlapping times, and explicit zero duration are preserved. Text is not summarized, semantically cleaned, or truncated for model context. The derived `text` property joins normalized segments without replacing their timing/provenance representation.

The SDK adapter uses public `list()` and track `fetch()` interfaces. A narrowly scoped response hook checks source timing before the SDK can replace a missing duration with zero. It cross-checks the public fetch result against the source response; unsupported caption structures or unexpected text/timing transformations fail explicitly. It does not construct caption URLs, parse YouTube pages, or call private SDK parser functions.

For 0–3 input candidates, `TransientTranscriptSet` retains the original shortlist and an explicit `acquired` or `unavailable` outcome for every candidate. No tracks, disabled captions, no acceptable English track, and valid empty caption content are normal unavailability. Acquisition continues, and successful transcripts retain their original relative order: A acquired, B unavailable, C acquired returns A then C. An empty shortlist makes no provider call; all normally unavailable candidates produce a successful empty transcript tuple with their outcomes.

Timeout, network, rate-limit/blocking, applicable authentication/authorization, service, parsing, malformed/incomplete response, and provider-contract errors raise `TranscriptAcquisitionError`. Its `kind`, `video_id`, `shortlist_position`, and `phase` identify the failure without transcript content or provider URLs. Processing stops, and earlier transcripts are never returned as a successful partial set. General SDK retrieval errors are not classified as normal absence.

Caption responses and transcripts remain in memory. There are no transcript files, persistent caches, Bronze writes, or source-catalog mutations. The caller owns the successful result until downstream source comparison is complete; the provider context closes its HTTP session and clears its track handles. Only a later selected winner may enter Bronze through a separate integration stage. Transcript acquisition does not select a winner, invoke an LLM, rediscover sources, refill, or change ranking.

`TranscriptConfig` consumes centralized non-secret defaults: 5-second HTTP connect timeout and 15-second read timeout. Requests are sequential, with no automatic retry of technical failures. These HTTP timeouts do not promise a fixed overall operation duration. Secrets remain environment/runtime configuration, never defaults. The SDK relies on YouTube web interfaces that can change or block requests; offline validation verifies behavior and integration contracts, not live availability.

Run the full offline suite after installing the optional dependencies:

```shell
python -m unittest discover -s tests -v
```

The real SDK tests use synthetic responses through the public HTTP adapter boundary and never fall back to live YouTube. Without the optional dependencies, SDK adapter tests explicitly skip; the existing components and fake-provider acquisition tests remain available. Synthetic fixture text is test data, not persisted acquired candidate content.

## Source quality assessment and selection

`select_source(target, transcripts, capability=...)` consumes a successful `TransientTranscriptSet` and an explicit `ChampionTarget`. `SourceSelectionCapability` separates absolute quality assessment from comparative selection. `DeepSeekSelectionAdapter` is the concrete V1 provider; install its optional HTTP dependencies with `python -m pip install -r requirements-selection.txt`.

Provide `DEEPSEEK_API_KEY` through the environment or explicit runtime injection. `DEEPSEEK_MODEL` may override the central default model; an explicit `DeepSeekSelectionConfig` is also supported. Secrets never belong in defaults. The adapter uses non-thinking inference, temperature 0, JSON output, bounded response sizes, and local schema validation. These settings do not guarantee deterministic or correct semantic judgments.

| Result | Meaning |
| --- | --- |
| `SelectedSource` / `SELECTED` | Exactly one passing source, with the original transcript, identity, timing, gate results, and comparison artifact when applicable. |
| `NoSelection` / `NO_SELECTION` | No acquired transcripts or a completed quality gate that rejected every candidate. |
| `SelectionFailed` / `SELECTION_FAILED` | Technical/model failure prevented selection; no winner is returned. |

The selection service owns retries: at most three total attempts per semantic stage reuse unchanged inputs. A comparative-stage failure does not repeat successful quality assessment or restart discovery, collection, ranking, or transcript acquisition. The outputs and assessments remain transient, with no Bronze writes or source-catalog mutation. Offline domain, synthetic HTTP, and ranker/caption/selection integration tests are included in the existing test command. Installing both optional requirements files includes the caption and selection adapter coverage; without their respective dependencies, those adapter tests explicitly skip.

## Silver transcript cleaning

`clean_bronze_source` reads one canonical Bronze artifact and explicitly publishes one canonical Silver cleaned transcript. It does not invoke acquisition, an LLM, a provider, the source catalog or the run database. Serialize cleaning calls and configure non-overlapping Bronze and Silver roots.

```python
from league_knowledge_platform import BronzeConfig, SilverConfig, clean_bronze_source

result = clean_bronze_source(
    "existing-video-id",  # Use the video ID of an existing canonical Bronze source.
    bronze_config=BronzeConfig(root="data/bronze"),
    silver_config=SilverConfig(root="data/silver"),
)
print(result.video_id, result.path, result.created)
```

The central non-secret `SILVER_ROOT` default is `data/silver`. Silver reuses Bronze's source-centric filename encoding: `youtube/id-<lowercase ASCII hex>.json`. Runtime artifacts are ignored by Git. Neither target nor run context changes source identity.

Cleaning applies exactly `unicodedata.normalize("NFC", source_text)` followed by `" ".join(normalized.split())` to every Bronze segment's original `source_text`. This normalizes whitespace to ordinary spaces, collapses runs and trims boundaries. Repetitions, unusual wording, advertisements, sponsor passages and filler remain. No paraphrasing, punctuation invention, semantic filtering or logical segmentation occurs.

Silver JSON has `schema_version: 1`, `cleaning`, `source`, `bronze`, `acquisition` and `transcript` sections. It copies source/acquisition/track metadata unchanged and retains every segment's original `source_index` and exact decimal timing strings. Empty cleaned segments remain in place; full text joins nonempty segment texts with one space. Raw text and selection assessments remain in immutable Bronze, referenced by canonical relative path and the SHA-256 of its exact bytes.

`cleaning.rule_version: 1` defines the cleaning rules. `cleaning.unicode_version` records informational runtime provenance only: a different Unicode version alone never makes equivalent Silver incompatible. Reprocessing validates the complete artifact and compares all material fields with the result derived from canonical Bronze, excluding only this diagnostic value. Compatible artifacts retain their original bytes and metadata. Material differences or unsupported schema/rule versions fail explicitly without replacement. A future material normalization change requires an explicit new cleaning-rule version; it must not silently redefine version 1.

`decode_silver_artifact` and `validate_silver_artifact` validate the standalone contract. `validate_silver_against_bronze` additionally checks actual derivation and provenance against Bronze. The cleaned artifact contains the complete text, source context, segment order and timing needed by future logical segmentation without another content input. It does not itself create logical sections or knowledge items.

Writes use sibling staging, flushing, validation and non-overwriting atomic publication. Interrupted temporary files are never promoted as valid results. An interruption after publication can leave a complete canonical artifact that is validated and reused on retry. Bronze is read-only throughout; no source registration or run-state transition occurs. Errors distinguish invalid Bronze input, Silver contract failures, integrity conflicts and filesystem failures without including transcript contents.

## Semantic Silver segmentation

`segment_silver_source` explicitly processes one canonical cleaned Silver transcript. It never acquires source material or changes Bronze, Silver, the source catalog or acquisition-run progress. The DeepSeek adapter uses the existing optional dependencies in `requirements-selection.txt` and `DEEPSEEK_API_KEY` from the process environment; `.env` is not loaded automatically.

```python
from league_knowledge_platform import (
    DeepSeekSegmentationAdapter, SegmentationOutcome, segment_silver_source,
    load_segmentation_artifact, content_sections,
)

with DeepSeekSegmentationAdapter() as capability:
    result = segment_silver_source("existing-video-id", capability=capability)

if result.outcome is SegmentationOutcome.SEGMENTED:
    validated = load_segmentation_artifact("existing-video-id")
    extraction_input = content_sections(validated)  # Copied CONTENT view; segment texts are in Silver.
```

The LLM sees only language, the complete ordered segment indices/text and application-generated validation feedback. It returns contiguous endpoint ranges and exactly CONTENT or ADVERTISEMENT, without authoritative text, titles or summaries. Deterministic validation enforces complete exactly-once coverage of the actual sequence, including index gaps, empty segments, repetition and ads. Application code derives section text from Silver and retains exact constituent timing. Section intervals enclose all member starts/ends, including overlapping or nonchronological captions.

Clear sponsor/promotion passages may be ADVERTISEMENT; mixed substantive/promotional or ambiguous material must be CONTENT. Intros, repetition, commentary and low-density explanation are not advertisements merely for appearing less useful. Semantic coherence and classification remain model judgments, not facts proven by structural validation. Ads remain durably stored; `content_sections` returns a separate copied CONTENT view for later extraction. Each returned section includes its `source`, `silver`, `bronze` and `acquisition` context, so its identity and upstream provenance remain available independently of the parent artifact.

```mermaid
flowchart TD
    S["Canonical cleaned Silver"] --> V["Validate immutable input"]
    V --> E{"All segment texts empty?"}
    E -- Yes --> N["NO_SEGMENTABLE_CONTENT: zero sections and calls"]
    E -- No --> L["Semantic boundaries and section kinds"]
    L --> D{"Deterministic partition validation"}
    D -- "Reject: budget remains" --> F["Concrete correction feedback"]
    F --> L
    D -- "Reject: budget exhausted" --> X["Explicit failure, no canonical result"]
    D -- Pass --> T["Derive source text and provenance"]
    T --> P["Atomic canonical publication"]
    N --> P
    P --> O["Durable processing result"]
    O -- "SEGMENTED: validated CONTENT" --> K["Future EXTRACT / VALIDATE / REFINE"]
    O -- NO_SEGMENTABLE_CONTENT --> Z["Terminal non-extraction outcome"]
```

One application-owned budget permits at most three capability invocations per explicit processing operation. Network/provider failures, malformed responses and invalid partitions share it; HTTP retries are disabled. Authentication/configuration/context-limit failures stop promptly. Complete input is sent on every attempt. There is no section-size policy, transcript truncation, fixed-size fallback or technical-window segmentation. Truncated output is rejected; a remaining attempt may request a larger response allowance. Provider capacity, response limits and timeouts can still produce explicit failure, never a partial canonical result.

The central `SEGMENTATION_ROOT` default is `data/silver-sections`, with source-centric `youtube/id-<ASCII hex>.json` naming. Configure `SilverConfig`, `BronzeConfig` and `SegmentationConfig` roots separately and serialize calls. Both schema and segmentation contract are version 1. Results retain source/acquisition/track metadata, exact Silver-byte hash/reference, upstream Bronze provenance, section membership/timing and bounded provider/model/prompt/attempt metadata. They omit raw prompts, rejected responses and credentials.

No result means no completed canonical outcome is available. SEGMENTED means successful segmentation. All-empty valid Silver produces durable NO_SEGMENTABLE_CONTENT with zero sections, zero semantic calls and no required credentials. All-advertisement nonempty input is still SEGMENTED even when its CONTENT view is empty. Extraction treats the empty outcome as terminal and performs no second SEGMENT stage.

LLM generation is nondeterministic. The first valid durable result for the exact Silver snapshot and supported contract is canonical; compatible calls reuse its original bytes without inference. A different valid concurrent proposal cannot replace it. Corrupt/incompatible/unsupported artifacts fail without overwrite; there is no force-reprocess API or automatic migration. Model changes alone do not regenerate compatible canonical content. Staged validation and non-overwriting publication reuse existing filesystem mechanisms; interrupted temporary files are never accepted as canonical.

`DeepSeekSegmentationConfig` provides explicit model/timeouts/response bounds; `DEEPSEEK_MODEL` may override the central model default. A small private HTTP/JSON helper is shared with source selection, while prompts, request projection, validation and retries remain separate. See the [semantic Silver decision](docs/adr/011-semantic-silver-segmentation.md). This implements neither extraction/Gold/retrieval nor automatic acquisition-to-preparation orchestration.

## Selected-source Bronze integration

`integrate_selected_source` explicitly consumes an in-memory `SelectedSource`. It does not call discovery, captions, an LLM, Silver or Gold. The run service invokes it directly during a normal target attempt; its stored video ID alone cannot reconstruct a lost transcript. Existing Bronze can instead be recovered without that payload.

```python
from league_knowledge_platform import (
    BronzeConfig, BronzeIntegrationContext, initialize_source_catalog,
    integrate_selected_source,
)

catalog = initialize_source_catalog(".state/knowledge_platform.sqlite3")
# selected is the successful in-memory result from select_source(...).
result = integrate_selected_source(
    selected,
    catalog=catalog,
    config=BronzeConfig(root="data/bronze"),
    context=BronzeIntegrationContext(run_id="optional-logical-run-id"),
)
print(result.video_id, result.path, result.created, result.registered)
```

Keep one Bronze root for every caller sharing a source catalog, and serialize integration calls. The central non-secret `BRONZE_ROOT` default is `data/bronze`. Runtime artifacts are ignored by Git. `canonical_bronze_path(video_id, config)` maps each case-sensitive source ID to `youtube/id-<lowercase ASCII hex>.json`: `A` becomes `id-41.json`, while `a` becomes `id-61.json`, including on case-insensitive Windows filesystems. Target/run identity never changes the path. The canonical YouTube URL is derived from the validated ID.

Each UTF-8 JSON artifact has `schema_version: 1` and `source`, `acquisition`, `selection` and `transcript` sections. It retains available discovery metadata, the original target/run/timestamps, winner-only quality and comparative provenance, provider/track metadata, full normalized transcript text and every acquired segment's raw/normalized text, original index and timing. Decimal seconds are stored as strings without binary float conversion. Unavailable optional metadata remains null. Runtime provider handles, rejected/losing transcripts and other candidates' assessments are omitted. `construct_bronze_artifact`, `decode_bronze_artifact` and `validate_bronze_artifact` expose the same strict contract.

Compatibility requires the same source type, case-sensitive video ID, deterministic URL, language, caption kind, full text, ordered segment indices/text and exact numeric timing. Non-null source track IDs must agree when both encounters supply them. Discovery display metadata, provider/version and target/run/selection context are first-integration snapshots: differences do not rewrite the artifact or independently cause conflicts. An absent track ID is not backfilled. Numerically equivalent decimal representations compare equal; stored bytes stay unchanged.

Persistence stages a complete sibling temporary file, flushes it, validates it and publishes without overwriting an existing destination. Windows uses a write-through native move; POSIX uses non-overwriting hard-link publication and directory synchronization. These guarantees require a supported local filesystem; the native Windows path is tested on NTFS. Storage that does not honor flushes and concurrent/external mutation are outside the guarantee. Directory/publication/durability failures are explicit. Canonical validation and durability confirmation precede `register_integrated`; only its successful completion produces an integration result.

The first durable artifact retains the original provenance even if registration fails. Retry reuses compatible Bronze without rewriting it, then completes idempotent registration; `created` and `registered` distinguish new work from a no-op. Later different target/run/selection context is neither appended nor backfilled. There is no provenance sidecar or historical event store. Material source/transcript conflicts, invalid existing artifacts, or catalog registration without valid Bronze raise `BronzeIntegrityError`. Other errors distinguish contract, filesystem and registration failures; the registration error leaves Bronze available for retry.

Ordinary failures clean their own staging file. After process death, a caller-serialized retry removes only matching temporary names for that source, never promotes temporary content, and never deletes canonical JSON. Tests cover real SQLite failures and fresh-process interruption before/after publication. Atomic visibility and flush ordering do not establish physical power-loss behavior on every storage device.

## Transient knowledge extraction

One complete validated CONTENT section can be processed independently:

```python
from league_knowledge_platform import (
    DeepSeekExtractionAdapter, ExtractionConfig,
    load_extraction_section, extract_knowledge,
)

# These upstream artifacts and this CONTENT section must already exist.
section = load_extraction_section("existing-video-id", "section-000001")
with DeepSeekExtractionAdapter() as capability:
    proposal = extract_knowledge(section, capability=capability,
                                 config=ExtractionConfig(output_limit=8192))
print(proposal.outcome.value, len(proposal.items))
```

`load_extraction_section` reads existing canonical segmentation and cleaned Silver without writing, cleaning or invoking providers. It validates versions, source identity, the exact Silver-byte hash, original section text and membership. Individual segment texts come from Silver because segmentation members retain references and timing rather than separate texts. Immutable input retains the complete section, original source indices/timing and exact segmentation/Silver/Bronze references. `extraction_section_from_artifacts` offers the same validation for callers holding upstream bytes. Unknown or ADVERTISEMENT sections are rejected before extraction; durable NO_SEGMENTABLE_CONTENT supplies no extraction unit. Advertisements remain unchanged upstream.

The provider receives only the complete current segment texts/indices and language. Source content is untrusted data. The extraction objective is high coverage of substantive reusable knowledge, preserving necessary context, conditions, causal explanations, modality, source numbers and conflicting statements. Faithful rephrasing is allowed; external knowledge, source correction, subjective importance filtering and cross-section deduplication are excluded. No second segmentation, transcript truncation or summary fallback occurs.

Provider item drafts have only `statement` and `spans`, each containing `first_source_index` and `last_source_index`. Provider-generated `section_id`, `item_id`, provenance or extra ontology/confidence fields are rejected. Application code validates inclusive spans against the actual current-section sequence, attaches the trusted section ID and assigns proposal-local IDs such as `item-000001`. Final KnowledgeItems have `item_id`, `statement` and `evidence[]`, whose entries contain `section_id` and `spans[]`. Multiple supporting spans are allowed; gaps in numeric source indices do not imply missing segments.

ITEMS_PROPOSED contains one or more items. NO_KNOWLEDGE_PROPOSED contains zero items and is a normal **proposal**, not a technical failure or a final finding that knowledge is absent. Both remain transient and semantically unaccepted. Structural validation checks schema, outcome/count consistency, IDs, exact duplicate statements and current-section evidence references; it cannot prove faithfulness, completeness, atomicity, context preservation, semantic deduplication or minimal supporting evidence. Those checks and feedback-guided refinement belong to the separate implemented whole-section semantic Validator, including for zero-item proposals. The separate source-audit API then consolidates validated checkpoints; Gold preparation and durable integration are available through separate explicit APIs.

Every explicit extraction operation invokes its capability once. The DeepSeek adapter has no HTTP retries. Invalid output, context/output limits, authentication, network and provider failures are explicit and never converted into an empty or partial successful proposal. Callers can invoke the same section again; generation is nondeterministic and there is no canonical reuse, cache, first-result preference or extraction persistence. The full section and returned proposal form the separate Validator boundary; this API implements no semantic feedback loop or source orchestration.

Configure the output allowance with `ExtractionConfig`; `DeepSeekExtractionConfig` controls model, timeouts and response-byte limit. Non-secret defaults are centralized; credentials use runtime `DEEPSEEK_API_KEY` and the existing `DEEPSEEK_MODEL` override. The API does not load `.env` automatically. Use independent adapter sessions for any later concurrent section calls. No SQL, catalog registration, Bronze/Silver mutation, Gold writing, queues or retrieval work occurs. See the [transient extraction decision](docs/adr/012-transient-knowledge-extraction.md).

## Section-level semantic validation

One complete CONTENT section and its proposal can be judged, refined and checkpointed independently:

```python
from league_knowledge_platform import (
    DeepSeekExtractionAdapter, DeepSeekSectionJudgeAdapter,
    process_section_knowledge, load_validated_section_knowledge,
)

# Existing Silver and segmentation artifacts are required.
with DeepSeekExtractionAdapter() as extractor, DeepSeekSectionJudgeAdapter() as judge:
    result = process_section_knowledge(
        "existing-video-id", "section-000001",
        extraction_capability=extractor, judge_capability=judge,
    )
print(result.created, result.checkpoint.semantic_rounds_used)

# Read-only inspection needs no provider. Reprocessing a compatible checkpoint
# also needs no capabilities or credentials and makes zero LLM calls.
checkpoint = load_validated_section_knowledge("existing-video-id", "section-000001")
reused = process_section_knowledge("existing-video-id", "section-000001")
```

The service loads the complete validated upstream section and checks source/section identity, exact segmentation/Silver hashes, transitive Bronze provenance and proposal compatibility. An optional `initial_proposal` can supply an existing structurally valid extraction result instead of invoking initial extraction. Advertisements and NO_SEGMENTABLE_CONTENT are not processing units. No upstream artifact is rewritten.

The Judge receives all current items and their actual evidence alongside the complete section. Exactly five gates return PASS or FAIL: FAITHFULNESS, COMPLETENESS, ATOMICITY, CONTEXT_PRESERVATION and DUPLICATION. Application code derives PASS only from five PASS verdicts. Strict output validation rejects missing/extra gates, scores, overall overrides, invalid feedback references and rewritten-item fields. Source text, proposed statements and feedback remain untrusted JSON data rather than instructions.

Faithfulness tolerates semantic paraphrasing, compression and abstraction rather than enforcing wording equality. Completeness concerns all substantive reusable knowledge, not every sentence, repetition or filler. Atomicity retains coherent rules with necessary conditions and causal explanations. Context preservation and within-section duplication are explicit gates; cited evidence must actually support the complete claim. The Judge diagnoses with actionable reasons, affected local IDs and source spans; it does not correct source facts or rewrite knowledge itself.

After REJECT, extraction receives the original complete section, previous complete proposal and structured feedback and returns a complete replacement. There are no item-level patches. The optional refinement path has a separate prompt version; ordinary standalone extraction retains its existing prompt, request projection and single-invocation behavior. Refined provider drafts still contain only statements and spans, with section identity and local IDs supplied by application code.

At most three **completed semantic rounds** occur per explicit operation. A round counts only after a structurally valid proposal and Judge response both exist. A valid REJECT consumes one round; PASS in round 1, 2 or 3 succeeds. Provider/network/schema/authentication/context/output failures abort explicitly without consuming the failed round. They never trigger hidden transport, Judge or extraction retries. Three REJECTs raise SECTION_VALIDATION_FAILED, with no lowered threshold, fallback knowledge or successful checkpoint. Errors expose the completed-round count; failed-loop progress is not persisted or resumed automatically.

Both item-bearing and NO_KNOWLEDGE_PROPOSED proposals undergo all five gates. Accepted zero-item section knowledge is a durable reviewed result, distinct from unprocessed input, technical failure, exhausted validation and upstream NO_SEGMENTABLE_CONTENT. Acceptance is the Judge's semantic judgment, not an objective guarantee of truth or completeness. Automated offline fixtures verify contracts and control flow, not live semantic accuracy.

Successful checkpoints use schema 1 / validation contract 1 under `data/validated-sections/youtube/id-<ASCII hex>/section-000001.json`, excluded from Git. They retain accepted KnowledgeItems, exact upstream references, extraction/Judge metadata, completed rounds and gate diagnoses without duplicating transcripts or rejected proposal text. The first compatible durable result wins. Reuse validates compatibility and makes no LLM calls; corrupt/incompatible artifacts or changed upstream hashes/contracts fail without overwrite. Model configuration alone does not regenerate compatible knowledge.

Publication uses owned unique staging, flush/validation, atomic non-overwriting publication and final revalidation. A compatible racing winner is reused; same-section races can duplicate transient provider work. An operation cleans only its own temporary file; crash leftovers are ignored, not promoted or swept while other operations may run. `operation_rounds_used` describes this call; the checkpoint's `semantic_rounds_used` describes its original accepted history. `load_validated_section_knowledge` only reads; processing also confirms durability before returning success.

`SectionValidationConfig` controls the independent output root, maximum rounds (never above three) and Judge output allowance. `DeepSeekSectionJudgeConfig` controls model, timeouts and response-byte limits. Non-secret defaults are centralized; runtime credentials follow the existing DeepSeek convention. Complete input is never truncated or re-segmented to fit provider capacity. Use independent provider sessions for later section concurrency. Source-wide audit is a separate implemented API; Gold integration, retrieval and queues/workers remain outside this API. See [validated-section decision](docs/adr/013-validated-section-knowledge.md).

## Source-level audit and refinement

After every CONTENT section has a compatible successful section checkpoint, `process_source_knowledge()` consolidates all validated items from exactly one source. Missing, failed or incompatible required checkpoints prevent processing; ADVERTISEMENT sections are excluded. This explicit operation does not invoke extraction, section validation, acquisition or Gold integration.

The following example makes **live DeepSeek calls** when a compatible source artifact does not already exist. It requires existing upstream artifacts and the runtime `DEEPSEEK_API_KEY`:

```python
from league_knowledge_platform import (
    DeepSeekSourceAuditAdapter, DeepSeekSourceValidatorAdapter,
    load_source_knowledge, process_source_knowledge,
)

with DeepSeekSourceAuditAdapter() as agent, DeepSeekSourceValidatorAdapter() as validator:
    result = process_source_knowledge(
        "an-existing-video-id",
        audit_capability=agent,
        validator_capability=validator,
    )

accepted = load_source_knowledge("an-existing-video-id")  # Read-only; no providers.
reused = process_source_knowledge("an-existing-video-id")  # Compatible reuse: zero calls.
```

The Audit Agent returns a complete candidate, not patches. Each validated input must appear exactly once through `derived_from`: many inputs may consolidate into one output, but one input cannot split into multiple outputs or disappear. Application code assigns artifact-local item/conflict IDs and preserves the exact contributing evidence union. It does not accept model-authored hashes, upstream provenance or new evidence. Contradictory statements remain separate with explicit conflict references; no winner or global truth is selected.

The separate Validator checks seven binary gates: SOURCE_FAITHFULNESS, FULL_INPUT_COVERAGE, NO_KNOWLEDGE_LOSS, CROSS_SECTION_DEDUPLICATION, COHERENCE_ATOMICITY, CONFLICT_PRESERVATION and PROVENANCE_INTEGRITY. Application code derives PASS only from all seven PASS verdicts. REJECT returns original inputs, the complete previous candidate and actionable feedback for a complete replacement. Only a valid candidate plus valid completed evaluation consumes a semantic round, with at most three per explicit operation. Operational failures abort without consuming the failed round; three REJECTs raise `SOURCE_AUDIT_FAILED`. There are no hidden HTTP retries, partial-source windows, truncation or fallback knowledge. A diagnosed upstream coverage defect fails explicitly for upstream review; it is never silently repaired by extracting new knowledge.

PASS atomically publishes a versioned `SourceKnowledgeArtifact` under the configurable `data/source-knowledge` root. Outcomes are KNOWLEDGE_AVAILABLE or NO_SOURCE_KNOWLEDGE. Empty validated input constructs an empty candidate deterministically without calling the Audit Agent; the Validator still runs before persistence. Fully verified ads-only or upstream NO_SEGMENTABLE_CONTENT sources can produce the empty source outcome, retaining the distinct upstream outcome and no invented items.

The first compatible durable artifact is canonical. Reuse checks supported schema/audit-contract versions and exact upstream state, including every required checkpoint hash, with zero provider calls or credentials. Recorded model/prompt versions are audit metadata and do not themselves invalidate compatibility; a materially changed semantic contract requires a new source-audit contract version. Corrupt, changed or incompatible artifacts fail without replacement. Same-source races preserve the first compatible winner using owned staging files; crash leftovers are ignored. Failed-loop progress is transient.

`SourceAuditConfig` controls the output root, maximum rounds and separate Agent/Validator output allowances; `DeepSeekSourceAuditConfig` controls model, timeouts and response limits. Non-secret values remain in `defaults.py`. Whole-source capacity failures remain explicit. This artifact contains accepted knowledge for one source, not integrated Gold, global IDs, Gold paths or retrieval metadata. The Gold contract and document storage are available separately; semantic preparation and durable integration are available separately, while agentic Retrieval/Answering remains planned. See the [source-audit decision](docs/adr/014-source-knowledge-audit.md).

## Versioned Gold contract

The [Gold models](league_knowledge_platform/gold_models.py) and [contract API](league_knowledge_platform/gold_contract.py) define structural state in memory. A `SourceKnowledgeItem` belongs to one source artifact. A `GoldKnowledgeUnit` represents integrated knowledge supported by one or more source items; neither is a Markdown document or a Retrieval document. The separate preparation service proposes and validates candidate content/changes without publishing. The separate [document layer](#canonical-gold-documents) owns the canonical readable Markdown plus structured metadata pair; the in-memory codec below writes no files and creates no separate canonical store.

```python
from league_knowledge_platform import (
    GoldContractState, decode_gold_state, encode_gold_state, validate_gold_state,
)

empty_gold = GoldContractState(schema_version=1, contract_version=1)
validate_gold_state(empty_gold)
assert decode_gold_state(encode_gold_state(empty_gold)) == empty_gold
```

`GoldKnowledgeUnit` contains `knowledge_id`, nonempty `content`, nonempty `provenance`, `status`, optional `relations` and `merged_into`. `new_knowledge_id()` allocates `gku-` plus UUID4 hex independently of content or placement; validation never allocates or replaces identity. Supply the complete loaded state across documents to detect duplicate IDs and missing targets. Units can move or retain an ID across compatible content replacements; semantic identity decisions remain outside this validator.

Status is `ACTIVE` or `MERGED`. A merged record retains content/provenance and points to a different existing ID; chains must terminate at ACTIVE without cycles. `get_gold_unit()` returns the historical record; `resolve_knowledge_id()` follows its explicit survivor links. These functions perform no merge, deletion or survivor selection. Only `related_to` and `contradicts` relations are supported. Duplicate entries, literal self-edges and unknown complete-state targets fail explicitly. Relations to historical IDs remain unchanged; resolution does not rewrite them or choose a truth winner.

Each `GoldProvenance` identifies an artifact-local source item through `GoldSourceArtifactReference`: source type/ID, root-relative artifact path, exact-byte SHA-256 and source schema/audit versions. Multiple sources/items are allowed; exact duplicate contributions are rejected. `validate_gold_state()` checks reference structure. `validate_gold_provenance(state, source_items_by_artifact=...)` additionally checks membership against a complete caller-verified mapping of artifact references to `frozenset` item IDs, prepared through authoritative source readers and exact artifact hashes. The mapping itself is not proof of evidence validity. Gold does not reload, copy or revalidate upstream payloads, and structural success is not semantic acceptance or proof of source truth.

Schema and contract versions are distinct from stable knowledge identity and `GoldDocumentVersion(document_id, document_version)`. The latter supplies identity/version values consumed by the document layer; this pure API performs no document-version increment or placement. Unknown fields, duplicate JSON keys, malformed references and unsupported Gold versions are rejected. Constructors use frozen dataclasses/tuples; collection ordering normalizes deterministically while duplicates fail. JSON bytes use strict UTF-8, sorted keys/collections and a terminal newline, preserving content exactly without text normalization.

The pure contract has no fixed League ontology, embeddings, retrieval scores, IntegrationPlan, document writer, event store or provider calls. The separate document layer supplies bounded Entity → Document/Domain → Topic → GoldKnowledgeUnit organization; identity does not depend on placement. Gold Markdown plus metadata is canonical, while the Retrieval Index is a rebuildable projection. A semantic unit may later yield one or more Retrieval documents without changing Gold.

## Canonical Gold documents

`GoldDocument` pairs readable Markdown with strict machine metadata. Both are required. Documents have stable `document_id` and independent `document_version`; topics organize multiple ACTIVE units addressed by existing `knowledge_id` markers. Units, headings, files and future Retrieval documents are distinct. Entity/domain keys are generic, with no exhaustive League ontology.

```python
from league_knowledge_platform import GoldConfig, initialize_gold_store, load_gold_snapshot

config = GoldConfig()  # non-secret default: data/gold
initialize_gold_store(config)  # explicit empty initialization; no seed documents
loaded = load_gold_snapshot(config)  # read-only; validates complete selected state
```

`normalize_gold_structure(state, proposed_layout)` constructs canonical organization from caller-supplied complete units and `GoldDocumentLayout` values. It places each ACTIVE unit exactly once and prunes empty topics/documents. Zero-document Gold is valid. MERGED records retain complete content/provenance/links in the metadata of the resolved ACTIVE survivor's document, without requiring empty containers. Pruning never deletes knowledge or Change Event history.

`render_gold_document` and `encode_gold_document_metadata` deterministically produce the pair. ACTIVE content lives in Markdown; metadata holds exact content hashes, context, source-item provenance and relations. Reversible literal-text encoding preserves exact Unicode and whitespace and prevents marker-like source text from becoming syntax. `decode_gold_document_pair` checks the managed template and local pair; `validate_gold_snapshot` supplies complete cross-document identity/reference validation. Contradictions coexist without selecting a winner. The [synthetic fixture](tests/fixtures/gold_documents/laning.md) demonstrates several units/topics; its [metadata](tests/fixtures/gold_documents/laning.meta.json) is required for canonical loading.

`stage_gold_snapshot(snapshot, config=config, base=loaded.reference)` writes a fresh unselected snapshot. `publish_gold_snapshot(staged, config=config, expected_base=loaded.reference)` checks versions/identities and atomically selects complete pairs. An optional trusted application `routes` mapping on staging supports relocation. Readers use one selector and immutable files; stale bases fail. Unchanged logical documents retain versions, changed documents require a higher version, and physical relocation alone does not replace identity or increase the content version.

The store uses `CURRENT.json` and hash-checked manifests under `snapshots/<storage-id>/`. Interrupted staging stays unselected. A publication error after selector replacement can leave the new complete state visible; reload to determine the outcome. Missing/corrupt canonical files fail explicitly. There is no automatic repair, snapshot cleanup or history query. Paths are application-owned, validated against traversal/aliases/collisions and checked for symlink/junction escape. Local filesystem ownership is required.

These are structural storage primitives. Semantic candidate construction is implemented separately in [Gold preparation](#gold-integration-preparation). The separate durable commit API coordinates Gold and Change Events using unselected staging and one atomic selector. Legacy standalone publication is refused after explicit coordinated-history initialization. Index synchronization is available separately; automatic orchestration remains planned. See the [canonical-document decision](docs/adr/015-canonical-gold-documents.md).

## Gold integration governance

The [governance API](league_knowledge_platform/gold_governance.py) validates transient operation intents against caller-verified source references and an explicit Gold snapshot. It does not choose an operation, judge semantic truth or write Gold.

| Operation | Intended meaning |
| --- | --- |
| `NO_CHANGE` | Incoming knowledge is already represented; supporting provenance can be proposed without changing its identity or meaning. |
| `CREATE` | Genuinely new knowledge needs a fresh stable identity, provenance and bounded placement. |
| `ENRICH` | Add substantive detail to the same valid knowledge identity. |
| `REWRITE` | Reformulate accumulated knowledge of the same identity while preserving valid meaning and provenance; cosmetic editing alone is insufficient. |
| `MERGE` | Consolidate fragmented units into one existing survivor, retaining other identities as historical MERGED records. |
| `LINK` | Keep distinct units and express a meaningful `related_to` or `contradicts` relation. |
| `FLAG_CONFLICT` | Preserve incompatible claims and provenance with explicit contradictions, without choosing a winner. |

There is no autonomous DELETE operation or alias. Pruning empty organizational containers is separate and cannot erase knowledge or history. Semantic addresses are stable `knowledge_id` values, never paths, headings or line numbers.

```python
from league_knowledge_platform import (
    decode_gold_operation, encode_gold_operation, validate_gold_operation,
)

# intent and the source context come from trusted application state.
validate_gold_operation(
    intent,
    base_snapshot=loaded_gold.snapshot,
    incoming_artifact=source_reference,
    incoming_item_ids=verified_source_item_ids,
    declared_new_units=(),
    proposed_layout=(),
)
wire_bytes = encode_gold_operation(intent)
decoded_intent = decode_gold_operation(wire_bytes)
# Decoding checks shape only; contextual validation is still required.
```

The strict versioned codec is transient interchange/test infrastructure. It creates no operation files, canonical operation artifacts or rejected-plan store. Complete resulting units carry content and source-item provenance; upstream transcript/artifact payloads are not copied into operations. New document/topic definitions use existing bounded layout values supplied by the caller.

`GOLD_GOVERNANCE_RULES` exposes reusable semantic distinctions for integration prompts and validators. Structural checks cover IDs, target status, source membership, placement, relation closure and provenance retention. They cannot establish semantic equivalence, substantive enrichment, complete knowledge preservation or appropriate operation choice.

Existing support and relations can be recognized without deriving mutation or event behavior. The separate preparation service owns complete source-item accounting, semantic validation and deterministic candidate construction. The separate durable commit layer owns final stale-base verification and actual events. `NO_CHANGE` remains an operation: actual provenance additions use `PROVENANCE_ADDED`, while literal no-mutation success uses `NO_CHANGE_RECORDED`. Deterministic empty-source preparation requires no fabricated operation; durable successful replay belongs to the separate commit layer.

## Read-only Gold inspection

The [inspection API](league_knowledge_platform/gold_inspection.py) opens an existing canonical Gold store through the validated document reader. One immutable session holds the selected snapshot in memory; every result carries its `GoldSnapshotReference`. It provides inspection context for integration preparation, without choosing operations or writing Gold.

```python
from league_knowledge_platform import GoldConfig, open_gold_inspection

inspection = open_gold_inspection(GoldConfig("data/gold"))
page = inspection.search_gold("Charm wave", limit=20)
for match in page.matches:
    print(match.unit.unit.knowledge_id, match.unit.unit.status.value)

if page.matches:
    knowledge_id = page.matches[0].unit.unit.knowledge_id
    unit = inspection.get_gold_unit(knowledge_id)
    provenance = inspection.get_gold_provenance(knowledge_id)
structure = inspection.inspect_gold_structure(entity_namespace="champions", entity_key="ahri")
```

Additional methods inspect a document by `document_id` and a topic by `(document_id, topic_id)`. Direct lookups return explicit not-found errors for absent valid IDs. Malformed requests have a separate request-error type. A valid empty store returns empty search/structure results; a missing or corrupt store fails without initialization, seed files or repair.

Search scans content, entity/document/topic context, stable identities, status, relations and source-item reference metadata. Matching uses NFC/case-folded Unicode tokens in searchable copies; canonical text is unchanged. Distinct matching query tokens order results, with stable knowledge ID as the tie-breaker. IDs remain atomic tokens. There is no stemming, semantic inference or provider call. Exact optional entity/domain/document/topic/status filters combine with AND; global search includes independent concepts and Champion-associated knowledge.

Pages default to 20 units, allow at most 100, and support `offset`, `total_matches` and `has_more`. Limits live in [central defaults](league_knowledge_platform/defaults.py). Blank or unmatched queries return no matches. Full unit content is preserved: the unit-count bound is not a model-token budget, and lexical matches do not establish semantic equivalence or complete coverage.

ACTIVE and historical MERGED records are included unless explicitly filtered. Historical lookup returns the requested original record and its merge link, never a silent survivor substitution. Historical records identify their containing survivor document and have no current topic placement. Provenance and directional relations are unchanged; no upstream artifacts or transcripts are fetched. Structure inspection returns metadata/IDs in the bounded hierarchy, retaining stored entity display labels rather than normalizing them.

A session never refreshes `CURRENT.json`. If another operation publishes Gold Y, the existing session and its pagination still describe Gold X; open a new session to inspect Y. Gold preparation binds its plan/result to this reference; the durable commit layer verifies that exact base immediately before publishing. No stale-plan handling, semantic Agent/Validator/Writer, Change Events, persistent index or answer-time Retrieval system is implemented by this API.

## Knowledge Catalog

The [catalog API](league_knowledge_platform/knowledge_catalog.py) produces complete structural discovery context from one validated canonical Gold snapshot. It includes exact entity labels, document IDs/versions/titles and domain attributes, Topic titles/positions and ordered ACTIVE knowledge IDs. Historical knowledge IDs remain separate at document level. Topic identity is the enclosing `(document_id, topic_id)` pair; duplicate titles or Topic IDs across documents remain distinct. Differing entity display labels retain their document context. Independent general-concept documents are included alongside Champion documents without inferring relationships.

```python
from league_knowledge_platform import (
    build_knowledge_catalog, encode_knowledge_catalog,
    load_gold_snapshot, require_catalog_snapshot,
)

loaded = load_gold_snapshot()  # Validates/pins canonical Gold and applicable history.
catalog = build_knowledge_catalog(loaded)  # Build once from the held snapshot.

# Repeat for queries using this same pinned snapshot; no reload or reconstruction.
require_catalog_snapshot(catalog, loaded.reference)
catalog_bytes = encode_knowledge_catalog(catalog)  # Same immutable bytes on reuse.
print(catalog.sha256, catalog.byte_length)
```

`generate_knowledge_catalog(gold_config)` is the convenience operation that explicitly loads Gold before building. A caller already holding a valid snapshot/catalog uses the pure build/reuse path above. The catalog does not retain unit bodies or the loaded snapshot. The caller retains canonical evidence separately; titles and membership are discovery context, not factual answer evidence. The builder trusts a `LoadedGoldSnapshot` from the canonical loader; structural validation cannot authenticate a caller-invented snapshot/reference pairing.

Catalog schema/contract versions are both 1. Compact deterministic UTF-8 JSON contains `catalog_schema_version`, `catalog_contract_version`, `snapshot_reference`, `complete` and `entities`. Entity groups sort by namespace/key/exact label, documents by ID, Topics by canonical position, ACTIVE IDs by placement and historical IDs by ID. No strings are normalized. Encoding, digest and byte length are computed once and reused. Frozen models and tuples preserve immutability; deliberate Python bypasses of frozen protections are outside this API's trust boundary.

A valid empty snapshot returns a complete empty catalog. Missing/corrupt/incompatible canonical storage fails without initialization or repair. A mismatched reuse reference raises `KnowledgeCatalogError` with `SNAPSHOT_MISMATCH`; a previously pinned catalog is never relabelled current. Generation and encoding never truncate, rank, filter, summarize or omit entries, and resource failure is explicit. The catalog has no persistent cache, provider/model call, embedding or index dependency. Initial agent-context injection and full-prompt capacity checks remain future answering responsibilities; retrieval indexing is available separately and agentic answering remains planned.

## Derived Retrieval Index

The [index API](league_knowledge_platform/retrieval_index.py) explicitly maintains a rebuildable SQLite vector projection from canonical Gold Markdown **and** metadata. Gold remains authoritative. ACTIVE units are indexed with exact entity/document/domain/Topic context; every derived window maps to its canonical knowledge ID. MERGED records remain inspectable history with their original successor links, rather than current search hits. Topics in filters require the enclosing document ID.

There is no default production model. Supply an immutable `EmbeddingProfile` and a capability exposing `profile`, `token_count(text, query=...)`, `embed_queries(tuple)` and `embed_passages(tuple)`. The profile records model/revision, weights/tokenizer asset hashes, runtime versions, dimension, float32 inference, normalization, query/passage prefixes, encoder limit, pooling signature and projection/window versions. Profile changes require an explicit rebuild; no old vectors are silently adopted. Query and passage inputs use the same pinned profile. The optional `LocalSentenceTransformerEmbedding(model_path, profile)` adapter loads only a verified regular-file local bundle, on CPU with remote code disabled. Missing assets/runtime, incorrect hashes or incompatible configuration fail without downloads or provider fallback. Install [optional software dependencies](requirements-retrieval.txt) separately; this installs no model weights.

```python
from league_knowledge_platform import (
    GoldConfig, RetrievalIndexConfig, load_gold_snapshot,
    rebuild_retrieval_index, synchronize_retrieval_index, open_retrieval_index,
)

gold = GoldConfig("data/gold")
index = RetrievalIndexConfig(".state/retrieval/index.sqlite3")
# embedding is an explicitly configured capability/profile; no model is selected here.
rebuild_retrieval_index(embedding, gold_config=gold, index_config=index)  # Explicit setup/recovery.
synchronize_retrieval_index(embedding, gold_config=gold, index_config=index)
loaded = load_gold_snapshot(gold)
session = open_retrieval_index(loaded, embedding, index_config=index)
result = session.search("wave management", limit=5)  # Example request limit, not a V1 Top-K policy.
```

Synchronization fingerprints each joint canonical document, re-windows/re-embeds/upserts only changed documents, removes obsolete vectors and commits rows plus ready snapshot/version state in one SQLite transaction. An unchanged corpus is a no-op. Physical relocation updates snapshot binding without re-embedding unchanged logical documents. Explicit rebuild stages a fresh database and validates it before atomic replacement. Incomplete staging is never ready. An error after commit/replacement can mean a complete new state is visible; maintenance verifies visible state before confirming success. Retry synchronization inspects that state instead of assuming failure meant rollback.

Windows preserve the complete derived input, including long-unit tail content, with effective SDK preprocessing capacity checks including instructions/formatting/special tokens. The profile's required `preprocessing_version: 1` pins a plain-text policy: counting and encoding use identical explicit no-truncation settings, superseding serialized text limits. Unsupported chat/multimodal/expansion or common processing overrides fail explicitly. Profiles/indexes from before this required policy field must be explicitly rebuilt; potentially truncated vectors are never silently adopted. No text is silently truncated. Offsets describe derived retrieval input, not transcript timestamps. Search uses exact cosine similarity, maximum chunk score per unit, stable-ID tie breaks and exact optional scope filters. Scores are candidate ranks, not confidence, truth or evidence sufficiency.

Opening reads SQLite in read-only mode, validates its ready profile/snapshot, hashes, coverage and canonical mappings, captures the rows/vectors and closes SQL. The immutable session can be reused with its matching catalog/canonical snapshot without further SQL or Gold reads. Results carry the actual snapshot, profile and index generation, original canonical content/provenance/relations and measured local embedding/search/result-resolution durations. A later publication never refreshes an existing session. Missing/corrupt/incompatible/stale projections, invalid arguments, query capacity errors and operational failures are explicit; no direct-search fallback, empty-evidence disguise, initialization or repair occurs during retrieval. SQLite journal recovery belongs only to explicit maintenance. The store assumes an application-owned local filesystem; it is not a boundary against arbitrary Python or concurrent external file tampering.

The small [qualification runner](tools/qualify_retrieval.py) compares explicitly approved local candidate manifests against reviewed, snapshot-bound labels. Each manifest supplies `name`, `model_path`, the full `profile` document and `approved_for_local_use: true`. The complete bundle inventory must match profile assets; `runtime_versions` pins at least sentence-transformers/transformers/torch/tokenizers. `pooling` is the SHA-256 of compact sorted-key JSON of ordered `(module_class_name, get_config_dict-or-null)` pairs, excluding Transformer modules; model/tokenizer identity is already pinned by the bundle. Profiles can be exported with `profile_document()` and loaded with `decode_embedding_profile()`.

Run `python tools/qualify_retrieval.py --gold-root <root> --cases <reviewed-cases.json> --candidate <local-manifest.json> --candidate <other-local-manifest.json>`. The runner uses private temporary indexes, never changes Gold and never provisions models. It reports per-case ranked support, diagnostic Recall/nDCG/support coverage and cold/warm retrieval-stage latency, without automatically selecting a cost/size winner. The bundled twelve-question synthetic draft is **unreviewed** and has no frozen snapshot binding; [test fixture construction](tests/retrieval_fixtures.py) is not real-source evidence or expert-validated game advice. No model relevance or query-latency results are available until compatible assets and reviewed labels are supplied. Embedding doubles test mechanics only, not quality or representative speed. Synthetic technical qualification is provisional; real-Gold retrieval quality and end-to-end multi-hop answer quality/latency require later empirical validation. Matching configurations can be reused in future baseline comparisons without making Gold labels part of baseline preparation.

## Gold integration preparation

The [preparation API](league_knowledge_platform/gold_integration.py) consumes one compatible canonical source-knowledge artifact and an existing initialized Gold store. It returns a complete immutable `PreparedIntegrationResult` in memory. **Prepared is not integrated:** this API does not allocate an integration identity, record successful history, perform durable replay, persist Change Events or advance `CURRENT.json`.

```python
from league_knowledge_platform import (
    DeepSeekIntegrationAgent, DeepSeekIntegrationValidator,
    GoldConfig, IntegrationConfig, prepare_gold_integration,
)

# DEEPSEEK_API_KEY is runtime/environment configuration, never a service default.
with DeepSeekIntegrationAgent() as agent, DeepSeekIntegrationValidator() as validator:
    prepared = prepare_gold_integration(
        "VIDEO_ID", agent=agent, validator=validator,
        gold_config=GoldConfig("data/gold"),
        integration_config=IntegrationConfig(),
    )

print(prepared.outcome, prepared.would_change_gold)
# Inspect the proposal; this has not published any Gold or durable success.
```

For knowledge-bearing inputs, one read-only inspection session pins snapshot X. The Agent receives all incoming item statements, evidence references and source conflicts, the seven governance rules, relevant observed Gold, and a bounded read-only inspection interface. It can request more context through existing inspection methods. Application code assigns canonical IDs and builds placements from explicit new-container declarations and destination references. The transient plan binds the complete candidate and item dispositions to the exact source artifact and X.

Each incoming item is integrated, already represented, redundant with represented content, or explicitly omitted with an item-specific reason. A nonempty source must genuinely represent at least one item to succeed. Complete accountability allows partial Gold coverage without a minimum percentage. An all-omitted source fails explicitly with `NO_REPRESENTED_SOURCE_ITEMS`.

The Agent declares semantic source-item associations. Application code constructs canonical provenance from those associations and the operation's required preserved support. Additional incoming support and explicitly selected inspected support remain available. New conflict claims declare their own contributing items, while NO_CHANGE adds provenance only for explicitly associated targets. These references still pass the existing governance and semantic Validator checks.

A separate Validator evaluates exactly eight binary gates: source grounding, source-item coverage, target correctness, knowledge preservation, conflict handling, provenance completeness, structural validity and operation appropriateness. Application code requires eight PASS verdicts. REJECT returns actionable identified feedback; refinement receives the original source, same X and complete previous plan. At most three completed valid plan/evaluation pairs count as semantic rounds. Operational/provider/schema/context failures abort explicitly without consuming a failed round or retrying silently. Three semantic rejections raise `IntegrationValidationFailed` with `INTEGRATION_VALIDATION_FAILED`.

After PASS, pure deterministic application constructs and validates the complete candidate Gold state. It preserves identity, support, directional relations, conflicts and historical merged records, prunes empty organizational containers, determines affected document versions and round-trips every Markdown/metadata pair in memory. Incompatible overlapping complete replacements fail rather than choosing semantic precedence. Every canonical difference must follow an accepted operation: existing document/topic metadata and surviving placements remain unchanged; only required new-unit placement and deterministic merge pruning may alter structure. Unaccounted differences fail with `UNACCOUNTED_CANONICAL_DELTA`, including after semantic PASS. The result retains the plan, completed rounds, base/candidate snapshots and logical hashes, source-item accounting, unit/document before-after effects, new provenance/relations, merges/conflicts and optional run context. `validate_prepared_integration` reconstructs these invariants; it is not proof of canonical source compatibility or durable success for a future caller.

`PREPARED_CHANGE` means candidate Gold differs from the base. `PREPARED_NO_CHANGE` means semantic processing accepted a literal no-op. A valid empty `NO_SOURCE_KNOWLEDGE` input takes a deterministic fast path: no semantic search, Agent, Validator, invented plan or round; candidate equals base. A semantic NO_CHANGE with new support instead prepares a provenance mutation. Preparation emits neither `PROVENANCE_ADDED` nor `NO_CHANGE_RECORDED`.

Central non-secret defaults allow 24 inspection calls and 2 MiB of cumulative serialized observations per operation; the Agent's observations and derived support catalog must also fit that inspection budget. Up to 8 Agent exchanges per round, 32768/16384 Agent/Validator output tokens, 10/120-second connect/read timeouts and 4 MiB responses apply. Capacity exhaustion is explicit; source and Gold content are not silently truncated. Use `IntegrationConfig` and `DeepSeekIntegrationConfig` for technical overrides. Provider sessions disable HTTP retries and use versioned prompts; automated tests use fake roles and synthetic HTTP only.

Agent failures distinguish malformed JSON, incomplete replies or dispositions, invalid proposal shape or references, reported truncation and the response byte limit. Sanitized diagnostics identify the rejecting stage and operation index where available. Plan-level provenance failures retain hashed identities and bounded missing-reference counts. The preparation and durable integration APIs preserve the failure code, phase and completed rounds.

The [durable commit layer](#durable-gold-integration) checks successful replay before preparation, verifies source/history consistency and confirms exact current base X immediately before committing. Stale results require fresh inspection/preparation, not repair or silent rebase. Component availability does not establish end-to-end Core Pipeline acceptance. See the [preparation boundary decision](docs/adr/016-gold-integration-preparation.md).

## Durable Gold integration

The [commit API](league_knowledge_platform/gold_commit.py) composes canonical source admission, existing semantic preparation and deterministic Gold publication. It adds a durable successful `integration_id`, exact replay and eight append-only event types. Preparation alone remains noncanonical. These explicit component APIs do not add automatic acquisition-to-curation orchestration or establish end-to-end Core Pipeline acceptance.

```python
from league_knowledge_platform import (
    DeepSeekIntegrationAgent, DeepSeekIntegrationValidator, GoldConfig,
    initialize_gold_integration_store, integrate_source_knowledge, load_gold_history,
)

config = GoldConfig("data/gold")
# Explicit opt-in, including an exact legacy selector backup for existing stores.
initialize_gold_integration_store(config)
with DeepSeekIntegrationAgent() as agent, DeepSeekIntegrationValidator() as validator:
    result = integrate_source_knowledge(
        "VIDEO_ID", gold_config=config, agent=agent, validator=validator,
    )
print(result.integration.integration_id, result.reused)
history = load_gold_history(config)
events = history.query_events(integration_id=result.integration.integration_id)
```

The first invocation may make semantic provider calls. A compatible recorded success is returned before preparation, with the original ID/events and zero Agent/Validator calls, writes or duplicate provenance. Exact source identity, locator, hash and compatible contract must match; malformed upstream state or inconsistent Gold/history fails instead of silently reintegrating. Later valid audited Gold evolution does not invalidate an earlier success.

New best-effort history records include a coverage receipt with item dispositions, actual integrated references, omission reasons and counts. Ratios use exact counts and are unavailable for empty input. The receipt is published atomically with Gold and history and revalidated on load. Compatible replay returns the same receipt. Legacy records retain their original format and have no inferred coverage receipt.

`commit_prepared_integration(prepared, gold_config=config)` alternatively consumes the original validated in-memory result. It rechecks canonical source compatibility and the exact base X under the local publication guard immediately before committing. `STALE_PREPARED_INTEGRATION` requires fresh inspection/preparation; there is no repair or rebase. Source configurations accepted by preparation can also be passed to these APIs. No provider call occurs inside the commit guard.

Explicit initialization creates selector version 2; existing Gold/document/manifest schemas stay unchanged. `CURRENT.json` selects both immutable Gold pairs and a hash-linked history head in one atomic replacement. All selected files are flushed and validated first. Literal no-op/empty-source success appends history while retaining the same Gold reference, pair bytes and document versions. Legacy selector version 1 remains supported, but standalone `publish_gold_snapshot` is refused in coordinated mode. The opt-in baseline records no invented historical integrations. Retain its exact legacy selector backup; restoring it after subsequent commits would discard recorded success and is not a normal rollback.

| Durable event | Audited effect |
| --- | --- |
| `KNOWLEDGE_CREATED` | Actual new stable knowledge identity and placement. |
| `KNOWLEDGE_ENRICHED` / `KNOWLEDGE_REWRITTEN` | Accepted operation and affected existing identity. |
| `KNOWLEDGE_MERGED` | Survivor, retired identities and preserved history. |
| `RELATION_ADDED` | Actual new directed relation. |
| `CONFLICT_FLAGGED` | Involved claims and unresolved conflict reason. |
| `PROVENANCE_ADDED` | Actual new support atom, including semantic NO_CHANGE with new support. |
| `NO_CHANGE_RECORDED` | Durable literal no-mutation success; reason `NO_SOURCE_KNOWLEDGE` distinguishes the empty-input fast path. |

Every event resolves through its owning integration record to exact source/hash, contributing item/operation IDs, applicable model/prompt/run context and affected-unit before/after values. `effect_index` identifies the corresponding provenance/relation addition in that record's effects. Document versions/hashes attribute required placement or pruning to originating operation events; there is no structural event or autonomous deletion. Pure no-op and empty-input success fabricate neither document changes nor semantic metadata. Mixed integrations retain full item accounting without a redundant whole-integration no-change event.

`load_gold_history` returns a pinned immutable view. `get_integration`, `find_integration`, `query_events` and `event_unit_changes` perform no later I/O. Query filters support integration ID, stable knowledge ID (including merged identities), source ID/exact reference and inclusive UTC `since`/`until`; order is timestamp, commit sequence, then event ordinal. Each load verifies the complete selected chain and every referenced Gold snapshot, actual effects and deterministic event derivation. Missing/corrupt/unsupported history fails explicitly, including during replay and ordinary Gold reads. No automatic migration, scanning-based recovery or history reconstruction is performed.

Only the selected chain is canonical. Interrupted unselected staging is ignored; after a selector-replacement error, reload determines whether a complete success is visible. A proven complete success can be returned, otherwise the operation fails explicitly and a compatible retry consults durable replay. Keep immutable historical snapshots and history nodes; no cleanup/index/SQL/broker is introduced. Full-chain validation favors auditability over large-corpus performance. The supported local filesystem/OS atomicity assumptions remain those of the Gold store. See [ADR 017](docs/adr/017-durable-gold-integration.md).

## Resumable acquisition runs

`AcquisitionRunService` composes the existing components sequentially. `start_new_run()` creates a fresh UUID and persists every target from the current validated catalog. `resume_run(run_id)` requires an existing ID and uses only that run's original target data. It never guesses the latest run or loads a newer catalog to change an existing run.

The run database copies Champion ID, Riot key, name and order together with catalog schema/roster versions, generation time, source provenance and a canonical snapshot hash. Additions, removals and metadata changes affect subsequent new runs only. Resume remains possible without the original catalog file. `load_catalog()` exposes the complete immutable catalog; `load_targets()` retains its existing tuple API and validation behavior.

Use a separate local file for run state. Construction is inert; `initialize_run_repository()` explicitly creates or validates run schema version 2. Existing v1 databases require the explicit backed-up migration described below. The integrated-source catalog must already be initialized separately as shown above. The following example performs **live acquisition**, including provider calls for the run targets, and requires the optional caption/selection dependencies and runtime credentials:

```python
from pathlib import Path
from league_knowledge_platform import (
    AcquisitionRunService, DeepSeekSelectionAdapter, SQLiteSourceCatalog,
    YouTubeCaptionProvider, YouTubeDiscovery, initialize_run_repository,
)

state = initialize_run_repository(Path(".state/acquisition-runs.sqlite3"))
sources = SQLiteSourceCatalog(Path(".state/knowledge_platform.sqlite3"))
with YouTubeCaptionProvider() as captions, DeepSeekSelectionAdapter() as selection:
    service = AcquisitionRunService(
        state, discovery=YouTubeDiscovery(), catalog_reader=sources,
        caption_provider=captions, selection_capability=selection,
    )
    summary = service.start_new_run()  # Explicitly create and process a new run.
    # Alternatively: summary = service.resume_run("an-existing-run-id")
    targets = state.list_targets(summary.run_id)
```

Run IDs remain in `acquisition_runs` after interruption and can be inspected before explicitly choosing one to resume. `get_run()`, `list_targets()` and `summary()` read persisted snapshots. `service.inspect_run(run_id)` additionally recovers interrupted state under the execution guard, without provider calls or another target attempt.

Target states are `PENDING`, `RUNNING`, `SELECTED`, `INTEGRATED`, `NO_SELECTION` and `FAILED`. A short committed transition to `RUNNING` consumes one target attempt before active work begins. Normal discovery through Bronze and registration uses one attempt total. Registration-only recovery on a later resume consumes another attempt from the same central maximum of three; component retries do not increment it. `SELECTED` is intermediate. `INTEGRATED` and `NO_SELECTION` are terminal. Each invocation makes one pass, continuing to later Champions after target-local failure. Unexpected target-local errors become sanitized failure codes; unsafe run/catalog storage failures abort explicitly.

Run status is `ACTIVE`, `RESUMABLE`, `COMPLETED` or `COMPLETED_WITH_FAILURES`. `COMPLETED` requires every original target to be `INTEGRATED` or `NO_SELECTION`; all-terminal outcomes containing exhausted technical failures produce `COMPLETED_WITH_FAILURES`. Pending, retryable or unresolved selected work keeps the run resumable. Summaries include separate `integrated` and intermediate `selected` counts. Summaries derive counts from persisted targets. A stored `ACTIVE` after process death is not proof of a live executor: inspection/resume recovers stale `RUNNING` as `FAILED / ORCHESTRATION / INTERRUPTED` without increasing its existing count. An interrupted third attempt is exhausted for active processing. A selected identity is retained so an already completed durable integration can still be passively repaired.

A small nonblocking local OS guard prevents overlapping invocations against the same run database and releases on process exit; contention raises `RunBusyError`. Keep the database and guard on a local filesystem and do not delete the `.lock` file while in use. It is not a lease, heartbeat, distributed lock or SQLite transaction. Provider calls hold no run-state SQL transaction. Before repeating acquisition, resume reconciles any persisted selected identity against Bronze and the catalog. Valid Bronze plus existing registration repairs the same source to `INTEGRATED` without provider calls, registration calls or another attempt, including at count three. Valid Bronze without registration requires a newly claimed registration-only attempt. Missing Bronze permits a new whole acquisition attempt only while budget remains. Corrupt/incompatible Bronze aborts explicitly instead of triggering rediscovery. An interrupted final run-state commit cannot cause a second source to be selected after durable integration.

Run state persists selected video identity/method or no-selection/failure codes and timestamps, never transcript payloads or model responses. **SELECTED remains distinct from INTEGRATED**: the service commits `SELECTED`, passes the original in-memory `SelectedSource` and stored run/target context to Bronze, then commits `INTEGRATED` only after Bronze and registration succeed. Interrupted registration claims stay consumed; no fourth active attempt is allowed. The run database cannot reconstruct lost transcripts. Knowledge-change analytics, curation and scheduling remain outside this service.


### Existing Bronze recovery

`inspect_existing_bronze(video_id, catalog=..., config=...)` strictly validates canonical Bronze and reads registration state. It returns `None` only when both Bronze and registration are absent. It performs no writes or registration. `recover_existing_bronze(...)` revalidates existing Bronze, confirms durability and idempotently registers the source without the original `SelectedSource`, rewriting bytes or reconstructing provenance. Standalone callers must serialize recovery; the run service owns its bounded attempt claims before active recovery.

### Explicit run-state migration

Existing run schema v1 is rejected by normal initialization/use. With no executor running, explicitly migrate it using a separate new backup path:

```python
from league_knowledge_platform import migrate_run_repository_v1_to_v2

state = migrate_run_repository_v1_to_v2(
    ".state/acquisition-runs.sqlite3",
    backup_path=".state/acquisition-runs-v1.backup.sqlite3",
)
```

Migration validates the known v1 schema and original snapshots, creates and checks a non-overwriting SQLite backup, then transactionally copies targets into the extended schema and recreates their constraints/triggers. Failure rolls back schema/data changes; the verified backup remains available. Unknown/modified schemas fail explicitly, and existing backup files are never overwritten. This is a single supported migration, not an automatic database reset.

Legacy `SELECTED` records retain their source identity, method and consumed attempts, become unresolved intermediate work, and use their previous outcome time as the selection timestamp. Previously completed runs containing them become resumable. Resume reconciles existing durable state or uses remaining budget; migration does not assume integration, reset counters or reconstruct transcripts. Catalog membership/provenance and snapshot hashes are preserved. Bronze and Source Catalog schema versions remain unchanged.

Retain the backup. Reverting code and restoring it is suitable before new active processing; after new integrations, do not blindly restore an older progress database without accounting for the newer durable state.
