# Architecture

The Knowledge Platform implements incremental source preparation and canonical Gold integration, with query-time Retrieval V1 developing in parallel with pending live Core acceptance. League of Legends is the experimental domain. Research prioritizes the complete-system comparison against a strong out-of-the-box product (RQ1), then agentic preparation versus same-corpus fixed-size chunking (RQ2). Generic preparation is conditional deferred RQ3. These are unproven hypotheses; the experiment view below does not change the accepted implementation contracts.

## V1 acquisition and compilation flow

The architecture has three separate views. Source Acquisition integrates selected transient sources into Bronze through resumable orchestration. Explicit deterministic Silver cleaning and semantic logical segmentation are implemented at persisted artifact boundaries. Standalone section extraction produces transient proposals, section validation publishes durable checkpoints, and source audit produces canonical one-source knowledge. Validated Gold preparation and durable Gold commit/history are implemented as explicit operations; end-to-end Core Pipeline acceptance and the comparative experiment remain pending. These views preserve the existing Bronze/Silver/Gold responsibilities and local-first design.

| View | Current status |
| --- | --- |
| [Source Acquisition](#source-acquisition) | Implemented target loading, discovery, integrated-ID lookup, filtering/refill, metadata ranking, transient transcripts, absolute quality assessment, deterministic gating, conditional comparison, and run-integrated Bronze persistence/registration |
| [Agentic Knowledge Curation](#knowledge-layers-and-curator) | Implemented Silver cleaning/segmentation, extraction, validated checkpoints, source audit, Gold storage/governance and read-only inspection; implemented semantic Gold preparation, candidate construction and durable commit/history |
| [Experimental Evaluation](#planned-comparative-evaluation) | Planned RQ1 practical out-of-the-box comparison and RQ2 same-corpus fixed-size comparison; RQ3 deferred |

Manually initiated sequential run orchestration is implemented through Bronze persistence and source registration, with its own SQLite progress database and immutable target snapshots. The integrated-source catalog remains separate. Run progress coordinates the existing Bronze API but remains separate from artifact storage. Curation through durable Gold is available through explicit operations beyond the acquisition run. Broader operational SQL responsibilities remain planned.

## Source Acquisition

Riot Games Data Dragon establishes the authoritative Champion target universe through a committed, versioned local catalog; target loading needs no runtime Riot request. YouTube supplies the public V1 educational source pool. Its video/transcript content contains the unstructured source knowledge; discovery metadata supports candidate collection and ranking. The target catalog is not a pre-structured knowledge base.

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
    W --> PS["Persist intermediate SELECTED"]
    PS -- "Original in-memory SelectedSource" --> B["Atomic selected-source Bronze persistence"]
    B -- "Durable file validated" --> IC["Idempotent integrated-source registration"]
    IC --> IT["Persist terminal INTEGRATED"]
```

The initial target catalog lists all Champions without enumerating Champion × Role combinations. Run orchestration attempts every original target, resumes across sessions, and integrates at most one source per target/run. The same target attempt passes its selected source directly to Bronze and completes only after registration. A Champion is never permanently complete. Role-specific and reusable general knowledge can emerge from content; systematic general-concept acquisition remains future scope.

For each target, collection seeks 20 unique unseen candidates and returns at most 20, refilling after integrated-ID filtering and cross-page deduplication until enough are found or search is exhausted. Normal absence of a usable source is a persisted `NO_SELECTION`, not a technical failure. Duration is an eligibility filter only; popularity/recency ranking returns up to three candidates. Available English transcripts are acquired transiently, retaining original candidate identity and segment timing/provenance. Technical transcript-acquisition errors abort that target attempt before source selection; later Champions can continue.

The implemented semantic stages are separate capabilities behind a provider-independent interface, with a DeepSeek adapter. Explicit allowlists serialize only target ID/name and video IDs/full transcript texts in canonical video-ID order. Neither stage receives popularity, recency, ranking scores, discovery order, channel popularity, or original shortlist rank. Both use complete available transcripts without silent truncation, summarization, or semantic pre-filtering.

**Stage 1 — absolute assessment:** Each transcript is assessed independently for target relevance, educational substance, usability, and whether noise dominates. Validated structured attributes enter application code. The rule is `target_relevant AND educational_substance AND transcript_usable AND NOT noise_dominates`. Thus **LLM semantic judgement → structured assessment → deterministic application rules → PASS / REJECT**. Semantic judgments themselves are not guaranteed deterministic or correct.

**Branching:** Zero acquired transcripts produces normal `NO_SELECTION` without an LLM call. After the quality gate, zero PASS also produces `NO_SELECTION`; one PASS selects that source directly; two or three PASS invoke Stage 2.

**Stage 2 — relative comparison:** Only passing transcripts are compared for target relevance, educational usefulness, information density, clarity/explanatory value, useful breadth/depth, and noise. Fresh request objects and messages exclude Stage-1 assessments, booleans, codes, and rationales. The chosen ID and complete assessment coverage are validated against the passing set. No weighted numeric formula is introduced.

Each semantic stage permits at most three total attempts for recoverable failures or invalid output, reusing unchanged inputs. Unrecoverable errors fail explicitly without consuming unnecessary retries. Technical inability to complete selection yields `SELECTION_FAILED`, not `NO_SELECTION` or a fallback winner. A Stage-2 failure does not repeat successful quality assessment or restart acquisition. All results, assessments, and transcripts remain transient. Only a successfully selected source is eligible for the Bronze integration API; it does not itself persist or register a source. See the [selection API overview](../README.md#source-quality-assessment-and-selection).

## Knowledge layers and curator

Bronze persistence is implemented and invoked directly by acquisition runs. A separate [Silver cleaning API](../README.md#silver-transcript-cleaning) reads canonical Bronze, applies only NFC/whitespace normalization and publishes a versioned canonical cleaned transcript. It preserves every existing segment's index, order and timing, including segments whose cleaned text is empty. No semantic advertisement/noise removal, synthesis or logical segmentation occurs. No provider calls or database changes are needed; acquisition-run orchestration does not invoke cleaning automatically.

Silver includes source, acquisition and track metadata, plus the canonical relative Bronze reference and SHA-256 of the exact input bytes. Strict validation and material comparison make compatible repeats byte-preserving; conflicts fail without replacement. Schema and cleaning-rule versions are explicit. Runtime Unicode version is diagnostic provenance only and cannot independently reject equivalent content. Future material normalization changes require an explicit cleaning-rule version change. Staging and non-overwriting atomic publication reuse the local filesystem mechanisms; Bronze remains read-only.

The separate [semantic segmentation API](../README.md#semantic-silver-segmentation) is the single SEGMENT stage. An LLM proposes contiguous boundaries over indivisible Silver segments and only CONTENT/ADVERTISEMENT kinds. Deterministic validation checks complete exactly-once ordered coverage, permitting inherited index gaps and caption overlaps. Application code derives section text, member provenance and enclosing timing from all members. Clear ads are retained; mixed or ambiguous substantive material remains CONTENT. No titles, summaries, content rewriting or semantic section-size rules are introduced. Structural validation does not prove semantic coherence or classification accuracy.

One application-owned budget permits at most three capability invocations, including transport and invalid-response failures, with concrete structural feedback and no HTTP retries. Full-source requests never fall back to fixed-size or technical-window segmentation. Non-overwriting atomic persistence records SEGMENTED or deterministic NO_SEGMENTABLE_CONTENT with zero sections/calls. Compatible canonical results are reused without inference; corrupt/incompatible results fail without overwrite. Original Silver/Bronze bytes remain unchanged. Exact Silver hash/reference, original indices/timing, upstream provenance and bounded provider/model/prompt/attempt metadata are retained. These explicit local APIs do not add automatic acquisition-to-preparation orchestration or async workers.

The standalone [Knowledge Extraction API](../README.md#transient-knowledge-extraction) now implements EXTRACT for one complete validated CONTENT section. It reconstructs member texts from the exact referenced Silver input, while retaining indices, timing and upstream hashes. The model returns only statements and spans; application code checks current-section bounds, attaches trusted section identity and assigns local item IDs. One invocation produces transient ITEMS_PROPOSED or NO_KNOWLEDGE_PROPOSED. Neither outcome is semantically accepted, canonical or persisted. Deterministic schema/reference checks do not establish semantic grounding, completeness or duplicate-free knowledge. Advertisements are rejected before provider calls and remain durable upstream; NO_SEGMENTABLE_CONTENT supplies no extraction unit. No semantic retry loop, source orchestration or upstream mutation is introduced.

The separate [section-validation API](../README.md#section-level-semantic-validation) now judges one complete section, all items and their cited evidence through five binary gates. Application code derives PASS only from five PASS verdicts. Rejection supplies actionable structured feedback for complete re-extraction; at most three completed valid proposal/Judge pairs consume semantic rounds, with no hidden retries. Operational failures abort without consuming the failed round. Zero-item proposals receive the same full-section Completeness review. PASS publishes a versioned durable per-section checkpoint, including accepted-empty results, with exact upstream references and compact round/model metadata. Compatible first durable results are reused without LLM calls; corrupt/incompatible results are never silently replaced. Standalone extraction stays transient and single-invocation. See the [validated-section decision](adr/013-validated-section-knowledge.md).

The separate [source-audit API](../README.md#source-level-audit-and-refinement) loads the authoritative CONTENT set and every compatible successful section checkpoint before processing. An Audit Agent consolidates a complete candidate with exactly-once contributor accounting. Application code attaches trusted evidence and lineage; a separate seven-gate Validator checks fidelity, coverage, retained meaning, deduplication, coherent units, preserved conflicts and provenance. REJECT supplies feedback for complete replacement within at most three completed semantic rounds. Provider/schema/resource failure aborts without a failed round; upstream coverage defects escalate rather than triggering extraction. Empty inputs construct a candidate without the Agent but still require Validator PASS. Successful KNOWLEDGE_AVAILABLE or NO_SOURCE_KNOWLEDGE artifacts retain exact upstream hashes, local identities and bounded round metadata. Schema, exact upstream state and audit-contract version govern reuse; recorded model/prompt versions are metadata. See the [source-audit decision](adr/014-source-knowledge-audit.md).

Read-only Existing-Gold inspection, semantic preparation, deterministic candidate construction and durable integration commit/history are implemented. SourceKnowledgeArtifact is canonical knowledge for one source, not integrated Gold. Same-section/source races may duplicate provider work but atomic publication preserves one compatible winner; owned staging cleanup never deletes another operation's file. Failed-loop progress is not durably resumed, and no automatic preparation orchestration or worker infrastructure is introduced. Gold preparation uses inspection to propose governed changes and constructs a validated candidate; the separate commit API owns durable success. See [curation](../README.md#agentic-knowledge-curation).

```mermaid
flowchart TD
    S["Persisted Bronze Source"] --> B["Deterministic NFC and Whitespace Cleaning"]
    B --> SC["Durable Silver Cleaned Transcript"]
    SC --> LS["Semantic Logical Segmentation and Structural Validation"]
    LS --> SR{"Durable Processing Outcome"}
    SR -- SEGMENTED --> SS["Source-Faithful CONTENT and ADVERTISEMENT Sections"]
    SR -- NO_SEGMENTABLE_CONTENT --> NS["Terminal: no extraction"]
    SS -- "Validated CONTENT" --> E["Knowledge Extraction: transient proposals"]
    E --> V["Section Semantic Validation and Corrective Feedback"]
    V -- "Needs correction" --> E
    V -- "Five PASS" --> CP["Durable ValidatedSectionKnowledge"]
    CP --> AU["Source-Level Audit and Seven-Gate Validation"]
    AU --> SK["Canonical SourceKnowledgeArtifact"]
    NS -. "Explicit empty-source audit" .-> AU
    SK --> K["Read-only Existing-Knowledge Inspection"]
    K --> I["Integration Agent: complete plan"]
    I --> A["Eight-gate Integration Validator"]
    A -- "Needs correction" --> I
    A -- "Eight PASS" --> W["Deterministic candidate Gold construction"]
    W --> P["Noncanonical prepared result bound to X"]
    P --> C["Durable commit: exact-base check and history"]
    C --> G["Updated Canonical Gold Knowledge"]
    G -. "Existing knowledge for later integrations" .-> K
```

| Component | Responsibility | Durable output |
| --- | --- | --- |
| Bronze | Retain only the admitted source's raw transcript and available provenance. | Selected source material and source identity. |
| Silver | Deterministic NFC/whitespace cleaning followed by the single semantic boundary/kind proposal and deterministic partition validation. | Versioned cleaned transcripts and durable logical-section/empty outcomes, preserving source content and provenance. |
| Knowledge Curator | Process one Silver source at a time after inspecting relevant existing Gold knowledge. | Governed changes or a recorded no-change outcome. |
| Gold | Maintain current structured League knowledge in an adaptive, versioned Markdown Knowledge Wiki. | Canonical knowledge with provenance and visible contradictions. |

### Gold contract and canonical document persistence

The implemented [Gold contract API](../README.md#versioned-gold-contract) provides immutable structural models and a pure versioned codec. SourceKnowledgeArtifact contains accepted knowledge from one source; GoldKnowledgeUnit has global identity and can reference multiple contributing source items. A Gold unit is distinct from a Markdown file, topic and Retrieval document. The separate preparation service proposes and validates synthesis without publishing it. The separate [document API](../README.md#canonical-gold-documents) renders, validates and persists canonical Markdown plus structured metadata without implementing those semantic decisions.

```mermaid
flowchart LR
    S["Canonical one-source artifacts"] --> P["Validated candidate preparation"]
    P -- "Durable coordinated commit" --> U["GoldKnowledgeUnit contract"]
    U --> M["Canonical Markdown plus metadata"]
    M --> R["Derived retrieval passages"]
```

Knowledge IDs are independent of text, paths, topics and embeddings. Complete-state validation detects duplicate active/historical IDs and dangling relations/survivors. ACTIVE and MERGED records retain content and source-item provenance; explicit merged links resolve through finite chains without choosing a survivor or rewriting historical IDs/relations. Minimal `related_to` and `contradicts` edges can retain unresolved disagreements without automatic winners. Schema/contract compatibility and document versions are separate from identity.

Gold source references retain source identity, a relative locator, exact-byte hash, upstream versions and artifact-local item ID. Structural validation is separate from checking reference membership in caller-verified source context; neither proves semantic truth. Upstream source readers own evidence validation. Deterministic UTF-8 interchange preserves content and sorts collections while rejecting duplicates, malformed fields and unsupported Gold versions. The contract carries no fixed ontology or vector state. Documents group units through bounded Entity → Document/Domain → Topic organization, and later Retrieval can preserve that context as optional-depth metadata.

Markdown and metadata are jointly canonical. ACTIVE content is marked by stable knowledge IDs; metadata records exact hashes, placements, provenance and relations. Document IDs survive relocation independently of versions. Changed logical documents require increased versions. Empty Gold is valid, but every canonical document/topic contains ACTIVE units. Pure normalization prunes empty containers while retaining full historical MERGED records in the resolved survivor document's metadata. It does not merge units or delete knowledge/history.

The local store stages complete immutable snapshots, validates all pairs and global references, then atomically selects one through `CURRENT.json` under a minimal local publication guard. Read-only loaders pin that selection. The manifest is integrity/routing metadata, not a second knowledge database. Unselected leftovers are ignored; corruption and stale bases fail explicitly. The durable integration layer uses unselected staging and one shared Gold/history selector. IntegrationPlan, semantic validation and deterministic candidate construction remain separate. Derived indexing is available separately; agentic answering and automatic orchestration remain planned. See [canonical-document decision](adr/015-canonical-gold-documents.md).

### Integration governance

The implemented [governance layer](../README.md#gold-integration-governance) defines exactly seven transient operation contracts. NO_CHANGE represents already-covered knowledge, CREATE genuinely new knowledge, ENRICH substantive detail to the same unit, REWRITE substantive reformulation of that identity, MERGE consolidation into one existing survivor, LINK a minimal supported relation, and FLAG_CONFLICT preserved unresolved incompatibility. No autonomous DELETE or alias exists.

```mermaid
flowchart LR
    O["Typed operation intent"] --> V["Pure structural validation"]
    S["Trusted source references and Gold context"] --> V
    V --> I["Structurally valid intent"]
    R["Governance appropriateness rules"] -.-> P["Semantic Integration preparation and Validator"]
    I -.-> P
    P -. "Semantic PASS" .-> W["Deterministic prepared result; separate durable commit"]
```

Frozen models reuse Gold identity, provenance, status, relation and bounded-layout contracts. ENRICH/REWRITE preserve identity; MERGE retains an existing survivor and requires preserved provenance while deterministic preparation retains historical MERGED records. Conflicts retain distinct claims and explicit contradictions without a winner. Relations remain directional `related_to` or `contradicts`; historical addressing is not silently rewritten.

Validation is pure and checks operation shape and caller-supplied references, not semantic truth. It neither searches Gold nor chooses operations, applies plans, prunes structures or emits events. Existing support/relations are recognized without deriving effects. The JSON codec is transient interchange only, with no durable operation layer. Whole-plan accounting, eight-gate semantic validation/refinement and deterministic candidate construction are implemented in preparation. The separate durable layer supplies final stale-base checking and coordinated Gold/event publication. New support emits PROVENANCE_ADDED; literal no-mutation success emits NO_CHANGE_RECORDED. Deterministic empty-source preparation bypasses semantic roles; durable replay belongs to the commit layer.

The curator is intended to favor enriching equivalent knowledge over duplication. Source and operational metadata in Bronze and Silver remain deterministic; this restriction does not prevent semantic knowledge in Gold or transcript-based LLM source selection.

### Read-only Gold inspection

The [inspection API](../README.md#read-only-gold-inspection) reuses canonical snapshot loading and pair/reference validation. It captures one selected immutable snapshot and exposes stable-ID lookup, document/topic context, provenance, status/relations, metadata-only hierarchy traversal and bounded lexical search. Results carry the original storage/manifest reference and applicable document version. MERGED lookup preserves the requested historical record; its storage document is known, but no rendered topic is invented.

```mermaid
flowchart TD
    G["Existing canonical Gold store"] --> L["Validated snapshot X"]
    L --> I["Immutable read-only inspection session"]
    I --> Q["Bounded lexical candidate search"]
    I --> D["Unit, document, topic, provenance and structure lookup"]
    Q --> R["Results bound to X"]
    D --> R
    R -.-> P["IntegrationPlan and prepared result bound to X"]
    P -.-> W["Durable commit checks expected base X"]
```

Search scans the loaded canonical state without a persistent derived index, embedding or model call. Distinct token overlap and stable-ID ties give deterministic candidate ordering; this is not a semantic operation decision or relevance guarantee. Optional exact filters support Champion-associated and independent concepts. Stored content/provenance is unchanged and no upstream payload is loaded. Opening validates the whole selected corpus, so corruption cannot be hidden by a narrow query.

After opening, methods perform no filesystem reads or writes. A separately published selection does not refresh an existing session; a new session observes the new reference. Missing/uninitialized storage fails rather than becoming empty Gold. The API adds no initialization, repair, stale-plan handling, Integration Agent/Validator/Writer, event history or answer-time Retrieval infrastructure.

### Complete structural Knowledge Catalog

The [catalog API](../README.md#knowledge-catalog) projects one existing validated `LoadedGoldSnapshot` into immutable structural discovery context. It reuses the Gold entity/document/Topic projection shapes, retains exact labels and document-qualified Topic membership, and includes historical IDs separately without inventing active placement. Unit bodies, provenance payloads and generated semantic descriptions are absent. Domain remains a document attribute; there is no new canonical field or concept registry.

```mermaid
flowchart LR
    X["Validated pinned Gold X"] --> B["Complete structural projection"]
    B --> C["Immutable Catalog for X"]
    C --> R["Reuse object and encoded bytes for X"]
    R -.-> A["Future initial agent context and capacity checks"]
```

Construction validates the held complete snapshot without filesystem I/O; the convenience generator explicitly invokes the existing canonical loader, including coordinated-history validation. Repeated queries may retain the matching snapshot and catalog, then check the reference and obtain cached encoding without loading or rebuilding either. Catalog generation and retrieval indexing are independent. The catalog never refreshes CURRENT or determines whether its reference is still current; consumers must bind it to the same canonical evidence and derived projection. Missing/corrupt storage, invalid input and mismatched reuse fail explicitly. Complete generation has no model-context cutoff or silent omission. No persistent catalog store, embedding, agent loop or prompt preflight is introduced.

### Derived SQLite Retrieval Index

The [index API](../README.md#derived-retrieval-index) maintains its own derived SQLite database, independent of the structural catalog and existing source/run databases. Explicit maintenance reads validated canonical Gold/history and fingerprints logical Markdown/metadata pairs. Only changed documents are re-windowed/re-embedded; obsolete vectors are removed. One transaction publishes complete rows and ready snapshot/version/profile identity. Explicit rebuild validates a fresh sibling database before atomic replacement; normal synchronization never silently rebuilds a mismatched profile.

```mermaid
flowchart LR
    G["Pinned canonical Gold X"] --> D["Changed document projection"]
    D --> E["Versioned local embedding profile"]
    E --> S["SQLite atomic ready state for X"]
    S --> R["Read-only capture and exact cosine search"]
    G --> R
    R --> Q["Reusable immutable session for X"]
```

All ACTIVE content and relevant structural context remain covered by tokenizer-aware derived windows; no window creates canonical knowledge identity. Search deduplicates by knowledge ID, retains document-qualified Topic context, and resolves canonical content/provenance from the same pinned state. MERGED identities remain historical lookup records. Immutable sessions close SQL after validated capture, so repeated queries need no canonical reload/index reconstruction and later publication cannot mix versions. Query-time reads do not initialize, synchronize or repair state. Profile/model replacement requires explicit rebuild. No model is validated as optimal by default; qualification needs approved local assets and reviewed labels. The small offline runner separates technical fixture evidence and local retrieval-stage timings from eventual empirical answer quality/end-to-end latency. No agent loop, provider fallback, vector service or benchmark framework is introduced.

### Semantic Gold preparation and durable commit boundary

The [preparation service](../README.md#gold-integration-preparation) validates one canonical source artifact, pins the read-only inspection snapshot X, obtains a complete seven-operation plan, and runs an independent eight-gate Validator. At most three completed semantic rounds are allowed; operational failure aborts without consuming a failed round. Application code attaches trusted source/base identities and new stable IDs; the Agent cannot publish or supply file paths. Full source-item accounting and relevant before-state are checked before semantic acceptance.

After PASS, deterministic construction preserves unit identities, existing provenance/relations, unresolved conflicts and MERGED history. It uses existing structural normalization/version/transition validation and verifies complete in-memory Markdown/metadata pairs. The immutable result contains complete base/candidate states, logical hashes, the accepted plan/rounds and normalized audit effects. No staging, selector write, durable integration identity, history, events or replay registry is added. Empty source knowledge produces a prepared no-op without either semantic role; pure NO_CHANGE differs from new supporting provenance.

```mermaid
flowchart TD
    S["Canonical source knowledge"] --> E{"Empty input?"}
    X["Pinned Gold inspection X"] --> E
    E -- Yes --> N["Deterministic prepared no-op"]
    E -- No --> A["Integration Agent: complete plan"]
    A --> V["Eight-gate Validator"]
    V -- "REJECT; budget remains" --> A
    V -- "PASS" --> D["Complete deterministic candidate Gold"]
    D --> P["Validated noncanonical result based on X"]
    N --> P
    P --> C["Stale-base check and atomic Gold/history commit"]
```

The implemented durable layer checks replay before invoking preparation, retains the existing successful integration identity on replay, verifies current Gold/history consistency and rejects stale X immediately before publication. Only that layer can complete canonical Source → Gold integration. Inspection limits are explicit capacity failures, never permission to truncate or invent knowledge. See [ADR 016](adr/016-gold-integration-preparation.md).

### Durable Gold and history publication

The [durable API](../README.md#durable-gold-integration) first validates the canonical source and selected Gold/history. Compatible successful replay returns its existing integration identity before invoking preparation. New work uses the original prepared result; source compatibility and the exact current Gold base X are checked again under the existing local guard. No semantic role runs inside that guard.

```mermaid
flowchart TD
    S["Canonical source admission"] --> R{"Compatible recorded success?"}
    R -- Yes --> O["Existing integration ID and events; no semantic calls"]
    R -- No --> P["Existing preparation against exact X"]
    P --> V["Validate source, prepared result and current X"]
    V --> G["Stage changed Gold; retain Gold reference for no-op"]
    G --> H["Stage complete immutable history node and events"]
    H --> C["One atomic CURRENT: Gold reference plus history head"]
    C --> Q["Validate visible complete success"]
```

Selector version 2 is explicitly enabled, with an exact version-1 selector backup and an event-free baseline; reads never migrate a store. One selector selects immutable Gold plus a hash-linked append-only history head, avoiding a second independent commit pointer. Legacy standalone publication refuses coordinated mode. Gold manifest/document versions remain unchanged, and the preparation contract remains transient. No-op success selects new history without manufacturing Gold/document changes.

Successful records retain exact source/base/result hashes, minimal accepted-operation audit facts, complete item accounting, affected-unit/document effects and applicable round/run metadata. They retain no transcripts, rejected plans or raw provider responses. Events derive deterministically from these validated effects; required structure is attributable to accepted operation events, never a new structural operation/event. The selected chain is fully validated against immutable historical Gold before reads/replay succeed. Unselected files are not promoted. A stale result fails, and a recorded success inconsistent with current history/Gold is an integrity error, not permission to reintegrate. See [ADR 017](adr/017-durable-gold-integration.md).

## Local state and retrieval boundary

The implemented SQLite catalog stores only integrated source IDs and their registration timestamps. Registration is idempotent and follows successful persistence by the Bronze integration API; the catalog does not implement Bronze itself. Collection reads a fixed integrated-ID snapshot and does not persist transient candidates.

The [Bronze API](../README.md#selected-source-bronze-integration) stores one versioned source-centric JSON artifact per case-sensitive video ID, using a reversible filename encoding for Windows compatibility. It retains the original source/transcript and first-integration target/run/winner provenance. Sibling staging, flushing, validation and non-overwriting publication precede catalog registration. Compatible retries reuse the original bytes, including after a crash between publication and registration. Later contextual provenance does not independently conflict or mutate Bronze; materially different source/transcript content fails explicitly. Bronze owns no event-history tables, provenance sidecars, Silver transformations or run-state transitions. Run orchestration separately projects successful integration into its own database.

**Selected and integrated are distinct states.** The run service persists selection before handing the in-memory source to Bronze; registration follows validated durable persistence. In the intended repeated-run flow, successful persistence/registration of A allows later collection to exclude A and seek B for the same Champion; after B is also integrated, another collection excludes both while seeking C. Run orchestration invokes the Bronze API directly and persists `INTEGRATED` only after that operation succeeds. Rejected or losing candidates are not registered by acquisition.

The run service exposes explicit new/resume operations. Its separate SQLite database stores `acquisition_runs` and `acquisition_run_targets`; it has no write path into `integrated_sources`. Creation atomically copies catalog/version provenance and each Champion's ID, key, name and order, with an immutable count and canonical snapshot hash. SQL constraints/triggers protect the original target universe. Resume reconstructs that universe from stored rows and never loads a current or historical external catalog file.

```mermaid
stateDiagram-v2
    [*] --> PENDING
    PENDING --> RUNNING: Commit attempt count + 1
    RUNNING --> SELECTED: Persist successful selection
    RUNNING --> NO_SELECTION: Normal domain outcome
    RUNNING --> FAILED: Technical failure or interruption
    SELECTED --> INTEGRATED: Bronze and registration succeeded
    SELECTED --> FAILED: Integration failed or payload lost
    SELECTED --> RUNNING: Claim registration recovery
    FAILED --> RUNNING: Claim bounded full or registration attempt
    FAILED --> INTEGRATED: Passive proof of durable integration
    RUNNING --> INTEGRATED: Registration-only recovery succeeded
    INTEGRATED --> [*]
    NO_SELECTION --> [*]
    FAILED --> [*]: Exhausted at count 3
```

The attempt-start commit precedes external calls; every persistence transaction is short. Existing component retries stay internal to their component. A local OS execution guard rejects overlapping invocations without holding SQL locks during provider calls; it has no lease or heartbeat. After a crash, persisted `ACTIVE`/`RUNNING` is stale until explicit inspection/resume recovers it. Recovery records `FAILED / ORCHESTRATION / INTERRUPTED` without increasing the already consumed attempt count. Each invocation makes one pass; failed targets below three attempts wait for another explicit resume. Integrated and normally unselected targets are skipped. Selected identities on unresolved/exhausted work are reconciled before any acquisition retry.

Run summaries derive counts from the original stored targets. Retryable work leaves `RESUMABLE`; all `INTEGRATED`/`NO_SELECTION` outcomes yield `COMPLETED`; terminal exhausted failures yield `COMPLETED_WITH_FAILURES`. Target failures do not prevent later Champions, while unsafe persistent-state failures abort explicitly. A valid canonical Bronze artifact plus existing registration repairs stale selected state without another attempt or registration call. Missing registration requires a newly committed registration-only attempt; missing Bronze requires a newly committed full attempt. Both share the maximum of three. Passive repair remains possible after exhaustion, while corrupt/incompatible Bronze aborts explicitly without rediscovery. Only minimal selection identity/method, outcome/failure codes and timestamps are persisted; transcripts remain outside run-state storage. The original in-memory selected source passes directly to Bronze with the stored run/target context. Run schema v2 is initialized explicitly; v1 requires a validated backup and atomic one-step migration. Legacy selections remain unresolved and retain their budgets/snapshots. See [run API and recovery](../README.md#resumable-acquisition-runs) and [migration](../README.md#explicit-run-state-migration).

Additional sources may create or enrich knowledge, overlap with existing knowledge, expose conflicts, or yield `NO_CHANGE` through explicit curation APIs. Gold evolves through governed integration with existing knowledge rather than a separate rebuild for every source. These are supported integration outcomes, not guaranteed marginal knowledge gain.

Run progress, per-target acquisition results and separate derived Gold index synchronization state are implemented. Wider operational SQL responsibilities, including raw knowledge-change counts, remain planned. Raw counts will support comparison of marginal knowledge gain across repeated runs; V1 has no synthetic aggregate score or automatic stop threshold. Schemas for those additional responsibilities remain future technical design work.

The local retrieval/vector index serves the Gold Wiki but is not authoritative. Changed Gold documents are re-chunked and re-embedded, their vectors are upserted, stale vectors are removed where applicable, and synchronization state is updated. A full rebuild after each curation run is not required. No vector database product is mandated.

The V1 design runs locally with filesystem Bronze/Silver/Gold artifacts and local operational and retrieval stores. External source/search and LLM APIs are used where needed. Azure infrastructure and Azure AI Search are not V1 requirements; Azure remains a possible later deployment direction.

## Planned comparative evaluation

The primary experiments ask whether the complete system improves **answer quality and/or end-to-end query-time latency**. No advantage or completed benchmark has been demonstrated.

| Priority | Comparison | Interpretation |
| --- | --- | --- |
| RQ1 — Build vs. Out-of-the-Box | Purpose-built Knowledge Preparation + Retrieval versus a strong major AI-lab product with relevant native capabilities. Gemini with Google Search/YouTube capabilities is a candidate, not a selected technology. | Practical end-to-end systems benchmark; different information universes, freshness, models and tools prevent treating it as a controlled preparation ablation. |
| RQ2 — Agentic Preparation vs. Fixed-Size Chunking | Same frozen source corpus/questions, comparable query-agent logic and preferably the same foundation model. | Compare the complete prepared-system treatment with conventional transcript chunking and indexing/retrieval. The prepared Knowledge Catalog remains part of the treatment; baseline Catalog parity or a Catalog-removal ablation is not required. |
| RQ3 — Custom vs. Generic Preparation Harness | Conditional follow-up only if RQ1/RQ2 show a meaningful advantage. Hermes is a candidate, not a dependency. | Deferred: no generic-harness planning or implementation in the current phase. |

Primary dimensions are **correctness, completeness, groundedness/evidence support, end-to-end query latency including p50/p95, and quality–latency trade-offs**. Query-time Catalog/context preparation is included where incurred. Retrieval calls, LLM calls and evidence coverage are explanatory. Cost and offline preparation efficiency are not primary research objectives; existing cost observability and raw knowledge-change requirements remain intact.

An optional **Knowledge Accumulation** analysis within RQ2 may compare matched cumulative corpus checkpoints from a fixed documented source order. Both systems receive exactly the same cumulative sources and comparable evaluations, including a stable question subset whose required source evidence exists at every compared checkpoint. This helps separate additional coverage from integration effects; source ordering and evaluation leakage must be controlled. Unit/chunk counts and evidence coverage are explanatory, not quality guarantees.

More sources may improve, degrade or leave quality unchanged, and consolidation can obscure distinctions. Incremental integration does not guarantee recovery of previously lost information. Identical successfully integrated artifacts replay idempotently rather than being automatically semantically reprocessed. This optional analysis is not a new primary RQ or mandatory V1 milestone.

Core live-E2E closure continues alongside the separately authorized **parallel Retrieval V1 development** over stable Gold contracts. Complete deterministic Catalog generation and immutable reuse are implemented; indexing, automatic initial-context injection/preflight and stateless agentic answering remain planned. The experiment sequence is later question/evidence/configuration freeze → RQ1 → RQ2 → analysis → conditional RQ3. No baseline implementation or experiment starts with this documentation.

The later experiment freeze determines the corpus/questions, evidence/scoring protocol, repetitions and percentile calculation, chunk size/overlap, models, embedding/index/reranker choices and resource limits. No technology, numeric budget or result is selected here. Core acceptance sources are not automatically the research corpus and are not changed by this roadmap.

```mermaid
flowchart TD
    C["Same frozen sources for RQ2"] --> F["Planned Fixed-Size RAG baseline"]
    C --> P["Purpose-built system: Catalog implemented; answering planned"]
    Q["Same evaluation questions"] --> E["RQ2: planned preparation-system comparison"]
    F --> E
    P --> E
    Q --> B["RQ1: planned practical systems benchmark"]
    P --> B
    L["Strong out-of-the-box major-lab system: candidate not selected"] --> B
    W["Native search/source capabilities: verify at later freeze"] --> L
    B --> A["Quality and p50/p95 query-latency analysis"]
    E --> A
    A -. "Meaningful advantage + later prioritization" .-> G["RQ3 generic harness: deferred"]
```

The diagram separates practical system-level evidence from the matched-corpus preparation-system comparison. It does not imply current baseline implementation, identical information access in RQ1, or a current generic-harness workstream. See the [README research questions](../README.md#research-questions) and [evaluation overview](../README.md#experimental-evaluation).
| Workstream | Priority and scope |
| --- | --- |
| A — Core Knowledge System | Technical implementation through durable canonical Gold and append-only integration history. Final end-to-end acceptance is pending. |
| B — Retrieval / Answering | Derived incremental indexing and pinned exact search are implemented; the stateless agent/answering path remains planned. |
| C — Baselines | Later: Fixed-Size RAG, Generic Agentic Preparation and Live Web Search Agent, with the purpose-built system as the system under test. No baseline system is implemented. |
| D — Experimental Evaluation | Later: evaluation dataset → ground truth / required evidence → experiment configuration freeze → runs → metrics → analysis. No comparative results exist. |

Answer quality/groundedness, evidence retrieval, query-time latency/tool/reasoning effort and preparation effort are candidate measurement areas, not a frozen protocol or reported results. Existing raw knowledge-gain requirements are preserved.

The later Baseline / Evaluation design freeze will decide chunk size and overlap; embedding model and vector store; reranking; Web Search provider/tool; generic-agent harness and prompts; tool/token budgets and search-call limits; evaluation questions and ground-truth/required-evidence construction; metric definitions and weighting; statistical tests and repetitions; and latency/cost measurement protocol. None is fixed by this framing update.

See the [research questions](../README.md#research-questions) and [evaluation overview](../README.md#experimental-evaluation).

## System context and decisions

The separate Voice Coach can later retrieve Gold knowledge and reason over the player's manually supplied game context while maintaining current-game session state. A separate evaluation system can assess retrieval and coaching quality as well as repeated-run knowledge gain. Automatic patch awareness, live game-state reading, and persistent cross-game memory are outside initial V1.

The decisions and superseded assumptions are recorded in the public ADRs: [medallion layers](adr/001-medallion-architecture.md), [Silver source alignment](adr/002-source-aligned-chunks.md), [superseded Azure index](adr/003-single-search-index.md), [source metadata](adr/004-minimal-deterministic-metadata.md), [local-first V1](adr/005-local-first-v1.md), [iterative acquisition](adr/006-iterative-champion-acquisition.md), [source selection](adr/007-two-stage-source-selection.md), [canonical Gold](adr/008-canonical-gold-wiki.md), [operational state](adr/009-local-state-and-knowledge-gain.md), [incremental retrieval](adr/010-incremental-gold-retrieval-index.md), and [semantic Silver segmentation](adr/011-semantic-silver-segmentation.md).

The source-selection ADR records the metadata-to-semantic funnel. The semantic portion now has its own absolute-assessment and conditional comparative stages, detailed above. The ADR history remains intact; these details do not replace its acquisition, provenance, or selected-source boundaries.
