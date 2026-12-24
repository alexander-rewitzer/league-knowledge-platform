# Agentic Knowledge Preparation for Multi-Hop Retrieval

A local-first research system that turns public video transcripts into an evolving knowledge base and uses it to answer multi-hop questions with source citations. The project tests whether organizing knowledge before a question arrives improves the quality or latency of the complete answering system.

**Research stage.** Both V1 components have passed live technical acceptance. Corpus expansion is underway, and comparative results are pending.

## Research Motivation

A multi-hop question can require evidence from several places. A retrieval agent may need to find a rule, identify when it applies, and connect it to a second concept before it can answer. When a system stores only transcript chunks, the agent often has to reconstruct that context during the query.

Our hypothesis is that some of this work can move upstream. Preparing source-grounded knowledge blocks, keeping their conditions and exceptions, and exposing the available topics at the start of a query may help the agent find and combine evidence with fewer search steps. Preparation can also omit useful detail or introduce errors. The experiments measure the net effect on answer quality and end-to-end query latency.

## Research Questions

1. **RQ1 — Build vs. Out-of-the-Box.** How does the purpose-built preparation and retrieval system compare with a strong general AI product using its native tools? Gemini with Google Search and relevant YouTube capabilities is one candidate.
2. **RQ2 — Agentic Preparation vs. Fixed-Size RAG.** On the same frozen source corpus, does agentic preparation improve answer quality, query latency, or the trade-off between them compared with fixed-size transcript chunking and conventional indexing?
3. **RQ3 — Custom vs. Generic Preparation Harness (deferred).** If the first two experiments establish a meaningful advantage, can a strong generic preparation harness deliver similar results?

**Experimental domain.** League of Legends combines interconnected mechanics, matchups and strategic decisions. A question about when to roam can depend on both matchup-specific advice and general wave management, often covered in different sources. The experiments prioritize durable gameplay knowledge over patch-specific facts, current meta rankings and short-lived balance changes. This reduces the influence of freshness while leaving room for patch-dependent material in the source corpus.

**Research corpus.** The target is roughly 200–2,000 existing YouTube transcripts spanning champion guides and general gameplay concepts. Breadth matters for RQ1 because a frontier model with web retrieval can draw on a substantially larger information space. Preliminary experiments can begin with smaller frozen subsets.

## System Architecture

### Offline Knowledge Preparation

Preparation runs ahead of queries. Resumable acquisition discovers, ranks and selects YouTube sources using existing timestamped captions, with no audio transcription. Bronze stores the selected transcripts and original timing. Silver normalizes and segments the text. An LLM extracts useful statements from each content section, and deterministic assembly checks structure and evidence references before publishing one source artifact. Gold integration adds contextual knowledge blocks or reuses matching blocks with additional support where appropriate. The Catalog and Index are derived from canonical Gold.

```mermaid
flowchart TD
    subgraph A["Acquisition"]
        direction LR
        Acquire["YouTube discovery and source selection"] --> Bronze["Bronze · raw transcripts and timing"]
    end
    subgraph P["Source preparation"]
        direction LR
        Silver["Silver · cleaning and semantic segmentation"] --> Extract["LLM extraction per content section"] --> Assemble["Deterministic source assembly"]
    end
    subgraph G["Gold and projections"]
        direction LR
        Integrate["Context-rich Gold integration"] --> Gold["Incrementally evolving Gold"]
        Gold --> Catalog["Derived Knowledge Catalog"]
        Gold --> Index["Derived Retrieval Index"]
    end
    A --> P --> G
    classDef process fill:#e6f4f1,stroke:#16766a,color:#143b36
    classDef artifact fill:#f9edcd,stroke:#92621b,color:#49310c
    class Acquire,Silver,Extract,Assemble,Integrate process
    class Bronze,Gold,Catalog,Index artifact
```

### Online Multi-Hop Retrieval and Answering

One stateless DeepSeek agent receives the question and the complete compact Catalog at the start. The Catalog exposes the entity, document and topic hierarchy. Knowledge text comes from retrieval. The agent can request bounded batches of independent read-only tools, then choose its next action based on the evidence returned. Search uses local E5 embeddings and resolves hits to canonical units in the same pinned Gold snapshot. Before delivery, the application checks citations against retrieved units and their provenance. The answer can include grounded partial findings and explicit gaps or unresolved conflicts.

```mermaid
flowchart TD
    Question["User question"] --> Agent["One stateless DeepSeek agent"]
    Catalog["Complete Knowledge Catalog"] -->|Initial context| Agent
    Agent -->|Evidence-dependent| Batch["Batched retrieval tools"]
    Batch -->|Search| Search["Local E5 embeddings and vector search"]
    Batch -->|Direct lookup| Evidence["Snapshot-bound Gold evidence"]
    Search --> Evidence
    Evidence -->|Follow-up evidence| Agent
    Agent --> Validate["Deterministic citation validation"]
    Validate --> Answer["Grounded answer"]
    Agent -.-> Report["Query observability"]
    classDef process fill:#ece8f8,stroke:#6852a3,color:#342555
    classDef artifact fill:#e6effc,stroke:#345d8a,color:#243f5c
    class Agent,Batch,Search,Validate process
    class Question,Catalog,Evidence,Answer,Report artifact
```

## Technical Highlights

- **Incremental knowledge accumulation.** New sources contribute to the same Gold store. Context-rich blocks can combine related statements while retaining their qualifiers and supporting evidence.
- **Reusable preparation and recovery.** Stored raw captions preserve the exact inputs for later experiments. Persisted intermediate artifacts let compatible runs reuse earlier work, and saved acquisition state supports resuming interrupted runs. An optional caption provider can take over when the primary provider is rate-limited.
- **Traceable provenance.** Gold references resolve through canonical source items and transcript segments to the original video and timestamps. Application code owns stable identities and verifies references.
- **Atomic persistence and idempotent replay.** Accepted Gold and its integration history become visible together. A compatible replay returns the prior outcome without new model work or duplicate writes.
- **Snapshot-consistent, Catalog-guided retrieval.** Pinning the Catalog, Index and canonical evidence to one Gold snapshot keeps a query on a reproducible knowledge state while the corpus evolves. Index maintenance re-embeds changed documents and can rebuild the projection from Gold.
- **End-to-end query instrumentation.** Each query reports call order, counts, timings, token usage, available cost estimates and the stop reason, including time spent preparing the initial context.

## Research Evaluation

**RQ1** is a practical end-to-end comparison against out-of-the-box web retrieval on the same evaluation questions. The systems use their native tools and information sources. **RQ2** is a controlled comparison against fixed-size RAG using identical frozen source transcripts and questions, comparable query-agent logic and the same foundation model where feasible. The Knowledge Catalog is part of the prepared-system treatment. An optional accumulation analysis would compare both systems at matched corpus checkpoints.

Primary measures are answer quality (correctness, completeness and groundedness) and end-to-end query latency (p50 and p95). Call counts and cost are diagnostic measures for interpreting quality–latency trade-offs. [Evaluation design](docs/scope.md#future-comparative-evaluation)

## Current Status

| Area | Evidence |
| --- | --- |
| Knowledge Preparation V1 | Implemented and passed the frozen two-source live acceptance, covering incremental integration, provenance, restart and replay. |
| Multi-Hop Retrieval and Answering V1 | Implemented and passed live technical acceptance. The bounded smoke query returned a cited partial answer. |
| Corpus expansion | As of 24 December 2026, 35 distinct videos covering 35 champions had been integrated, yielding 1,099 active Gold knowledge units across two local stores. |
| Comparative research | RQ1 and RQ2 results for answer quality and latency are pending. |

Local run logs and Gold history record 23 integrations and 751 active units from sequential runs, plus 12 integrations and 348 active units from an asynchronous pilot that overlapped acquisition with preparation.

## Getting Started

Clone the repository, open a shell at its root, and use Python 3.10 or newer. These offline tests use local fixtures and require only the standard library.

```sh
python --version
python -m unittest discover -s tests -p "test_knowledge_catalog*.py" -v
python -m unittest discover -s tests -p "test_extracted_source_knowledge.py" -v
```

Follow the [offline getting-started guide](docs/getting-started.md) for a temporary Gold store walkthrough, [scripted answering tests](docs/getting-started.md#test-answering-with-a-scripted-provider) and catalog maintenance. See the [architecture](docs/architecture.md), [V1 scope](docs/scope.md), [Python API reference](docs/api-reference.md) and [architecture decisions](docs/adr/) for implementation details.
