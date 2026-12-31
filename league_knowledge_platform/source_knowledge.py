"""Versioned source artifacts, exact upstream compatibility and atomic first-winner publication."""

from contextlib import suppress
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import re

from . import _bronze_filesystem as filesystem
from . import _corpus_trace as trace
from ._deepseek_json import strict_json
from .bronze import DEFAULT_BRONZE_CONFIG
from .extraction import extract_knowledge, validate_extraction_proposal
from .extraction_models import (DEFAULT_EXTRACTION_CONFIG, ArtifactReference, EvidenceSpan, ExtractionError,
                                ExtractionProvenance, KnowledgeEvidence)
from .section_knowledge import decode_extraction_proposal, extraction_proposal_document
from .models import _require_video_id
from .section_validation_models import DEFAULT_SECTION_VALIDATION_CONFIG, GateVerdict
from .selection_models import SemanticCallMetadata
from .segmentation_models import DEFAULT_SEGMENTATION_CONFIG
from .silver import DEFAULT_SILVER_CONFIG, _keys, _timestamp
from .source_audit import validate_source_candidate, validate_source_evaluation
from .source_audit_input import (load_source_audit_input, load_source_sections, read_source_file,
                                 resolved_source_path, validate_source_path, verify_source_bronze, verify_source_snapshot)
from .source_audit_models import (
    DEFAULT_SOURCE_AUDIT_CONFIG, ExtractedSourceKnowledgeArtifact, SectionCheckpointReference, SectionItemReference,
    SourceAuditDecision, SourceAuditGate, SourceAuditIntegrityError, SourceAuditIssue,
    SourceAuditRound, SourceConflict, SourceGateEvaluation, SourceIssueKind, SourceKnowledgeArtifact,
    SourceKnowledgeCandidate, SourceKnowledgeContractError, SourceKnowledgeFilesystemError,
    SourceKnowledgeItem, SourceKnowledgeOutcome, SourceKnowledgeResult, SourceValidatorEvaluation,
)


def _canonical_source_knowledge_relative_path(video_id):
    _require_video_id(video_id)
    return f"youtube/id-{video_id.encode('ascii').hex()}.json"


def canonical_source_knowledge_path(video_id, config=DEFAULT_SOURCE_AUDIT_CONFIG):
    relative_path = _canonical_source_knowledge_relative_path(video_id)
    config.__post_init__()
    return resolved_source_path(config.root) / relative_path


def candidate_document(candidate):
    return {"outcome": candidate.outcome.value, "items": [asdict(i) for i in candidate.items],
            "conflicts": [asdict(c) for c in candidate.conflicts],
            "audit_metadata": None if candidate.audit_metadata is None else asdict(candidate.audit_metadata)}


def candidate_sha256(candidate):
    return sha256(json.dumps(candidate_document(candidate), sort_keys=True, ensure_ascii=True,
                             allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def evaluation_document(evaluation):
    return {"gates": {g.gate.value: {"verdict": g.verdict.value, "issues": [asdict(i) for i in g.issues]}
                      for g in evaluation.gates}}


def _array(value):
    if type(value) is not list:
        raise ValueError("Expected JSON array")
    return value


def _metadata(value, *, optional=False):
    if optional and value is None:
        return None
    return SemanticCallMetadata(**_keys(value, "provider requested_model reported_model prompt_version"))


def _reference(value):
    return SectionItemReference(**_keys(value, "section_id item_id"))


def _evidence(value):
    _keys(value, "section_id spans")
    return KnowledgeEvidence(value["section_id"], tuple(EvidenceSpan(**_keys(s, "first_source_index last_source_index"))
                                                       for s in _array(value["spans"])))


def decode_source_evaluation(document, metadata):
    _keys(document, "gates")
    _keys(document["gates"], " ".join(g.value for g in SourceAuditGate))
    gates = []
    for gate in SourceAuditGate:
        value = _keys(document["gates"][gate.value], "verdict issues")
        issues = []
        for issue in _array(value["issues"]):
            _keys(issue, "kind reason affected_source_item_ids affected_section_item_refs relevant_evidence actionable_feedback")
            issues.append(SourceAuditIssue(SourceIssueKind(issue["kind"]), issue["reason"],
                tuple(_array(issue["affected_source_item_ids"])),
                tuple(_reference(v) for v in _array(issue["affected_section_item_refs"])),
                tuple(_evidence(v) for v in _array(issue["relevant_evidence"])), issue["actionable_feedback"]))
        gates.append(SourceGateEvaluation(gate, GateVerdict(value["verdict"]), tuple(issues)))
    return SourceValidatorEvaluation(tuple(gates), metadata)


def decode_candidate(document):
    _keys(document, "outcome items conflicts audit_metadata")
    items, conflicts = [], []
    for item in _array(document["items"]):
        _keys(item, "item_id statement evidence derived_from")
        items.append(SourceKnowledgeItem(item["item_id"], item["statement"],
            tuple(_evidence(e) for e in _array(item["evidence"])),
            tuple(_reference(r) for r in _array(item["derived_from"]))))
    for conflict in _array(document["conflicts"]):
        _keys(conflict, "conflict_id item_ids reason")
        conflicts.append(SourceConflict(conflict["conflict_id"], tuple(_array(conflict["item_ids"])), conflict["reason"]))
    return SourceKnowledgeCandidate(SourceKnowledgeOutcome(document["outcome"]), tuple(items), tuple(conflicts),
                                     _metadata(document["audit_metadata"], optional=True))


def validate_source_artifact(artifact, inputs):
    try:
        if not isinstance(artifact, SourceKnowledgeArtifact):
            raise ValueError("Expected source artifact")
        if any(type(v) is not int or v != 1 for v in (artifact.schema_version, artifact.source_audit_contract_version)):
            raise ValueError("Unsupported source artifact contract")
        _timestamp(artifact.created_at_utc)
        if (artifact.provenance != inputs.provenance or artifact.validated_sections != inputs.validated_sections
                or artifact.upstream_segmentation_outcome != inputs.upstream_segmentation_outcome):
            raise ValueError("Upstream snapshot mismatch")
        validate_source_candidate(artifact.candidate, inputs)
        if not isinstance(artifact.rounds, tuple) or not 1 <= len(artifact.rounds) <= 3:
            raise ValueError("Invalid source round budget")
        for number, record in enumerate(artifact.rounds, 1):
            if (not isinstance(record, SourceAuditRound) or type(record.number) is not int or record.number != number
                    or type(record.item_count) is not int or not 0 <= record.item_count <= len(inputs.items)
                    or bool(record.item_count) != bool(inputs.items)
                    or type(record.conflict_count) is not int or record.conflict_count < 0
                    or record.item_count < 2 and record.conflict_count
                    or not isinstance(record.candidate_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", record.candidate_sha256) is None
                    or (record.audit_metadata is None) != (not inputs.items)):
                raise ValueError("Invalid completed audit round")
            if record.audit_metadata is not None:
                record.audit_metadata.__post_init__()
            evaluation = validate_source_evaluation(record.evaluation, inputs, item_count=record.item_count)
            if any(i.kind is SourceIssueKind.UPSTREAM_COVERAGE_DEFECT for g in evaluation.gates for i in g.issues):
                raise ValueError("Upstream defect cannot produce successful source artifact")
            expected = SourceAuditDecision.PASS if number == len(artifact.rounds) else SourceAuditDecision.REJECT
            if evaluation.decision is not expected:
                raise ValueError("Only final round may PASS")
        final = artifact.rounds[-1]
        if (final.candidate_sha256 != candidate_sha256(artifact.candidate)
                or final.item_count != len(artifact.candidate.items) or final.conflict_count != len(artifact.candidate.conflicts)
                or final.audit_metadata != artifact.candidate.audit_metadata):
            raise ValueError("Final candidate disagrees with accepted round")
        # Recorded model/prompt versions are metadata, not compatibility gates.
        return artifact
    except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError, RuntimeError):
        raise SourceAuditIntegrityError("SOURCE_ARTIFACT_COMPATIBILITY", phase="ARTIFACT") from None


def source_artifact_document(artifact):
    candidate = candidate_document(artifact.candidate)
    return {"schema_version": artifact.schema_version, "source_audit_contract_version": artifact.source_audit_contract_version,
            "created_at_utc": artifact.created_at_utc,
            "source": {"type": "youtube", "video_id": artifact.provenance.video_id},
            "upstream_segmentation_outcome": artifact.upstream_segmentation_outcome,
            "provenance": asdict(artifact.provenance), "validated_sections": [asdict(r) for r in artifact.validated_sections],
            **candidate, "rounds_used": artifact.rounds_used,
            "rounds": [{"number": r.number, "candidate_sha256": r.candidate_sha256, "item_count": r.item_count,
                "conflict_count": r.conflict_count, "generation": "DETERMINISTIC_EMPTY" if r.audit_metadata is None else "MODEL",
                "audit_metadata": None if r.audit_metadata is None else asdict(r.audit_metadata),
                "validator_metadata": asdict(r.evaluation.metadata), **evaluation_document(r.evaluation),
                "decision": r.evaluation.decision.value} for r in artifact.rounds]}


def decode_source_artifact(content, inputs):
    try:
        d = strict_json(content.decode("utf-8"))
        _keys(d, "schema_version source_audit_contract_version created_at_utc source upstream_segmentation_outcome provenance validated_sections outcome items conflicts audit_metadata rounds_used rounds")
        _keys(d["source"], "type video_id")
        if d["source"] != {"type": "youtube", "video_id": inputs.provenance.video_id}:
            raise ValueError("Source mismatch")
        p = _keys(d["provenance"], "video_id segmentation silver bronze segmentation_contract_version cleaning_rule_version")
        provenance = ExtractionProvenance(p["video_id"], *(ArtifactReference(**_keys(p[n], "relative_path sha256 schema_version"))
            for n in ("segmentation", "silver", "bronze")), p["segmentation_contract_version"], p["cleaning_rule_version"])
        references = tuple(SectionCheckpointReference(**_keys(r, "section_id relative_path sha256 schema_version validation_contract_version"))
                           for r in _array(d["validated_sections"]))
        candidate = decode_candidate({k: d[k] for k in ("outcome", "items", "conflicts", "audit_metadata")})
        rounds = []
        for r in _array(d["rounds"]):
            _keys(r, "number candidate_sha256 item_count conflict_count generation audit_metadata validator_metadata gates decision")
            audit_metadata = _metadata(r["audit_metadata"], optional=True)
            if r["generation"] != ("DETERMINISTIC_EMPTY" if audit_metadata is None else "MODEL"):
                raise ValueError("Invalid generation record")
            evaluation = decode_source_evaluation({"gates": r["gates"]}, _metadata(r["validator_metadata"]))
            if r["decision"] != evaluation.decision.value:
                raise ValueError("Decision contradicts gates")
            rounds.append(SourceAuditRound(r["number"], r["candidate_sha256"], r["item_count"], r["conflict_count"], audit_metadata, evaluation))
        artifact = SourceKnowledgeArtifact(d["schema_version"], d["source_audit_contract_version"], d["created_at_utc"],
            provenance, d["upstream_segmentation_outcome"], references, candidate, tuple(rounds))
        if type(d["rounds_used"]) is not int or d["rounds_used"] != artifact.rounds_used:
            raise ValueError("Round count mismatch")
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError, ArithmeticError, RecursionError):
        raise SourceKnowledgeContractError("SOURCE_ARTIFACT_SCHEMA", phase="ARTIFACT") from None
    return validate_source_artifact(artifact, inputs)


def read_source_knowledge(path, inputs, config):
    try:
        return decode_source_artifact(read_source_file(path, config.root), inputs)
    except OSError:
        raise SourceKnowledgeFilesystemError("ARTIFACT_READ", phase="ARTIFACT") from None


def _extracted_document(artifact):
    return {"schema_version": artifact.schema_version, "preparation_method": artifact.preparation_method,
            "created_at_utc": artifact.created_at_utc, "outcome": artifact.outcome.value,
            "source": {"type": "youtube", "video_id": artifact.provenance.video_id},
            "upstream_segmentation_outcome": artifact.upstream_segmentation_outcome,
            "provenance": asdict(artifact.provenance),
            "sections": [{"section_id": proposal.section_id, **extraction_proposal_document(proposal)}
                         for proposal in artifact.proposals]}


def _decode_extracted(document, inputs):
    try:
        d = _keys(document, "schema_version preparation_method created_at_utc outcome source "
                  "upstream_segmentation_outcome provenance sections")
        p = _keys(d["provenance"], "video_id segmentation silver bronze segmentation_contract_version cleaning_rule_version")
        provenance = ExtractionProvenance(p["video_id"], *(ArtifactReference(**_keys(p[n], "relative_path sha256 schema_version"))
            for n in ("segmentation", "silver", "bronze")), p["segmentation_contract_version"], p["cleaning_rule_version"])
        if (type(d["schema_version"]) is not int or d["schema_version"] != ExtractedSourceKnowledgeArtifact.schema_version
                or d["preparation_method"] != ExtractedSourceKnowledgeArtifact.preparation_method
                or d["source"] != {"type": "youtube", "video_id": inputs.provenance.video_id}
                or provenance != inputs.provenance
                or d["upstream_segmentation_outcome"] != inputs.upstream_segmentation_outcome
                or inputs.upstream_segmentation_outcome != "SEGMENTED"):
            raise ValueError("Extraction-only source context mismatch")
        _timestamp(d["created_at_utc"])
        proposals = []
        for entry, section in zip(_array(d["sections"]), inputs.sections, strict=True):
            fields = dict(_keys(entry, "section_id extraction_contract_version outcome items extraction_metadata"))
            section_id = fields.pop("section_id")
            proposal = decode_extraction_proposal(fields, section_id, inputs.provenance)
            proposals.append(validate_extraction_proposal(proposal, section))
        artifact = ExtractedSourceKnowledgeArtifact(d["created_at_utc"], inputs.provenance,
                                                    inputs.upstream_segmentation_outcome, tuple(proposals))
        if d["outcome"] != artifact.outcome.value:
            raise ValueError("Extraction-only source outcome mismatch")
        return artifact
    except (ExtractionError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError, RecursionError):
        raise SourceKnowledgeContractError("EXTRACTED_SOURCE_SCHEMA_OR_EVIDENCE", phase="ARTIFACT") from None


def _source_document(content):
    try:
        value = strict_json(content.decode("utf-8"))
        if type(value) is not dict:
            raise ValueError("Expected source document")
        return value
    except (ValueError, UnicodeError, RecursionError):
        raise SourceKnowledgeContractError("SOURCE_ARTIFACT_SCHEMA", phase="ARTIFACT") from None


def load_source_knowledge_context(video_id, *, silver_config=DEFAULT_SILVER_CONFIG,
                                  segmentation_config=DEFAULT_SEGMENTATION_CONFIG,
                                  section_validation_config=DEFAULT_SECTION_VALIDATION_CONFIG,
                                  config=DEFAULT_SOURCE_AUDIT_CONFIG):
    upstream = {"silver_config": silver_config, "segmentation_config": segmentation_config}
    path = canonical_source_knowledge_path(video_id, config)
    try:
        content = read_source_file(path, config.root)
    except OSError:
        raise SourceKnowledgeFilesystemError("ARTIFACT_READ", phase="ARTIFACT") from None
    d = _source_document(content)
    if d.get("schema_version") == ExtractedSourceKnowledgeArtifact.schema_version:
        inputs = load_source_sections(video_id, **upstream)
        artifact = _decode_extracted(d, inputs)
    else:
        inputs = load_source_audit_input(video_id, section_validation_config=section_validation_config, **upstream)
        artifact = decode_source_artifact(content, inputs)
    verify_source_snapshot(inputs)
    return artifact, inputs.sections


def load_source_knowledge(video_id, *, silver_config=DEFAULT_SILVER_CONFIG,
                          segmentation_config=DEFAULT_SEGMENTATION_CONFIG,
                          section_validation_config=DEFAULT_SECTION_VALIDATION_CONFIG,
                          config=DEFAULT_SOURCE_AUDIT_CONFIG):
    artifact, _ = load_source_knowledge_context(video_id, silver_config=silver_config,
        segmentation_config=segmentation_config, section_validation_config=section_validation_config, config=config)
    return artifact


def prepare_extracted_source_knowledge(video_id, *, extraction_capability=None,
                                       extraction_config=DEFAULT_EXTRACTION_CONFIG, bronze_config=DEFAULT_BRONZE_CONFIG,
                                       silver_config=DEFAULT_SILVER_CONFIG, segmentation_config=DEFAULT_SEGMENTATION_CONFIG,
                                       section_validation_config=DEFAULT_SECTION_VALIDATION_CONFIG,
                                       config=DEFAULT_SOURCE_AUDIT_CONFIG):
    """Prepare or reuse canonical source knowledge. None means terminal NO_SEGMENTABLE_CONTENT."""
    path = canonical_source_knowledge_path(video_id, config)
    root = resolved_source_path(config.root)
    for upstream in (bronze_config, silver_config, segmentation_config, section_validation_config):
        protected = resolved_source_path(upstream.root)
        if root.is_relative_to(protected) or protected.is_relative_to(root):
            raise SourceAuditIntegrityError("OVERLAPPING_ROOTS")
    validate_source_path(path, root)
    configs = {"silver_config": silver_config, "segmentation_config": segmentation_config,
               "section_validation_config": section_validation_config, "config": config}

    def read_winner():
        return load_source_knowledge(video_id, **configs)

    if path.exists():
        with trace.step("source_artifact", outcome="reused"):
            artifact = read_winner()
            if isinstance(artifact, ExtractedSourceKnowledgeArtifact):
                verify_source_bronze(artifact.provenance, bronze_config, silver_config)
            try:
                filesystem.confirm_durable(path)
            except OSError:
                raise SourceKnowledgeFilesystemError("ARTIFACT_DURABILITY", phase="PERSISTENCE") from None
            return SourceKnowledgeResult(path, False, artifact, 0)
    inputs = load_source_sections(video_id, silver_config=silver_config, segmentation_config=segmentation_config)
    if inputs.upstream_segmentation_outcome == "NO_SEGMENTABLE_CONTENT":
        return None
    bronze = verify_source_bronze(inputs.provenance, bronze_config, silver_config)
    inputs = replace(inputs, snapshots=(*inputs.snapshots, bronze))
    with trace.step("extraction", sections=len(inputs.sections)):
        proposals = tuple(extract_knowledge(section, capability=extraction_capability, config=extraction_config)
                          for section in inputs.sections)
    with trace.step("source_artifact") as timing:
        artifact = ExtractedSourceKnowledgeArtifact(datetime.now(timezone.utc).isoformat(), inputs.provenance,
                                                    inputs.upstream_segmentation_outcome, proposals)
        path, created, winner = _publish_artifact(artifact, inputs, config, _extracted_document,
            lambda content: _decode_extracted(_source_document(content), inputs), read_winner)
        timing["outcome"] = "created" if created else "reused"
        return SourceKnowledgeResult(path, created, winner, 0)


def publish_source_knowledge(artifact, inputs, config):
    validate_source_artifact(artifact, inputs)
    path = canonical_source_knowledge_path(inputs.provenance.video_id, config)
    return _publish_artifact(artifact, inputs, config, source_artifact_document,
        lambda content: decode_source_artifact(content, inputs), lambda: read_source_knowledge(path, inputs, config))


def _publish_artifact(artifact, inputs, config, document, decode, read_winner):
    path = canonical_source_knowledge_path(inputs.provenance.video_id, config)
    temporary, created = None, False
    try:
        verify_source_snapshot(inputs)
        validate_source_path(path, config.root, phase="PERSISTENCE")
        content = (json.dumps(document(artifact), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
        filesystem.prepare_directory(path.parent)
        temporary = filesystem.stage(path.parent, path.stem, content, namespace="source-knowledge")
        if decode(temporary.read_bytes()) != artifact:
            raise SourceAuditIntegrityError("STAGED_ARTIFACT", phase="PERSISTENCE")
        verify_source_snapshot(inputs)
        try:
            filesystem.publish(temporary, path)
            created = True
        except FileExistsError:
            pass
        winner = read_winner()
        filesystem.confirm_durable(path)
        verify_source_snapshot(inputs)
        return path, created, winner
    except (OSError, ValueError, TypeError, UnicodeError, ArithmeticError, RecursionError):
        raise SourceKnowledgeFilesystemError("SOURCE_ARTIFACT_PUBLICATION", phase="PERSISTENCE") from None
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)
