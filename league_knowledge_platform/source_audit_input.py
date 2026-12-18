"""Read-only source snapshots and historical validated-section inputs."""

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

from .bronze import BronzeContractError, canonical_bronze_path, decode_bronze_artifact
from .extraction import extraction_section_from_artifacts
from .extraction_models import ArtifactReference, ExtractionError, ExtractionProvenance, ExtractionSection
from .models import _require_video_id
from .section_knowledge import canonical_section_knowledge_path, decode_section_checkpoint
from .section_validation_models import DEFAULT_SECTION_VALIDATION_CONFIG, SectionValidationError
from .segmentation import canonical_segmentation_path, decode_segmentation_artifact, validate_segmentation_against_silver
from .segmentation_models import DEFAULT_SEGMENTATION_CONFIG, SegmentationError
from .silver import (DEFAULT_SILVER_CONFIG, SilverError, canonical_silver_path, decode_silver_artifact,
                     validate_silver_against_bronze)
from .source_audit_models import (
    SectionCheckpointReference, SectionItemReference, SourceAuditError, SourceAuditInput,
    SourceAuditInputError, SourceAuditIntegrityError, SourceFileSnapshot, SourceInputItem,
)


def resolved_source_path(path):
    result = Path(path).expanduser().resolve()
    if os.name == "nt":
        # During concurrent directory creation, Windows realpath can return an
        # equivalent extended-length spelling for only one side of a comparison.
        # Normalize that spelling AFTER resolving links; never bypass containment.
        value = str(result)
        if value[:8].upper() == "\\\\?\\UNC\\":
            result = Path("\\\\" + value[8:])
        elif value.startswith("\\\\?\\") and len(value) >= 7 and value[4].isalpha() and value[5:7] == ":\\":
            result = Path(value[4:])
    return result


def validate_source_path(path, root, *, phase="INPUT"):
    if Path(path).is_symlink() or not resolved_source_path(Path(path).parent).is_relative_to(resolved_source_path(root)):
        raise SourceAuditIntegrityError("ARTIFACT_PATH", phase=phase)


def read_source_file(path, root):
    path = Path(path)
    validate_source_path(path, root)
    return path.read_bytes()


def verify_source_snapshot(inputs):
    """Never flush, regenerate or clean upstream state."""
    try:
        for entry in inputs.snapshots:
            if sha256(read_source_file(entry.path, entry.root)).hexdigest() != entry.sha256:
                raise SourceAuditIntegrityError("UPSTREAM_CHANGED")
    except OSError:
        raise SourceAuditIntegrityError("UPSTREAM_CHANGED") from None


def verify_source_bronze(provenance, bronze_config, silver_config):
    """Check exact original bytes and timings, returning the pinned Bronze file."""
    bronze_path = canonical_bronze_path(provenance.video_id, bronze_config)
    silver_path = canonical_silver_path(provenance.video_id, silver_config)
    try:
        bronze_root = resolved_source_path(bronze_config.root)
        silver_root = resolved_source_path(silver_config.root)
        bronze = read_source_file(bronze_path, bronze_root)
        silver = read_source_file(silver_path, silver_root)
        for path, root, content, reference in ((bronze_path, bronze_root, bronze, provenance.bronze),
                                               (silver_path, silver_root, silver, provenance.silver)):
            if (path.relative_to(root).as_posix() != reference.relative_path
                    or sha256(content).hexdigest() != reference.sha256):
                raise SourceAuditIntegrityError("INPUT_EVIDENCE_CHANGED")
        validate_silver_against_bronze(decode_silver_artifact(silver), decode_bronze_artifact(bronze),
                                      bronze_sha256=provenance.bronze.sha256)
        return SourceFileSnapshot(bronze_path, bronze_root, provenance.bronze.sha256)
    except SourceAuditIntegrityError as error:
        if error.kind == "INPUT_EVIDENCE_CHANGED":
            raise
        raise SourceAuditIntegrityError("BRONZE_LINEAGE") from None
    except (OSError, SilverError, BronzeContractError):
        raise SourceAuditIntegrityError("BRONZE_LINEAGE") from None


@dataclass(frozen=True, slots=True)
class SourceSections:
    provenance: ExtractionProvenance
    upstream_segmentation_outcome: str
    sections: tuple[ExtractionSection, ...]
    snapshots: tuple[SourceFileSnapshot, ...]


def _capture(path, root, snapshots):
    content = read_source_file(path, root)
    digest = sha256(content).hexdigest()
    snapshots.append(SourceFileSnapshot(path, resolved_source_path(root), digest))
    return content, digest


def load_source_sections(video_id, *, silver_config=DEFAULT_SILVER_CONFIG,
                         segmentation_config=DEFAULT_SEGMENTATION_CONFIG):
    snapshots = []
    try:
        _require_video_id(video_id)
        silver_config.__post_init__()
        segmentation_config.__post_init__()
        silver_bytes, silver_hash = _capture(canonical_silver_path(video_id, silver_config), silver_config.root, snapshots)
        section_bytes, section_hash = _capture(canonical_segmentation_path(video_id, segmentation_config),
                                               segmentation_config.root, snapshots)
        silver = decode_silver_artifact(silver_bytes)
        segmented = decode_segmentation_artifact(section_bytes)
        validate_segmentation_against_silver(segmented, silver, silver_sha256=silver_hash)
        if silver["source"]["video_id"] != video_id:
            raise SourceAuditIntegrityError("SOURCE_IDENTITY")
        relative = f"youtube/id-{video_id.encode('ascii').hex()}.json"
        provenance = ExtractionProvenance(video_id, ArtifactReference(relative, section_hash, segmented["schema_version"]),
            ArtifactReference(relative, silver_hash, silver["schema_version"]), ArtifactReference(**silver["bronze"]),
            segmented["segmentation_contract_version"], silver["cleaning"]["rule_version"])
        sections = tuple(extraction_section_from_artifacts(segmentation_content=section_bytes, silver_content=silver_bytes,
                         section_id=section["section_id"]) for section in segmented["sections"] if section["kind"] == "CONTENT")
        result = SourceSections(provenance, segmented["outcome"], sections, tuple(snapshots))
        verify_source_snapshot(result)
        return result
    except SourceAuditError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError,
            SilverError, SegmentationError, ExtractionError):
        raise SourceAuditInputError("UPSTREAM_INPUT") from None


def load_source_audit_input(video_id, *, silver_config=DEFAULT_SILVER_CONFIG,
                            segmentation_config=DEFAULT_SEGMENTATION_CONFIG,
                            section_validation_config=DEFAULT_SECTION_VALIDATION_CONFIG):
    try:
        section_validation_config.__post_init__()
        upstream = load_source_sections(video_id, silver_config=silver_config, segmentation_config=segmentation_config)
        snapshots = list(upstream.snapshots)
        references, items = [], []
        for section in upstream.sections:
            path = canonical_section_knowledge_path(video_id, section.section_id, section_validation_config)
            content, digest = _capture(path, section_validation_config.root, snapshots)
            checkpoint = decode_section_checkpoint(content, section)
            references.append(SectionCheckpointReference(section.section_id,
                f"youtube/id-{video_id.encode('ascii').hex()}/{section.section_id}.json", digest,
                checkpoint.schema_version, checkpoint.validation_contract_version))
            for item in checkpoint.accepted_proposal.items:
                items.append(SourceInputItem(f"input-{len(items)+1:06d}", SectionItemReference(section.section_id, item.item_id), item))
        result = SourceAuditInput(upstream.provenance, upstream.upstream_segmentation_outcome,
                                  upstream.sections, tuple(references), tuple(items), tuple(snapshots))
        verify_source_snapshot(result)
        return result
    except SourceAuditError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError, SectionValidationError):
        raise SourceAuditInputError("UPSTREAM_INPUT") from None
