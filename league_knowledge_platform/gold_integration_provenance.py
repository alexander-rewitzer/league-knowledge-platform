"""Pure construction of canonical support from validated provider associations."""

from dataclasses import asdict, fields
from hashlib import sha256
import json

from .gold_models import GoldKnowledgeUnit, GoldProvenance, GoldSourceArtifactReference
from .gold_integration_input import json_value
from .gold_integration_models import ProvenanceDiagnostic, require


def _fields(value, expected):
    require(type(value) is dict and set(value) == set(expected), "FIELDS")


def association_ids(values, allowed, *, nonempty=False):
    require(type(values) is list and all(type(value) is str for value in values), "ASSOCIATION_SHAPE")
    require(not nonempty or bool(values), "EMPTY_ASSOCIATION")
    require(len(set(values)) == len(values), "DUPLICATE_ASSOCIATION")
    require(set(values) <= allowed, "UNKNOWN_ASSOCIATION")
    return values


def support_catalog(observed_provenance):
    """Only typed, previously delivered inspection results authorize these keys."""
    result = {}
    for encoded in sorted(observed_provenance):
        value = json.loads(encoded)
        _fields(value, ("source_knowledge_artifact", "source_item_id"))
        reference = GoldSourceArtifactReference(**value["source_knowledge_artifact"])
        support = GoldProvenance(reference, value["source_item_id"])
        key = "support-" + sha256(json_value(asdict(support)).encode("utf-8")).hexdigest()
        require(key not in result or result[key] == support, "SUPPORT_IDENTITY")
        result[key] = support
    return result


def construct_provenance(kind, payload, source, contributors, base_units, supports, *,
                         compact=False, omitted_items=frozenset(), reused_items=None):
    """Project associations once; the existing canonical governance still validates them."""
    require(type(payload) is dict, "FIELDS")
    canonical_fields = {field.name for field in fields(GoldKnowledgeUnit)} - {"provenance"}
    unit_fields = canonical_fields | {"additional_source_item_ids", "existing_support_refs"}

    def incoming(identities):
        return {GoldProvenance(source.reference, identity) for identity in identities}

    def resulting_unit(value, required, retained=()):
        if compact:
            _fields(value, unit_fields - {"status", "merged_into"})
            value = {**value, "status": "ACTIVE", "merged_into": None}
        else:
            _fields(value, unit_fields)
        extra = association_ids(value["additional_source_item_ids"], source.item_ids)
        selected = association_ids(value["existing_support_refs"], supports.keys())
        explicit = incoming(extra) | {supports[key] for key in selected}
        exact_incoming = {ref for ref in explicit if ref.source_knowledge_artifact == source.reference}
        require(not any(ref.source_item_id in omitted_items for ref in exact_incoming), "OMITTED_SUPPORT")
        if reused_items is not None:
            # A deliberately selected reference may already be on the target.
            # Record that attribution without turning it into a provenance addition.
            reused_items.update(ref.source_item_id for ref in exact_incoming.intersection(retained)
                                if ref.source_item_id not in contributors)
        provenance = required | explicit
        return {**{name: value[name] for name in canonical_fields},
                "provenance": [asdict(p) for p in sorted(provenance, key=GoldProvenance._sort_key)]}

    def original_support(identities):
        require(all(identity in base_units for identity in identities), "UNKNOWN_TARGET")
        return {p for identity in identities for p in base_units[identity].provenance}

    payload = dict(payload)
    required = incoming(contributors)
    if kind == "CREATE":
        intent = payload["new_unit"]
        _fields(intent, ("unit", "placement"))
        payload["new_unit"] = {**intent, "unit": resulting_unit(intent["unit"], required)}
    elif kind in ("ENRICH", "REWRITE"):
        retained = original_support((payload["target_knowledge_id"],))
        payload["resulting_unit"] = resulting_unit(payload["resulting_unit"], required | retained, retained)
    elif kind == "MERGE":
        required |= original_support(payload["target_knowledge_ids"])
        survivor = payload["survivor_unit"]
        existing = base_units.get(survivor["knowledge_id"])
        payload["survivor_unit"] = resulting_unit(survivor, required, existing.provenance if existing else ())
    elif kind == "FLAG_CONFLICT":
        require(type(payload["new_claims"]) is list, "ARRAY")
        claims = []
        for claim in payload["new_claims"]:
            _fields(claim, ("unit", "placement", "source_item_ids"))
            associated = association_ids(claim["source_item_ids"], set(contributors), nonempty=True)
            claims.append({"unit": resulting_unit(claim["unit"], incoming(associated)), "placement": claim["placement"]})
        payload["new_claims"] = claims
    if kind in ("NO_CHANGE", "FLAG_CONFLICT"):
        require(type(payload["provenance_additions"]) is list, "ARRAY")
        additions = []
        for addition in payload["provenance_additions"]:
            _fields(addition, ("knowledge_id", "source_item_id"))
            association_ids([addition["source_item_id"]], set(contributors), nonempty=True)
            additions.append({"knowledge_id": addition["knowledge_id"],
                              "provenance": asdict(GoldProvenance(source.reference, addition["source_item_id"]))})
        payload["provenance_additions"] = additions
    return payload


def provenance_diagnostics(operation, index, base_units):
    """Hash-only, bounded context for the original deterministic preservation failure."""
    payload = operation.payload
    if operation.kind.value == "CREATE":
        proposed, original = payload.new_unit.unit, ()
    elif operation.kind.value in ("ENRICH", "REWRITE"):
        proposed, original = payload.resulting_unit, (base_units[payload.target_knowledge_id],)
    elif operation.kind.value == "MERGE":
        proposed = payload.survivor_unit
        original = tuple(base_units[identity] for identity in payload.target_knowledge_ids)
    else:
        return ()
    required = set(operation.source_refs) | {p for unit in original for p in unit.provenance}
    missing = required - set(proposed.provenance)
    if not missing:
        return ()
    hashes = tuple(sorted(sha256(json_value(asdict(p)).encode("utf-8")).hexdigest() for p in missing))
    return (ProvenanceDiagnostic(index, sha256(operation.operation_id.encode("utf-8")).hexdigest(),
        operation.kind.value, sha256(proposed.knowledge_id.encode("utf-8")).hexdigest(),
        "resulting_unit.provenance", len(required), len(proposed.provenance), len(missing),
        hashes[:20], max(0, len(missing) - 20)),)
