"""Strict transient provider projection into the existing governance contracts."""

from dataclasses import asdict
import json
from contextlib import contextmanager

from .gold_governance import decode_gold_operation, gold_operation_document
from .gold_governance_models import GOVERNANCE_CONTRACT_VERSION, OPERATION_SCHEMA_VERSION
from .gold_document_models import GoldDocumentLayout, GoldTopic, GoldUnitPlacement, GoldEntity
from .gold_models import GoldContractError, GoldDocumentVersion
from .gold_coverage import GoldItemDisposition
from .gold_integration_provenance import association_ids, construct_provenance
from .gold_integration_models import (IntegrationPlan, IntegrationIssue, IntegrationGateEvaluation,
    IntegrationEvaluation, IntegrationGate, IntegrationVerdict, AgentOutputDiagnostic, IntegrationError, require)


@contextmanager
def _output_stage(stage, operation_index=None):
    try:
        yield
    except GoldContractError as error:
        if not getattr(error, "diagnostics", ()):
            error.diagnostics = (AgentOutputDiagnostic(stage, operation_index),)
        raise
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise IntegrationError("FIELDS", diagnostics=(AgentOutputDiagnostic(stage, operation_index),)) from None


def keys(value, names):
    require(type(value) is dict and set(value) == set(names.split()), "FIELDS")
    return value


def array(value):
    require(type(value) is list, "ARRAY")
    return value


def plan_document(plan):
    result = {"schema_version": plan.schema_version, "integration_contract_version": plan.integration_contract_version,
            "source_reference": asdict(plan.source_reference), "base_reference": asdict(plan.base_reference),
            "operations": [gold_operation_document(o) for o in plan.operations],
            "proposed_layout": [asdict(d) for d in plan.proposed_layout]}
    if plan.schema_version == 2:
        result["dispositions"] = [asdict(row) for row in plan.dispositions]
        if plan.reused_support:
            result["reused_support"] = dict(plan.reused_support)
    return result


def _assemble_layouts(operations, containers, snapshot):
    """Derive placements without asking the model to echo the pinned layout."""
    layouts = {}
    existing = {document.document_id: document for document in snapshot.documents}

    def existing_layout(document_id):
        require(type(document_id) is str and document_id in existing, "UNOBSERVED_GOLD_ID")
        document = existing[document_id]
        return {"document_id": document_id, "title": document.title, "entity": asdict(document.entity),
                "domain_key": document.domain_key, "topics": [
                    {"topic_id": t.topic_id, "title": t.title, "position": t.position,
                     "units": [asdict(unit) for unit in t.units]} for t in document.topics]}

    declarations = set()
    declared_topics = set()
    for container in array(containers):
        require(type(container) is dict and type(container.get("document_id")) is str, "FIELDS")
        document_id = container["document_id"]
        require(document_id not in declarations, "UNDECLARED_ALIAS")
        declarations.add(document_id)
        if document_id.startswith("new-"):
            keys(container, "document_id title entity domain_key topics")
            layout = {**container, "topics": []}
        else:
            keys(container, "document_id topics")
            layout = existing_layout(document_id)
        layouts[document_id] = layout
        topics = array(container["topics"])
        require(bool(topics), "FIELDS")
        next_topic = max((t["position"] for t in layout["topics"]), default=-1) + 1
        for offset, topic in enumerate(topics):
            keys(topic, "topic_id title")
            require(type(topic["topic_id"]) is str and topic["topic_id"].startswith("new-"), "UNDECLARED_TOPIC")
            pair = (document_id, topic["topic_id"])
            require(pair not in declared_topics, "UNDECLARED_TOPIC")
            declared_topics.add(pair)
            layout["topics"].append({**topic, "position": next_topic + offset, "units": []})

    for operation in operations:
        keys(operation, "kind source_item_ids rationale payload")
        payload = operation["payload"]
        require(type(payload) is dict, "FIELDS")
        intents = ([payload["new_unit"]] if operation["kind"] == "CREATE" else
                   array(payload["new_claims"]) if operation["kind"] == "FLAG_CONFLICT" else [])
        for intent in intents:
            require(type(intent) is dict, "FIELDS")
            placement = keys(intent["placement"], "document_id topic_id")
            doc, topic_id = placement["document_id"], placement["topic_id"]
            require(type(doc) is str and type(topic_id) is str, "IDENTITY")
            if doc not in layouts:
                layouts[doc] = existing_layout(doc)
            topic = next((t for t in layouts[doc]["topics"] if t["topic_id"] == topic_id), None)
            require(topic is not None, "UNOBSERVED_GOLD_TOPIC")
            position = max((unit["position"] for unit in topic["units"]), default=-1) + 1
            topic["units"].append({"knowledge_id": intent["unit"]["knowledge_id"], "position": position})
            intent["placement"] = {**placement, "position": position}
    require(all(any(t["units"] for t in layouts[doc]["topics"] if t["topic_id"] == topic)
                for doc, topic in declared_topics), "UNUSED_CONTAINER")
    return list(layouts.values())


def proposal_to_plan(document, request, metadata, observed_ids, observed_topics, supports, *, version=1):
    """Source/base bindings and new identities come exclusively from application state.

    Only identity positions are resolved; literal content/rationale is never rewritten.
    Association drafts become the exact existing canonical governance payload.
    """
    keys(document, "operations containers dispositions" if version == 2 else "operations layouts")
    inspection, source = request.inspection, request.source
    if version == 2:
        from copy import deepcopy
        document = deepcopy(document)
        with _output_stage("PLACEMENT"):
            document["layouts"] = _assemble_layouts(array(document["operations"]), document["containers"], inspection.snapshot)
    source_reference, source_item_ids = asdict(source.reference), source.item_ids
    declarations = {}

    def declare(alias, kind):
        declarations[kind, alias] = inspection.allocate(kind, alias)

    def identity(value, kind):
        require(type(value) is str, "IDENTITY")
        if value.startswith("new-"):
            require((kind, value) in declarations, "UNDECLARED_ALIAS")
            return declarations[kind, value]
        require(value in observed_ids and value.startswith(
            {"document": "gdoc-", "topic": "topic-", "unit": "gku-"}[kind]), "UNOBSERVED_GOLD_ID")
        return value

    def topic_identity(value, document_id):
        resolved = identity(value, "topic")
        if value.startswith("new-"):
            require((document_id, resolved) in declared_topics, "UNDECLARED_TOPIC")
        else:
            require((document_id, resolved) in observed_topics, "UNOBSERVED_GOLD_TOPIC")
        return resolved

    def resolve(value):
        if type(value) is list:
            return [resolve(v) for v in value]
        if type(value) is not dict:
            return value
        result = {}
        for name, member in value.items():
            if name in ("knowledge_id", "target_knowledge_id", "source_knowledge_id", "merged_into") and member is not None:
                result[name] = identity(member, "unit")
            elif name in ("target_knowledge_ids", "claim_knowledge_ids"):
                result[name] = [identity(v, "unit") for v in array(member)]
            elif name == "document_id":
                result[name] = identity(member, "document")
            elif name == "topic_id":
                result[name] = topic_identity(member, identity(value["document_id"], "document"))
            else:
                result[name] = resolve(member)
        return result

    # Collect new identities only from declarations, never arbitrary invented stable IDs.
    for operation in array(document["operations"]):
        keys(operation, "kind source_item_ids rationale payload")
        payload = operation["payload"]
        require(type(payload) is dict, "FIELDS")
        if operation["kind"] == "CREATE":
            declare(payload["new_unit"]["unit"]["knowledge_id"], "unit")
        elif operation["kind"] == "FLAG_CONFLICT":
            for claim in array(payload["new_claims"]):
                declare(claim["unit"]["knowledge_id"], "unit")
    declared_topics = set()
    trusted_layouts = {d.document_id: d for d in inspection.snapshot.documents}
    for layout in array(document["layouts"]):
        keys(layout, "document_id title entity domain_key topics")
        if layout["document_id"].startswith("new-"):
            declare(layout["document_id"], "document")
        doc_id = identity(layout["document_id"], "document")
        for topic in array(layout["topics"]):
            keys(topic, "topic_id title position units")
            if topic["topic_id"].startswith("new-"):
                declare(topic["topic_id"], "topic")
                declared_topics.add((doc_id, identity(topic["topic_id"], "topic")))

    dispositions = None
    omitted_items = frozenset()
    if version == 2:
        with _output_stage("DISPOSITIONS"):
            groups = keys(document["dispositions"], "integrated represented redundant omitted")
            rows = [GoldItemDisposition(i, "INTEGRATED")
                    for i in association_ids(groups["integrated"], source_item_ids)]
            for row in array(groups["represented"]):
                keys(row, "item gold reason")
                targets = tuple(identity(i, "unit") for i in array(row["gold"]))
                require(set(targets) <= observed_ids, "UNOBSERVED_GOLD_ID")
                rows.append(GoldItemDisposition(row["item"], "ALREADY_REPRESENTED", targets, reason=row["reason"]))
            for row in array(groups["redundant"]):
                keys(row, "item same_as")
                rows.append(GoldItemDisposition(row["item"], "REDUNDANT",
                                                tuple(association_ids(row["same_as"], source_item_ids, nonempty=True))))
            for row in array(groups["omitted"]):
                keys(row, "item category reason")
                rows.append(GoldItemDisposition(row["item"], "OMITTED", reason_category=row["category"], reason=row["reason"]))
            association_ids([row.source_item_id for row in rows], source_item_ids)
            require({row.source_item_id for row in rows} == source_item_ids, "MISSING_DISPOSITIONS")
            dispositions = tuple(sorted(rows, key=lambda row: row.source_item_id))
            omitted_items = frozenset(row.source_item_id for row in rows if row.status == "OMITTED")
    operations = []
    reused_support = []
    base_units = {unit.knowledge_id: unit for doc in inspection.snapshot.documents
                  for unit in doc.units + doc.historical_units}
    for index, draft in enumerate(document["operations"], 1):
        with _output_stage("OPERATION", index):
            contributors = association_ids(draft["source_item_ids"], source_item_ids, nonempty=True)
            value = {k: v for k, v in draft.items() if k != "source_item_ids"}
            value = resolve(value)
            retained = set()
            operation_id = f"op-{index}"
            value["payload"] = construct_provenance(value["kind"], value["payload"], source, contributors, base_units,
                supports, compact=version == 2, omitted_items=omitted_items,
                reused_items=retained if version == 2 else None)
            if retained:
                reused_support.append((operation_id, tuple(sorted(retained))))
            value.update(operation_id=operation_id, operation_schema_version=OPERATION_SCHEMA_VERSION,
                governance_contract_version=GOVERNANCE_CONTRACT_VERSION,
                source_refs=[{"source_knowledge_artifact": source_reference, "source_item_id": i} for i in contributors])
            operations.append(decode_gold_operation(json.dumps(value, ensure_ascii=False).encode("utf-8")))
    layouts = []
    for layout in document["layouts"]:
        doc_id = identity(layout["document_id"], "document")
        topics = []
        base_doc = trusted_layouts.get(doc_id) if version == 2 else None
        base_topics = {topic.topic_id: topic for topic in base_doc.topics} if base_doc else {}
        for topic in layout["topics"]:
            base_topic = base_topics.get(topic["topic_id"])
            topic_id = base_topic.topic_id if base_topic is not None else topic_identity(topic["topic_id"], doc_id)
            original_placements = {p.knowledge_id: p.position for p in base_topic.units} if base_topic else {}
            placements = []
            for p in array(topic["units"]):
                keys(p, "knowledge_id position")
                unit_id = p["knowledge_id"]
                if unit_id not in original_placements or original_placements[unit_id] != p["position"]:
                    unit_id = identity(unit_id, "unit")
                placements.append(GoldUnitPlacement(unit_id, p["position"]))
            topics.append(GoldTopic(topic_id, topic["title"], topic["position"], tuple(placements)))
        entity = keys(layout["entity"], "namespace entity_key display_name")
        layouts.append(GoldDocumentLayout(GoldDocumentVersion(doc_id, 1), layout["title"], GoldEntity(**entity),
                                           layout["domain_key"], tuple(topics)))
    return IntegrationPlan(version, version, source.reference, inspection.reference, tuple(operations),
                           tuple(layouts), metadata, dispositions, tuple(reused_support))


def evaluation_document(evaluation):
    return {"gates": {g.gate.value: {"verdict": g.verdict.value, "issues": [asdict(i) for i in g.issues]}
                      for g in evaluation.gates}}


def decode_integration_evaluation(document, metadata):
    keys(document, "gates")
    require(type(document["gates"]) is dict and set(document["gates"]) == {g.value for g in IntegrationGate}, "GATES")
    values = []
    for gate in IntegrationGate:
        value = keys(document["gates"][gate.value], "verdict issues")
        issues = []
        for issue in array(value["issues"]):
            keys(issue, "reason actionable_feedback affected_operation_ids affected_source_item_ids affected_gold_ids")
            issues.append(IntegrationIssue(issue["reason"], issue["actionable_feedback"],
                *(tuple(array(issue[n])) for n in ("affected_operation_ids", "affected_source_item_ids", "affected_gold_ids"))))
        values.append(IntegrationGateEvaluation(gate, IntegrationVerdict(value["verdict"]), tuple(issues)))
    return IntegrationEvaluation(tuple(values), metadata)
