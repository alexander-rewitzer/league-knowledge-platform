"""Legacy v1 semantic adapters for offline compatibility fixtures."""

from dataclasses import asdict, fields
import json

from league_knowledge_platform import defaults

from league_knowledge_platform.deepseek_integration import _IntegrationJSONAdapter

from league_knowledge_platform.gold_governance import GOLD_GOVERNANCE_RULES

from league_knowledge_platform import gold_governance_models as governance

from league_knowledge_platform.gold_inspection import _request_identity

from league_knowledge_platform.gold_inspection_models import GoldInspectionNotFoundError, GoldInspectionRequestError

from league_knowledge_platform.gold_integration_codec import (array, keys, plan_document, proposal_to_plan,
    evaluation_document, decode_integration_evaluation)

from league_knowledge_platform.gold_integration_input import json_value, projected_gold_references

from league_knowledge_platform.gold_integration_provenance import support_catalog

from league_knowledge_platform.gold_integration_models import (IntegrationAgentRequest, IntegrationValidatorRequest,
    IntegrationOperationalError, require)

from legacy_gold_prompts import (INTEGRATION_AGENT_SYSTEM_PROMPT, INTEGRATION_AGENT_PROMPT_VERSION,
    INTEGRATION_VALIDATOR_SYSTEM_PROMPT, INTEGRATION_VALIDATOR_PROMPT_VERSION)

def _rules():
    return [asdict(rule) for rule in GOLD_GOVERNANCE_RULES]


_QUERY_ID_PREFIXES = {"document_id": "gdoc", "topic_id": "topic", "knowledge_id": "gku"}


def _contracts():
    names = ("GoldNoChangePayload", "GoldCreatePayload", "GoldEnrichPayload", "GoldRewritePayload",
             "GoldMergePayload", "GoldLinkPayload", "GoldFlagConflictPayload", "GoldNewUnitIntent",
             "GoldPlacementIntent", "GoldProvenanceAddition", "GoldRelationIntent")
    filters = {name: "null or routing key matching [a-z0-9][a-z0-9_-]{0,79}"
               for name in ("entity_namespace", "entity_key", "domain_key")}
    filters["document_id"] = "null or observed document_id"
    return {**{n: {f.name: str(f.type) for f in fields(getattr(governance, n))} for n in names},
            "GoldKnowledgeUnit": "knowledge_id,content,additional_source_item_ids[],existing_support_refs[],status ACTIVE|MERGED,relations[],merged_into null|ID",
            "GoldProvenanceAddition": {"knowledge_id": "observed target ID", "source_item_id": "operation contributor ID"},
            "new_claims_element": "unit,placement,source_item_ids (nonempty subset of operation contributors)",
            "existing_support_refs": "exact keys from available_supports; select only semantically applicable support",
            "GoldRelation": "kind related_to|contradicts,target_knowledge_id",
            "observed_id_formats": {name: prefix + "-[0-9a-f]{32}" for name, prefix in _QUERY_ID_PREFIXES.items()},
            "queries": {
                "search_gold": {"required": {"query": "string"}, "optional": {
                    **filters, "topic_id": "null or observed topic_id; with document_id use the observed pair",
                    "status": "null, ACTIVE or MERGED",
                    "limit": f"integer 1 through {defaults.GOLD_INSPECTION_MAX_PAGE_LIMIT}", "offset": "integer >= 0"}},
                "get_gold_unit": {"required": {"knowledge_id": "observed knowledge_id"}},
                "get_gold_document": {"required": {"document_id": "observed document_id"}},
                "get_gold_topic": {"required": {"document_id": "observed document_id",
                    "topic_id": "observed topic_id from the same document_id"}},
                "get_gold_provenance": {"required": {"knowledge_id": "observed knowledge_id"}},
                "inspect_gold_structure": {"required": {}, "optional": filters}}}


class DeepSeekIntegrationAgent(_IntegrationJSONAdapter):
    def _inspect(self, inspection, method, arguments, query_contracts, observed_ids, observed_topics):
        require(isinstance(method, str) and method in query_contracts, "INSPECTION_METHOD")
        required = set(query_contracts[method]["required"])
        optional = set(query_contracts[method].get("optional", ()))
        if not required <= arguments.keys() <= required | optional:
            raise self._error("INSPECTION_INVALID_ARGUMENTS")
        try:
            for name, identity in arguments.items():
                if name not in _QUERY_ID_PREFIXES or (identity is None and name in optional):
                    continue
                _request_identity(identity, _QUERY_ID_PREFIXES[name])
                if identity not in observed_ids:
                    raise self._error("INSPECTION_UNKNOWN_ID")
            document_id, topic_id = arguments.get("document_id"), arguments.get("topic_id")
            if document_id is not None and topic_id is not None and (document_id, topic_id) not in observed_topics:
                raise self._error("INSPECTION_UNKNOWN_ID")
            inspection.query(method, **arguments)
        except GoldInspectionRequestError as error:
            code = "INSPECTION_INVALID_IDENTITY" if error.code == "IDENTITY" else "INSPECTION_INVALID_ARGUMENTS"
            raise self._error(code) from None
        except GoldInspectionNotFoundError:
            raise self._error("INSPECTION_UNKNOWN_ID") from None

    def propose(self, request: IntegrationAgentRequest):
        require(type(request) is IntegrationAgentRequest and bool(request.source.item_ids), "AGENT_REQUEST")
        require((request.previous_plan is None) == (request.feedback is None), "REFINEMENT")
        if request.feedback is not None:
            require(request.feedback.decision == "REJECT", "REFINEMENT")
        contracts = _contracts()
        for _ in range(request.config.max_agent_exchanges):
            observations = [json.loads(s) for s in request.inspection.observations]
            observed_ids, observed_topics, observed_provenance = projected_gold_references(
                *(observation["result"] for observation in observations))
            supports = support_catalog(observed_provenance)
            available_supports = {key: asdict(value) for key, value in supports.items()}
            if len(json_value({"inspected_gold": observations, "available_supports": available_supports}).encode("utf-8")) > request.config.max_inspection_bytes:
                raise IntegrationOperationalError("INSPECTION_LIMIT", phase="INSPECTION")
            payload = {"source": request.source.semantic_document(), "base_reference": asdict(request.inspection.reference),
                       "governance": _rules(), "contracts": contracts,
                       "gold_has_documents": bool(request.inspection.snapshot.documents),
                       "application_declarations": request.inspection.declarations,
                       "available_supports": available_supports,
                       "inspected_gold": observations}
            if request.previous_plan is not None:
                payload["refinement"] = {"previous_complete_plan": plan_document(request.previous_plan),
                                         "feedback": evaluation_document(request.feedback)}
            document, metadata = self._complete(payload, INTEGRATION_AGENT_SYSTEM_PROMPT,
                INTEGRATION_AGENT_PROMPT_VERSION, request.config.agent_output_limit)
            try:
                if type(document) is dict and set(document) == {"proposal"}:
                    return proposal_to_plan(document["proposal"], request, metadata,
                                            observed_ids, observed_topics, supports)
                keys(document, "queries")
                queries = array(document["queries"])
                require(bool(queries), "INSPECTION_QUERY")
                for query in queries:
                    keys(query, "method arguments")
                    require(type(query["arguments"]) is dict, "INSPECTION_QUERY")
                    self._inspect(request.inspection, query["method"], query["arguments"], contracts["queries"],
                                  observed_ids, observed_topics)
            except IntegrationOperationalError:
                raise
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                raise self._error("INVALID_OUTPUT") from None
        raise self._error("INSPECTION_EXCHANGES_EXHAUSTED")


class DeepSeekIntegrationValidator(_IntegrationJSONAdapter):
    def evaluate(self, request: IntegrationValidatorRequest):
        require(type(request) is IntegrationValidatorRequest, "VALIDATOR_REQUEST")
        payload = {"source": request.source.semantic_document(), "complete_plan": plan_document(request.plan),
                   "inspected_gold": [json.loads(s) for s in request.inspected_context], "governance": _rules()}
        document, metadata = self._complete(payload, INTEGRATION_VALIDATOR_SYSTEM_PROMPT,
            INTEGRATION_VALIDATOR_PROMPT_VERSION, request.output_limit)
        try:
            evaluation = decode_integration_evaluation(document, metadata)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            raise self._error("INVALID_OUTPUT") from None
        supplied_ids, _, _ = projected_gold_references(payload["complete_plan"],
            *(observation["result"] for observation in payload["inspected_gold"]))
        if any(not supplied_ids.issuperset(issue.affected_gold_ids)
               for gate in evaluation.gates for issue in gate.issues):
            raise self._error("FEEDBACK_REFERENCE")
        return evaluation
