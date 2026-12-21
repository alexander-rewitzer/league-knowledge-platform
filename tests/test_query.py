"""Offline contracts for the stateless multi-hop query and provider adapter."""

from contextlib import ExitStack
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import requests

import league_knowledge_platform as core
from league_knowledge_platform.gold_integration_input import load_integration_source
from gold_document_fixtures import document, topic
from retrieval_fixtures import FakeEmbedding
from section_validation_fixtures import FakeExtractor, response
from test_gold_models import identity, unit
from test_gold_provenance import source_workspace
from test_retrieval_index import files


def tools(*calls):
    return {"action": "tools", "calls": [{"tool": name, "arguments": args} for name, args in calls]}


def statement(text, *ids):
    return {"text": text, "knowledge_ids": list(ids)}


def final(*claims, gaps=(), conflicts=()):
    return {"action": "final", "claims": list(claims), "gaps": list(gaps), "conflicts": list(conflicts)}


class Provider:
    model = "offline-model"
    context_window_tokens = 1_048_576

    def __init__(self, *steps, metadata=None):
        self.steps = iter(steps)
        self.requests = []
        self.metadata = metadata

    def complete(self, messages, *, on_metadata, **kwargs):
        self.requests.append((messages, kwargs))
        if self.metadata is not None:
            on_metadata(self.model, self.metadata)
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        return step(messages) if callable(step) else step


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


class QueryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        audited = self.root / "audited"
        extracted = self.root / "extracted"
        self.source_configs, _, _ = source_workspace(audited, "A")
        configs, _, _ = source_workspace(extracted, "B", audited=False)
        core.prepare_extracted_source_knowledge("B", bronze_config=core.BronzeConfig(extracted / "bronze"),
            extraction_capability=FakeExtractor([response("Hold the wave near safety."), response()]), **configs)
        for folder in ("bronze", "silver", "sections", "source-knowledge"):
            shutil.copytree(extracted / folder, audited / folder, dirs_exist_ok=True)
        a = load_integration_source("A", **self.source_configs)
        b = load_integration_source("B", **self.source_configs)
        self.a = core.GoldProvenance(a.reference, a.artifact.candidate.items[0].item_id)
        self.b = core.GoldProvenance(b.reference, b.artifact.candidate.items[0].item_id)
        self.gold = core.GoldConfig(self.root / "gold")
        self.index_config = core.RetrievalIndexConfig(self.root / "index.sqlite3")
        self.embedding = FakeEmbedding()
        core.initialize_gold_store(self.gold)
        self.champion = document(1, topics=(topic(1, (1,), title="Ahri trading"),),
            units=(unit(1, content="Hold Charm against an engage. Look for wave near safety.", provenance=(self.a,),
                        relations=(core.GoldRelation(core.GoldRelationKind.CONTRADICTS, identity(3)),)),))
        self.general = replace(document(2, topics=(topic(1, (2, 3), title="Wave Management"),),
            units=(unit(2, content="Keep the wave near safety.", provenance=(self.b,)),
                   unit(3, content="Earlier conflicting Charm note.", provenance=(self.b,)))),
            entity=core.GoldEntity("concepts", "wave", "Wave Management"), title="General Wave Management")
        self.pin((self.champion, self.general))
        self.clock = Clock()

    def pin(self, documents):
        base = core.load_gold_snapshot(self.gold).reference
        stage = core.stage_gold_snapshot(core.GoldSnapshot(documents), config=self.gold, base=base)
        core.publish_gold_snapshot(stage, config=self.gold, expected_base=base)
        core.rebuild_retrieval_index(self.embedding, gold_config=self.gold, index_config=self.index_config)
        self.loaded = core.load_gold_snapshot(self.gold)
        self.index = core.open_retrieval_index(self.loaded, self.embedding, index_config=self.index_config)
        self.catalog = core.build_knowledge_catalog(self.loaded)

    def answer(self, provider, **kwargs):
        options = dict(loaded_gold=self.loaded, pinned_index=self.index, catalog=self.catalog,
                       provider=provider, clock=self.clock, source_configs=self.source_configs)
        return core.answer_question("How should I trade around the wave?", **(options | kwargs))

    def test_independent_batch_then_evidence_dependent_hop_and_early_final(self):
        before = files(self.root)
        followup_queries = []
        expected = identity(2)

        def first(messages):
            catalog = json.loads(messages[1]["content"].split("\nComplete Catalog (JSON):\n", 1)[1])
            domains = {entity["entity"]["entity_key"]:entity for entity in catalog["entities"]}
            self.assertEqual(set(domains), {"ahri", "wave"})
            self.assertNotIn("Hold Charm against an engage", messages[1]["content"])
            return tools(("search", {"query":"Hold Charm", "limit":1,
                                    "document_id":domains["ahri"]["documents"][0]["document_id"]}),
                         ("inspect_context", {"entity_key":"wave", "limit":1}))

        def next_hop(messages):
            group = json.loads(messages[-1]["content"])["tool_results"]
            self.assertEqual([(x["position"], x["tool"]) for x in group], [(1,"search"),(2,"inspect_context")])
            lead = group[0]["result"]["matches"][0]["unit"]["unit"]
            self.assertEqual(lead["knowledge_id"], identity(1))
            clue = lead["content"].split("Look for ", 1)[1].rstrip(".")
            followup_queries.append(clue)
            doc = group[1]["result"]["entries"][0]["document_id"]
            self.assertEqual(group[1]["result"]["entries"][0]["title"], "General Wave Management")
            return tools(("search", {"query":clue, "limit":1, "document_id":doc}))

        def end(messages):
            group = json.loads(messages[-1]["content"])["tool_results"]
            followup = group[0]["result"]["matches"][0]["unit"]["unit"]
            self.assertEqual(followup["knowledge_id"], expected)
            if expected == identity(3):
                return final(conflicts=(statement("Earlier advice conflicts with holding Charm.", identity(1), expected),))
            return final(statement("Keep Charm for an engage and position the wave near safety.", identity(1), expected))

        provider = Provider(first, next_hop, end)
        with ExitStack() as stack:
            for name in ("sqlite3.connect", "socket.create_connection", "socket.getaddrinfo"):
                stack.enter_context(patch(name, side_effect=AssertionError(name)))
            result = self.answer(provider)
        self.assertEqual(result.outcome, "ANSWERED")
        self.assertEqual(len(provider.requests), 3)
        self.assertEqual((result.report.model_attempts, result.report.tool_attempts), (3,3))
        self.assertEqual([(c.kind,c.turn,c.position) for c in result.report.calls],
                         [("model",1,None),("tool",1,1),("tool",1,2),("model",2,None),("tool",2,1),("model",3,None)])
        self.assertEqual(result.report.catalog_sha256, self.catalog.sha256)
        self.assertEqual(result.report.snapshot_reference, self.loaded.reference)
        self.assertEqual(result.report.index_generation, self.index.generation)
        self.assertEqual(result.report.profile_sha256, self.index.profile.fingerprint)
        citations = result.claims[0].citations
        self.assertEqual([c.provenance for c in citations], [self.a,self.b])
        self.assertTrue(all(c.url.startswith("https://www.youtube.com/watch?v=") and "&t=" in c.url for c in citations))
        self.assertEqual(files(self.root), before)

        expected = identity(3)
        new_lead = replace(self.champion.units[0], content="Hold Charm against an engage. Look for Earlier conflicting Charm note.")
        updated = replace(self.champion, version=replace(self.champion.version, document_version=2),
                          units=(new_lead,))
        self.pin((updated, self.general))
        varied = self.answer(Provider(first, next_hop, end))
        self.assertEqual(followup_queries, ["wave near safety", "Earlier conflicting Charm note"])
        self.assertEqual(varied.outcome, "PARTIAL")
        self.assertEqual({cite.knowledge_id for cite in varied.conflicts[0].citations}, {identity(1), identity(3)})

    def test_large_three_search_batch_preserves_every_block_and_citation(self):
        searches = (
            "Ahri wave management trading aggressive mid laner",
            "Ahri invade support wave control rotation timing",
            "Ahri Q usage wave control ability leveling order",
        )
        self.embedding = FakeEmbedding(replace(self.embedding.profile, max_tokens=768))
        documents = []
        expected = {}
        for document_number, search in enumerate(searches, start=3):
            ids = range(document_number * 10, document_number * 10 + 5)
            blocks = tuple(unit(n, content=f"{search}. " * 48 + f"End of block {n}.", provenance=(self.a,))
                           for n in ids)
            documents.append(document(document_number, topics=(topic(1, ids),), units=blocks,
                                      domain=f"test-domain-{document_number}"))
            expected.update({block.knowledge_id: block.content for block in blocks})
        self.gold = core.GoldConfig(self.root / "large-batch-gold")
        core.initialize_gold_store(self.gold)
        self.pin(tuple(documents))
        before = files(self.root)
        batch = tools(*(("search", {"query": search, "limit": 5, "document_id": doc.document_id})
                        for search, doc in zip(searches, documents)))
        encoded_catalog = core.encode_knowledge_catalog(self.catalog).decode("utf-8")

        def finish(messages):
            self.assertEqual(messages[1]["content"].split("\nComplete Catalog (JSON):\n", 1)[1], encoded_catalog)
            self.assertGreater(len(messages[3]["content"].encode("utf-8")), 32768)
            group = json.loads(messages[3]["content"])["tool_results"]
            self.assertEqual([entry["position"] for entry in group], [1, 2, 3])
            claims = []
            for entry, doc in zip(group, documents):
                matches = [match["unit"]["unit"] for match in entry["result"]["matches"]]
                self.assertEqual({u["knowledge_id"]: u["content"] for u in matches},
                                 {u.knowledge_id: expected[u.knowledge_id] for u in doc.units})
                claims.extend(statement(u["content"], u["knowledge_id"]) for u in matches)
            return final(*claims)

        provider = Provider(batch, finish)
        result = self.answer(provider)
        self.assertEqual((result.outcome, result.report.stop_reason), ("ANSWERED", "FINAL"))
        self.assertEqual((result.report.model_attempts, result.report.tool_attempts), (2, 3))
        self.assertEqual({c.knowledge_id for claim in result.claims for c in claim.citations}, set(expected))
        self.assertEqual(set(result.report.evidence_ids), set(expected))
        self.assertTrue(all(call[1]["max_tokens"] == core.QueryLimits().final_tokens for call in provider.requests))
        self.assertEqual(files(self.root), before)

    def test_only_dispatched_members_count_and_failed_batch_never_answers(self):
        provider = Provider(tools(("get_unit",{"knowledge_id":identity(1)}),
                                  ("get_unit",{"knowledge_id":identity(999)}),
                                  ("get_unit",{"knowledge_id":identity(2)})))
        result = self.answer(provider)
        self.assertEqual((result.outcome,result.report.stop_reason), ("FAILED","UNKNOWN_REFERENCE"))
        self.assertEqual(result.claims, ())
        self.assertEqual(result.report.tool_attempts, 2)
        self.assertEqual(result.report.batches[0].attempted, 2)
        self.assertEqual(result.report.calls[-1].error_code, "UNKNOWN_REFERENCE")

    def test_batch_preflight_rejects_malformed_oversized_and_repeated_actions(self):
        get = lambda n: ("get_unit",{"knowledge_id":identity(n)})
        for action, limits, reason in (
            (tools(get(1), ("get_unit",{"knowledge_id":"$calls.0"})), core.QueryLimits(), "INVALID_TOOL_ARGUMENTS"),
            (tools(get(1), ("get_unit",{"knowledge_id":identity(2),"extra":True})), core.QueryLimits(), "INVALID_TOOL_ARGUMENTS"),
            (tools(get(1),("invented",{})), core.QueryLimits(), "INVALID_TOOL_ACTION"),
            (tools(get(1), ("search",{"query":"wave","topic_id":self.general.topics[0].topic_id,"limit":1})),
             core.QueryLimits(), "INVALID_TOOL_ARGUMENTS"),
            (tools(get(1), get(2)), core.QueryLimits(batch_size=1), "BATCH_LIMIT"),
            (tools(get(1), get(2)), core.QueryLimits(tool_attempts=1), "TOOL_LIMIT"),
            (tools(get(1), get(1)), core.QueryLimits(), "REPEATED_TOOL"),
            ({"action":"tools","calls":[]}, core.QueryLimits(), "INVALID_TOOL_ACTION"),
            ({"action":"tools","calls":[{"tool":"get_unit","arguments":{"knowledge_id":identity(1)}}],"claims":[]},
             core.QueryLimits(), "INVALID_TOOL_ACTION"),
        ):
            with self.subTest(reason=reason):
                result = self.answer(Provider(action), limits=limits)
                self.assertEqual(result.report.stop_reason, reason)
                self.assertEqual(result.report.tool_attempts, 0)
                self.assertEqual(result.report.model_attempts, 1)
                self.assertEqual(result.claims, ())

    def test_exhaustion_sends_last_batch_to_reserved_final_turn(self):
        def end(messages):
            self.assertIn("Tool actions are no longer available", messages[-1]["content"])
            group = json.loads(messages[-2]["content"])["tool_results"]
            self.assertEqual(len(group), 2)
            return final(statement("Hold Charm.", identity(1)), gaps=("How to approach a particular roam",))

        provider = Provider(tools(("get_unit",{"knowledge_id":identity(1)}),("get_unit",{"knowledge_id":identity(2)})), end)
        limits = core.QueryLimits(model_attempts=2, tool_attempts=2, batch_size=2)
        result = self.answer(provider, limits=limits)
        self.assertEqual((result.outcome,result.report.stop_reason), ("PARTIAL","TOOL_LIMIT"))
        self.assertEqual((result.report.model_attempts,result.report.tool_attempts),(2,2))
        self.assertEqual(provider.requests[-1][1]["max_tokens"], limits.final_tokens)

    def test_repeated_across_batches_stops_collection(self):
        action = tools(("get_unit",{"knowledge_id":identity(1)}))
        result = self.answer(Provider(action, action, final(statement("Hold Charm.",identity(1)),gaps=("More context",))))
        self.assertEqual((result.outcome,result.report.stop_reason),("PARTIAL","REPEATED_TOOL"))
        self.assertEqual((result.report.model_attempts,result.report.tool_attempts),(3,1))
        self.assertEqual(result.report.batches[-1].attempted,0)

    def test_model_limit_and_final_only_protocol(self):
        first = tools(("get_unit",{"knowledge_id":identity(1)}))
        limits = core.QueryLimits(model_attempts=2)
        rejected = self.answer(Provider(first, first), limits=limits)
        no_gaps = self.answer(Provider(first, final(statement("Hold Charm.", identity(1)))), limits=limits)
        self.assertEqual((no_gaps.outcome, no_gaps.report.stop_reason), ("PARTIAL", "MODEL_LIMIT"))
        self.assertTrue(no_gaps.gaps)
        no_claims = self.answer(Provider(first, final()), limits=limits)
        self.assertEqual((no_claims.outcome, no_claims.report.stop_reason), ("EXHAUSTED", "MODEL_LIMIT"))
        self.assertEqual((rejected.outcome,rejected.report.stop_reason),("FAILED","FINAL_ACTION_REQUIRED"))
        good = self.answer(Provider(first, final(statement("Hold Charm.",identity(1)),gaps=("Unknown matchup",))), limits=limits)
        self.assertEqual((good.outcome,good.report.stop_reason),("PARTIAL","MODEL_LIMIT"))
        self.assertEqual(good.report.model_attempts,2)

    def test_time_exhausted_during_batch_and_after_provider_response(self):
        original = type(self.index).get_gold_unit
        def delayed(index, knowledge_id):
            self.clock.now += 3
            return original(index, knowledge_id)
        limits = core.QueryLimits(wall_seconds=2)
        action = tools(("get_unit",{"knowledge_id":identity(1)}),("get_unit",{"knowledge_id":identity(2)}))
        with patch.object(type(self.index), "get_gold_unit", delayed):
            result = self.answer(Provider(action), limits=limits)
        self.assertEqual((result.outcome,result.report.stop_reason),("EXHAUSTED","DEADLINE"))
        self.assertEqual(result.report.tool_attempts,1)
        self.assertEqual(result.report.total_seconds,3)
        self.clock.now=0
        def late(_):
            self.clock.now=3
            return final()
        result = self.answer(Provider(late), limits=limits)
        self.assertEqual(result.outcome,"EXHAUSTED")
        self.assertEqual(result.report.model_attempts,1)
        self.assertEqual(result.report.calls[0].error_code,"DEADLINE")

    def test_catalog_binding_and_prompt_exact_boundary(self):
        limits=core.QueryLimits()
        normal=self.answer(Provider(final()))
        needed=normal.report.initial_prompt_units+limits.initial_reserve
        inside=self.answer(Provider(final()),limits=replace(limits,context_units=needed))
        outside=self.answer(Provider(),limits=replace(limits,context_units=needed-1))
        self.assertEqual(inside.report.preflight,"fit")
        self.assertEqual((outside.report.preflight,outside.report.stop_reason),("overflow","KNOWLEDGE_CATALOG_TOO_LARGE"))
        self.assertEqual((outside.report.model_attempts,outside.report.tool_attempts),(0,0))
        self.assertEqual(outside.report.calls,())
        large_action = replace(limits, action_tokens=20000)
        edge = normal.report.initial_prompt_units + large_action.initial_reserve
        wide = self.answer(Provider(final()), limits=replace(large_action, context_units=edge))
        refused = Provider()
        overflow = self.answer(refused, limits=replace(large_action, context_units=edge-1))
        self.assertEqual(wide.report.preflight, "fit")
        self.assertEqual(overflow.report.preflight, "overflow")
        self.assertEqual(refused.requests, [])
        self.assertEqual(overflow.report.model_attempts, 0)
        old_catalog=self.catalog
        self.gold=core.GoldConfig(self.root / "empty-gold")
        core.initialize_gold_store(self.gold)
        self.pin(())
        mismatch = self.answer(Provider(),catalog=old_catalog)
        self.assertEqual((mismatch.outcome,mismatch.report.model_attempts,mismatch.report.preflight),
                         ("FAILED",0,"binding_failed"))
        self.assertEqual(self.answer(Provider(final())).outcome,"INSUFFICIENT_EVIDENCE")

    def test_context_window_resolves_from_model_or_explicit_configuration(self):
        flash = core.DeepSeekQueryProvider()
        self.assertEqual(flash.context_window_tokens, 1_048_576)
        self.assertEqual(core.DeepSeekQueryProvider(model="deepseek-v4-pro").context_window_tokens, 1_048_576)
        self.assertIsNone(core.DeepSeekQueryProvider(model="custom-deployment").context_window_tokens)
        provider = Provider(final())
        provider.context_window_tokens = flash.context_window_tokens
        result = self.answer(provider, limits=core.QueryLimits(context_units=2_000_000))
        self.assertEqual(result.report.limits.context_units, flash.context_window_tokens)

        provider = Provider(final())
        provider.context_window_tokens = None
        missing = self.answer(provider)
        self.assertEqual((missing.outcome, missing.report.stop_reason), ("FAILED", "CONTEXT_WINDOW_UNAVAILABLE"))
        self.assertFalse(provider.requests)
        configured = self.answer(provider, limits=core.QueryLimits(context_units=120_000))
        self.assertEqual(configured.report.limits.context_units, 120_000)
        self.assertEqual(configured.report.preflight, "fit")

    def test_full_batch_fit_and_overflow_use_the_existing_token_counter(self):
        batch = tools(("get_unit", {"knowledge_id": identity(1)}))
        answer = final(statement("Hold Charm in lane.", identity(1)))
        limits = core.QueryLimits(model_attempts=2)

        def count_tokens(payload):
            return len(payload) // 2 + 1

        normal = self.answer(Provider(batch, answer), limits=limits, token_counter=count_tokens)
        self.assertEqual(normal.report.unit_basis, "configured_counter")
        needed = normal.report.calls[-1].prompt_units + limits.final_tokens + limits.framing_units
        exact = self.answer(Provider(batch, answer), limits=replace(limits, context_units=needed),
                            token_counter=count_tokens)
        self.assertEqual((exact.outcome, exact.report.stop_reason), ("PARTIAL", "MODEL_LIMIT"))
        self.assertEqual(exact.claims[0].citations[0].knowledge_id, identity(1))

        refused = Provider(batch)
        over = self.answer(refused, limits=replace(limits, context_units=needed - 1), token_counter=count_tokens)
        self.assertEqual((over.outcome, over.report.stop_reason), ("EXHAUSTED", "CONTEXT_LIMIT"))
        self.assertEqual(len(refused.requests), 1)
        self.assertEqual(over.report.tool_attempts, 1)
        self.assertEqual(over.report.evidence_ids, ())

    def test_held_query_survives_gold_and_index_advancement(self):
        old_reference = self.loaded.reference
        old_generation = self.index.generation
        def advance(_):
            changed = replace(self.champion, title="Advanced snapshot",
                              version=replace(self.champion.version, document_version=2))
            self.pin((changed,self.general))
            return tools(("get_unit",{"knowledge_id":identity(1)}))

        def answer(messages):
            group = json.loads(messages[-1]["content"])["tool_results"]
            self.assertEqual(group[0]["result"]["document_title"], self.champion.title)
            self.assertEqual(group[0]["result"]["document_version"], self.champion.document_version)
            return final(statement("Hold Charm against an engage.",identity(1)))

        result = self.answer(Provider(advance,answer))
        self.assertEqual(result.outcome,"ANSWERED")
        self.assertEqual((result.report.snapshot_reference,result.report.index_generation),(old_reference,old_generation))
        self.assertNotEqual(self.loaded.reference,old_reference)

    def test_catalog_and_structure_are_not_citation_evidence(self):
        citation=final(statement("An invented answer.",identity(1)))
        self.assertEqual(self.answer(Provider(citation)).report.stop_reason,"UNKNOWN_CITATION")
        model_url = final(statement("See https://youtube.com/watch?v=invented",identity(1)))
        checked = self.answer(Provider(tools(("get_unit",{"knowledge_id":identity(1)})), model_url))
        self.assertEqual(checked.report.stop_reason,"INVALID_FINAL_ACTION")
        result=self.answer(Provider(tools(("inspect_context",{"document_id":self.champion.document_id,"limit":1})),citation))
        self.assertEqual(result.report.stop_reason,"UNKNOWN_CITATION")

    def test_conflicts_citation_validation_and_source_load_once(self):
        batch=tools(("get_unit",{"knowledge_id":identity(1)}),("get_unit",{"knowledge_id":identity(3)}))
        claims=(statement("Keep Charm.",identity(1)), statement("Earlier advice differs.",identity(3)))
        mismatch=self.answer(Provider(batch,final(*claims)))
        self.assertEqual(mismatch.report.stop_reason,"UNACKNOWLEDGED_CONFLICT")
        for claim in claims:
            hidden = self.answer(Provider(batch, final(claim)))
            self.assertEqual((hidden.outcome, hidden.report.stop_reason), ("FAILED", "UNACKNOWLEDGED_CONFLICT"))
        qualified=final(*claims, conflicts=(statement("The sources disagree.",identity(1),identity(3)),))
        with patch("league_knowledge_platform.query.load_integration_source",wraps=load_integration_source) as lookup:
            result=self.answer(Provider(batch,qualified))
        self.assertEqual(result.outcome,"PARTIAL")
        self.assertEqual(len(result.conflicts[0].citations),2)
        self.assertEqual(lookup.call_count,2)
        changed=replace(self.a,source_item_id="missing")
        champion=replace(self.champion,version=replace(self.champion.version,document_version=2),
                         units=(replace(self.champion.units[0],provenance=(changed,)),))
        self.pin((champion,self.general))
        error=self.answer(Provider(batch,qualified))
        self.assertEqual((error.outcome,error.report.stop_reason),("FAILED","CITATION_SOURCE_MISMATCH"))

    def test_provider_failure_never_converts_earlier_evidence_to_an_answer(self):
        result=self.answer(Provider(tools(("get_unit",{"knowledge_id":identity(1)})), core.QueryError("RATE_LIMIT")))
        self.assertEqual((result.outcome,result.report.stop_reason),("FAILED","RATE_LIMIT"))
        self.assertEqual(result.claims,())
        self.assertEqual(result.report.model_attempts,2)
        self.assertIsNone(result.report.usage.input_tokens)

    def test_transient_usage_cost_and_clock_accounting_with_repeated_catalog(self):
        metadata={"prompt_tokens":100, "completion_tokens":12, "prompt_cache_hit_tokens":20}
        def initial(_):
            self.clock.now+=1
            return tools(("get_unit",{"knowledge_id":identity(1)}))
        def end(_):
            self.clock.now+=2
            return final(statement("Hold Charm.",identity(1)))
        prices=core.QueryPricing("offline-model","USD","fixture rates as of Dec 20",Decimal("2"),Decimal("1"),Decimal("3"))
        result=self.answer(Provider(initial,end,metadata=metadata),pricing=prices)
        rpt=result.report
        self.assertEqual(rpt.total_seconds,3)
        model_calls=[call for call in rpt.calls if call.kind=="model"]
        self.assertEqual([call.elapsed_seconds for call in model_calls],[1,2])
        self.assertEqual((rpt.usage.input_tokens,rpt.usage.output_tokens,rpt.usage.cached_input_tokens),(200,24,40))
        self.assertEqual(rpt.cost,Decimal("0.000432"))
        self.assertEqual(rpt.cost_basis,"estimated")
        self.assertEqual(rpt.catalog_input_cost,sum(c.catalog_input_cost for c in model_calls))
        self.assertGreater(model_calls[1].prompt_units,model_calls[0].prompt_units)
        self.assertEqual(rpt.unit_basis,"utf8_bytes_estimate")
        self.assertEqual(rpt.catalog_prompt_units,rpt.catalog_units * 2)
        self.assertEqual(rpt.evidence_ids,(identity(1),))
        unknown=self.answer(Provider(final(),metadata={"prompt_tokens":100}),pricing=prices)
        self.assertIsNone(unknown.report.cost)
        self.assertEqual(unknown.report.cost_basis,"unavailable")
        self.assertIsNone(unknown.report.usage.output_tokens)
        partial = self.answer(Provider(final(), metadata={"prompt_tokens":100, "prompt_cache_hit_tokens":20}), pricing=prices)
        self.assertIsNone(partial.report.cost)
        self.assertGreater(partial.report.catalog_input_cost, Decimal(0))
        self.assertEqual(partial.report.catalog_cost_basis, "estimated_share_of_input_cost_by_catalog_prompt_units")


class FakeHTTP(requests.adapters.BaseAdapter):
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status
        self.requests = []

    def send(self, request, **kwargs):
        self.requests.append((request,kwargs))
        response=requests.Response()
        response.status_code=self.status
        response._content=self.payload
        response._content_consumed=True
        return response

    def close(self):
        pass


class ProviderTests(unittest.TestCase):
    def call(self, adapter, metadata, *, cap=4096, deadline=lambda:None):
        with core.DeepSeekQueryProvider(api_key="fixture-key",http_adapter=adapter) as provider:
            return provider.complete([{"role":"user","content":"fixture"}],max_tokens=512,timeout=3,
                                     response_bytes=cap,check_deadline=deadline,
                                     on_metadata=lambda model,usage:metadata.append((model,usage)))

    def test_bounded_json_http_and_usage(self):
        body={"model":"offline-model","usage":{"prompt_tokens":0},"choices":[
            {"finish_reason":"stop","message":{"role":"assistant","content":json.dumps(final())}}]}
        adapter=FakeHTTP(json.dumps(body).encode())
        metadata=[]
        self.assertEqual(self.call(adapter,metadata),final())
        req,kw=adapter.requests[0]
        self.assertEqual(req.url,"https://api.deepseek.com/chat/completions")
        self.assertEqual(kw["timeout"],(3,3))
        sent=json.loads(req.body)
        self.assertEqual(sent["thinking"],{"type":"disabled"})
        self.assertEqual(sent["response_format"],{"type":"json_object"})
        self.assertEqual(metadata,[("offline-model",{"prompt_tokens":0})])

    def test_malformed_truncation_http_failures_and_wire_size(self):
        for payload,status,limit,code in (
            (b"{",200,4096,"MALFORMED_RESPONSE_JSON"),
            (b'{"choices":[{"finish_reason":"length"}]}',200,4096,"OUTPUT_TRUNCATED"),
            (b'{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":" "}}]}',200,4096,"INCOMPLETE_RESPONSE"),
            (b"{}",429,4096,"RATE_LIMIT"),
            (b"{}",200,1,"INVALID_OUTPUT"),
        ):
            with self.subTest(code=code):
                adapter=FakeHTTP(payload,status)
                with self.assertRaises(core.QueryError) as caught:
                    self.call(adapter,[],cap=limit)
                self.assertEqual(caught.exception.code,code)
                self.assertEqual(len(adapter.requests),1)

    def test_response_reader_checks_deadline_between_chunks(self):
        attempts=0
        def check():
            nonlocal attempts
            attempts+=1
            if attempts==3:
                raise core.QueryError("DEADLINE")
        adapter=FakeHTTP(b'{"choices": []}')
        with self.assertRaises(core.QueryError) as caught:
            self.call(adapter,[],deadline=check)
        self.assertEqual(caught.exception.code,"DEADLINE")
        self.assertEqual(len(adapter.requests),1)
