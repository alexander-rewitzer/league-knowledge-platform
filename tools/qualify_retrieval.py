"""Small local-only qualification runner; no downloads, model choice or benchmark service."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import tempfile
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from league_knowledge_platform import (
    GoldConfig, RetrievalIndexConfig, RetrievalIndexError, LocalSentenceTransformerEmbedding,
    decode_embedding_profile, load_gold_snapshot, rebuild_retrieval_index, open_retrieval_index,
)
from league_knowledge_platform._deepseek_json import strict_json
from league_knowledge_platform.retrieval_index_models import require


def relevance_metrics(ranked, grades, support_sets):
    """Fixture mathematics alone is not evidence of any embedding model's quality."""
    positive={k for k,v in grades.items() if v>0}
    def recall(k):return len(set(ranked[:k]) & positive)/len(positive) if positive else None
    dcg=sum((2**grades.get(v,0)-1)/math.log2(i+2) for i,v in enumerate(ranked[:5]))
    ideal=sum((2**g-1)/math.log2(i+2) for i,g in enumerate(sorted(grades.values(),reverse=True)[:5]))
    covered=set(ranked[:5])
    return {"recall_at_3":recall(3),"recall_at_5":recall(5),"ndcg_at_5":dcg/ideal if ideal else None,
        "support_coverage_at_5":max((len(covered & set(s))/len(s) for s in support_sets),default=None),
        "full_support_at_5":any(set(s)<=covered for s in support_sets)}


def distribution(values):
    values=sorted(values)
    return {"count":len(values),"p50_ns":statistics.median(values),
            "p95_ns":values[math.ceil(.95*len(values))-1]} if values else None


def _validate_cases(cases, loaded):
    require(cases.get("schema_version")==1 and type(cases["schema_version"]) is int,"QUALIFICATION_LABELS")
    require(cases.get("snapshot_reference")==asdict(loaded.reference),"QUALIFICATION_SNAPSHOT")
    require(cases.get("evidence_kind") in ("synthetic","real_gold"),"QUALIFICATION_LABELS")
    known={u.knowledge_id for d in loaded.snapshot.documents for u in d.units}
    require(type(cases.get("cases")) is list and bool(cases["cases"]),"QUALIFICATION_LABELS")
    ids=set()
    for c in cases["cases"]:
        require(type(c) is dict and set(c)=={"id","query","grades","support_sets"},"QUALIFICATION_LABELS")
        require(type(c["id"]) is str and c["id"] not in ids and bool(c["id"]),"QUALIFICATION_LABELS");ids.add(c["id"])
        require(type(c["query"]) is str and bool(c["query"].strip()),"QUALIFICATION_LABELS")
        require(type(c["grades"]) is dict and bool(c["grades"]) and set(c["grades"])<=known,"QUALIFICATION_LABELS")
        require(all(type(v) is int and v in (0,1,2) for v in c["grades"].values())
                and any(c["grades"].values()),"QUALIFICATION_LABELS")
        require(type(c["support_sets"]) is list and bool(c["support_sets"]),"QUALIFICATION_LABELS")
        for support in c["support_sets"]:
            require(type(support) is list and bool(support) and len(set(support))==len(support)
                    and all(c["grades"].get(v,0)>0 for v in support),"QUALIFICATION_LABELS")


def qualify(cases, candidates, gold_config, *, _factory=None, _clock=perf_counter_ns):
    """CLI always uses the real local adapter. Injection is explicitly contract-only."""
    report={"status":"BLOCKED","snapshot_reference":None,"model_selected":None,
            "answer_quality_validated":False,"end_to_end_answer_latency_measured":False,
            "evidence_scope":"contract_test_only" if _factory else "unavailable",
            "latency_measurements":None,"candidates":[],"reasons":[]}
    if cases.get("labels_reviewed") is not True or not isinstance(cases.get("reviewed_by"),str) or not cases["reviewed_by"].strip():
        report["reasons"].append("LABELS_UNREVIEWED")
    if len(candidates)<2:report["reasons"].append("COMPARATIVE_QUALIFICATION_BLOCKED_ASSETS_UNAVAILABLE")
    else:
        names=set()
        for candidate in candidates:
            require(type(candidate) is dict and set(candidate)=={"name","model_path","profile","approved_for_local_use"},"QUALIFICATION_CANDIDATE")
            require(type(candidate["name"]) is str and bool(candidate["name"]) and candidate["name"] not in names,"QUALIFICATION_CANDIDATE")
            names.add(candidate["name"])
            if candidate["approved_for_local_use"] is not True or not Path(candidate["model_path"]).is_dir():
                report["reasons"].append("COMPARATIVE_QUALIFICATION_BLOCKED_ASSETS_UNAVAILABLE")
    if report["reasons"]:return report
    began=_clock();loaded=load_gold_snapshot(gold_config);canonical_load_ns=_clock()-began
    _validate_cases(cases,loaded)
    report.update(status="COMPLETED_TECHNICAL_QUALIFICATION",snapshot_reference=asdict(loaded.reference),
        evidence_scope="contract_test_only" if _factory else "labelled_"+cases["evidence_kind"]+"_retrieval",
        canonical_load_ns=canonical_load_ns,
        protocol={"warmups_per_query":3,"timed_repetitions_per_query":10,"diagnostic_cutoffs":[3,5]},
        environment={"python":platform.python_version(),"platform":platform.platform(),"processor":platform.processor()})
    factory=LocalSentenceTransformerEmbedding if _factory is None else _factory
    with tempfile.TemporaryDirectory(prefix="retrieval-qualification-") as root:
        for number,candidate in enumerate(candidates):
            item={"name":candidate["name"],"status":"FAILED"}
            try:
                profile=decode_embedding_profile(candidate["profile"])
                item.update(profile=candidate["profile"],profile_sha256=profile.fingerprint)
                start=_clock();embedding=factory(candidate["model_path"],profile);embedding.prepare();item["cold_model_prepare_ns"]=_clock()-start
                item["runtime_settings"]=getattr(embedding,"runtime_settings",{})
                index=RetrievalIndexConfig(Path(root)/f"candidate-{number}.sqlite3")
                start=_clock();result=rebuild_retrieval_index(embedding,gold_config=gold_config,index_config=index);item["index_build_ns"]=_clock()-start
                require(result.snapshot_reference==loaded.reference,"QUALIFICATION_SNAPSHOT_CHANGED")
                start=_clock();session=open_retrieval_index(loaded,embedding,index_config=index);item["index_capture_ns"]=_clock()-start
                start=_clock();session.search(cases["cases"][0]["query"],limit=5);item["first_query_ns"]=_clock()-start
                records=[];all_times=[]
                for c in cases["cases"]:
                    for _ in range(3):session.search(c["query"],limit=5)
                    samples=[];orders=[];embedding_times=[];search_times=[];resolution_times=[]
                    for _ in range(10):
                        start=_clock();page=session.search(c["query"],limit=5)
                        for m in page.matches:session.get_gold_unit(m.knowledge_id)
                        samples.append(_clock()-start)
                        orders.append(tuple(m.knowledge_id for m in page.matches))
                        embedding_times.append(page.query_embedding_ns);search_times.append(page.search_ns);resolution_times.append(page.resolution_ns)
                    ranked=orders[0];all_times.extend(samples)
                    records.append({"id":c["id"],"ranked_ids":ranked,"observed_rank_orders":len(set(orders)),
                        "support_ranks":{v:ranked.index(v)+1 if v in ranked else None for v in c["grades"] if c["grades"][v]>0},
                        "metrics":relevance_metrics(ranked,c["grades"],c["support_sets"]),
                        "retrieval":distribution(samples),"embedding":distribution(embedding_times),
                        "exact_search":distribution(search_times),"result_resolution":distribution(resolution_times)})
                item.update(status="COMPLETE",cases=records,latency=distribution(all_times))
            except RetrievalIndexError as e:item["failure"]=e.code
            except Exception:item["failure"]="QUALIFICATION_OPERATION_FAILED"
            report["candidates"].append(item)
    if any(c["status"]!="COMPLETE" for c in report["candidates"]):report["status"]="INCOMPLETE_QUALIFICATION"
    settings=[c.get("runtime_settings") for c in report["candidates"] if c["status"]=="COMPLETE"]
    if settings and any(s!=settings[0] for s in settings):
        report["status"]="INCOMPLETE_QUALIFICATION";report["reasons"].append("RUNTIME_SETTINGS_DIFFER")
    if any(c["status"]=="COMPLETE" for c in report["candidates"]):
        report["latency_measurements"]="contract_test_only" if _factory else "measured_local_retrieval_stages"
    report["model_selection_note"]="Pending human relevance/coverage and query-latency review; no automatic cost/size winner."
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-root",default="data/gold")
    parser.add_argument("--cases",default=str(Path(__file__).resolve().parents[1]/"tests/fixtures/retrieval/qualification-cases.json"))
    parser.add_argument("--candidate",action="append",default=[],help="Approved local candidate manifest JSON; repeat for comparison")
    args=parser.parse_args(argv)
    try:
        cases=strict_json(Path(args.cases).read_text(encoding="utf-8"))
        candidates=[strict_json(Path(p).read_text(encoding="utf-8")) for p in args.candidate]
        report=qualify(cases,candidates,GoldConfig(args.gold_root))
    except RetrievalIndexError as e:report={"status":"FAILED","failure":e.code}
    except Exception:report={"status":"FAILED","failure":"QUALIFICATION_INPUT"}
    print(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2))
    return 0 if report["status"]=="COMPLETED_TECHNICAL_QUALIFICATION" else 2


if __name__=="__main__":raise SystemExit(main())
