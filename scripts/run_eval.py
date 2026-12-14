"""Step 6: full evaluation - retrieval strategies, answer quality, baselines, ablations,
evidence-dependency test, runtime and failure analysis.

    python scripts/run_eval.py                       # verified queries only
    python scripts/run_eval.py --include-unverified  # while you are still verifying
Outputs (results/): retrieval.csv, answers.csv, summary.json, summary.md, failures.csv
"""
import json
import statistics
import time

import pandas as pd

from _common import ROOT, base_parser, cfg_from, write_json

from finvest.evaluation import citation_precision, retrieval_metrics, score_answer
from finvest.retrieval.router import STRATEGIES
from finvest.system import FinVestigator

SYSTEMS = {
    # name: (strategy, decomposition, verifier)
    "baseline_bm25_rag": ("bm25", False, False),
    "baseline_dense_rag": ("dense", False, False),
    "full_system": ("adaptive", True, True),
    "ablation_no_router(hybrid)": ("hybrid", True, True),
    "ablation_no_decomposition": ("adaptive", False, True),
    "ablation_no_verifier": ("adaptive", True, False),
}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


def main():
    p = base_parser(__doc__)
    p.add_argument("--include-unverified", action="store_true")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    a = p.parse_args()
    cfg = cfg_from(a)
    out_dir = ROOT / cfg.get_path("paths.results_dir")
    queries = [json.loads(l) for l in (ROOT / "eval" / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if not a.include_unverified:
        queries = [q for q in queries if q.get("verified")]
    print(f"[eval] {len(queries)} queries")
    fv = FinVestigator(cfg)

    # ---------------------------------------------------------------- retrieval
    rrows = []
    for strat in STRATEGIES:
        if strat == "dense" and fv.dense is None:
            continue
        for q in queries:
            if not q.get("evidence"):
                continue
            t0 = time.perf_counter()
            hits, _ = fv.retrieve(q["query"], strat, a.k)
            ms = 1000 * (time.perf_counter() - t0)
            rows = [{"text": h.text, **h.meta} for h in hits]
            m = retrieval_metrics(rows, q["evidence"], a.k)
            rrows.append({"strategy": strat, "id": q["id"], "intent": q["intent"], "latency_ms": ms, **m})
    rdf = pd.DataFrame(rrows)
    rdf.to_csv(out_dir / "retrieval.csv", index=False)
    rsum = rdf.groupby("strategy")[["hit", "mrr", "ndcg", "evidence_recall", "all_evidence", "latency_ms"]].mean().round(3)
    rby = rdf.pivot_table(index="intent", columns="strategy", values="evidence_recall", aggfunc="mean").round(3)
    print("\nRetrieval (k=%d)\n" % a.k, rsum.to_string(), "\n\nEvidence recall by intent\n", rby.to_string())

    # ---------------------------------------------------------------- answers
    arows = []
    for name in a.systems:
        strat, dec, ver = SYSTEMS[name]
        if strat == "dense" and fv.dense is None:
            continue
        for q in queries:
            t0 = time.perf_counter()
            out = fv.ask(q["query"], strategy=strat, decomposition=dec, verify=ver, use_llm=False)
            ms = 1000 * (time.perf_counter() - t0)
            s = score_answer(q, out)
            arows.append({"system": name, "id": q["id"], "intent": q["intent"], "answer_type": q["answer_type"],
                          "multi_hop": q.get("multi_hop", False), "correct": s["correct"],
                          "abstained": s["abstained"], "detail": s["detail"], "decision": out["decision"],
                          "uncertainty": out["uncertainty"]["level"], "citation_precision": citation_precision(q, out, fv.store),
                          "latency_ms": ms, "query": q["query"], "answer": out["answer"][:400],
                          "reference": q.get("reference_answer") or q.get("reference_list") or q.get("reference_keywords")
                          or q.get("reference_label") or "ABSTAIN"})
        acc = sum(r["correct"] for r in arows if r["system"] == name) / max(1, len(queries))
        print(f"[eval] {name:30s} accuracy={acc:.3f}")
    adf = pd.DataFrame(arows)
    adf.to_csv(out_dir / "answers.csv", index=False)

    def summarize(df):
        ans = df[df.answer_type != "abstain"]
        una = df[df.answer_type == "abstain"]
        lat = list(df.latency_ms)
        return {"accuracy": round(df.correct.mean(), 3), "accuracy_answerable": round(ans.correct.mean(), 3) if len(ans) else None,
                "multi_hop_accuracy": round(df[df.multi_hop].correct.mean(), 3) if df.multi_hop.any() else None,
                "abstention_on_unanswerable": round(una.correct.mean(), 3) if len(una) else None,
                "false_abstention_rate": round(ans.abstained.mean(), 3) if len(ans) else None,
                "wrong_non_abstained_rate": round(((~ans.correct) & (~ans.abstained)).mean(), 3) if len(ans) else None,
                "citation_precision": round(df.citation_precision.dropna().mean(), 3) if df.citation_precision.notna().any() else None,
                "latency_ms_mean": round(statistics.mean(lat), 1), "latency_ms_p50": round(pct(lat, 50), 1),
                "latency_ms_p95": round(pct(lat, 95), 1)}

    summary = {name: summarize(adf[adf.system == name]) for name in adf.system.unique()}
    by_intent = adf.pivot_table(index="intent", columns="system", values="correct", aggfunc="mean").round(3)

    # ---------------------------------------------------------------- evidence dependency (requirement D)
    dep = []
    for q in queries:
        if not q.get("multi_hop"):
            continue
        full = fv.ask(q["query"], use_llm=False)
        if not score_answer(q, full)["correct"]:
            continue
        n_sub = len(full["plan"]["sub_questions"])
        for i in range(n_sub):
            out = fv.ask(q["query"], use_llm=False, drop_sub=i)
            s = score_answer(q, out)
            dep.append({"id": q["id"], "dropped_sub": i, "n_subs": n_sub, "still_correct": s["correct"],
                        "decision": out["decision"]})
    dep_df = pd.DataFrame(dep)
    dependency = {"pairs_tested": len(dep_df),
                  "answer_changed_or_abstained_rate": float(round(1 - dep_df.still_correct.mean(), 3)) if len(dep_df) else None}
    print("\nEvidence dependency:", dependency)

    # ---------------------------------------------------------------- failures
    fails = adf[(adf.system == "full_system") & (~adf.correct)].copy()
    fails["failure_category"] = ""          # fill manually: retrieval_miss | extraction_error | period_mismatch | ...
    fails["notes"] = ""
    fails.to_csv(out_dir / "failures.csv", index=False)

    result = {"n_queries": len(queries), "retrieval": rsum.to_dict(orient="index"),
              "evidence_recall_by_intent": rby.to_dict(), "answers": summary,
              "answers_by_intent": by_intent.to_dict(), "evidence_dependency": dependency}
    write_json(out_dir / "summary.json", result)
    md = ["# Evaluation summary", f"Queries: {len(queries)}", "", "## Retrieval (k=%d)" % a.k, rsum.to_markdown(),
          "", "## Evidence recall by intent", rby.to_markdown(), "", "## Answer quality",
          pd.DataFrame(summary).T.to_markdown(), "", "## Accuracy by intent", by_intent.to_markdown(), "",
          "## Evidence dependency", json.dumps(dependency)]
    (out_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n", pd.DataFrame(summary).T.to_string())
    print(f"-> {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
