"""Step 7: resource-constrained optimisation experiments (requirement G).

    python scripts/run_experiments.py --exp embed index k        # quick ones (reuse main corpus)
    python scripts/run_experiments.py --exp chunk                # re-ingests corpus 3x (slower)
    python scripts/run_experiments.py --exp llm                  # needs Ollama running

Every experiment varies ONE factor and records quality AND cost; results/experiments/*.csv + *.png.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

import pandas as pd

from _common import ROOT, base_parser, cfg_from

from finvest.evaluation import retrieval_metrics, score_answer
from finvest.system import FinVestigator

# CPU-friendly candidates (22M / 33M / 33M parameters). Add "sentence-transformers/all-mpnet-base-v2" (110M) on a GPU.
EMBED_MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L12-v2",
                "BAAI/bge-small-en-v1.5"]


def load_queries(include_unverified=True):
    qs = [json.loads(l) for l in (ROOT / "eval" / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return [q for q in qs if include_unverified or q.get("verified")]


def ensure_dense(fv: FinVestigator) -> float:
    rows = fv.store.all_chunks()
    missing = [r for r in rows if r["chunk_id"] not in set(fv.dense.ids)]
    t0 = time.perf_counter()
    for i in range(0, len(missing), 512):
        b = missing[i:i + 512]
        fv.dense.add([r["chunk_id"] for r in b], [r["text"] for r in b])
    fv.dense.save(fv.dense_dir)
    return time.perf_counter() - t0


def retrieval_eval(fv, queries, strategies, k=10):
    out = []
    for s in strategies:
        lat, ms = [], []
        for q in queries:
            if not q.get("evidence"):
                continue
            t0 = time.perf_counter()
            hits, _ = fv.retrieve(q["query"], s, k)
            lat.append(1000 * (time.perf_counter() - t0))
            ms.append(retrieval_metrics([{"text": h.text, **h.meta} for h in hits], q["evidence"], k))
        out.append({"strategy": s, "k": k, "evidence_recall": statistics.mean(m["evidence_recall"] for m in ms),
                    "mrr": statistics.mean(m["mrr"] for m in ms), "ndcg": statistics.mean(m["ndcg"] for m in ms),
                    "latency_ms": statistics.mean(lat), "p95_ms": sorted(lat)[int(0.95 * (len(lat) - 1))]})
    return out


def plot(df, x, ys, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(ys), figsize=(5 * len(ys), 3.6))
        axes = axes if len(ys) > 1 else [axes]
        for ax, y in zip(axes, ys):
            for key, g in (df.groupby("strategy") if "strategy" in df else [("", df)]):
                ax.plot(g[x].astype(str), g[y], marker="o", label=key)
            ax.set_xlabel(x); ax.set_title(y); ax.grid(alpha=.3)
        axes[-1].legend(fontsize=8)
        fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    except Exception as e:
        print("plot failed:", e)


def exp_embed(cfg, qs, out):
    rows = []
    for m in EMBED_MODELS:
        c = cfg.copy_with(**{"retrieval.embedding_model": m, "retrieval.index_type": "flat"})
        fv = FinVestigator(c, load_models=False)
        enc_s = ensure_dense(fv)
        n = len(fv.dense.ids)
        params = sum(p.numel() for p in fv.dense.enc.model.parameters()) / 1e6
        for r in retrieval_eval(fv, qs, ["dense", "adaptive"]):
            rows.append({"model": m.split("/")[-1], "params_M": round(params, 1), "dim": fv.dense.enc.dim,
                         "encode_s_total": round(enc_s, 1), "chunks": n,
                         "index_MB": round(fv.dense.vecs.nbytes / 1e6, 1), **r})
        print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(out / "embedding_models.csv", index=False)
    plot(df.rename(columns={"model": "x"}), "x", ["evidence_recall", "latency_ms"], out / "embedding_models.png",
         "Embedding model")


def exp_index(cfg, qs, out):
    rows = []
    base = FinVestigator(cfg.copy_with(**{"retrieval.index_type": "flat"}), load_models=False)
    ensure_dense(base)
    exact = {q["id"]: [c for c, _ in base.dense.search(q["query"], 10)] for q in qs}
    for idx, ef in [("flat", None), ("hnsw", 16), ("hnsw", 64), ("hnsw", 256)]:
        c = cfg.copy_with(**{"retrieval.index_type": idx, "retrieval.hnsw_ef_search": ef or 64})
        fv = FinVestigator(c, load_models=False)
        t0 = time.perf_counter()
        fv.dense.load(fv.dense_dir)                 # rebuild index structure from cached vectors
        build_s = time.perf_counter() - t0
        lat, overlap = [], []
        for q in qs:
            t1 = time.perf_counter()
            got = [cid for cid, _ in fv.dense.search(q["query"], 10)]
            lat.append(1000 * (time.perf_counter() - t1))
            overlap.append(len(set(got) & set(exact[q["id"]])) / 10)
        r = retrieval_eval(fv, qs, ["dense"])[0]
        rows.append({"index": f"{idx}" + (f"(ef={ef})" if ef else ""), "build_s": round(build_s, 3),
                     "recall_vs_exact@10": round(statistics.mean(overlap), 3),
                     "query_ms": round(statistics.mean(lat), 2), "evidence_recall": r["evidence_recall"],
                     "n_vectors": len(fv.dense.ids)})
        print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(out / "index_type.csv", index=False)
    plot(df.rename(columns={"index": "x"}), "x", ["recall_vs_exact@10", "query_ms"], out / "index_type.png",
         "Exact (Flat) vs approximate (HNSW)")


def exp_k(cfg, qs, out):
    fv = FinVestigator(cfg)
    rows = []
    for k in [3, 5, 10, 20]:
        r = retrieval_eval(fv, qs, ["bm25", "dense", "adaptive"], k)
        acc, lat = [], []
        for q in qs:
            t0 = time.perf_counter()
            o = fv.ask(q["query"], k=k, use_llm=False)
            lat.append(1000 * (time.perf_counter() - t0))
            acc.append(score_answer(q, o)["correct"])
        for x in r:
            rows.append({**x, "answer_accuracy(full)": round(statistics.mean(acc), 3),
                         "answer_latency_ms": round(statistics.mean(lat), 1)})
        print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(out / "retrieval_depth.csv", index=False)
    plot(df, "k", ["evidence_recall", "answer_accuracy(full)", "answer_latency_ms"], out / "retrieval_depth.png",
         "Retrieval depth k")


def exp_chunk(cfg, qs, out):
    from subprocess import run

    rows = []
    for cs, ov in [(120, 20), (200, 40), (400, 60)]:
        sub = f"data/processed/exp_chunk_{cs}"
        over = [f"chunking.chunk_size={cs}", f"chunking.overlap={ov}", f"paths.db={sub}/finvest.sqlite",
                f"paths.index_dir={sub}/index", f"paths.results_dir={sub}/results"]   # keep results/ untouched
        if not (ROOT / sub / "finvest.sqlite").exists():
            t0 = time.perf_counter()
            run([sys.executable, str(ROOT / "scripts" / "ingest.py"), "--set", *over], check=True, cwd=ROOT)
            ingest_s = time.perf_counter() - t0
        else:
            ingest_s = float("nan")
        c = cfg.copy_with(**{"chunking.chunk_size": cs, "chunking.overlap": ov, "paths.db": f"{sub}/finvest.sqlite",
                             "paths.index_dir": f"{sub}/index"})
        fv = FinVestigator(c)
        n = fv.store.stats()["chunks"]
        for r in retrieval_eval(fv, qs, ["bm25", "dense", "adaptive"]):
            rows.append({"chunk_size": cs, "chunks": n, "ingest_s": round(ingest_s, 1), **r})
        acc = [score_answer(q, fv.ask(q["query"], use_llm=False))["correct"] for q in qs]
        for r in rows[-3:]:
            r["answer_accuracy(full)"] = round(statistics.mean(acc), 3)
        print(rows[-1])
    df = pd.DataFrame(rows); df.to_csv(out / "chunk_size.csv", index=False)
    plot(df, "chunk_size", ["evidence_recall", "mrr", "latency_ms"], out / "chunk_size.png", "Chunk size (words)")


def _llm_unsupported(fv, answer: str, facts: list[str], ev: list[tuple[str, str]], n_ctx: int) -> tuple[int, int]:
    """(unsupported sentences, sentences) of a generated answer. The verified facts come FIRST and nothing is
    cut off, so a sentence that restates a verified fact is always checked against that fact."""
    from finvest.text_utils import split_sentences

    ev_text = "\n".join(facts) + "\n" + "\n".join(t for _, t in ev[:n_ctx])
    sents = split_sentences(answer)
    bad = sum(fv.engine.verifier.check_text(x, ev_text).status != "supported" for x in sents)
    return bad, len(sents)


def _llm_correct(q: dict, answer: str):
    """True/False: the first amount in the answer equals the verified reference value (within its tolerance);
    None for question types without a single reference number."""
    from finvest.text_utils import numbers_in, values_match

    if q.get("answer_type") != "number" or q.get("unit", "USD") != "USD":
        return None
    nums = numbers_in(answer)
    return bool(nums) and values_match(nums[0], q["reference_value"], q.get("tolerance", 0.01))


def _llm_prepare(fv, sample):
    """Evidence for each question, computed once so every setting sees the same ranked chunks."""
    prepared = []
    for q in sample:
        o = fv.ask(q["query"], use_llm=False)
        seen, ev = set(), []
        for sub in o["evidence"]:
            for e in sub:
                if e["chunk_id"] not in seen:
                    seen.add(e["chunk_id"]); ev.append((e["chunk_id"], e["text"]))
        prepared.append((q, [f["statement"] for f in o["supported_facts"]], ev))
    return prepared


def exp_llm(cfg, qs, out):
    """Generator size x context length: latency, prompt/output tokens, correctness of the answer against the
    verified reference, and the share of generated sentences the verifier cannot support.
    Each setting starts with an empty Ollama cache (llm.unload)."""
    import requests
    from finvest.reasoning import llm

    cfg = cfg.copy_with(**{"llm.timeout_s": 600, "llm.max_output_tokens": 250})
    fv = FinVestigator(cfg)
    sample = [q for q in qs if q["answer_type"] in ("number", "percent", "entity", "keywords")][:6]
    prepared = _llm_prepare(fv, sample)
    rows, texts = [], []
    for model in ["qwen2.5:0.5b-instruct", "qwen2.5:1.5b-instruct"]:     # CPU-only laptop
        for n_ctx in [2, 4, 8]:
            llm.unload(cfg, model)
            lat, ptok, otok, unsup, correct, empty, timeouts, used = [], [], [], [], [], 0, 0, []
            for q, facts, ev in prepared:
                try:
                    g = llm.generate(cfg, q["query"], facts, ev, model, n_ctx)
                except requests.Timeout:
                    timeouts += 1
                    continue
                except Exception as e:
                    print("LLM unavailable:", e); return
                lat.append(g["latency_s"]); ptok.append(g.get("prompt_tokens") or 0)
                otok.append(g.get("output_tokens") or 0); used.append(g["n_chunks"])
                bad, n = _llm_unsupported(fv, g["text"], facts, ev, n_ctx)
                empty += n == 0
                unsup.append(bad / max(1, n))
                ok = _llm_correct(q, g["text"])
                if ok is not None:
                    correct.append(ok)
                texts.append({"model": model, "context_chunks": n_ctx, "id": q["id"], "query": q["query"],
                              "answer": g["text"], "correct": ok, "unsupported_sentences": bad, "sentences": n,
                              "latency_s": g["latency_s"]})
            rows.append({"model": model, "context_chunks": n_ctx,
                         "chunks_used": round(statistics.mean(used), 1) if used else None,
                         "answered": len(lat), "timeouts": timeouts, "empty_answers": empty,
                         "correct": f"{sum(correct)}/{len(correct)}" if correct else None,
                         "latency_s_mean": round(statistics.mean(lat), 1) if lat else None,
                         "latency_s_median": round(statistics.median(lat), 1) if lat else None,
                         "prompt_tokens": round(statistics.mean(ptok)) if ptok else None,
                         "output_tokens": round(statistics.mean(otok)) if otok else None,
                         "unsupported_sentence_rate": round(statistics.mean(unsup), 3) if unsup else None})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / "llm_context.csv", index=False)          # saved after every setting
            (out / "llm_outputs.jsonl").write_text("\n".join(json.dumps(t) for t in texts), encoding="utf-8")
    df = pd.DataFrame(rows)
    plot(df.rename(columns={"model": "strategy"}), "context_chunks", ["latency_s_mean", "unsupported_sentence_rate"],
         out / "llm_context.png", "Generator size x context length")


def exp_llm_score(cfg, qs, out):
    """Re-score saved generations (llm_outputs.jsonl) without running the LLM again: correctness against the
    verified reference and the unsupported-sentence rate with the facts first and nothing cut off.
    Latency and token columns are taken over from llm_context.csv."""
    lines = [json.loads(l) for l in (out / "llm_outputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {q["id"]: q for q in qs}
    fv = FinVestigator(cfg)
    prepared = {q["id"]: (q, facts, ev) for q, facts, ev in _llm_prepare(fv, [by_id[i] for i in
                                                                               dict.fromkeys(d["id"] for d in lines)])}
    for d in lines:
        q, facts, ev = prepared[d["id"]]
        d["unsupported_sentences"], d["sentences"] = _llm_unsupported(fv, d["answer"], facts, ev, d["context_chunks"])
        d["correct"] = _llm_correct(q, d["answer"])
    (out / "llm_outputs_scored.jsonl").write_text("\n".join(json.dumps(d) for d in lines), encoding="utf-8")
    rows = []
    for (model, n_ctx), g in pd.DataFrame(lines).groupby(["model", "context_chunks"], sort=False):
        c = [x for x in g["correct"] if x is not None]
        rows.append({"model": model, "context_chunks": n_ctx, "correct": f"{sum(c)}/{len(c)}" if c else None,
                     "unsupported_sentence_rate": round((g.unsupported_sentences / g.sentences.clip(lower=1)).mean(), 3)})
    df = pd.DataFrame(rows)
    old = out / "llm_context.csv"
    if old.exists():
        keep = [c for c in pd.read_csv(old).columns if c not in ("correct", "unsupported_sentence_rate")]
        df = pd.read_csv(old)[keep].merge(df, on=["model", "context_chunks"])
    df.to_csv(out / "llm_context_scored.csv", index=False)
    print(df.to_string(index=False))
    for d in lines:
        print(d["model"].split(":")[1][:4], d["context_chunks"], d["id"], "correct" if d["correct"] else "WRONG",
              f"{d['unsupported_sentences']}/{d['sentences']}", "|", d["answer"][:110].replace("\n", " "))


def main():
    p = base_parser(__doc__)
    p.add_argument("--exp", nargs="+", default=["embed", "index", "k"],
                   choices=["embed", "index", "k", "chunk", "llm", "llm_score"])
    a = p.parse_args()
    cfg = cfg_from(a)
    out = ROOT / cfg.get_path("paths.results_dir") / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    qs = load_queries()
    hw = {}
    try:
        import torch
        hw = {"cuda": torch.cuda.is_available(),
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "cpu_count": os.cpu_count()}
    except ImportError:
        pass
    (out / "hardware.json").write_text(json.dumps(hw, indent=2))
    for e in a.exp:
        print(f"\n===== experiment: {e}")
        {"embed": exp_embed, "index": exp_index, "k": exp_k, "chunk": exp_chunk, "llm": exp_llm,
         "llm_score": exp_llm_score}[e](cfg, qs, out)


if __name__ == "__main__":
    main()
