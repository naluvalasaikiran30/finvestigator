"""Step 3: train & compare query-intent classifiers (requirement C).

    python scripts/train_intent.py

Models: keyword rules (baseline 1), TF-IDF + logistic regression (baseline 2), fine-tuned DistilBERT.
Test sets: (a) held-out synthetic template queries, (b) the independent hand-written evaluation
queries (eval/queries.jsonl, field "intent") which were never used for training.
"""
import random

from _common import ROOT, base_parser, cfg_from, write_json

from finvest.models import intent as I
from finvest.models.intent_data import generate


def main():
    p = base_parser(__doc__)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--skip-transformer", action="store_true")
    a = p.parse_args()
    cfg = cfg_from(a)

    data = generate(n_per_intent=180, seed=13)
    extra = I.load_jsonl(ROOT / "data" / "intent_extra.jsonl")       # optional hand-labelled training queries
    data += extra
    random.Random(cfg["seed"]).shuffle(data)
    n_val = int(0.15 * len(data))
    val, train = data[:n_val], data[n_val:]
    eval_q = [{"text": q["query"], "intent": q["intent"]} for q in I.load_jsonl(ROOT / "eval" / "queries.jsonl")
              if q.get("intent")]
    print(f"[intent] train={len(train)} val={len(val)} independent_eval={len(eval_q)}")

    results = {}
    rules = I.RuleIntent()
    results["keyword_rules"] = {"val": I.evaluate(rules, val), "eval_queries": I.evaluate(rules, eval_q)}
    tf = I.TfidfIntent().fit([r["text"] for r in train], [r["intent"] for r in train])
    results["tfidf_logreg"] = {"val": I.evaluate(tf, val), "eval_queries": I.evaluate(tf, eval_q)}

    if not a.skip_transformer:
        out_dir = cfg.path("models.intent_model_dir")
        info = I.train_transformer(train, val, out_dir, cfg.get_path("models.intent_base"), epochs=a.epochs,
                                   seed=cfg["seed"])
        tm = I.TransformerIntent(out_dir)
        results["distilbert_finetuned"] = {"training": info, "val": I.evaluate(tm, val),
                                           "eval_queries": I.evaluate(tm, eval_q)}

    for name, r in results.items():
        v, e = r["val"], r.get("eval_queries") or {}
        print(f"{name:22s} val_acc={v['accuracy']:.3f} val_F1={v['macro_f1']:.3f} | "
              f"eval_acc={e.get('accuracy', float('nan')):.3f} eval_F1={e.get('macro_f1', float('nan')):.3f} "
              f"latency={v['latency_ms_per_query']}ms")
    write_json(ROOT / cfg.get_path("paths.results_dir") / "intent_results.json", results)


if __name__ == "__main__":
    main()
