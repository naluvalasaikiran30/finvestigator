"""Independent evaluation of the verification mechanism (requirement F).

    python scripts/eval_verifier.py [--n 300]

Test set: claims extracted from filings, restated as templated statements, paired with evidence:
  SUPPORTED     statement + its own source chunk
  UNSUPPORTED   (a) value perturbed 5-30%   (b) fiscal year shifted   (c) other company named
                (d) correct statement paired with an unrelated chunk
If eval/verifier_gold.jsonl exists ({statement, evidence, label, value?, metric?}) it is scored too
(write ~50 by hand for a non-synthetic check).
Compared configurations: numeric-only, NLI-only, lexical-overlap baseline, full verifier.
"""
import json
import random
from collections import defaultdict

from _common import ROOT, base_parser, cfg_from, write_json

from finvest.models.nli import LexicalNLI, load_nli
from finvest.reasoning.verifier import Verifier
from finvest.store import Store
from finvest.text_utils import DISPLAY, fmt_value


def stmt(c, y, fp, m, v, unit, scope):
    per = f"fiscal {y}" if fp in (None, "FY") else f"{fp} of fiscal {y}"
    sc = "" if scope == "total" else f" {scope.split(':')[1]}"
    return f"{DISPLAY.get(c, c)}{sc} {m.replace('_', ' ')} for {per} was {fmt_value(v, unit)}."


def build(store, n, seed):
    rng = random.Random(seed)
    rows = store.q("SELECT cl.*, c.text AS chunk_text, c.company AS ccomp, c.fiscal_year AS cfy FROM claims cl "
                   "JOIN chunks c ON cl.source_chunk=c.chunk_id WHERE cl.origin='text' AND cl.fiscal_year IS NOT NULL")
    rng.shuffle(rows)
    rows = rows[:n]
    all_chunks = store.q("SELECT text, company, fiscal_year FROM chunks ORDER BY RANDOM() LIMIT 2000")
    out = []
    for r in rows:
        base = dict(evidence=r["chunk_text"], metric=r["metric"], ev_company=r["ccomp"], ev_year=r["cfy"])
        s = stmt(r["entity"], r["fiscal_year"], r["fiscal_period"], r["metric"], r["value"], r["unit"], r["scope"])
        out.append({**base, "statement": s, "value": r["value"], "label": "supported", "type": "true"})
        kind = rng.choice(["value", "year", "company", "unrelated"])
        if kind == "value":
            v2 = r["value"] * (1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.3))
            out.append({**base, "statement": stmt(r["entity"], r["fiscal_year"], r["fiscal_period"], r["metric"], v2,
                                                  r["unit"], r["scope"]), "value": v2, "label": "unsupported", "type": kind})
        elif kind == "year":
            y2 = r["fiscal_year"] + rng.choice([-3, -2, 2, 3])
            out.append({**base, "statement": stmt(r["entity"], y2, r["fiscal_period"], r["metric"], r["value"], r["unit"],
                                                  r["scope"]), "value": r["value"], "label": "unsupported", "type": kind})
        elif kind == "company":
            other = rng.choice([c for c in DISPLAY if c != r["entity"]])
            out.append({**base, "statement": stmt(other, r["fiscal_year"], r["fiscal_period"], r["metric"], r["value"],
                                                  r["unit"], r["scope"]), "value": r["value"], "label": "unsupported", "type": kind})
        else:
            ch = rng.choice(all_chunks)
            out.append({"evidence": ch["text"], "metric": r["metric"], "ev_company": ch["company"],
                        "ev_year": ch["fiscal_year"], "statement": s, "value": r["value"],
                        "label": "unsupported" if r["chunk_text"] != ch["text"] else "supported", "type": kind})
    return out


def score(ver: Verifier, data, **kw):
    tp = fp = fn = tn = 0
    by_type = defaultdict(lambda: [0, 0])
    for d in data:
        c = ver.verify_claim(d["statement"], d["evidence"], d.get("value"), d.get("metric"), d.get("ev_company"),
                             d.get("ev_year"), **kw)
        pred = c.status == "supported"
        gold = d["label"] == "supported"
        tp += pred and gold; fp += pred and not gold; fn += (not pred) and gold; tn += (not pred) and not gold
        by_type[d.get("type", "gold")][0] += (pred == gold)
        by_type[d.get("type", "gold")][1] += 1
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"n": len(data), "accuracy": round((tp + tn) / max(1, len(data)), 3), "precision_supported": round(prec, 3),
            "recall_supported": round(rec, 3), "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
            "unsupported_detection_rate": round(tn / max(1, tn + fp), 3),
            "accuracy_by_case": {k: round(v[0] / v[1], 3) for k, v in by_type.items()}}


def main():
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=300)
    a = p.parse_args()
    cfg = cfg_from(a)
    store = Store(cfg.path("paths.db"))
    data = build(store, a.n, cfg["seed"])
    gold_path = ROOT / "eval" / "verifier_gold.jsonl"
    gold = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()] if gold_path.exists() else []
    nli = load_nli(cfg)
    tol = cfg.get_path("reasoning.numeric_rel_tolerance")
    th = cfg.get_path("reasoning.entail_threshold")
    configs = {
        "numeric_only": (Verifier(None, th, tol), {"use_nli": False}),
        "lexical_baseline": (Verifier(LexicalNLI(), th, tol), {"use_numeric": False}),
        "nli_only": (Verifier(nli, th, tol), {"use_numeric": False}),
        "full_verifier": (Verifier(nli, th, tol), {}),
    }
    res = {}
    for name, (ver, kw) in configs.items():
        if "nli" in name and nli is None:
            continue
        res[name] = {"synthetic": score(ver, data, **kw)}
        if gold:
            res[name]["gold"] = score(ver, gold, **kw)
        print(f"{name:18s}", res[name]["synthetic"])
    write_json(ROOT / cfg.get_path("paths.results_dir") / "verifier_results.json", res)


if __name__ == "__main__":
    main()
