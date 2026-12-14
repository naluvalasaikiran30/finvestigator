"""Step 4: build the evaluation set eval/queries.jsonl (>= 50 queries).

    python scripts/make_eval_set.py            # auto numeric/temporal/comparative queries + manual queries
    python scripts/review_eval.py              # verify each reference answer against the filing (y/n)

Numeric reference values are PRE-FILLED from XBRL (structured SEC data) and marked verified=false.
You must check each one against the human-readable filing (URL shown by review_eval.py) before it
counts: run_eval.py only scores verified queries unless --include-unverified is given.
Phrasings are written separately from the intent-classifier training templates.
"""
import json
import random

from _common import ROOT, base_parser, cfg_from

from finvest.store import Store
from finvest.text_utils import DISPLAY, METRICS, fmt_value

EXACT = [
    ("net_interest_income", "How much net interest income did {n} earn in {y}?"),
    ("net_income", "In {y}, what net income did {n} post?"),
    ("provision_credit_losses", "What was {n}'s provision for credit losses for full-year {y}?"),
    ("eps_diluted", "What diluted EPS did {n} report for {y}?"),
    ("total_assets", "What were {n}'s total assets at the end of {y}?"),
    ("deposits", "How large were {n}'s total deposits at year-end {y}?"),
    ("noninterest_income", "Tell me {n}'s noninterest income for fiscal {y}."),
    ("noninterest_expense", "What noninterest expense did {n} report in {y}?"),
    ("revenue", "What total net revenue did {n} generate in {y}?"),
]
TEMPORAL = [
    ("net_interest_income", "By what percentage did {n}'s net interest income change from {y0} to {y}?"),
    ("net_income", "How did {n}'s net income develop between {y0} and {y}?"),
    ("provision_credit_losses", "How much did {n}'s provision for credit losses change from {y0} to {y}?"),
    ("deposits", "How did {n}'s total deposits evolve from year-end {y0} to year-end {y}?"),
]
COMPARE = [
    ("net_interest_income", "In {y}, did {a} or {b} earn more net interest income?"),
    ("net_income", "Which earned more net income in {y}: {a} or {b}?"),
    ("deposits", "Between {a} and {b}, which had larger total deposits at the end of {y}?"),
    ("provision_credit_losses", "Who set aside more for credit losses in {y}, {a} or {b}?"),
]


def fact(store, c, m, y):
    rows = store.facts(c, m, y, "FY")
    return rows[-1] if rows else None


def ev(c, m, y, f):
    period = f"fiscal year {y}"   # wording used in the XBRL fact sheets
    specs = [{"company": c, "form": "XBRL", "fiscal_year": y, "contains": [f"{m.replace('_', ' ')} for {period}"]}]
    if f and f["unit"] == "USD":
        specs.append({"company": c, "form": "10-K", "contains": [f"{f['value'] / 1e6:,.0f}"]})
    return specs


def main():
    p = base_parser(__doc__)
    p.add_argument("--n-exact", type=int, default=20)
    p.add_argument("--n-temporal", type=int, default=9)
    p.add_argument("--n-compare", type=int, default=9)
    a = p.parse_args()
    cfg = cfg_from(a)
    rng = random.Random(7)
    store = Store(cfg.path("paths.db"))
    tickers = cfg.get_path("data.tickers")
    years = cfg.get_path("data.fiscal_years")
    out, n = [], 0

    def add(row):
        nonlocal n
        n += 1
        row["id"] = f"A{n:02d}"
        row["verified"] = False
        out.append(row)

    combos = [(c, m, q, y) for c in tickers for (m, q) in EXACT for y in years]
    rng.shuffle(combos)
    for c, m, q, y in combos:
        if sum(r["intent"] == "exact_lookup" for r in out) >= a.n_exact:
            break
        f = fact(store, c, m, y)
        if not f:
            continue
        add({"query": q.format(n=DISPLAY[c], y=y), "intent": "exact_lookup", "answer_type": "number",
             "reference_value": f["value"], "unit": f["unit"], "tolerance": 0.01,
             "reference_answer": fmt_value(f["value"], f["unit"]), "company": c, "metric": m, "fiscal_year": y,
             "evidence": ev(c, m, y, f), "source": f"XBRL {f['concept']} accn {f['accn']}"})

    combos = [(c, m, q) for c in tickers for (m, q) in TEMPORAL]
    rng.shuffle(combos)
    for c, m, q in combos:
        if sum(r["intent"] == "temporal" for r in out) >= a.n_temporal:
            break
        y0, y = years[0], years[-1]
        f0, f1 = fact(store, c, m, y0), fact(store, c, m, y)
        if not (f0 and f1 and f0["value"]):
            continue
        g = (f1["value"] - f0["value"]) / abs(f0["value"]) * 100
        add({"query": q.format(n=DISPLAY[c], y0=y0, y=y), "intent": "temporal", "answer_type": "percent",
             "reference_value": round(g, 2), "tolerance_abs": 1.0, "multi_hop": True,
             "reference_answer": f"{g:+.1f}% ({fmt_value(f0['value'], f0['unit'])} -> {fmt_value(f1['value'], f1['unit'])})",
             "company": c, "metric": m, "evidence": ev(c, m, y0, f0) + ev(c, m, y, f1)})

    pairs = [(x, z) for x in tickers for z in tickers if x < z]
    combos = [(pa, m, q, y) for pa in pairs for (m, q) in COMPARE for y in years]
    rng.shuffle(combos)
    for (c1, c2), m, q, y in combos:
        if sum(r["intent"] == "comparative" for r in out) >= a.n_compare:
            break
        f1, f2 = fact(store, c1, m, y), fact(store, c2, m, y)
        if not (f1 and f2):
            continue
        win = c1 if f1["value"] > f2["value"] else c2
        add({"query": q.format(a=DISPLAY[c1], b=DISPLAY[c2], y=y), "intent": "comparative",
             "answer_type": "entity", "reference_entity": win, "multi_hop": True,
             "reference_answer": f"{DISPLAY[win]} ({fmt_value(f1['value'], f1['unit'])} vs {fmt_value(f2['value'], f2['unit'])})",
             "evidence": ev(c1, m, y, f1) + ev(c2, m, y, f2)})

    manual = [json.loads(l) for l in (ROOT / "eval" / "queries_manual.jsonl").read_text(encoding="utf-8").splitlines()
              if l.strip()]
    path = ROOT / "eval" / "queries.jsonl"
    old = {}
    if path.exists():   # keep verification flags you already set
        old = {r["query"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}
    rows = out + manual
    for r in rows:
        if r["query"] in old:
            r["verified"] = old[r["query"]].get("verified", r["verified"])
            r["verified_by"] = old[r["query"]].get("verified_by")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    from collections import Counter

    print(f"-> {path}: {len(rows)} queries", dict(Counter(r["intent"] for r in rows)))


if __name__ == "__main__":
    main()
