"""Interactively verify reference answers in eval/queries.jsonl against the original filings.

    python scripts/review_eval.py

For each unverified query it shows the reference answer, the matching XBRL/filing evidence from the
corpus and the SEC URL. Open the URL, check the number/fact, then answer:
  y = correct (marks verified)   n = wrong (you can type the correct value)   s = skip   q = quit
Progress is saved after every answer.
"""
import json

from _common import ROOT, base_parser, cfg_from

from finvest.store import Store


def _save(path, rows):
    keep = [r for r in rows if not r.get("drop")]
    path.write_text("\n".join(json.dumps(r) for r in keep) + "\n", encoding="utf-8")
    return keep


def main():
    a = base_parser(__doc__).parse_args()
    cfg = cfg_from(a)
    store = Store(cfg.path("paths.db"))
    path = ROOT / "eval" / "queries.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    who = input("Your name/initials for the verification log: ").strip() or "student"
    for r in rows:
        if r.get("verified"):
            continue
        print("\n" + "=" * 90)
        print(f"[{r['id']}] {r['query']}")
        print(f"   reference: {r.get('reference_answer') or r.get('reference_list') or r.get('reference_keywords') or r.get('reference_label')}")
        for e in r.get("evidence", [])[:3]:
            sql = "SELECT d.title, d.url, c.text FROM chunks c JOIN documents d ON c.doc_id=d.doc_id WHERE 1=1"
            params = []
            if e.get("company"):
                sql += " AND d.company=?"; params.append(e["company"])
            if e.get("form"):
                sql += " AND d.form=?"; params.append(e["form"])
            if e.get("fiscal_year"):
                sql += " AND d.fiscal_year=?"; params.append(e["fiscal_year"])
            for row in store.q(sql, tuple(params)):
                hit = next((s for s in e["contains"] if s.lower() in row["text"].lower()), None)
                if hit:
                    i = row["text"].lower().index(hit.lower())
                    print(f"   evidence [{row['title']}] ...{row['text'][max(0, i - 150):i + 200]}...")
                    print(f"   url: {row['url']}")
                    break
        ans = input("   correct? [y/n/s/q] ").strip().lower()
        if ans == "q":
            break
        if ans == "y":
            r["verified"], r["verified_by"] = True, who
        elif ans == "n":
            fix = input("   correct value / answer (blank = drop query): ").strip()
            if not fix:
                r["drop"] = True
            else:
                r["reference_answer"] = fix
                try:
                    r["reference_value"] = float(fix.replace(",", ""))
                except ValueError:
                    pass
                r["verified"], r["verified_by"] = True, who + " (corrected)"
        _save(path, rows)                       # progress is saved after EVERY answer
    rows = _save(path, rows)
    print(f"verified: {sum(r.get('verified', False) for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
