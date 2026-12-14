"""Add XBRL fact sheets for older fiscal years to the existing corpus (incremental, no rebuild).

    python scripts/add_xbrl_years.py --from 2015

The SEC companyfacts files already downloaded in data/raw/<TICKER>/companyfacts.json contain every year a bank
has reported. By default only FY2021 onward becomes a searchable fact sheet. This script adds one fact sheet
per older year (with its claims) through the normal incremental path, so number questions such as
"What was JPMorgan Chase's net income in 2018?" can be answered. Years that are already indexed are skipped.
"""
import json

from _common import ROOT, base_parser, cfg_from

from finvest.system import FinVestigator


def main():
    p = base_parser(__doc__)
    p.add_argument("--from", dest="first_year", type=int, default=2015)
    a = p.parse_args()
    cfg = cfg_from(a)
    cfg.set_path("data.xbrl_min_year", a.first_year)
    fv = FinVestigator(cfg)
    raw = cfg.path("data.raw_dir")
    manifest = [json.loads(l) for l in (raw / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    before = fv.store.stats()
    for m in manifest:
        if m.get("form") != "XBRL":
            continue
        reps = fv.add_xbrl(raw / m["path"], m["company"], m.get("url"))
        added = [r["doc_id"] for r in reps if r.get("status") not in ("already indexed", "exact duplicate")]
        print(f"[xbrl] {m['company']}: added {len(added)} fact sheet(s) {', '.join(added)}")
    fv.save()
    after = fv.store.stats()
    print("[xbrl] documents", before["documents"], "->", after["documents"], "| chunks", before["chunks"], "->",
          after["chunks"], "| claims", before["claims"], "->", after["claims"])


if __name__ == "__main__":
    main()
