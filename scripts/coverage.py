"""Show which years and periods the corpus covers.

    python scripts/coverage.py

Text documents (earnings releases, 10-K, uploaded PDFs) answer text questions;
XBRL facts answer number questions (net income, net interest income, CET1 ratio, ...).
"""
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from finvest.config import load_config  # noqa: E402

cfg = load_config()
con = sqlite3.connect(str(cfg.path("paths.db")))

print("TEXT DOCUMENTS (company, form: fiscal years and periods)")
rows = con.execute("SELECT company, form, fiscal_year, fiscal_period FROM documents WHERE form != 'XBRL' "
                   "ORDER BY company, form, fiscal_year, fiscal_period").fetchall()
cover = {}
for comp, form, fy, fp in rows:
    cover.setdefault((comp or "?", form or "?"), []).append(f"{fp or ''}{fy or '?'}")
for (comp, form), periods in cover.items():
    print(f"  {comp:5s} {form:14s} {', '.join(periods)}")

print("\nXBRL NUMBERS (company: first and last fiscal year with annual figures; latest quarter)")
for comp, lo, hi in con.execute("SELECT entity, MIN(fiscal_year), MAX(fiscal_year) FROM facts "
                                "WHERE fiscal_period='FY' GROUP BY entity ORDER BY entity"):
    q = con.execute("SELECT fiscal_year, fiscal_period FROM facts WHERE entity=? AND fiscal_period!='FY' "
                    "ORDER BY fiscal_year DESC, fiscal_period DESC LIMIT 1", (comp,)).fetchone()
    print(f"  {comp:5s} annual FY{lo}-FY{hi}" + (f", latest quarter {q[1]} {q[0]}" if q else ""))
