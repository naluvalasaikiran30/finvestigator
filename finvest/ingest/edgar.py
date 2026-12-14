"""SEC EDGAR downloader.

Downloads, for each ticker:
  * XBRL "companyfacts" JSON         (source type: json)  -> structured facts + ground-truth checks
  * 10-K (and optionally 10-Q) HTML  (source type: html), plus Exhibit 13 when the bank puts its
                                     annual report (MD&A, financial statements) there

  * 8-K earnings releases (Item 2.02), exhibit 99.x HTML (source type: html)

Writes data/raw/manifest.jsonl with one metadata record per file.
SEC fair-access policy: identify yourself in the User-Agent and stay <= 10 requests/s.
"""
from __future__ import annotations

import json
import re
import time
from datetime import date
from pathlib import Path
from typing import Any, Optional

import requests

from ..config import Config

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{name}"
INDEX_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/index.json"
INDEX_HTML_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{acc_dash}-index.htm"


class EdgarClient:
    def __init__(self, user_agent: str, sleep_s: float = 0.15):
        if "@" not in user_agent or "example.com" in user_agent:
            print("[edgar] WARNING: set data.user_agent in config.yaml to your name + real e-mail (SEC policy).")
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.sleep_s = sleep_s

    def get(self, url: str, as_json: bool = False, retries: int = 4) -> Any:
        for attempt in range(retries):
            time.sleep(self.sleep_s)
            r = self.s.get(url, timeout=60)
            if r.status_code == 200:
                return r.json() if as_json else r.content
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        raise RuntimeError(f"Failed after {retries} retries: {url}")


def _accn_period_map(facts: dict) -> dict[str, tuple[int, str]]:
    """accession number -> (fiscal_year, fiscal_period) using XBRL DocumentFiscalYearFocus semantics."""
    out: dict[str, tuple[int, str]] = {}
    for taxonomy in facts.get("facts", {}).values():
        for concept in taxonomy.values():
            for unit_vals in concept.get("units", {}).values():
                for v in unit_vals:
                    if v.get("accn") and v.get("fy") and v.get("fp") and v["accn"] not in out:
                        out[v["accn"]] = (int(v["fy"]), "FY" if v["fp"] == "FY" else v["fp"])
    return out


def _period_for_8k(filing_date: str, periodic: list[dict]) -> Optional[tuple[int, str]]:
    """An earnings release reports on the latest period that ended before it was filed."""
    cands = [p for p in periodic if p["report_date"] and p["report_date"] < filing_date and p.get("fy")]
    if not cands:
        return None
    best = max(cands, key=lambda p: p["report_date"])
    return best["fy"], best["fp"]


def _exhibits_from_index_html(html: bytes, prefix: str = "EX-99", first: str = "EX-99.1", limit: int = 1) -> list[str]:
    """Parse the filing index page; its 'Type' column names exhibits (EX-99.1 = press release,
    EX-13 = annual report to shareholders, which some banks such as Wells Fargo incorporate into the 10-K)."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    found = []
    for tr in soup.select("table.tableFile tr"):
        tds = tr.find_all("td")
        if len(tds) >= 4:
            typ, link = tds[3].get_text(strip=True).upper(), tds[2].find("a")
            if typ.startswith(prefix) and link:
                name = link.get_text(strip=True).split(" ")[0]
                if name.lower().endswith((".htm", ".html", ".txt")):
                    found.append((0 if typ.startswith(first) else 1, name))
    return [n for _, n in sorted(found)][:limit]


def _pick_exhibits(index_json: dict) -> list[str]:
    names = [it["name"] for it in index_json.get("directory", {}).get("item", [])]
    ex = [n for n in names if re.search(r"ex[-_]?99|exhibit[-_]?99|dex99", n, re.I) and n.lower().endswith((".htm", ".html", ".txt"))]
    ex.sort(key=lambda n: (0 if re.search(r"99[-_.]?1(?!\d)", n) else 1, n))
    return ex[:1]   # the press release is exhibit 99.1; 99.2 is usually CFO commentary/slides


def download(cfg: Config, dry_run: bool = False) -> Path:
    raw_dir = cfg.path("data.raw_dir")
    raw_dir.mkdir(parents=True, exist_ok=True)
    client = EdgarClient(cfg.get_path("data.user_agent"), cfg.get_path("data.request_sleep_s", 0.15))
    years = set(cfg.get_path("data.fiscal_years"))
    forms = set(cfg.get_path("data.forms"))

    tick = client.get(TICKERS_URL, as_json=True)
    cik_of = {v["ticker"].upper(): int(v["cik_str"]) for v in tick.values()}

    manifest_path = raw_dir / "manifest.jsonl"
    existing = set()
    if manifest_path.exists():
        existing = {json.loads(l)["path"] for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    mf = open(manifest_path, "a", encoding="utf-8")

    for ticker in cfg.get_path("data.tickers"):
        cik = cik_of[ticker.upper()]
        tdir = raw_dir / ticker
        tdir.mkdir(exist_ok=True)
        print(f"[edgar] {ticker} CIK={cik}")

        facts = client.get(FACTS_URL.format(cik=cik), as_json=True)
        facts_path = tdir / "companyfacts.json"
        facts_path.write_text(json.dumps(facts), encoding="utf-8")
        rel = str(facts_path.relative_to(raw_dir))
        if rel not in existing:
            mf.write(json.dumps({
                "path": rel, "company": ticker, "form": "XBRL", "source_type": "json",
                "title": f"{facts.get('entityName', ticker)} XBRL company facts",
                "url": FACTS_URL.format(cik=cik), "filing_date": str(date.today()),
                "fiscal_year": None, "fiscal_period": None, "accession": None,
            }) + "\n")
        accn_map = _accn_period_map(facts)

        sub = client.get(SUBMISSIONS_URL.format(cik=cik), as_json=True)
        rec = sub["filings"]["recent"]
        rows = [dict(zip(rec.keys(), vals)) for vals in zip(*rec.values())]
        # "recent" holds ~1000 filings (insider Form 4s fill it fast): page back far enough
        cutoff = f"{min(years) - 1}-01-01"
        for extra in sub["filings"].get("files", []):
            if extra.get("filingTo", "9999") < cutoff:
                continue
            more = client.get(f"https://data.sec.gov/submissions/{extra['name']}", as_json=True)
            rows += [dict(zip(more.keys(), vals)) for vals in zip(*more.values())]
        periodic = []
        for r in rows:
            if r["form"] in ("10-K", "10-Q"):
                fy_fp = accn_map.get(r["accessionNumber"])
                periodic.append({"report_date": r.get("reportDate"), "fy": fy_fp[0] if fy_fp else None,
                                 "fp": fy_fp[1] if fy_fp else None})

        for r in rows:
            form = r["form"]
            if form not in forms:
                continue
            if form == "8-K" and "2.02" not in (r.get("items") or ""):
                continue
            if form in ("10-K", "10-Q"):
                fy_fp = accn_map.get(r["accessionNumber"])
            else:
                fy_fp = _period_for_8k(r["filingDate"], periodic)
            if not fy_fp or fy_fp[0] not in years:
                continue
            fy, fp = fy_fp
            acc_nodash = r["accessionNumber"].replace("-", "")
            if form == "8-K":
                try:
                    names = _exhibits_from_index_html(client.get(INDEX_HTML_URL.format(
                        cik=cik, acc=acc_nodash, acc_dash=r["accessionNumber"])))
                except Exception:
                    names = []
                if not names:
                    names = _pick_exhibits(client.get(INDEX_URL.format(cik=cik, acc=acc_nodash), as_json=True))
            else:
                names = [r["primaryDocument"]]
                if form == "10-K":   # annual report exhibit (EX-13) holds MD&A + financials for some banks
                    try:
                        names += _exhibits_from_index_html(client.get(INDEX_HTML_URL.format(
                            cik=cik, acc=acc_nodash, acc_dash=r["accessionNumber"])), "EX-13", "EX-13", 2)
                    except Exception as e:
                        print(f"   (no EX-13 lookup: {e})")
            for j, name in enumerate(names):
                url = ARCHIVE_URL.format(cik=cik, acc=acc_nodash, name=name)
                local = tdir / f"{form}_{fy}{fp}_{acc_nodash}_{name}"
                rel = str(local.relative_to(raw_dir))
                print(f"   {form:5s} FY{fy} {fp:3s} filed {r['filingDate']}  {name}")
                if dry_run or rel in existing:
                    continue
                if not local.exists():
                    local.write_bytes(client.get(url))
                is_ex13 = form == "10-K" and j > 0
                mf.write(json.dumps({
                    "doc_id": f"{ticker}_{form}_{acc_nodash}" + (f"_EX13_{j}" if is_ex13 else ""),
                    "path": rel, "company": ticker, "form": form, "source_type": "html",
                    "title": f"{ticker} {form} {fp} FY{fy}" + (" earnings release" if form == "8-K" else "")
                             + (" annual report (Exhibit 13)" if is_ex13 else ""),
                    "url": url, "filing_date": r["filingDate"], "period_end": r.get("reportDate") or None,
                    "fiscal_year": fy, "fiscal_period": fp, "accession": r["accessionNumber"],
                }) + "\n")
                mf.flush()
    mf.close()

    # PDFs placed manually in data/pdf_manual/ (annual / Pillar 3 / climate reports) are registered by scripts/ingest.py
    print(f"[edgar] manifest: {manifest_path}")
    return manifest_path
