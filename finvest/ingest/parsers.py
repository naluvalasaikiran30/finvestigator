"""Format-specific parsers -> plain text (+ structured facts for XBRL JSON).

Supported source types: html (EDGAR filings / exhibits), pdf (annual & sustainability reports),
json (XBRL companyfacts), txt/md (uploads).
"""
from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from ..text_utils import METRICS, XBRL_TO_METRIC, fmt_value, normalize

warnings.filterwarnings("ignore", category=UserWarning, module="bs4")


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def parse_html(raw: bytes | str) -> str:
    from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

    warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "head", "title", "meta", "noscript"]):
        tag.decompose()
    # inline-XBRL hidden header + display:none blocks
    for tag in soup.find_all(lambda t: t.name and (t.name.lower() in ("ix:header",) or
                                                   "display:none" in (t.get("style") or "").replace(" ", "").lower())):
        tag.decompose()

    # source-code line breaks inside text are not real breaks: collapse whitespace in every text node
    from bs4 import NavigableString

    for node in soup.find_all(string=True):
        if isinstance(node, NavigableString) and ("\n" in node or "  " in node):
            node.replace_with(re.sub(r"\s+", " ", str(node)))

    # tables -> "cell | cell" rows, merging "$" / "%" / ")" fragments
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            cells = [c for c in cells if c]
            if not cells:
                continue
            row = " | ".join(cells)
            row = re.sub(r"\$\s*\|\s*", "$", row)
            row = re.sub(r"\s*\|\s*(%|\))", r"\1", row)
            row = re.sub(r"\(\s*\|\s*", "(", row)
            rows.append(row)
        table.replace_with(soup.new_string("\n" + "\n".join(rows) + "\n\n"))

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for blk in soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr"]):
        blk.insert_after("\n")
    text = soup.get_text()
    return _clean(text)


def _clean(text: str) -> str:
    text = normalize(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # drop page-number-only lines and "Table of Contents" running headers
    lines = [l for l in text.split("\n") if not re.fullmatch(r"(\d{1,3}|table of contents)", l.strip(), re.I)]
    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
# PDF
# --------------------------------------------------------------------------- #
def parse_pdf(path: str | Path) -> str:
    pages: list[str] = []
    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                pages.append(f"[page {i}]\n" + (page.extract_text() or ""))
    except Exception:  # fall back to pypdf
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, 1):
            pages.append(f"[page {i}]\n" + (page.extract_text() or ""))
    # re-join words hyphenated across lines
    text = "\n\n".join(pages)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return _clean(text)


# --------------------------------------------------------------------------- #
# XBRL companyfacts JSON
# --------------------------------------------------------------------------- #
def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def parse_xbrl_facts(facts_json: dict[str, Any], ticker: str) -> list[dict[str, Any]]:
    """Return a list of facts with the fiscal period *the fact describes* (not the filing's).

    Within one filing, distinct period-end dates are ranked newest-first: the newest
    belongs to the filing's own fiscal period, the next one to the prior year, and so on.
    The same (metric, period) reported by several filings exposes revisions/restatements.
    """
    gaap = facts_json.get("facts", {}).get("us-gaap", {})
    raw: list[dict[str, Any]] = []
    for concept, metric in XBRL_TO_METRIC.items():
        if concept not in gaap:
            continue
        for unit, vals in gaap[concept]["units"].items():
            for v in vals:
                if v.get("form") not in ("10-K", "10-Q", "10-K/A", "10-Q/A") or not v.get("fy"):
                    continue
                if "start" in v:
                    d = _days(v["start"], v["end"])
                    kind = "annual" if 350 <= d <= 380 else "quarter" if 80 <= d <= 100 else None
                else:
                    kind = "instant"
                if kind is None:
                    continue
                raw.append({"concept": concept, "metric": metric, "unit": "USD/share" if "shares" in unit else unit,
                            "val": float(v["val"]), "end": v["end"], "start": v.get("start"), "kind": kind,
                            "filing_fy": int(v["fy"]), "filing_fp": v["fp"], "accn": v["accn"], "filed": v["filed"],
                            "form": v["form"]})

    # rank period ends within (accession, kind)
    by_filing: dict[tuple, set] = defaultdict(set)
    for f in raw:
        by_filing[(f["accn"], f["kind"])].add(f["end"])
    out = []
    for f in raw:
        ends = sorted(by_filing[(f["accn"], f["kind"])], reverse=True)
        lag = ends.index(f["end"])
        if f["filing_fp"] == "FY":
            if f["kind"] == "quarter":
                continue
            fy, fp = f["filing_fy"] - lag, "FY"
        else:
            if f["kind"] == "annual":
                continue
            if f["kind"] == "instant":
                fy, fp = (f["filing_fy"], f["filing_fp"]) if lag == 0 else (f["filing_fy"] - 1, "FY")
            else:
                fy, fp = f["filing_fy"] - lag, f["filing_fp"]
        out.append({**f, "entity": ticker, "fiscal_year": fy, "fiscal_period": fp})

    # several concepts can map to one metric (e.g. Revenues vs RevenueFromContract...):
    # keep the first concept in METRICS[metric]["xbrl"] order that has the value for that period.
    pref = {c: i for m in METRICS.values() for i, c in enumerate(m["xbrl"])}
    best: dict[tuple, int] = {}
    for f in out:
        k = (f["metric"], f["fiscal_year"], f["fiscal_period"])
        best[k] = min(best.get(k, 99), pref[f["concept"]])
    return [f for f in out if pref[f["concept"]] == best[(f["metric"], f["fiscal_year"], f["fiscal_period"])]]


def xbrl_fact_documents(facts: list[dict], ticker: str, entity_name: str, min_year: int) -> dict[int, str]:
    """One plain-text 'fact sheet' per fiscal year. Revisions across filings are written out explicitly."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for f in facts:
        if f["fiscal_year"] >= min_year:
            groups[(f["fiscal_year"], f["fiscal_period"], f["metric"])].append(f)
    by_year: dict[int, list[str]] = defaultdict(list)
    for (fy, fp, metric), fs in sorted(groups.items()):
        fs.sort(key=lambda x: x["filed"])
        first, last = fs[0], fs[-1]
        period_txt = f"fiscal year {fy}" if fp == "FY" else f"{fp} of fiscal {fy}"
        line = (f"{entity_name} ({ticker}) {metric.replace('_', ' ')} for {period_txt} (period ending {last['end']}) "
                f"was {fmt_value(last['val'], last['unit'])} [XBRL {last['concept']}, {last['form']} filed "
                f"{last['filed']}, accession {last['accn']}].")
        vals = {round(x["val"], 2) for x in fs}
        if len(vals) > 1:
            line += (f" REVISION: originally reported as {fmt_value(first['val'], first['unit'])} in the "
                     f"{first['form']} filed {first['filed']} (accession {first['accn']}).")
        by_year[fy].append(line)
    header = "XBRL financial facts (structured data reported to the SEC)."
    return {fy: f"{header}\n" + "\n".join(lines) for fy, lines in by_year.items()}


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def detect_source_type(path: str | Path) -> str:
    suf = Path(path).suffix.lower()
    return {".htm": "html", ".html": "html", ".pdf": "pdf", ".json": "json", ".txt": "txt", ".md": "txt",
            ".xml": "html"}.get(suf, "txt")


def parse_file(path: str | Path, source_type: str | None = None) -> str:
    source_type = source_type or detect_source_type(path)
    path = Path(path)
    if source_type == "html":
        return parse_html(path.read_bytes())
    if source_type == "pdf":
        return parse_pdf(path)
    if source_type == "json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(data, indent=1)[:200_000]   # generic JSON upload: index as text
    return _clean(path.read_text(encoding="utf-8", errors="ignore"))
