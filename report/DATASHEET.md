# Dataset datasheet: FinVestigator US bank filings corpus

> Fill in the bracketed parts after running `scripts/download.py` and `scripts/ingest.py`
> (`results/corpus_report.json` has the counts).

## Provenance
- **Source:** U.S. Securities and Exchange Commission (SEC) EDGAR system (https://www.sec.gov/edgar).
  - Filings: `https://www.sec.gov/Archives/edgar/data/...` (10-K annual reports incl. Exhibit 13 where used, 8-K Item 2.02 earnings releases, exhibit 99.1)
  - Structured data: XBRL company facts API `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`
- **PDF reports:** bank investor-relations pages (annual reports, Pillar 3 regulatory capital disclosures, climate reports). [list URLs + access date]
- **Access date:** [date]. **Downloader:** `scripts/download.py` (User-Agent with contact e-mail, ≤10 requests/s per the SEC fair-access policy).

## Legal basis
SEC EDGAR filings are public records that U.S. law requires companies to disclose. The SEC provides them for free
public access and programmatic use under its fair-access rules. The corpus contains no confidential data.
Personal data is limited to names of executive officers, which the companies themselves publish in public
filings; the project does not profile individuals. Company PDF reports are used for non-commercial academic research only. [check each site's terms]

## Scope
- Companies: JPMorgan Chase (JPM), Bank of America (BAC), Citigroup (C), Wells Fargo (WFC), Goldman Sachs (GS)
- Fiscal years: 2023–2025 (XBRL fact sheets include comparatives back to 2021)
- Document counts: [n] documents, [n] chunks; by form: [..]; by source type: html [n], json [n], pdf [n]

## Preprocessing
HTML → text (hidden inline-XBRL removed, tables flattened to `cell | cell` rows); PDF → text per page;
XBRL → per-fiscal-year fact sheets + a structured `facts` table; section-aware chunking (300 words, 50 overlap);
exact (SHA-256) and near-duplicate (MinHash, J ≥ 0.85) detection.

## Known limitations and biases
- Five large US banks only (English, US GAAP), so results may not generalise to regional banks, European banks (IFRS) or other sectors.
- All five banks use calendar fiscal years, so cross-bank comparisons are period-aligned; however banks define non-GAAP
  measures differently (managed basis, ROTCE), and these are only comparable within one bank.
- Capital ratios (CET1), ROE/ROTCE and the efficiency ratio have no standard US-GAAP XBRL tag. They come from text only, so the system cannot confirm them against structured data.
- XBRL is used both as evidence and to pre-fill reference answers. Every reference answer is therefore checked by a human against the
  human-readable filing (`scripts/review_eval.py`) to keep ground truth independent of the system.
- Rule-based relation extraction favours first-person sentences ("the Firm is supervised by the Federal Reserve"), so recall for other phrasings is lower.
- Earnings-call transcripts and news are excluded because of copyright.
