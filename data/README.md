# Data: how to get it

The corpus is public SEC EDGAR data for JPMorgan Chase, Bank of America, Citigroup, Wells Fargo and Goldman Sachs.
It is not stored in this repository because of its size. To re-create it (from the project folder, venv active):

1. Put your name and e-mail in `config.yaml` → `data.user_agent` (the SEC requires a contact for API requests).
2. `python scripts/download.py` – 10-K annual reports, 8-K earnings releases (Exhibit 99.1) and XBRL company facts → `data/raw/`
3. Optional: download the three PDFs listed in `report/DATASHEET.md` into `data/pdf_manual/`, or upload them later in the dashboard (tab A Documents).
4. `python scripts/ingest.py` – parse, deduplicate, classify, chunk, extract entities, relations and claims, build the indexes → `data/processed/`
5. `python scripts/add_xbrl_years.py --from 2015` – adds the older XBRL fact sheets incrementally.
6. `python scripts/coverage.py` – prints which banks, forms and years the corpus covers.

Sources, legal basis, preprocessing and known gaps (e.g. the missing Citigroup Q2 2024 release) are described in `report/DATASHEET.md`.


Dataset Links :
Bank of America : https://investor.bankofamerica.com/regulatory-and-other-filings/select-sec-filings/content/0000070858-25-000139/0000070858-25-000139.pdf
Citi Group : https://www.citigroup.com/rcs/citigpa/storage/public/c-baseI-III-adv-approach-12-31-2024-forum.pdf
JP Morgan : https://www.jpmorganchase.com/content/dam/jpmc/jpmorgan-chase-and-co/investor-relations/documents/financial-highlights-2024.pdf
