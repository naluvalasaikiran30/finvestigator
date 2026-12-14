"""Step 2: ingest everything (EDGAR manifest + manual PDFs), train the document-type classifier,
save indexes, and write a corpus report.

    python scripts/ingest.py                 # full ingest
    python scripts/ingest.py --no-dense      # skip embeddings (fast; BM25/graph only)

Manual PDFs: put files in data/pdf_manual/ and describe them in data/pdf_manual/metadata.csv:
    filename,company,fiscal_year,form,title,url
    jpm_annual_report_2024.pdf,JPM,2024,ANNUAL_REPORT,JPMorgan Chase Annual Report 2024,https://...
    citi_pillar3_2024q4.pdf,C,2024,PILLAR3,Citigroup Pillar 3 disclosures 4Q24,https://...
"""
import csv
import json
import time
from collections import Counter

from _common import ROOT, base_parser, cfg_from, write_json

from finvest.processing.classify import DocTypeClassifier, evaluate_loco, label_for
from finvest.system import FinVestigator


def main():
    p = base_parser(__doc__)
    p.add_argument("--no-dense", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="ingest only N files (debugging)")
    a = p.parse_args()
    cfg = cfg_from(a)
    fv = FinVestigator(cfg, load_models=False, dense=not a.no_dense)

    raw = cfg.path("data.raw_dir")
    items = []
    mf = raw / "manifest.jsonl"
    if mf.exists():
        for line in mf.read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                items.append((raw / m.pop("path"), m))
    pdf_dir = cfg.path("data.pdf_dir")
    meta_csv = pdf_dir / "metadata.csv"
    if meta_csv.exists():
        with open(meta_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                path = pdf_dir / row.pop("filename")
                row["fiscal_year"] = int(row["fiscal_year"]) if row.get("fiscal_year") else None
                row["fiscal_period"] = "FY"
                row["source_type"] = "pdf" if path.suffix.lower() == ".pdf" else None
                items.append((path, row))
    if a.limit:
        items = items[:a.limit]
    print(f"[ingest] {len(items)} files")

    reports, t0 = [], time.perf_counter()
    for i, (path, meta) in enumerate(items, 1):
        if not path.exists():
            print(f"  missing file: {path}")
            continue
        r = fv.add_file(path, meta)
        rs = r if isinstance(r, list) else [r]
        reports += rs
        for x in rs:
            print(f"  [{i}/{len(items)}] {x.get('doc_id')}: {x.get('status')} "
                  f"chunks={x.get('chunks', '-')} rels={x.get('relations', '-')} claims={x.get('claims', '-')}"
                  + (f" NEAR-DUP of {x['near_duplicate_of']} ({x['near_dup_score']})" if x.get('near_duplicate_of') else ""))
    total_s = time.perf_counter() - t0

    # ---------------- document-type classifier (weak labels from EDGAR form types)
    rows = fv.store.q("SELECT c.text, d.form, d.company FROM chunks c JOIN documents d ON c.doc_id=d.doc_id")
    lab = [(r["text"], label_for(r["form"]), r["company"] or "UNK") for r in rows if label_for(r["form"])]
    clf_eval = {}
    if len({l for _, l, _ in lab}) >= 2:
        texts, labels, groups = zip(*lab)
        clf_eval = evaluate_loco(list(texts), list(labels), list(groups))
        clf = DocTypeClassifier().fit(list(texts), list(labels))
        clf.save(fv.index_dir / "doc_classifier.pkl")
        fv.doc_clf = clf
        for d in fv.store.documents():
            ch = [c["text"] for c in fv.store.q("SELECT text FROM chunks WHERE doc_id=? ORDER BY position", (d["doc_id"],))]
            pred, conf = clf.predict_doc(ch)
            fv.store.con.execute("UPDATE documents SET doc_type_pred=?, doc_type_conf=? WHERE doc_id=?",
                                 (pred, conf, d["doc_id"]))
        fv.store.commit()
        print("[ingest] doc classifier LOCO macro-F1 per held-out company:", clf_eval["fold_macro_f1"])

    fv.save()
    docs = fv.store.documents()
    summary = {
        "stats": fv.store.stats(), "ingest_seconds": round(total_s, 1),
        "by_form": Counter(d["form"] for d in docs), "by_source_type": Counter(d["source_type"] for d in docs),
        "by_company": Counter(d["company"] for d in docs),
        "exact_duplicates": [r for r in reports if r.get("status") == "exact duplicate"],
        "near_duplicates": [{"doc": d["doc_id"], "of": d["near_duplicate_of"], "score": d["near_dup_score"]}
                            for d in docs if d["near_duplicate_of"]],
        "doc_classifier_loco": clf_eval,
        "dedup_lsh_threshold": round(fv.lsh.threshold, 3),
    }
    write_json(ROOT / cfg.get_path("paths.results_dir") / "corpus_report.json", summary)


if __name__ == "__main__":
    main()
