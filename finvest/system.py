"""FinVestigator: the facade that wires storage, processing, indexes, models and reasoning together."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Optional

from .config import Config, resolve_device
from .ingest.chunking import chunk_document
from .ingest.parsers import detect_source_type, parse_file, parse_xbrl_facts, xbrl_fact_documents
from .processing.classify import DocTypeClassifier, label_for
from .processing.dedup import MinHashLSH
from .processing.extract import Extractor, guess_filer
from .reasoning.claims import extract_claims
from .retrieval.bm25 import BM25Index
from .retrieval.graph import GraphIndex
from .retrieval.router import HybridRetriever
from .schema import Claim, Document
from .store import Store
from .text_utils import DISPLAY, fmt_value, sha256


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_")


class FinVestigator:
    def __init__(self, cfg: Config, load_models: bool = True, dense: bool = True):
        self.cfg = cfg
        self.index_dir = cfg.path("paths.index_dir")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(cfg.path("paths.db"))

        # lexical
        bm25_path = self.index_dir / "bm25.pkl"
        self.bm25 = BM25Index.load(bm25_path) if bm25_path.exists() else BM25Index(
            cfg.get_path("retrieval.bm25_k1"), cfg.get_path("retrieval.bm25_b"))
        # dense
        self.dense = None
        if dense:
            try:
                from .retrieval.dense import DenseIndex, Encoder

                enc = Encoder.get(cfg.get_path("retrieval.embedding_model"), resolve_device(cfg))
                self.dense = DenseIndex(enc, cfg.get_path("retrieval.index_type"), cfg.get_path("retrieval.hnsw_m"),
                                        cfg.get_path("retrieval.hnsw_ef_search"))
                self.dense.load(self.dense_dir)
            except ImportError as e:
                print(f"[system] dense retrieval disabled ({e})")
        # graph
        self.graph = GraphIndex()
        self.graph.add(self.store.relations())
        # dedup
        self.lsh = MinHashLSH(cfg.get_path("dedup.num_perm"), cfg.get_path("dedup.bands"),
                              cfg.get_path("dedup.shingle_size"), cfg.get("seed", 42))
        for doc_id, blob in self.store.minhashes():
            self.lsh.insert(doc_id, self.lsh.from_bytes(blob))
        # processing models
        self.doc_clf = DocTypeClassifier.load(self.index_dir / "doc_classifier.pkl")
        self._extractor: Optional[Extractor] = None
        # language models
        self.intent_model = None
        self.nli = None
        if load_models:
            from .models.intent import load_intent_model
            from .models.nli import load_nli

            self.intent_model = load_intent_model(cfg)
            self.nli = load_nli(cfg)
        intent_fn = self.intent_model.predict_proba if self.intent_model else None
        self.retriever = HybridRetriever(self.store, self.bm25, self.dense, self.graph, intent_fn,
                                         cfg.get_path("retrieval.rrf_k", 60))
        from .reasoning.answer import AnswerEngine

        self.engine = AnswerEngine(self)

    @property
    def dense_dir(self) -> Path:
        return self.index_dir / f"dense_{_slug(self.cfg.get_path('retrieval.embedding_model'))}"

    @property
    def extractor(self) -> Extractor:
        if self._extractor is None:
            model = self.cfg.get_path("models.spacy_model") if self.cfg.get_path("models.use_spacy", True) else "__none__"
            self._extractor = Extractor(model)
        return self._extractor

    # ===================================================================== ingestion
    def add_document(self, doc: Document, extra_claims: Optional[list[tuple[str, Claim]]] = None,
                     encode: bool = True) -> dict:
        """Incrementally add ONE document. Returns a processing report."""
        t0 = time.perf_counter()
        doc.sha256 = doc.sha256 or sha256(doc.text)
        if self.store.has_doc(doc.doc_id):
            return {"doc_id": doc.doc_id, "status": "already indexed"}
        dup = self.store.doc_by_hash(doc.sha256)
        if dup:
            return {"doc_id": doc.doc_id, "status": "exact duplicate", "duplicate_of": dup}
        if len(doc.text.split()) < 20:
            return {"doc_id": doc.doc_id, "status": "skipped (no text extracted)"}

        sig = self.lsh.signature(doc.text)
        near = self.lsh.query(sig)
        near_score = near[0][1] if near else 0.0
        if near and near_score >= self.cfg.get_path("dedup.near_dup_threshold"):
            doc.near_duplicate_of = near[0][0]
        if doc.company is None:
            doc.company = guess_filer(doc.text)

        chunks = chunk_document(doc, self.cfg.get_path("chunking.chunk_size"), self.cfg.get_path("chunking.overlap"),
                                self.cfg.get_path("chunking.min_chunk_words"))
        pred, conf = self.doc_clf.predict_doc([c.text for c in chunks])
        doc.doc_type = label_for(doc.form) or (pred if conf >= 0.4 else "other")
        for c in chunks:
            c.doc_type = doc.doc_type

        self.store.add_document(doc, len(chunks), pred, conf, near_score)
        self.store.add_chunks(chunks)
        ents, rels = self.extractor.process_chunks(chunks, doc.company)
        self.store.add_entities(ents)
        self.store.add_relations(rels)
        claims: list[Claim] = []
        if doc.form != "XBRL":
            for c in chunks:
                claims += extract_claims(c.text, doc.company, doc.fiscal_year, doc.fiscal_period, c.chunk_id,
                                         doc.doc_id, doc.filing_date)
        for line, cl in extra_claims or []:
            key = line[:80]
            cl.source_chunk = next((c.chunk_id for c in chunks if key in c.text), chunks[0].chunk_id if chunks else None)
            claims.append(cl)
        self.store.add_claims(claims)
        self.store.set_minhash(doc.doc_id, self.lsh.to_bytes(sig))
        self.lsh.insert(doc.doc_id, sig)
        self.store.commit()

        self.bm25.add((c.chunk_id, c.text) for c in chunks)
        enc_s = 0.0
        if self.dense is not None and encode:
            enc_s = self.dense.add([c.chunk_id for c in chunks], [c.text for c in chunks])
        self.graph.add([{"head": h, "rel": r, "tail": t, "chunk_id": cid, "sentence": s}
                        for h, r, t, cid, _, s, _ in rels])
        self.retriever.refresh_meta()
        return {"doc_id": doc.doc_id, "status": "indexed", "doc_type": doc.doc_type, "predicted_type": pred,
                "type_confidence": round(conf, 3), "near_duplicate_of": doc.near_duplicate_of,
                "near_dup_score": round(near_score, 3), "chunks": len(chunks), "entities": len(ents),
                "relations": len(rels), "claims": len(claims), "seconds": round(time.perf_counter() - t0, 2),
                "encode_seconds": round(enc_s, 2)}

    def add_xbrl(self, path: Path, ticker: str, url: Optional[str] = None) -> list[dict]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        facts = parse_xbrl_facts(data, ticker)
        known = {(r["accn"], r["metric"], r["fiscal_year"], r["fiscal_period"])
                 for r in self.store.q("SELECT accn, metric, fiscal_year, fiscal_period FROM facts WHERE entity=?",
                                       (ticker,))}
        new_facts = [f for f in facts if (f["accn"], f["metric"], f["fiscal_year"], f["fiscal_period"]) not in known]
        self.store.add_facts(new_facts)
        # first fiscal year that gets a searchable fact sheet (default: two years before the text documents)
        min_year = self.cfg.get_path("data.xbrl_min_year", None) or min(self.cfg.get_path("data.fiscal_years")) - 2
        name = data.get("entityName", DISPLAY.get(ticker, ticker))
        docs = xbrl_fact_documents(facts, ticker, name, min_year)
        reports = []
        for fy, text in docs.items():
            claims = []
            for f in facts:
                if f["fiscal_year"] != fy:
                    continue
                line_key = f"{name} ({ticker}) {f['metric'].replace('_', ' ')} for " + (
                    f"fiscal year {fy}" if f["fiscal_period"] == "FY" else f"{f['fiscal_period']} of fiscal {fy}")
                claims.append((line_key, Claim(ticker, f["metric"], f["val"], f["unit"], fy, f["fiscal_period"],
                                               "total", "GAAP", None, f"XBRL:{f['accn']}", f["filed"],
                                               f"{f['concept']} = {fmt_value(f['val'], f['unit'])} ({f['form']} "
                                               f"filed {f['filed']}, accession {f['accn']})", 0.5, "xbrl")))
            doc = Document(doc_id=f"{ticker}_XBRL_FY{fy}", text=text, source_type="json",
                           title=f"{name} XBRL facts FY{fy}", company=ticker, form="XBRL", fiscal_year=fy,
                           fiscal_period="FY", url=url, path=str(path))
            reports.append(self.add_document(doc, extra_claims=claims))
        return reports

    def add_file(self, path: str | Path, meta: Optional[dict] = None) -> list[dict] | dict:
        """Entry point for the UI upload and for the batch ingest script."""
        path = Path(path)
        meta = dict(meta or {})
        st = meta.pop("source_type", None) or detect_source_type(path)
        if st == "json" and meta.get("form") == "XBRL" or (st == "json" and _looks_like_companyfacts(path)):
            ticker = meta.get("company") or path.parent.name
            return self.add_xbrl(path, ticker, meta.get("url"))
        if meta.get("form") == "8-K" and meta.get("fiscal_period") == "FY":
            meta["fiscal_period"] = "Q4"   # Q4 release: unlabelled figures are quarterly; "full-year" ones are tagged FY
        text = parse_file(path, st)
        doc_id = meta.pop("doc_id", None) or _slug(f"{meta.get('company') or 'UPL'}_{meta.get('form') or 'DOC'}_"
                                                    f"{meta.get('accession') or path.stem}")[:120]
        known = {k: meta.get(k) for k in ("title", "company", "form", "fiscal_year", "fiscal_period", "period_end",
                                          "filing_date", "accession", "url")}
        known["title"] = known["title"] or path.stem
        doc = Document(doc_id=doc_id, text=text, source_type=st, path=str(path), **known)
        return self.add_document(doc)

    def save(self) -> None:
        self.bm25.save(self.index_dir / "bm25.pkl")
        if self.dense is not None:
            self.dense.save(self.dense_dir)

    # ===================================================================== querying
    def latest_year(self, companies: list[str]) -> Optional[int]:
        sql = "SELECT MAX(fiscal_year) m FROM documents WHERE form != 'XBRL'"
        params: tuple = ()
        if companies:
            sql += f" AND company IN ({','.join('?' * len(companies))})"
            params = tuple(companies)
        r = self.store.q(sql, params)
        return r[0]["m"] if r and r[0]["m"] else None

    def text_year_range(self, companies: list[str]) -> tuple[Optional[int], Optional[int]]:
        """First and last fiscal year of the filing TEXT (not XBRL) in the corpus."""
        sql = "SELECT MIN(fiscal_year) lo, MAX(fiscal_year) hi FROM documents WHERE form != 'XBRL'"
        params: tuple = ()
        if companies:
            sql += f" AND company IN ({','.join('?' * len(companies))})"
            params = tuple(companies)
        r = self.store.q(sql, params)
        return (r[0]["lo"], r[0]["hi"]) if r else (None, None)

    def ask(self, query: str, **kw) -> dict:
        return self.engine.run(query, **kw)

    def retrieve(self, query: str, strategy: str = "adaptive", k: int = 10):
        return self.retriever.retrieve(query, strategy, k)


def _looks_like_companyfacts(path: Path) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as f:
            head = f.read(400)
        return '"cik"' in head and '"facts"' in head
    except Exception:
        return False
