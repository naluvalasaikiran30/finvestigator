"""SQLite metadata store (documents, chunks, entities, relations, XBRL facts, claims).

SQLite keeps the system incremental: adding a document only inserts new rows; no table
is rebuilt. Vector/lexical indexes are kept in sync by finvest.system.FinVestigator.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from .schema import Chunk, Claim, Document

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, title TEXT, source_type TEXT, company TEXT, form TEXT, doc_type TEXT,
  doc_type_pred TEXT, doc_type_conf REAL, fiscal_year INTEGER, fiscal_period TEXT, period_end TEXT,
  filing_date TEXT, accession TEXT, url TEXT, path TEXT, sha256 TEXT, near_duplicate_of TEXT,
  near_dup_score REAL, n_chunks INTEGER, n_words INTEGER, added_at TEXT, meta TEXT);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT, position INTEGER, section TEXT, text TEXT, company TEXT,
  fiscal_year INTEGER, fiscal_period TEXT, form TEXT, doc_type TEXT, filing_date TEXT);
CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS entities (chunk_id TEXT, entity TEXT, label TEXT, surface TEXT);
CREATE INDEX IF NOT EXISTS ix_ent ON entities(entity);
CREATE TABLE IF NOT EXISTS relations (head TEXT, rel TEXT, tail TEXT, chunk_id TEXT, doc_id TEXT, sentence TEXT,
  method TEXT);
CREATE INDEX IF NOT EXISTS ix_rel_head ON relations(head);
CREATE INDEX IF NOT EXISTS ix_rel_tail ON relations(tail);
CREATE TABLE IF NOT EXISTS facts (entity TEXT, metric TEXT, value REAL, unit TEXT, fiscal_year INTEGER,
  fiscal_period TEXT, period_end TEXT, concept TEXT, accn TEXT, filed TEXT, form TEXT);
CREATE INDEX IF NOT EXISTS ix_facts ON facts(entity, metric, fiscal_year);
CREATE TABLE IF NOT EXISTS claims (entity TEXT, metric TEXT, value REAL, unit TEXT, fiscal_year INTEGER,
  fiscal_period TEXT, scope TEXT, basis TEXT, source_chunk TEXT, source_doc TEXT, filing_date TEXT,
  sentence TEXT, precision REAL, origin TEXT);
CREATE INDEX IF NOT EXISTS ix_claims ON claims(entity, metric);
CREATE TABLE IF NOT EXISTS minhash (doc_id TEXT PRIMARY KEY, sig BLOB);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.con = sqlite3.connect(self.path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)

    # ---------------------------------------------------------------- writes
    def has_doc(self, doc_id: str) -> bool:
        return self.con.execute("SELECT 1 FROM documents WHERE doc_id=?", (doc_id,)).fetchone() is not None

    def doc_by_hash(self, sha: str) -> Optional[str]:
        r = self.con.execute("SELECT doc_id FROM documents WHERE sha256=?", (sha,)).fetchone()
        return r["doc_id"] if r else None

    def add_document(self, doc: Document, n_chunks: int, pred: Optional[str] = None, conf: Optional[float] = None,
                     near_dup_score: Optional[float] = None) -> None:
        d = doc.to_dict()
        self.con.execute(
            "INSERT OR REPLACE INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (d["doc_id"], d["title"], d["source_type"], d["company"], d["form"], d["doc_type"], pred, conf,
             d["fiscal_year"], d["fiscal_period"], d["period_end"], d["filing_date"], d["accession"], d["url"],
             d["path"], d["sha256"], d["near_duplicate_of"], near_dup_score, n_chunks, len(doc.text.split()),
             datetime.now().isoformat(timespec="seconds"), json.dumps(d["meta"])))

    def add_chunks(self, chunks: Iterable[Chunk]) -> None:
        self.con.executemany(
            "INSERT OR REPLACE INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(c.chunk_id, c.doc_id, c.position, c.section, c.text, c.company, c.fiscal_year, c.fiscal_period,
              c.form, c.doc_type, c.filing_date) for c in chunks])

    def add_entities(self, rows: Iterable[tuple]) -> None:
        self.con.executemany("INSERT INTO entities VALUES (?,?,?,?)", list(rows))

    def add_relations(self, rows: Iterable[tuple]) -> None:
        self.con.executemany("INSERT INTO relations VALUES (?,?,?,?,?,?,?)", list(rows))

    def add_facts(self, facts: Iterable[dict]) -> None:
        self.con.executemany(
            "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(f["entity"], f["metric"], f["val"], f["unit"], f["fiscal_year"], f["fiscal_period"], f["end"],
              f["concept"], f["accn"], f["filed"], f["form"]) for f in facts])

    def add_claims(self, claims: Iterable[Claim]) -> None:
        self.con.executemany(
            "INSERT INTO claims VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(c.entity, c.metric, c.value, c.unit, c.fiscal_year, c.fiscal_period, c.scope, c.basis, c.source_chunk,
              c.source_doc, c.filing_date, c.sentence, c.precision, c.origin) for c in claims])

    def set_minhash(self, doc_id: str, sig: bytes) -> None:
        self.con.execute("INSERT OR REPLACE INTO minhash VALUES (?,?)", (doc_id, sig))

    def commit(self) -> None:
        self.con.commit()

    # ---------------------------------------------------------------- reads
    def q(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.con.execute(sql, params).fetchall()]

    def chunk(self, chunk_id: str) -> Optional[dict]:
        r = self.con.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return dict(r) if r else None

    def chunks(self, ids: list[str]) -> dict[str, dict]:
        out = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            rows = self.q(f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})", tuple(part))
            out.update({r["chunk_id"]: r for r in rows})
        return out

    def all_chunks(self) -> list[dict]:
        return self.q("SELECT * FROM chunks ORDER BY rowid")

    def document(self, doc_id: str) -> Optional[dict]:
        r = self.con.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return dict(r) if r else None

    def documents(self) -> list[dict]:
        return self.q("SELECT * FROM documents ORDER BY company, fiscal_year, form")

    def minhashes(self) -> list[tuple[str, bytes]]:
        return [(r["doc_id"], r["sig"]) for r in self.q("SELECT doc_id, sig FROM minhash")]

    def facts(self, entity: str, metric: str, fiscal_year: Optional[int] = None,
              fiscal_period: Optional[str] = None) -> list[dict]:
        sql, p = "SELECT * FROM facts WHERE entity=? AND metric=?", [entity, metric]
        if fiscal_year is not None:
            sql += " AND fiscal_year=?"; p.append(fiscal_year)
        if fiscal_period is not None:
            sql += " AND fiscal_period=?"; p.append(fiscal_period)
        return self.q(sql + " ORDER BY filed", tuple(p))

    def claims_for_chunks(self, chunk_ids: list[str]) -> list[Claim]:
        if not chunk_ids:
            return []
        rows = self.q(f"SELECT * FROM claims WHERE source_chunk IN ({','.join('?' * len(chunk_ids))})",
                      tuple(chunk_ids))
        return [Claim(**r) for r in rows]

    def claims(self, entity: str, metric: str) -> list[Claim]:
        return [Claim(**r) for r in self.q("SELECT * FROM claims WHERE entity=? AND metric=?", (entity, metric))]

    def relations(self, entity: Optional[str] = None) -> list[dict]:
        if entity is None:
            return self.q("SELECT * FROM relations")
        return self.q("SELECT * FROM relations WHERE head=? OR tail=?", (entity, entity))

    def stats(self) -> dict[str, int]:
        return {t: self.con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("documents", "chunks", "entities", "relations", "facts", "claims")}
