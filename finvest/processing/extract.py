"""Named entity recognition + relationship extraction.

NER = spaCy statistical NER (ORG, PERSON, MONEY, DATE, PERCENT, GPE) merged with a domain
gazetteer (companies -> canonical names/tickers), metric terms and business segments.
If spaCy or its model is unavailable, the gazetteer/regex layer still works (graceful degradation).

Relations = transparent sentence-level rules. Filings are written in the first person
("we are supervised by the Federal Reserve", "the Firm acquired First Republic"), so "we/our/the Firm"
resolves to the filing company. Each relation keeps its
evidence sentence and chunk id so every graph edge is traceable.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

from ..text_utils import (FILERS, MONEY_RE, entity_kind, find_entities, find_metrics, find_periods, find_segment,
                          split_sentences)

# Relation rules. Which rules apply depends on the TYPE of the other entity (regulator / subsidiary / org / filer),
# which keeps precision high: "OCC" can only be a regulator, "Citibank, N.A." only a subsidiary.
REGULATOR_TRIGGER = re.compile(r"\b(regulat\w*|supervis\w*|examin\w*|oversight|oversee\w*|consent order\w*|"
                               r"enforcement|subject to|approv\w*|stress test\w*|capital plan|penalt\w*|fine[sd]?)\b", re.I)
SUBSIDIARY_TRIGGER = re.compile(r"\b(subsidiar\w*|principal bank|national bank|bank entit\w*|legal entit\w*|"
                                r"broker-dealer|wholly[- ]owned|through)\b", re.I)
REL_RULES: list[tuple[str, re.Pattern, str]] = [
    # (relation, trigger regex, direction)  direction "fwd": filer -> X ; "rev": X -> filer
    ("ACQUIRED", re.compile(r"\b(acquir\w*|acquisition of|merger with|completed the purchase of|purchase of)\b", re.I), "fwd"),
    ("DIVESTED", re.compile(r"\b(sold|sale of|divest\w*|exit\w* (?:from|of)|transition\w* (?:of|away))\b", re.I), "fwd"),
    ("PARTNERS_WITH", re.compile(r"\b(partner\w*|collaborat\w*|alliance|co-brand\w*|joint venture|issuer of)\b", re.I), "fwd"),
    ("COMPETES_WITH", re.compile(r"\b(compet\w*|rival\w*|peers?)\b", re.I), "fwd"),
    ("CUSTOMER_OF", re.compile(r"\b(client\w*|customer\w*)\b", re.I), "rev"),
]
EXEC_RE = re.compile(r"\b(chief executive officer|chief financial officer|president|ceo|cfo|chairman|chair)\b", re.I)
FIRST_PERSON = re.compile(r"\b(we|our|us|the firm|the firm's|the company|the corporation|the bank)\b", re.I)


class Extractor:
    def __init__(self, spacy_model: str = "en_core_web_sm"):
        self.nlp = None
        try:
            import spacy

            self.nlp = spacy.load(spacy_model, disable=["parser", "lemmatizer", "tagger", "attribute_ruler"])
            self.nlp.max_length = 2_000_000
        except Exception as e:  # pragma: no cover
            print(f"[extract] spaCy unavailable ({e.__class__.__name__}); using gazetteer/regex NER only.")

    # ------------------------------------------------------------------ NER
    def entities(self, text: str) -> list[tuple[str, str, str]]:
        """[(canonical_entity, label, surface)]"""
        ents: list[tuple[str, str, str]] = []
        for ent, s, e in find_entities(text):
            ents.append((ent, "ORG", text[s:e]))
        for metric, s, e in find_metrics(text):
            ents.append((metric, "METRIC", text[s:e]))
        for m in MONEY_RE.finditer(text):
            ents.append((m.group(0), "MONEY", m.group(0)))
        for fy, fp, s, e in find_periods(text):
            ents.append((f"{fp} FY{fy}", "PERIOD", text[s:e]))
        seg = find_segment(text)
        if seg:
            ents.append((seg, "SEGMENT", seg))
        if self.nlp is not None:
            for e in self.nlp(text[:100_000]).ents:
                if e.label_ in ("PERSON", "ORG", "GPE"):
                    ents.append((e.text.strip(), e.label_, e.text))
        # de-duplicate
        seen, out = set(), []
        for x in ents:
            if (x[0].lower(), x[1]) not in seen:
                seen.add((x[0].lower(), x[1]))
                out.append(x)
        return out

    def persons(self, sentence: str) -> list[str]:
        if self.nlp is None:
            return []
        return [e.text.strip() for e in self.nlp(sentence).ents if e.label_ == "PERSON"]

    # ------------------------------------------------------------ relations
    def relations(self, text: str, filer: Optional[str]) -> list[tuple[str, str, str, str]]:
        """[(head, rel, tail, sentence)]"""
        out = []
        for sent in split_sentences(text):
            if len(sent.split()) > 80:
                continue
            mentioned = [e for e, _, _ in find_entities(sent)]
            subject = filer if (filer and (FIRST_PERSON.search(sent) or filer in mentioned)) else None
            if subject is None:
                continue
            others = [e for e in dict.fromkeys(mentioned) if e != subject]
            for x in others:
                kind = entity_kind(x)
                if kind == "regulator":
                    if REGULATOR_TRIGGER.search(sent):
                        out.append((subject, "REGULATED_BY", x, sent))
                    continue
                if kind == "subsidiary":
                    if SUBSIDIARY_TRIGGER.search(sent) or FIRST_PERSON.search(sent):
                        out.append((x, "SUBSIDIARY_OF", subject, sent))
                    continue
                for rel, rx, direction in REL_RULES:
                    if rx.search(sent):
                        h, t = (subject, x) if direction == "fwd" else (x, subject)
                        out.append((h, rel, t, sent))
                        break
            if EXEC_RE.search(sent) and filer:
                for p in self.persons(sent):
                    out.append((p, "EXECUTIVE_OF", filer, sent))
        return out

    def process_chunks(self, chunks: Iterable, filer: Optional[str]) -> tuple[list[tuple], list[tuple]]:
        ent_rows, rel_rows = [], []
        for c in chunks:
            for ent, label, surface in self.entities(c.text):
                ent_rows.append((c.chunk_id, ent, label, surface))
            for h, r, t, s in self.relations(c.text, filer):
                rel_rows.append((h, r, t, c.chunk_id, c.doc_id, s[:500], "rule"))
        return ent_rows, rel_rows


def guess_filer(text: str) -> Optional[str]:
    """For uploads without metadata: most frequent filer mentioned in the first part of the text."""
    counts: dict[str, int] = {}
    for e, _, _ in find_entities(text[:20000]):
        if e in FILERS:
            counts[e] = counts.get(e, 0) + 1
    return max(counts, key=counts.get) if counts else None
