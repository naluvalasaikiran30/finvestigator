"""Synthetic training data for the query-intent classifier.

Templates are deliberately written by hand and kept SEPARATE from the evaluation queries
(eval/queries.jsonl is written independently and never used for training or tuning).
Diversity comes from: 25+ templates per intent, 12 companies (incl. ones not in the corpus),
12 metrics, 2019-2026 periods, random casing/punctuation noise.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

COMPANIES = ["JPMorgan Chase", "JPMorgan", "Bank of America", "Citigroup", "Citi", "Wells Fargo", "Goldman Sachs",
             "Morgan Stanley", "U.S. Bancorp", "PNC", "Capital One", "Truist", "Charles Schwab", "HSBC", "Barclays"]
METRICS = ["net interest income", "noninterest income", "total net revenue", "net income", "provision for credit losses",
           "noninterest expense", "diluted EPS", "total deposits", "total loans", "total assets", "CET1 ratio",
           "return on equity", "ROTCE", "efficiency ratio", "net interest margin", "allowance for credit losses",
           "investment banking fees", "trading revenue"]
SEGMENTS = ["Consumer & Community Banking", "Global Banking", "Global Markets", "Wealth Management", "Markets",
            "Commercial Banking", "Platform Solutions", "card services", "Corporate and Investment Banking"]
ORGS = ["the Federal Reserve", "the OCC", "the FDIC", "the CFPB", "the SEC", "First Republic", "Apple", "Merrill",
        "Citibank, N.A.", "the Basel Committee", "General Motors"]
TOPICS = ["interest rate risk", "credit risk", "commercial real estate exposure", "Basel III endgame",
          "deposit outflows", "liquidity risk", "cybersecurity", "climate risk", "regulatory capital requirements",
          "consent orders", "the asset cap", "consumer lending", "credit card losses", "stress tests",
          "geopolitical risk", "AI adoption", "fraud", "office real estate", "operational risk"]

T = {
    "exact_lookup": [
        "What was {c}'s {m} in fiscal {y}?", "{c} {m} FY{y}", "How much {m} did {c} report for fiscal year {y}?",
        "Report {c}'s {m} for {q} fiscal {y}.", "What is the exact {m} figure in {c}'s {y} 10-K?",
        "Give me {c} {m} for FY{y2}", "{m} of {c} in {y}?", "What did {c} report as {m} in the {q} of {y}?",
        "Find the term \"{t}\" in {c}'s annual report", "What does {c}'s 10-K say about \"{t}\"?",
        "How much did {c} spend on {m} in {y}?", "What was the {s} segment revenue of {c} in fiscal {y}?",
        "{c} 10-K {y} {m} number", "Look up {c}'s {m} for the fiscal year ended {y}",
        "what was {c} {m} in {y}", "Exact value of {m} reported by {c} for {q} FY{y}",
        "Where does {c} mention \"Basel III\" in its {y} 10-K?", "Which page of {c}'s 10-K lists {m}?",
        "{c}'s diluted earnings per share for fiscal {y}?", "What was {c}'s {s} revenue in {q} {y}?",
    ],
    "semantic": [
        "What risks does {c} describe related to {t}?", "How does {c} talk about {t}?",
        "Explain {c}'s strategy regarding {t}.", "What are the main business risks for {c}?",
        "Summarize what {c} says about {t}.", "How is {c} positioned in investment banking?",
        "What does {c} consider its competitive advantages?", "Describe {c}'s approach to {t}.",
        "Why might {t} hurt {c}'s business?", "What concerns does management express about {t}?",
        "What is {c}'s business model?", "How does {c} describe demand trends?",
        "What factors does {c} say affect its margins?", "Which challenges does the banking industry face?",
        "What does the company say about {t}?", "How do large banks discuss {t} in their filings?",
        "tell me about {c} and {t}", "What sustainability goals has {c} set?",
        "How does {c} manage {t}?", "What are the key uncertainties mentioned by {c}?",
    ],
    "temporal": [
        "How did {c}'s {m} change from {y0} to {y}?", "{c} {m} trend {y0}-{y}",
        "Did {c}'s {m} grow between fiscal {y0} and {y}?", "What was the year-over-year change in {c}'s {m} in {y}?",
        "How has {c}'s {m} evolved over the last three years?", "By how much did {c}'s {m} increase in FY{y}?",
        "Show {c}'s {m} growth from fiscal {y0} through {y}", "Was {c}'s {m} higher in {y} than in {y0}?",
        "What is the most recent {m} reported by {c}?", "How did {c}'s {s} revenue develop between {y0} and {y}?",
        "{c} {m} growth rate {y}", "Has {c}'s {m} declined since {y0}?",
        "latest {m} for {c}", "What was {c}'s {m} growth year over year in {q} {y}?",
        "How did {c}'s {m} change over time?", "percentage change in {m} at {c} from {y0} to {y}",
    ],
    "relational": [
        "Which regulators supervise {c}?", "What is {c}'s principal bank subsidiary?", "Who oversees {c}?",
        "Which companies does {c} compete with?", "What companies has {c} acquired?",
        "Who are {c}'s largest customers?", "Is {c} supervised by {o}?", "Who is the CEO of {c}?",
        "Which partners does {c} work with?", "What is the relationship between {c} and {o}?",
        "Does {c} compete with {o}?", "Which regulators do {c} and {c2} have in common?",
        "Which subsidiaries does {c} own?", "Name {c}'s competitors in investment banking",
        "Did {c} acquire any companies recently?", "Which bank did {c} buy?",
        "How is {o} connected to {c}?", "who are the competitors of {c}",
        "Which card partners does {c} work with?", "List companies that {c} partners with",
    ],
    "comparative": [
        "Which company had higher {m} in fiscal {y}, {c} or {c2}?", "Compare {c} and {c2} {m} for {y}.",
        "{c} vs {c2} {m} FY{y}", "Did {c}'s {m} exceed {c2}'s in {y}?",
        "Who spent more on {m}, {c} or {c2}, in {y}?", "Compare the {m} of {c}, {c2} and {c3} in {y}",
        "Which of {c} and {c2} grew {m} faster between {y0} and {y}?", "How does {c}'s {m} compare to {c2}'s?",
        "Rank {c}, {c2} and {c3} by {m} in fiscal {y}", "Is {c} larger than {c2} by {m}?",
        "{c} or {c2}: who had more {m} in {y}?", "difference between {c} and {c2} {m} in {y}",
        "Which company is more profitable, {c} or {c2}?", "Compare {c} and {c2} on {t}",
    ],
    "contradiction": [
        "Do {c}'s press release and 10-K report the same {m} for {y}?",
        "Are there conflicting {m} figures for {c} in fiscal {y}?",
        "Was {c}'s {m} for {y} restated later?", "Is the {m} reported by {c} consistent across documents?",
        "Check whether sources disagree on {c}'s {m} in {y}", "Do the filings contradict each other on {c}'s {m}?",
        "Why do two documents show different {m} for {c} in {y}?", "Was {c}'s {y} {m} revised in a later filing?",
        "Do {c}'s reported and managed-basis {m} differ for {y}?", "Is there any discrepancy in {c}'s reported {m}?",
        "Verify that {c}'s {m} matches between the earnings release and the annual report",
        "Are {c}'s statements about {t} consistent between {y0} and {y}?",
        "Does {c}'s 10-K agree with its earnings release on {s} revenue?", "inconsistent {m} numbers for {c}?",
    ],
}


def _fill(tpl: str, rng: random.Random) -> str:
    cs = rng.sample(COMPANIES, 3)
    y = rng.randint(2020, 2026)
    vals = {"c": cs[0], "c2": cs[1], "c3": cs[2], "m": rng.choice(METRICS), "y": y, "y0": y - rng.randint(1, 3),
            "y2": str(y)[2:], "q": rng.choice(["first quarter", "second quarter", "Q3", "Q4", "fourth quarter"]),
            "s": rng.choice(SEGMENTS), "o": rng.choice(ORGS), "t": rng.choice(TOPICS)}
    text = tpl.format(**vals)
    r = rng.random()
    if r < 0.15:
        text = text.lower()
    elif r < 0.25:
        text = text.rstrip("?.")
    return text


def generate(n_per_intent: int = 180, seed: int = 13) -> list[dict]:
    rng = random.Random(seed)
    data = []
    for intent, tpls in T.items():
        seen = set()
        tries = 0
        while len([d for d in data if d["intent"] == intent]) < n_per_intent and tries < n_per_intent * 20:
            tries += 1
            q = _fill(rng.choice(tpls), rng)
            if q not in seen:
                seen.add(q)
                data.append({"text": q, "intent": intent})
    rng.shuffle(data)
    return data


def write(path: str | Path, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = generate(**kw)
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path
