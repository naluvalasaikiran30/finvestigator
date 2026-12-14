"""Offline smoke tests (no internet, no GPU, no transformer models needed).

    python -m pytest -q tests        or        python tests/test_smoke.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finvest.config import load_config  # noqa: E402
from finvest.processing.dedup import MinHashLSH  # noqa: E402
from finvest.reasoning.claims import extract_claims  # noqa: E402
from finvest.reasoning.contradiction import compare_claims  # noqa: E402
from finvest.retrieval.bm25 import BM25Index  # noqa: E402
from finvest.schema import Claim  # noqa: E402
from finvest.text_utils import find_periods  # noqa: E402

TENK_2024 = """<html><body>
<p>PART I</p><p>Item 1. Business</p>
<p>JPMorgan Chase & Co. is a financial holding company. The Firm's principal bank subsidiary is JPMorgan Chase Bank,
N.A., a national banking association. The Firm is subject to supervision and regulation by the Federal Reserve, and
JPMorgan Chase Bank, N.A. is supervised by the OCC. On May 1, 2023, the Firm acquired First Republic Bank.
We compete with Bank of America and Citigroup. Jamie Dimon is our Chairman and Chief Executive Officer.</p>
<p>Item 1A. Risk Factors</p>
<p>Commercial real estate loans could experience higher losses if office valuations decline. Higher interest rates
could reduce deposit balances and pressure net interest income.</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Net income for 2024 was $58.5 billion. Net interest income for 2024 was $92.6 billion. Consumer & Community
Banking net income for 2024 was $18.2 billion. Net income for 2023 was $49.6 billion. Average deposits were
$2.4 trillion. The Firm's CET1 capital ratio was 15.7% at December 31, 2024.</p>
<table><tr><td>Net income</td><td>$</td><td>58,471</td><td>$</td><td>49,552</td></tr></table>
</body></html>"""

PR_Q4 = """<html><body><p>JPMorgan Chase Reports Fourth-Quarter 2024 Net Income of $14.0 billion</p>
<p>Reported revenue for 2024 was $177.6 billion. On a managed basis, revenue for 2024 was $180.6 billion.
Full-year 2024 net income was $58.5 billion. ROTCE was 22%.</p></body></html>"""

AMD_10K = """<html><body><p>Item 1. Business</p>
<p>Bank of America Corporation is a bank holding company. Our principal banking subsidiary is Bank of America, N.A.
We are subject to regulation by the Federal Reserve and the OCC. In 2009 we acquired Merrill Lynch. Our competitors
include JPMorgan Chase and Wells Fargo.</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Net interest income for 2024 was $56.1 billion compared to $56.9 billion in 2023.
Net income for 2024 was $27.1 billion.</p></body></html>"""


def fake_facts(name, cik, rows):
    """rows: (concept, start, end, val, fy, fp, form, filed, accn)"""
    facts = {}
    for concept, start, end, val, fy, fp, form, filed, accn in rows:
        unit = "USD/shares" if "PerShare" in concept else "USD"
        e = {"end": end, "val": val, "accn": accn, "fy": fy, "fp": fp, "form": form, "filed": filed}
        if start:
            e["start"] = start
        facts.setdefault(concept, {"units": {unit: []}})["units"][unit].append(e)
    return {"cik": cik, "entityName": name, "facts": {"us-gaap": facts}}


def build_corpus(tmp: Path):
    raw = tmp / "raw"
    (raw / "JPM").mkdir(parents=True)
    (raw / "BAC").mkdir(parents=True)
    (raw / "JPM" / "10k.htm").write_text(TENK_2024)
    (raw / "JPM" / "pr.htm").write_text(PR_Q4)
    (raw / "JPM" / "pr_copy.htm").write_text(PR_Q4.replace("</body>", "<p>Forward-looking statements apply.</p></body>"))
    (raw / "BAC" / "10k.htm").write_text(AMD_10K)
    nv = fake_facts("JPMORGAN CHASE & CO", 19617, [
        ("Revenues", "2024-01-01", "2024-12-31", 177556e6, 2024, "FY", "10-K", "2025-02-14", "A24"),
        ("NetIncomeLoss", "2018-01-01", "2018-12-31", 32474e6, 2018, "FY", "10-K", "2019-02-26", "A18"),
        ("NetIncomeLoss", "2024-01-01", "2024-12-31", 58471e6, 2024, "FY", "10-K", "2025-02-14", "A24"),
        ("NetIncomeLoss", "2023-01-01", "2023-12-31", 49552e6, 2024, "FY", "10-K", "2025-02-14", "A24"),
        ("NetIncomeLoss", "2023-01-01", "2023-12-31", 49552e6, 2023, "FY", "10-K", "2024-02-16", "A23"),
        ("InterestIncomeExpenseNet", "2024-01-01", "2024-12-31", 92583e6, 2024, "FY", "10-K", "2025-02-14", "A24"),
        ("InterestIncomeExpenseNet", "2023-01-01", "2023-12-31", 89267e6, 2024, "FY", "10-K", "2025-02-14", "A24"),
        ("InterestIncomeExpenseNet", "2023-01-01", "2023-12-31", 89100e6, 2023, "FY", "10-K", "2024-02-16", "A23"),  # revised
    ])
    amd = fake_facts("BANK OF AMERICA CORP", 70858, [
        ("InterestIncomeExpenseNet", "2024-01-01", "2024-12-31", 56060e6, 2024, "FY", "10-K", "2025-02-25", "B24"),
        ("InterestIncomeExpenseNet", "2023-01-01", "2023-12-31", 56931e6, 2024, "FY", "10-K", "2025-02-25", "B24"),
        ("NetIncomeLoss", "2024-01-01", "2024-12-31", 27132e6, 2024, "FY", "10-K", "2025-02-25", "B24"),
    ])
    (raw / "JPM" / "companyfacts.json").write_text(json.dumps(nv))
    (raw / "BAC" / "companyfacts.json").write_text(json.dumps(amd))
    man = [
        {"path": "JPM/companyfacts.json", "company": "JPM", "form": "XBRL", "source_type": "json", "title": "JPM XBRL"},
        {"path": "BAC/companyfacts.json", "company": "BAC", "form": "XBRL", "source_type": "json", "title": "BAC XBRL"},
        {"path": "JPM/10k.htm", "company": "JPM", "form": "10-K", "source_type": "html", "title": "JPM 10-K FY2024",
         "fiscal_year": 2024, "fiscal_period": "FY", "filing_date": "2024-02-21", "accession": "A24", "url": "https://x"},
        {"path": "JPM/pr.htm", "company": "JPM", "form": "8-K", "source_type": "html", "title": "JPM Q4 FY2024 release",
         "fiscal_year": 2024, "fiscal_period": "Q4", "filing_date": "2024-02-21", "accession": "P24"},
        {"path": "JPM/pr_copy.htm", "company": "JPM", "form": "8-K", "source_type": "html", "title": "JPM release copy",
         "fiscal_year": 2024, "fiscal_period": "Q4", "filing_date": "2024-02-22", "accession": "P24b"},
        {"path": "BAC/10k.htm", "company": "BAC", "form": "10-K", "source_type": "html", "title": "BAC 10-K FY2024",
         "fiscal_year": 2024, "fiscal_period": "FY", "filing_date": "2025-02-05", "accession": "B24"},
    ]
    (raw / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in man))
    return raw


def test_units():
    assert find_periods("third quarter of fiscal 2024")[0][:2] == (2024, "Q3")
    assert find_periods("FY24 results")[0][:2] == (2024, "FY")
    assert find_periods("4Q24 results")[0][:2] == (2024, "Q4")
    cl = extract_claims("Net income for 2024 was $58.5 billion, up 18% from a year ago.", "JPM", 2024, "FY")
    assert cl and abs(cl[0].value - 58.5e9) < 1 and cl[0].fiscal_year == 2024
    cl = extract_claims("Net interest income was $23.5 billion, compared with $24.1 billion a year ago.", "JPM", 2024, "Q4")
    assert [c.fiscal_year for c in cl] == [2024, 2023]
    cl = extract_claims("The Firm's CET1 capital ratio was 15.7% at December 31, 2024.", "JPM", 2024, "FY")
    assert cl and cl[0].metric == "cet1_ratio" and cl[0].value == 15.7
    a = Claim("JPM", "net_income", 58.5e9, "USD", 2024, "FY", precision=5e7)
    b = Claim("JPM", "net_income", 58.471e9, "USD", 2024, "FY", precision=0.5)
    assert compare_claims(a, b)[0] == "CONSISTENT"
    c = Claim("JPM", "net_income", 18.2e9, "USD", 2024, "FY", scope="segment:consumer & community banking")
    assert compare_claims(a, c)[0] == "SCOPE_DIFFERENCE"
    d = Claim("JPM", "deposits", 2.1e12, "USD", 2024, "FY", scope="subsidiary:JPMorgan Chase Bank, N.A.")
    e = Claim("JPM", "deposits", 2.4e12, "USD", 2024, "FY")
    assert compare_claims(d, e)[0] == "ENTITY_DIFFERENCE"
    bm = BM25Index()
    bm.add([("a", "CET1 capital ratio under Basel III"), ("b", "net income grew strongly"), ("c", "Basel Basel endgame")])
    assert bm.search("CET1 Basel", 1)[0][0] == "a"
    lsh = MinHashLSH()
    import random
    rng = random.Random(0)
    t = " ".join(f"w{rng.randint(0, 5000)}" for _ in range(400))
    s1, s2 = lsh.signature(t), lsh.signature(t + " extra words here")
    assert lsh.jaccard(s1, s2) > 0.8


def test_end_to_end():
    tmp = Path(tempfile.mkdtemp())
    try:
        raw = build_corpus(tmp)
        cfg = load_config(overrides=[f"data.raw_dir={raw}", f"paths.db={tmp}/db.sqlite", f"paths.index_dir={tmp}/index",
                                     "data.fiscal_years=[2023, 2024]", "dedup.near_dup_threshold=0.8"])
        from finvest.system import FinVestigator

        fv = FinVestigator(cfg, load_models=False, dense=False)
        for line in (raw / "manifest.jsonl").read_text().splitlines():
            m = json.loads(line)
            rep = fv.add_file(raw / m.pop("path"), m)
            print(rep)
        fv.save()
        st = fv.store.stats()
        print(st)
        assert st["facts"] > 0 and st["relations"] > 0 and st["claims"] > 0
        docs = {d["doc_id"]: d for d in fv.store.documents()}
        assert any(d["near_duplicate_of"] for d in docs.values()), "near-duplicate press release not detected"

        def ask(q, **kw):
            out = fv.ask(q, **kw)
            print("\nQ:", q, "\nA:", out["decision"], out["answer"])
            for f in out["supported_facts"]:
                print("   F:", f["statement"], f.get("verification", {}).get("status"))
            for c in out["conflicts"]:
                print("   C:", c["category"], c["explanation"])
            for i in out["inferences"]:
                print("   I:", i["statement"])
            print("   M:", out["missing"], "| U:", out["uncertainty"])
            return out

        o = ask("What was JPMorgan Chase's net interest income in 2024?")
        assert o["supported_facts"] and abs(o["supported_facts"][0]["value"] - 92583e6) / 92583e6 < 0.01
        o = ask("In 2024, did Bank of America or JPMorgan Chase earn more net interest income?")
        assert o["answer"].startswith("JPMorgan Chase")
        o = ask("How did JPMorgan Chase's net income develop between 2023 and 2024?")
        assert any("+18.0%" in i["statement"] for i in o["inferences"])
        o = ask("Which regulators supervise both JPMorgan Chase and Bank of America?")
        assert "Federal Reserve" in o["answer"]
        o = ask("Is JPMorgan Chase's 2024 net income consistent across its earnings release, 10-K and XBRL data?")
        assert not any(c["category"] == "CONTRADICTION" for c in o["conflicts"])
        o = ask("Was JPMorgan Chase's 2023 net interest income revised in a later filing?")
        assert any(c["category"] == "REVISION" for c in o["conflicts"])
        o = ask("Does JPMorgan Chase's managed-basis revenue differ from its reported revenue in 2024?")
        assert any(c["category"] == "BASIS_DIFFERENCE" for c in o["conflicts"])
        o = ask("Which bank did JPMorgan Chase acquire?")
        assert "First Republic" in o["answer"]
        o = ask("What does JPMorgan Chase say about commercial real estate risk?")
        assert o["supported_facts"]
        o = ask("What was JPMorgan Chase's net income in 2031?")
        assert o["decision"] == "ABSTAIN"
        o = ask("What does JPMorgan Chase say about commercial real estate risk in 2027?")
        assert o["decision"] == "ABSTAIN" and "2027" in o["answer"], o["answer"]
        print("   text question, year not in corpus ->", o["answer"][:120])
        o = ask("What was JPMorgan Chase's profit in 2024?")
        assert o["supported_facts"] and o["supported_facts"][0].get("metric") == "net_income", o["answer"]
        print("   everyday word 'profit' ->", o["answer"][:100])
        o = ask("What does JPMorgan Chase say about compensation plans in 2018?")
        assert o["decision"] == "ABSTAIN" and "no filing text for 2018" in o["answer"], o["answer"]
        o = ask("What does JPMorgan Chase say about loss carryforwards in 2027?")
        assert o["decision"] == "ABSTAIN" and "no filing text for 2027" in o["answer"], o["answer"]
        # 2018 is in the XBRL file but has no fact sheet by default -> abstain; after adding older years -> answer
        o = ask("What is the loss of JPMorgan Chase in 2018?")
        assert o["decision"] == "ABSTAIN", o["answer"]
        fv.cfg.set_path("data.xbrl_min_year", 2015)
        reps = fv.add_xbrl(raw / "JPM" / "companyfacts.json", "JPM")
        fv.save()
        assert any(r["doc_id"] == "JPM_XBRL_FY2018" and r.get("status") not in ("already indexed",) for r in reps), reps
        o = ask("What is the loss of JPMorgan Chase in 2018?")
        assert o["decision"] == "ANSWER" and "32.47" in o["answer"], o["answer"]
        print("   after adding older XBRL years ->", o["answer"][:100])
        fv.cfg.set_path("data.xbrl_min_year", None)
        o = ask("What is the next year profit of JPMorgan Chase?")
        assert o["decision"] == "ABSTAIN" and "future period" in o["answer"], o["answer"]
        print("   future question ->", o["answer"][:140])
        o = ask("What was JPMorgan Chase's net income in 2031?", verify=False)
        print("   (no verifier) ->", o["decision"])
        o = ask("How did JPMorgan Chase's net income develop between 2023 and 2024?", drop_sub=0)
        assert not o["inferences"]
        for s in ["bm25", "graph", "structured", "hybrid", "adaptive"]:
            hits, tr = fv.retrieve("Which regulators supervise JPMorgan Chase? OCC", s, 3)
            print(s, [h.chunk_id for h in hits], tr.get("weights"))
        # incremental add + reload from disk
        fv2 = FinVestigator(cfg, load_models=False, dense=False)
        assert len(fv2.bm25) == len(fv.bm25)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_units()
    test_end_to_end()
    print("\nALL SMOKE TESTS PASSED")
