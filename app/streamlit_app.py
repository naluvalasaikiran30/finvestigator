"""FinVestigator examiner interface.

    streamlit run app/streamlit_app.py

Tabs follow the exam requirements:
  Ask | A Documents | B Retrieval | C Transformers | D Multi-step | E Contradictions |
  F Self-check | G Resources | Evaluation

The Ask tab runs the live system. Tabs A-G and Evaluation show (1) live numbers from the database
and (2) the result files written by the scripts in scripts/ (results/*.json, results/*.csv).
If a result file is missing, the tab says which script creates it.
"""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finvest.config import load_config  # noqa: E402
from finvest.retrieval.router import STRATEGIES  # noqa: E402
from finvest.system import FinVestigator  # noqa: E402
from finvest.text_utils import DISPLAY  # noqa: E402

st.set_page_config(page_title="FinVestigator: bank filings", layout="wide")

# A little CSS: coloured requirement banners and slightly larger tab labels.
st.markdown("""
<style>
.req {background:#eef2ff;border-left:5px solid #4f46e5;padding:0.6rem 1rem;border-radius:6px;margin-bottom:0.8rem}
.req b {background:#4f46e5;color:white;padding:2px 10px;border-radius:12px;margin-right:8px}
button[data-baseweb="tab"] p {font-size:0.95rem}
.answer {background:#f8fafc;border-left:6px solid;padding:0.8rem 1rem;border-radius:6px;font-size:1.1rem;margin-bottom:0.8rem}
.pill {color:white;padding:4px 14px;border-radius:14px;font-weight:600;font-size:1.3rem;line-height:2.4rem}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the database, indexes and models (up to a minute the first time)...")
def get_system():
    return FinVestigator(load_config())


fv = get_system()
cfg = fv.cfg
RES = ROOT / cfg.get_path("paths.results_dir")          # where the scripts write their results


# ------------------------------------------------------------------------------- small helpers
def load_json(rel_path):
    """Read results/<rel_path> as JSON, or return None if the script has not been run yet."""
    p = RES / rel_path
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_csv(rel_path):
    p = RES / rel_path
    return pd.read_csv(p) if p.exists() else None


def missing(script):
    st.info(f"No results yet. Run `python scripts/{script}` to create them.")


def banner(letter, text):
    st.markdown(f'<div class="req"><b>Requirement {letter}</b>{text}</div>', unsafe_allow_html=True)


def table(df):
    st.dataframe(df, width="stretch")


def load_questions():
    """All evaluation questions (verified set first, manual file as fallback)."""
    for name in ("queries.jsonl", "queries_manual.jsonl"):
        p = ROOT / "eval" / name
        if p.exists():
            return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return []


def reference_of(q):
    """The expected answer stored with an evaluation question."""
    ref = q.get("reference_answer") or q.get("reference_list") or q.get("reference_keywords") or q.get("reference_label")
    if q.get("answer_type") == "abstain":
        return "the system should abstain (the information is not in the corpus)"
    return ", ".join(map(str, ref)) if isinstance(ref, list) else str(ref)


PLAN_TEXT = {"single": "a single look-up", "compare": "a comparison: one sub-question per bank (and year)",
             "change": "a change over time: one sub-question per year",
             "shared_rel": "a shared relationship: one sub-question per bank",
             "consistency": "a consistency check: the same figure looked up in each type of source"}
INTENT_TEXT = {"exact_lookup": "an exact figure look-up", "semantic": "a text search",
               "temporal": "a question about change over time", "relational": "a relationship question",
               "comparative": "a comparison", "contradiction": "a consistency question"}
GENUINE = ("CONTRADICTION", "REVISION", "POSSIBLE_TEXTUAL_CONTRADICTION")


def reasoning_steps(out, sources):
    """Plain-language account of how the answer was reached, built only from what the system actually did
    (plan, retrieval trace, extracted facts, inferences, conflicts, self-check, decision). No LLM involved."""
    plan, steps = out["plan"], []
    # 1. understanding the question (banks and years over all sub-questions)
    tr0 = out["trace"][0] if out["trace"] else {}
    intent = max(tr0["intents"], key=tr0["intents"].get) if tr0.get("intents") else None
    banks = list(dict.fromkeys(DISPLAY.get(q["company"], q["company"]) for q in plan["sub_questions"] if q.get("company")))
    years = sorted({q["fiscal_year"] for q in plan["sub_questions"] if q.get("fiscal_year")})
    about = (", ".join(banks) or "no specific bank") + "; " + (", ".join(map(str, years)) or "no specific year")
    steps.append(f"**Understood** the question as {PLAN_TEXT.get(plan['kind'], plan['kind'])} ({about}), "
                 f"split into {len(plan['sub_questions'])} sub-question(s). The intent model reads the first one as "
                 f"{INTENT_TEXT.get(intent, 'a general question')}.")
    # 2. retrieval per sub-question
    lines = []
    for i, (sq, tr, ev) in enumerate(zip(plan["sub_questions"], out["trace"], out["evidence"])):
        if tr.get("not_searched"):
            lines.append(f"\"{sq['text']}\": not searched, because it asks about a future period.")
            continue
        used = sorted(((w, r) for r, w in (tr.get("weights") or {}).items() if w > 0), reverse=True)
        main = ", ".join(r for _, r in used[:2]) or "-"
        extra = " The first search found nothing usable, so a second, wider search was run." \
            if (sq.get("retrieval_rounds") or 1) > 1 else ""
        lines.append(f"\"{sq['text']}\": {len(ev)} passages, mainly from {main}; "
                     f"{'evidence found' if sq.get('found') else 'no usable evidence'}.{extra}")
    steps.append("**Retrieved** evidence for each sub-question:\n" + "\n".join(f"    - {l}" for l in lines))
    # 3. facts taken from the evidence
    facts = []
    for f in out["supported_facts"][:6]:
        ref = " ".join(f"[{sources[c['chunk_id']][0]}]" for c in f.get("citations", []) if c and c["chunk_id"] in sources)
        if "value" in f:
            src = "the XBRL data reported to the SEC" if f.get("origin") == "xbrl" else "the text of the filing"
            facts.append(f"{f['statement']}: taken from {src} {ref}")
        elif f.get("relation"):
            facts.append(f"{f['statement']}: found in {f.get('n_evidence', 1)} passage(s) {ref}")
        else:
            facts.append(f"sentence quoted from source {ref}")
    steps.append("**Extracted** " + (f"{len(out['supported_facts'])} fact(s):\n" +
                                     "\n".join(f"    - {x}" for x in facts) if facts else "no fact that answers the question."))
    # 4. combination
    if out["inferences"]:
        steps.append("**Combined** the facts: " + "; ".join(i["statement"] for i in out["inferences"]) + ".")
    elif len(plan["sub_questions"]) > 1:
        steps.append("**Combined** the sub-answers into one answer (no calculation needed).")
    # 5. comparison of sources
    gen = [c for c in out["conflicts"] if c["category"] in GENUINE]
    expl = len(out["conflicts"]) - len(gen)
    steps.append("**Compared** the sources: " + (
        f"{len(gen)} genuine conflict(s) or revision(s), {expl} difference(s) explained by period, scope, basis or entity."
        if out["conflicts"] else "no conflicting figures among the retrieved sources."))
    # 6. self-check
    checks = out["verification"].get("checks") or []
    if checks:
        ok = sum(c["status"] == "supported" for c in checks)
        methods = ", ".join(sorted({c["method"] for c in checks}))
        steps.append(f"**Checked** every statement against its evidence ({methods}): {ok} of {len(checks)} supported.")
    elif out["verification"].get("support_rate") is None:
        steps.append("**Checked:** self-check switched off in the sidebar.")
    else:
        steps.append("**Checked:** nothing to check, because no statement answering the question was found.")
    # 7. decision
    reason = {"ANSWER": "all required evidence was found and the statements passed the self-check",
              "PARTIAL": "some of the required evidence is missing or a statement failed the check",
              "ABSTAIN": "the evidence needed for an answer is missing, so no answer is given"}.get(out["decision"], "")
    missing = (" Missing: " + "; ".join(out["missing"]) + ".") if out["missing"] else ""
    steps.append(f"**Decided: {out['decision']}**, because {reason}. Uncertainty {out['uncertainty']['level']}." + missing)
    return steps


def show_answer(out):
    """Render one answer of fv.ask() in five parts:
    1 summary + how the answer was reached, 2 evidence by kind (E), 3 numbered sources,
    4 plan and retrieval steps (B, D), 5 self-check (F)."""
    # ---- 1. summary: answer box + four numbers
    decision = out["decision"]
    color = {"ANSWER": "#16a34a", "PARTIAL": "#d97706", "ABSTAIN": "#dc2626"}.get(decision, "#6b7280")
    st.subheader(out["query"])
    st.markdown(f'<div class="answer" style="border-left-color:{color}">{out["answer"] or "(no answer)"}</div>',
                unsafe_allow_html=True)
    checks = out["verification"].get("checks") or []
    n_ok = sum(c["status"] == "supported" for c in checks)
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(f'Decision<br><span class="pill" style="background:{color}">{decision}</span>', unsafe_allow_html=True)
    m2.metric("Statements verified", f"{n_ok}/{len(checks)}" if checks else "not checked")
    m3.metric("Uncertainty", out["uncertainty"]["level"])
    m4.metric("Time", f"{out['timing_ms'] / 1000:.2f} s")

    # number every cited chunk once, in order of first use
    sources = {}
    for f in out["supported_facts"]:
        for c in f.get("citations", []):
            if c and c["chunk_id"] not in sources:
                sources[c["chunk_id"]] = (len(sources) + 1, c)

    # ---- reasoning: how the answer was reached (from the system's own trace, no LLM)
    st.markdown("#### How the answer was reached")
    with st.container(border=True):
        st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(reasoning_steps(out, sources), 1)))

    if use_llm and out["decision"] == "ABSTAIN" and not out.get("llm"):
        st.caption("LLM narrative skipped: the system abstained, so there are no verified facts to write about "
                   "(for questions about the future, a generator would only invent a forecast).")
    if out.get("llm"):
        st.markdown("**LLM narrative (verified sentence by sentence)**")
        st.write(out["llm"].get("text") or out["llm"].get("error"))
        if out["llm"].get("unsupported_sentences"):
            st.warning("Unsupported sentences: " + " | ".join(out["llm"]["unsupported_sentences"]))


    def refs(f):
        return " ".join(f"[{sources[c['chunk_id']][0]}]" for c in f.get("citations", []) if c)

    # ---- 2. evidence by kind (requirement E)
    st.markdown("#### Evidence by kind (E)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Supported facts**")
        for f in out["supported_facts"]:
            badge = {"supported": "✅", "unsupported": "⚠️", "refuted": "❌"}.get(f.get("verification", {}).get("status"), "•")
            st.markdown(f"{badge} {f['statement']} {refs(f)}")
        if not out["supported_facts"]:
            st.caption("none")
        st.markdown("**Inferences (computed from the facts)**")
        for i in out["inferences"]:
            st.markdown(f"🧮 {i['statement']}")
            if i.get("caveat"):
                st.caption("caveat: " + i["caveat"])
        if not out["inferences"]:
            st.caption("none")
    with c2:
        st.markdown("**Conflicting evidence**")
        genuine = [c for c in out["conflicts"] if c["category"] in ("CONTRADICTION", "REVISION",
                                                                     "POSSIBLE_TEXTUAL_CONTRADICTION")]
        explained = [c for c in out["conflicts"] if c not in genuine]

        def show_conflict(c):
            st.markdown(f"**{c['category']}** — {c['explanation']}")
            st.caption(f"A: {c['a'].get('claim', c['a'].get('sentence', ''))[:200]}  \n"
                       f"B: {c['b'].get('claim', c['b'].get('sentence', ''))[:200]}")

        for c in genuine:
            show_conflict(c)
        if not genuine:
            st.caption("no genuine contradiction or revision")
        if explained:
            with st.expander(f"Explained differences ({len(explained)}): period, scope, basis, entity"):
                for c in explained:
                    show_conflict(c)
        st.markdown("**Missing information**")
        for m in out["missing"]:
            st.markdown(f"❓ {m}")
        if not out["missing"]:
            st.caption("none")
        st.markdown("**Why this uncertainty level**")
        for r in out["uncertainty"]["reasons"]:
            st.markdown(f"- {r}")

    # ---- 3. numbered sources
    st.markdown("#### Sources")
    for chunk_id, (n, c) in sources.items():
        section = "XBRL fact sheet" if c.get("form") == "XBRL" else (c.get("section") or "")
        with st.expander(f"[{n}] {c.get('title')} · {c.get('form') or ''} · {section} · filed {c.get('filing_date') or '-'}"):
            st.text((fv.store.chunk(chunk_id) or {}).get("text", "")[:1500])
            st.caption(f"chunk `{chunk_id}`" + (f" · [open the filing]({c['url']})" if c.get("url") else ""))
    if not sources:
        st.caption("no cited sources")

    # ---- 4. plan and retrieval steps (requirements B and D)
    st.markdown("#### Plan and retrieval steps (B, D)")
    plan = out["plan"]
    st.markdown(f"Plan: **{plan['kind']}**" + (f" · operation: {plan['operation']}" if plan.get("operation") else "") +
                (f" · {plan['note']}" if plan.get("note") else ""))
    for i, (sq, tr, ev) in enumerate(zip(plan["sub_questions"], out["trace"], out["evidence"])):
        intent = max(tr["intents"], key=tr["intents"].get) if tr.get("intents") else "-"
        flt = tr.get("filters") or {}
        used = {r: w for r, w in (tr.get("weights") or {}).items() if w > 0}
        st.markdown(f"**Step {i + 1}:** {sq['text']}  \n"
                    f"intent **{intent}** · filters companies={flt.get('companies') or '-'}, years={flt.get('years') or '-'}"
                    f" · retrievers " + ", ".join(f"{r} ({w})" for r, w in used.items()) +
                    f" · rounds {sq.get('retrieval_rounds')} · {len(ev)} chunks · "
                    f"{'found' if sq.get('found') else 'not found'}")
        with st.expander(f"Retrieved chunks for step {i + 1}"):
            for e in ev:
                st.markdown(f"**#{e['rank']}** `{e['chunk_id']}` · {e.get('form')} {e.get('fiscal_period') or ''} "
                            f"FY{e.get('fiscal_year')} · {e.get('section')} · score {e['score']}")
                st.text(e["text"][:900])

    # ---- 5. self-check of each statement (requirement F)
    st.markdown("#### Self-check of each statement (F)")
    if checks:
        icon = {"supported": "✅ supported", "unsupported": "⚠️ unsupported", "refuted": "❌ refuted"}
        st.dataframe(pd.DataFrame([{"statement": c["statement"], "result": icon.get(c["status"], c["status"]),
                                    "checked by": c["method"], "score": round(c.get("score") or 0, 3),
                                    "evidence": (c.get("evidence") or "")[:200]} for c in checks]), width="stretch")
        rate = out["verification"].get("support_rate")
        st.caption(f"Support rate {rate}. " + " ".join(out["verification"].get("reasons") or []))
    else:
        st.caption("Verification is switched off in the sidebar.")
    with st.expander("Raw output (JSON)"):
        st.json({k: v for k, v in out.items() if k not in ("evidence",)}, expanded=False)


# ------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    strategy = st.selectbox("Retrieval strategy", STRATEGIES, index=STRATEGIES.index("adaptive"))
    k = st.slider("Retrieval depth k", 3, 30, cfg.get_path("retrieval.k"))
    decomposition = st.checkbox("Query decomposition (multi-step)", True)
    verify = st.checkbox("Verification (re-retrieve / abstain)", True)
    use_llm = st.checkbox("LLM narrative (Ollama)", cfg.get_path("llm.enabled"))
    st.caption(f"Intent model: {'fine-tuned DistilBERT' if fv.intent_model else 'keyword rules'} | "
               f"NLI: {'loaded' if fv.nli else 'off'} | Dense: {fv.cfg.get_path('retrieval.embedding_model').split('/')[-1]}"
               f" ({fv.cfg.get_path('retrieval.index_type')})")

# ------------------------------------------------------------------------------------- header
st.title("Intelligent Multi-Document Investigation System")
st.caption("Financial intelligence over SEC filings of five US banks: JPMorgan Chase, Bank of America, Citigroup, "
           "Wells Fargo and Goldman Sachs (earnings releases, 10-K, 10-Q, XBRL data and uploaded PDFs).")
stats = fv.store.stats()
cols = st.columns(6)
for col, (label, key) in zip(cols, [("Documents", "documents"), ("Chunks", "chunks"), ("Entities", "entities"),
                                    ("Relations", "relations"), ("XBRL facts", "facts"), ("Claims", "claims")]):
    col.metric(label, f"{stats.get(key, 0):,}")

tabs = st.tabs(["🔎 Ask", "A Documents", "B Retrieval", "C Transformers", "D Multi-step",
                "E Contradictions", "F Self-check", "G Resources", "📊 Evaluation"])
tab_ask, tab_a, tab_b, tab_c, tab_d, tab_e, tab_f, tab_g, tab_eval = tabs

QUESTIONS = load_questions()
INTENT_LABEL = {"exact_lookup": "Reported figure", "semantic": "Text search", "temporal": "Change over time",
                "relational": "Relationship", "comparative": "Comparison", "contradiction": "Consistency check"}
EXAMPLES = ["What was JPMorgan Chase's net interest income in 2024?",
            "In 2024, did Bank of America or Wells Fargo earn more net interest income?",
            "How did Citigroup's net income develop between 2023 and 2025?",
            "Which regulators supervise both Wells Fargo and Citigroup?",
            "Is JPMorgan Chase's 2024 net income consistent across its earnings release, 10-K and XBRL data?",
            "Do the sources agree on Bank of America's 2024 net income?",
            "What does Wells Fargo say about the asset cap imposed by the Federal Reserve?",
            "What was Citigroup's net income in 2031?"]

# ============================================================================================ Ask
with tab_ask:
    st.caption("Requirements D (multi-step retrieval), E (evidence by kind, with sources) and F (self-check) in action.")
    source = st.radio("Question source", ["Demo examples", f"Evaluation set ({len(QUESTIONS)})", "My own question"],
                      horizontal=True)
    picked_q = None
    if source == "Demo examples":
        query = st.selectbox("Demo example", EXAMPLES)
    elif source.startswith("Evaluation set"):
        labels = {}
        for q in QUESTIONS:
            kind = "Unanswerable" if q.get("answer_type") == "abstain" else INTENT_LABEL.get(q.get("intent"), q.get("intent"))
            labels[f"{q['id']} ({kind}): {q['query']}"] = q
        picked_q = labels[st.selectbox("Evaluation question", list(labels))] if labels else None
        query = picked_q["query"] if picked_q else ""
    else:
        query = st.text_input("Your question", placeholder="e.g. How did Goldman Sachs' net revenues change in 2024?")
    if st.button("Investigate", type="primary") and query:
        with st.spinner("Decomposing, retrieving, verifying..."):
            out = fv.ask(query, strategy=strategy, k=k, decomposition=decomposition, verify=verify, use_llm=use_llm)
        show_answer(out)
        if picked_q:
            st.info(f"Reference answer in the evaluation set ({picked_q['id']}, "
                    f"{'verified' if picked_q.get('verified') else 'not verified'}): {reference_of(picked_q)}")

# ================================================================================ A Documents
with tab_a:
    banner("A", "formats, document classification, duplicate and near-duplicate detection, entities and relations, "
                "metadata, incremental addition")
    docs = pd.DataFrame(fv.store.documents())
    report = load_json("corpus_report.json")

    st.subheader("1. Document formats and source types")
    if len(docs):
        docs["format"] = docs["path"].fillna("").map(lambda p: Path(p).suffix.lower().lstrip(".") or "-")
        docs["format"] = docs["format"].replace({"htm": "html"})
        table(docs.groupby(["format", "source_type"]).agg(documents=("doc_id", "count"),
                                                          chunks=("n_chunks", "sum")).reset_index())

    st.subheader("2. Automatic document classification")
    st.caption("TF-IDF + logistic regression, trained on weak labels from the SEC form type. "
               "Evaluated leave-one-company-out: train on four banks, test on the fifth.")
    if len(docs):
        table(docs.groupby(docs["doc_type_pred"].fillna("(not classified)"))
              .agg(documents=("doc_id", "count"), mean_confidence=("doc_type_conf", "mean")).round(3).reset_index())
    if report and report.get("doc_classifier_loco"):
        loco = report["doc_classifier_loco"]
        folds = loco.get("fold_macro_f1", {})
        f = pd.Series(folds, name="macro_F1").round(3)
        f.index.name = "held-out company"
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Macro-F1 per held-out company**")
            table(f.reset_index())
        with c2:
            st.markdown("**Per-class report (all folds)**")
            rep = pd.DataFrame(loco.get("report", {})).T
            table(rep.drop(index=[i for i in ("accuracy",) if i in rep.index]).round(3))
    else:
        missing("ingest.py")

    st.subheader("3. Duplicate and near-duplicate detection")
    st.caption("Exact duplicates: SHA-256 of the text. Near duplicates: MinHash (128 permutations) + LSH "
               "(32 bands × 4 rows), implemented from scratch; a pair is a near duplicate at Jaccard ≥ 0.85.")
    if report:
        c1, c2, c3 = st.columns(3)
        c1.metric("Exact duplicates skipped", len(report.get("exact_duplicates", [])))
        c2.metric("Near duplicates flagged", len(report.get("near_duplicates", [])))
        c3.metric("LSH candidate threshold", report.get("dedup_lsh_threshold"))
    if len(docs) and docs["near_dup_score"].notna().any():
        st.markdown("**Most similar earlier document for each document (top 10)**")
        table(docs[docs["near_dup_score"].notna()].sort_values("near_dup_score", ascending=False)
              [["doc_id", "title", "near_duplicate_of", "near_dup_score"]].head(10))

    st.subheader("4. Named entities and typed relations")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Entities by type**")
        table(pd.DataFrame(fv.store.q("SELECT label, COUNT(*) AS mentions FROM entities GROUP BY label "
                                      "ORDER BY mentions DESC")))
    with c2:
        st.markdown("**Relations by type**")
        table(pd.DataFrame(fv.store.q("SELECT rel AS relation, COUNT(*) AS n FROM relations GROUP BY rel "
                                      "ORDER BY n DESC")))
    ent = st.text_input("Explore the knowledge graph: entity (ticker or name)", "JPM")
    rels = pd.DataFrame(fv.store.relations(ent))
    if len(rels):
        agg = rels.groupby(["head", "rel", "tail"]).size().reset_index(name="evidence_chunks")
        table(agg.sort_values("evidence_chunks", ascending=False))
        with st.expander("Evidence sentences"):
            table(rels[["head", "rel", "tail", "sentence", "chunk_id"]])
    else:
        st.caption("no relations for this entity")

    st.subheader("5. Metadata of every document")
    if len(docs):
        table(docs[["doc_id", "title", "company", "form", "format", "doc_type", "doc_type_pred", "doc_type_conf",
                    "fiscal_year", "fiscal_period", "filing_date", "source_type", "n_chunks", "n_words",
                    "near_duplicate_of", "near_dup_score"]])

    st.subheader("6. Incremental addition (upload new documents)")
    st.write("Upload HTML, PDF, TXT/MD or XBRL companyfacts JSON. Documents are added without rebuilding the index: "
             "parsed → deduplicated → classified → chunked → NER/relations/claims → indexed.")
    files = st.file_uploader("Documents", accept_multiple_files=True, type=["htm", "html", "pdf", "txt", "md", "json"])
    c1, c2, c3 = st.columns(3)
    company = c1.text_input("Company ticker (optional)", "")
    fy = c2.number_input("Fiscal year (optional, 0 = unknown)", 0, 2035, 0)
    form = c3.selectbox("Form (optional)", ["", "10-K", "10-Q", "8-K", "ANNUAL_REPORT", "PILLAR3", "CLIMATE", "XBRL"])
    if st.button("Add to corpus") and files:
        for f in files:
            tmp = Path(tempfile.mkdtemp()) / f.name
            tmp.write_bytes(f.getbuffer())
            meta = {"company": company or None, "fiscal_year": int(fy) or None, "form": form or None,
                    "fiscal_period": "FY" if fy else None, "title": f.name}
            rep = fv.add_file(tmp, meta)
            st.json(rep)
        fv.save()
        st.success("Indexed. You can query the new documents immediately.")

# ================================================================================ B Retrieval
with tab_b:
    banner("B", "lexical (BM25, from scratch), semantic (MiniLM + FAISS HNSW), graph and structured XBRL retrieval, "
                "hybrid fusion, and an adaptive router that picks the weights per question")
    summary = load_json("summary.json")
    if summary:
        st.subheader("Retrieval quality on the evaluation questions")
        table(pd.DataFrame.from_dict(summary["retrieval"], orient="index"))
        st.markdown("**Evidence recall by question type**")
        table(pd.DataFrame(summary["evidence_recall_by_intent"]))
    else:
        missing("run_eval.py")

    st.subheader("Compare the strategies on one question")
    q2 = st.text_input("Query", value=EXAMPLES[0], key="cmp")
    kk = st.slider("k", 3, 20, 5, key="kcmp")
    if st.button("Compare"):
        cols = st.columns(len(STRATEGIES))
        for col, s in zip(cols, STRATEGIES):
            hits, tr = fv.retrieve(q2, s, kk)
            with col:
                st.markdown(f"**{s}**  \n{sum(tr.get('timing_ms', {}).values()):.0f} ms")
                if tr.get("weights"):
                    st.caption("weights " + ", ".join(f"{a}={b}" for a, b in tr["weights"].items()))
                if tr.get("intents"):
                    st.caption("intent: " + max(tr["intents"], key=tr["intents"].get))
                for h in hits:
                    st.markdown(f"{h.rank}. `{h.meta.get('company')} {h.meta.get('form')} FY{h.meta.get('fiscal_year')}`")
                    st.caption(h.text[:160] + "...")

# ============================================================================= C Transformers
with tab_c:
    banner("C", "three transformer tasks: intent classification (fine-tuned DistilBERT), "
                "verification by natural language inference (fine-tuned DeBERTa-v3-small) and dense embeddings "
                "(MiniLM sentence transformer); each compared against a baseline")

    st.subheader("1. Intent classification (router input)")
    intent = load_json("intent_results.json")
    if intent:
        rows = []
        for name, r in intent.items():
            v, e = r.get("val", {}), r.get("eval_queries", {})
            rows.append({"method": name, "validation accuracy": v.get("accuracy"), "validation macro-F1": v.get("macro_f1"),
                         "eval-question accuracy": e.get("accuracy"), "eval-question macro-F1": e.get("macro_f1"),
                         "latency ms/query": v.get("latency_ms_per_query")})
        table(pd.DataFrame(rows).round(3))
        st.caption("The eval questions were written independently of the training templates.")
    else:
        missing("train_intent.py")
    if fv.intent_model:
        tq = st.text_input("Try the intent model", "Did Citigroup's net income rise between 2023 and 2024?")
        probs = fv.intent_model.predict_proba(tq)
        st.bar_chart(pd.Series(probs, name="probability"))

    st.subheader("2. Natural language inference for verification")
    nli = load_json("nli_results.json")
    if nli:
        rows = []
        for name in ("lexical_baseline", "pretrained", "finetuned"):
            r = (nli.get(name) or {}).get("silver") or {}
            rows.append({"model": name, "accuracy": r.get("accuracy"), "macro-F1": r.get("macro_f1"),
                         "supported precision": r.get("supported_precision"),
                         "supported recall": r.get("supported_recall"), "latency ms/pair": r.get("latency_ms_per_pair"),
                         "test pairs": r.get("n")})
        table(pd.DataFrame(rows).round(3))
        if nli.get("training"):
            st.caption("Fine-tuning: " + ", ".join(f"{a}={b}" for a, b in nli["training"].items()) +
                       ". Test pairs come from two held-out banks.")
    else:
        missing("train_nli.py")
    if fv.nli:
        c1, c2 = st.columns(2)
        prem = c1.text_area("Evidence (premise)", "Net income was $58.5 billion in 2024, up from $49.6 billion.")
        hyp = c2.text_area("Statement (hypothesis)", "Net income in 2024 was $58.5 billion.")
        st.bar_chart(pd.Series(fv.nli.predict([(prem, hyp)])[0], name="probability"))

    st.subheader("3. Dense embeddings (sentence transformer)")
    emb = load_csv("experiments/embedding_models.csv")
    if emb is not None:
        table(emb)
    else:
        missing("run_experiments.py --exp embed")

# ============================================================================== D Multi-step
with tab_d:
    banner("D", "multi-step retrieval: the question is split into sub-questions, each sub-question is retrieved "
                "separately, and the answer combines the evidence")
    summary = load_json("summary.json")
    if summary:
        ans = summary["answers"]
        rows = [{"system": s, "accuracy": ans[s].get("accuracy"), "multi-hop accuracy": ans[s].get("multi_hop_accuracy")}
                for s in ("full_system", "ablation_no_decomposition", "baseline_bm25_rag") if s in ans]
        table(pd.DataFrame(rows))
        dep = summary.get("evidence_dependency", {})
        st.markdown(f"**Evidence dependency test:** each sub-question's evidence was removed in turn. "
                    f"Pairs tested: {dep.get('pairs_tested')}; the answer changed or the system abstained in "
                    f"{dep.get('answer_changed_or_abstained_rate')} of them, so every step was needed.")
    else:
        missing("run_eval.py")
    multi = [q for q in QUESTIONS if q.get("multi_hop")]
    if multi:
        mq = st.selectbox("Show the plan for a multi-hop question", [f"{q['id']}: {q['query']}" for q in multi])
        if st.button("Run plan"):
            text = mq.split(": ", 1)[1]
            out = fv.ask(text, use_llm=False)
            for i, sq in enumerate(out["plan"]["sub_questions"]):
                st.markdown(f"**Step {i + 1}:** {sq['text']}  →  {len(out['evidence'][i])} evidence chunks")
            st.success(out["answer"])

# ========================================================================== E Contradictions
with tab_e:
    banner("E", "contradiction and evidence handling: differences are explained (period, scope, basis, entity) "
                "before anything is called a contradiction")
    table(pd.DataFrame([
        {"category": "CONSISTENT", "meaning": "same value within the stated precision"},
        {"category": "PERIOD_DIFFERENCE", "meaning": "values refer to different periods (quarter vs year)"},
        {"category": "SCOPE_DIFFERENCE", "meaning": "segment vs whole firm, subsidiary vs parent"},
        {"category": "BASIS_DIFFERENCE", "meaning": "managed vs reported basis, average vs period-end"},
        {"category": "ENTITY_DIFFERENCE", "meaning": "values belong to different legal entities"},
        {"category": "SCALE_DIFFERENCE", "meaning": "same digits in a different unit scale (thousands vs millions)"},
        {"category": "REVISION", "meaning": "a later filing restates the figure"},
        {"category": "CONTRADICTION", "meaning": "same entity, metric, period and basis, but different values"},
        {"category": "POSSIBLE_TEXTUAL_CONTRADICTION", "meaning": "the NLI model finds two sentences that contradict each other"},
    ]))

    st.subheader("Restatements found in the XBRL data")
    st.caption("Same company, metric, fiscal year and period end, but different values in different filings.")
    rev = pd.DataFrame(fv.store.q(
        "SELECT entity, metric, fiscal_year, period_end, COUNT(DISTINCT value) AS n_values, "
        "MIN(value) AS min_value, MAX(value) AS max_value, GROUP_CONCAT(DISTINCT filed) AS filed_dates "
        "FROM facts WHERE fiscal_period='FY' GROUP BY entity, metric, fiscal_year, period_end "
        "HAVING n_values > 1 ORDER BY entity, metric, fiscal_year"))
    if len(rev):
        rev["difference_%"] = (100 * (rev.max_value - rev.min_value) / rev.min_value.abs().clip(lower=1e-9)).round(2)
        table(rev)
    else:
        st.caption("no restated annual figures found")

    st.subheader("Live consistency check")
    cq = st.selectbox("Question", [EXAMPLES[5], EXAMPLES[4]] +
                      [q["query"] for q in QUESTIONS if q.get("intent") == "contradiction"])
    if st.button("Check consistency"):
        out = fv.ask(cq, use_llm=False)
        if out["conflicts"]:
            counts = pd.Series([c["category"] for c in out["conflicts"]]).value_counts()
            st.bar_chart(counts)
        show_answer(out)

# ============================================================================= F Self-check
with tab_f:
    banner("F", "self-verification: every statement is checked (entity, period, number, NLI, coverage) and the "
                "system answers, retrieves more, gives a partial answer or abstains; evaluated independently")
    ver = load_json("verifier_results.json")
    if ver:
        rows = []
        for name, r in ver.items():
            for split, m in r.items():
                rows.append({"verifier": name, "test set": split, "n": m.get("n"), "accuracy": m.get("accuracy"),
                             "precision (supported)": m.get("precision_supported"),
                             "recall (supported)": m.get("recall_supported"), "F1": m.get("f1"),
                             "unsupported detected": m.get("unsupported_detection_rate")})
        pre = load_json("verifier_pretrained/verifier_results.json")
        for name, r in (pre or {}).items():
            if "nli" in name or "full" in name:
                for split, m in r.items():
                    rows.append({"verifier": name + " (pretrained NLI)", "test set": split, "n": m.get("n"),
                                 "accuracy": m.get("accuracy"), "precision (supported)": m.get("precision_supported"),
                                 "recall (supported)": m.get("recall_supported"), "F1": m.get("f1"),
                                 "unsupported detected": m.get("unsupported_detection_rate")})
        table(pd.DataFrame(rows))
        st.caption("Test statements are built from held-out evidence (true statements and altered ones: wrong number, "
                   "wrong year, wrong company), separate from the answer evaluation.")
    else:
        missing("eval_verifier.py")
    summary = load_json("summary.json")
    if summary:
        ans = summary["answers"]
        st.markdown("**Effect on answers (ablation)**")
        table(pd.DataFrame([{"system": s, **{m: ans[s].get(m) for m in
                             ("accuracy", "false_abstention_rate", "wrong_non_abstained_rate", "latency_ms_p50")}}
                            for s in ("full_system", "ablation_no_verifier") if s in ans]))
    answers = load_csv("answers.csv")
    if answers is not None:
        st.markdown("**Decisions of the full system on the evaluation questions**")
        st.bar_chart(answers[answers.system == "full_system"]["decision"].value_counts())

# ============================================================================== G Resources
with tab_g:
    banner("G", "resource experiments on a CPU-only laptop: embedding model, index type, retrieval depth k, "
                "chunk size and LLM context")
    hw = load_json("experiments/hardware.json")
    if hw:
        st.caption("Hardware: " + ", ".join(f"{a}: {b}" for a, b in hw.items()))
    for title, name, exp in [("Embedding model", "embedding_models.csv", "embed"),
                             ("Index type (exact Flat vs approximate HNSW)", "index_type.csv", "index"),
                             ("Retrieval depth k", "retrieval_depth.csv", "k"),
                             ("Chunk size", "chunk_size.csv", "chunk"),
                             ("LLM model and context size", "llm_context.csv", "llm")]:
        st.subheader(title)
        df = load_csv(f"experiments/{name}")
        if df is not None:
            table(df)
        else:
            missing(f"run_experiments.py --exp {exp}")
    summary = load_json("summary.json")
    if summary:
        st.subheader("Latency per system (ms)")
        table(pd.DataFrame({s: {m: v[m] for m in ("latency_ms_mean", "latency_ms_p50", "latency_ms_p95")}
                            for s, v in summary["answers"].items()}).T)

# ============================================================================== Evaluation
with tab_eval:
    summary = load_json("summary.json")
    if summary:
        st.markdown(f"**{summary['n_queries']} verified evaluation questions**, baselines and ablations.")
        st.subheader("Answer quality")
        table(pd.DataFrame.from_dict(summary["answers"], orient="index"))
        st.subheader("Accuracy by question type")
        table(pd.DataFrame(summary["answers_by_intent"]))
    else:
        missing("run_eval.py")
    fails = load_csv("failures.csv")
    if fails is not None:
        st.subheader(f"Failure analysis: {len(fails)} wrong answers of the full system")
        table(fails[[c for c in ("id", "intent", "query", "answer", "reference", "decision", "failure_category", "notes")
                     if c in fails.columns]])
    answers = load_csv("answers.csv")
    if answers is not None:
        st.subheader("All answers")
        sys_pick = st.selectbox("System", sorted(answers.system.unique()),
                                index=sorted(answers.system.unique()).index("full_system")
                                if "full_system" in set(answers.system) else 0)
        table(answers[answers.system == sys_pick][["id", "intent", "query", "answer", "reference", "correct",
                                                   "decision", "latency_ms"]])
    if QUESTIONS:
        with st.expander(f"The evaluation questions ({len(QUESTIONS)})"):
            table(pd.DataFrame([{"id": q["id"], "type": q.get("intent"), "question": q["query"],
                                 "reference": reference_of(q), "verified": q.get("verified")} for q in QUESTIONS]))
