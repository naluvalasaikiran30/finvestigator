# FinVestigator: Intelligent Multi-Document Investigation System (Financial Intelligence)


FinVestigator investigates SEC filings from the five largest US banks (JPMorgan Chase, Bank of America, Citigroup,
Wells Fargo, Goldman Sachs). It connects evidence across 10-K filings (including Exhibit 13 annual reports), earnings
releases, XBRL financial data and PDF reports (annual report, Pillar 3 disclosures, financial highlights). It understands banking concepts
(net interest income, provision for credit losses, CET1, ROTCE, managed basis, average vs period-end balances, parent vs
bank subsidiary) and the regulatory network (Federal Reserve, OCC, FDIC, CFPB). It decomposes
multi-step questions, retrieves with an adaptive mix of lexical, semantic, graph and structured retrievers,
separates **supported facts / conflicting evidence / inferences / missing information / uncertainty**, and verifies
every claim before answering (or abstains).

## Results at a glance

Measured on a CPU-only laptop (Intel Core i5-12450H, 16 GB RAM) with 61 manually verified evaluation questions.

| System | Answer accuracy | Multi-step accuracy | Confident wrong answers | Median time |
|---|---|---|---|---|
| BM25 RAG baseline | 0.46 | 0.11 | 25% | 20 ms |
| Dense RAG baseline | 0.33 | 0.11 | 47% | 19 ms |
| **FinVestigator (full system)** | **0.84** | **1.00** | **16%** | **148 ms** |

- Corpus: 114 documents, 18,657 chunks, 9,427 structured claims, 10,451 XBRL facts.
- Retrieval: the adaptive router finds a relevant document for 93% of questions (BM25 alone: 60%).
- Fine-tuned transformers beat their baselines: intent accuracy 0.97 (TF-IDF 0.95); NLI macro-F1 0.70 (pretrained 0.21).
- Ablation: removing decomposition drops accuracy from 0.84 to 0.57.
- Full results: `results/`; discussion, ablation and failure analysis: the technical report in `report/`.

## Quick start: run the dashboard

```powershell
.venv\Scripts\activate
python tests/test_smoke.py              # offline check, should end with ALL SMOKE TESTS PASSED
streamlit run app/streamlit_app.py
```
The dashboard needs the processed corpus and the fine-tuned models. On a fresh clone, build them first with the run order below.

## Requirement → implementation map

| Exam requirement | Where |
|---|---|
| **A** ≥3 formats (HTML, PDF, JSON/XBRL, TXT) | `finvest/ingest/parsers.py` |
| A document classification | `finvest/processing/classify.py` (TF-IDF+LR, weak labels, leave-one-company-out eval) |
| A exact + near-duplicate detection | `finvest/processing/dedup.py` (SHA-256 + MinHash/LSH from scratch) |
| A NER + relation extraction | `finvest/processing/extract.py` (spaCy + banking gazetteer; 8 typed relations REGULATED_BY, SUBSIDIARY_OF, ACQUIRED, DIVESTED, PARTNERS_WITH, COMPETES_WITH, CUSTOMER_OF, EXECUTIVE_OF, each with its evidence sentence) |
| A metadata, incremental addition | `finvest/store.py` (SQLite), `FinVestigator.add_document` (no rebuild) |
| **B** lexical / semantic / graph / structured retrieval | `finvest/retrieval/{bm25,dense,graph}.py`, `router.py` |
| B from-scratch algorithm + maths | `finvest/retrieval/bm25.py` (BM25), also MinHash |
| B automatic selection/combination | `finvest/retrieval/router.py` (intent → weights → weighted RRF, metadata filters) |
| **C** ≥3 transformer tasks | intent classification (fine-tuned DistilBERT), NLI/contradiction (DeBERTa cross-encoder, optional LoRA fine-tune), semantic similarity (bi-encoder), NER |
| C baseline comparison | `scripts/train_intent.py` (rules, TF-IDF), `scripts/train_nli.py` (lexical, pretrained) |
| **D** multi-step retrieval | `finvest/reasoning/decompose.py`, `answer.py`; evidence-dependency test in `run_eval.py` |
| **E** contradiction intelligence | `finvest/reasoning/claims.py`, `contradiction.py` (GAAP vs managed basis, average vs period-end, parent vs bank subsidiary, segment vs firm, restatements) |
| **F** self-evaluating generation | `finvest/reasoning/verifier.py`; independent eval `scripts/eval_verifier.py` |
| **G** resource experiments | `scripts/run_experiments.py` (embedding model, Flat vs HNSW, k, chunk size, LLM size × context) |
| Evaluation (≥50 queries, ablation, failures) | `scripts/make_eval_set.py`, `review_eval.py`, `run_eval.py` |
| Interface | `app/streamlit_app.py` |

## Setup (Windows, CPU-only laptop; Python 3.12)

The defaults target a CPU-only laptop (developed on Intel UHD graphics, no CUDA): MiniLM embeddings, 200-word chunks,
DistilBERT fine-tuning, DeBERTa-v3-small NLI, and 0.5B/1.5B local LLMs.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch                      # CPU build
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
With an NVIDIA GPU, install `torch` from `https://download.pytorch.org/whl/cu121` instead; `retrieval.device: auto` picks it up.
Optional LLM narrative: install [Ollama](https://ollama.com), then `ollama pull qwen2.5:1.5b-instruct` and `ollama pull qwen2.5:0.5b-instruct`.

**Before downloading, edit `config.yaml` → `data.user_agent` to contain your name and real e-mail.** The SEC requires this.

## Run order (rough timings on a CPU-only laptop)

| # | Command | Time |
|---|---|---|
| 0 | `python tests/test_smoke.py` (offline sanity check) | 10 s |
| 1 | `python scripts/download.py` | 5–10 min |
| 2 | (recommended) put 3–5 PDFs (e.g. a bank's annual report, Pillar 3 or climate report) into `data/pdf_manual/` + `metadata.csv` (see `scripts/ingest.py`), so the third format is real | 15 min |
| 3 | `python scripts/ingest.py` (bank 10-Ks are 300+ pages; set `models.use_spacy: false` if this is too slow) | 30–60 min |
| 3b | `python scripts/add_xbrl_years.py --from 2015` (adds XBRL fact sheets for FY2015–2020 incrementally, no rebuild) | 5 min |
| 3c | `python scripts/coverage.py` (prints which years and periods the corpus covers) | 5 s |
| 4 | `python scripts/make_eval_set.py` then **`python scripts/review_eval.py`** (you verify every reference answer) | 1–2 h (manual) |
| 5 | `python scripts/train_intent.py` | 10–15 min |
| 6 | `python scripts/train_nli.py` (add `--lora` for the PEFT variant; or train in Google Colab) | 20–40 min |
| 7 | `python scripts/eval_verifier.py` | 2 min |
| 8 | `python scripts/run_eval.py` | 5–15 min |
| 9 | `python scripts/run_experiments.py --exp embed index k` (then `--exp llm`, and `--exp chunk` if time allows) | 45–120 min |
| 10 | `streamlit run app/streamlit_app.py` (tabs: Ask · A Documents · B Retrieval · C Transformers · D Multi-step · E Contradictions · F Self-check · G Resources · Evaluation) | – |

All results land in `results/` (JSON, CSV, Markdown and PNG plots), ready to paste into the report.
Override any setting from the command line, e.g. `python scripts/run_eval.py --set retrieval.k=5`.
Exact package versions used for the reported results: `requirements-lock.txt` (created with `pip freeze`).

## Architecture

Documents are processed **once** by the ingest pipeline; every question then runs the answer pipeline over the stored claims.
The design principle is *structure first, generation last*: figures become structured claims, are compared and verified by rules and models, and the optional LLM may only rephrase verified facts.

```mermaid
flowchart TB
    SRC["<b>Sources</b><br/>SEC EDGAR 10-K and 8-K (HTML) · bank reports (PDF, uploads) · XBRL company facts (JSON)"]

    subgraph ING["Ingest pipeline: runs once per document (requirement A)"]
        direction LR
        I1["<b>1 Parse</b><br/>HTML, PDF, XBRL<br/>tables kept as rows"] --> I2["<b>2 Deduplicate</b><br/>SHA-256: exact<br/>MinHash + LSH*: near"] --> I3["<b>3 Classify</b><br/>TF-IDF + logistic<br/>regression"] --> I4["<b>4 Chunk</b><br/>by 10-K section<br/>200 words, 40 overlap"] --> I5["<b>5 Entities</b><br/>spaCy +<br/>gazetteer"] --> I6["<b>6 Relations</b><br/>8 typed rules"] --> I7["<b>7 Claims</b><br/>bank, metric, value,<br/>period, scope, basis"]
    end

    subgraph STORE["Store and indexes: appended, never rebuilt"]
        direction LR
        D1[("SQLite<br/>documents, chunks, entities,<br/>claims, XBRL facts")]
        D2[("BM25 index*")]
        D3[("FAISS HNSW<br/>MiniLM vectors")]
        D4[("Entity graph<br/>networkx")]
        D1 ~~~ D2 ~~~ D3 ~~~ D4
    end

    Q(["User question"])

    subgraph ANS1["Answer pipeline, part 1: understand and retrieve (requirements B, C, D)"]
        direction LR
        A1["<b>1 Understand</b><br/>rules: banks, metric,<br/>years, future words"] --> A2["<b>2 Intent</b><br/>DistilBERT, fine-tuned<br/>6 intents"] --> A3["<b>3 Plan</b><br/>5 decomposition plans<br/>one sub-question per part"] --> A4["<b>4 Retrieve</b><br/>BM25* · dense · graph · structured<br/>router weights + weighted RRF"]
    end

    subgraph ANS2["Answer pipeline, part 2: reason and verify (requirements D, E, F)"]
        direction LR
        B1["<b>5 Extract and combine</b><br/>claims per sub-question<br/>XBRL value preferred"] --> B2["<b>6 Compare sources</b><br/>8 rules: period, scope, basis,<br/>rounding, scale, revision, conflict"] --> B3["<b>7 Verify</b><br/>numeric, period, XBRL<br/>DeBERTa NLI, fine-tuned"] --> B4["<b>8 Decide</b><br/>ANSWER · PARTIAL · ABSTAIN<br/>missing evidence: retry with<br/>a wider search first"]
    end

    subgraph OUT["Output"]
        direction LR
        L["Optional LLM narrative<br/>Qwen 2.5 0.5B / 1.5B via Ollama<br/>off by default, rephrases only"] -.-> DASH["<b>Streamlit dashboard</b><br/>answer, reasoning, evidence,<br/>sources, self-check"]
    end

    SRC --> ING
    ING --> STORE
    Q --> ANS1
    STORE --> ANS1
    ANS1 --> ANS2
    ANS2 --> OUT

    classDef key stroke-width:3px
    class B3,I7 key
```

\* written from scratch. Models: DistilBERT (intent, fine-tuned), DeBERTa-v3-small NLI (verification, fine-tuned), all-MiniLM-L6-v2 (embeddings), spaCy en_core_web_sm (entities), Qwen 2.5 (optional narrative). Everything runs on a CPU-only laptop.

| Stage | What it does | Model or algorithm | Requirement |
|---|---|---|---|
| Parse, deduplicate, classify, chunk | turns raw filings into clean, typed chunks | SHA-256, MinHash + LSH*, TF-IDF + LR | A |
| Entities, relations, claims | finds names and links; turns every figure into a comparable claim | spaCy + gazetteer, 8 rules | A |
| Understand, intent, plan | reads banks/metric/years, predicts the question type, splits it into sub-questions | rules, DistilBERT | C, D |
| Retrieve | four retrievers, weighted by intent, merged by rank | BM25*, MiniLM + FAISS HNSW, graph, structured, RRF | B |
| Extract, combine, compare | picks the claims, computes differences, explains why sources differ | rules | D, E |
| Verify, decide | checks every statement; answers, answers partly, or abstains | numeric/XBRL checks, DeBERTa NLI | F |

## Folder structure
```
finvest/            library code (ingest, processing, retrieval, models, reasoning, evaluation)
scripts/            command-line steps (download → ingest → train → evaluate → experiments)
app/                Streamlit interface
eval/               evaluation set: queries.jsonl = 61 test questions with verified reference answers
results/            evaluation results: metrics, ablation, retrieval, verifier and resource experiments, failures.csv
report/             technical report (PDF), AI usage declaration, dataset datasheet
data/               README with access instructions (the downloaded filings themselves are not in git)
tests/              offline smoke tests
config.yaml         every tunable parameter (seed, chunking, retrieval, models, reasoning, LLM)
```
All code is in Python scripts and modules; the project uses no notebooks.

## What is not in the repository
- **Raw and processed data** (`data/raw/`, `data/processed/`): several hundred MB. Re-create them with steps 1–3b above; see `data/README.md`.
- **The three manually added PDFs** (`data/pdf_manual/`): published by the banks; their links are in `report/DATASHEET.md`.
- **Fine-tuned models** (`models_out/`): larger than GitHub's 100 MB file limit. Re-train with steps 5 and 6 (about 2.5 min and 20–40 min on a CPU).
- **`config.yaml` e-mail**: replaced by a placeholder; put your own e-mail in `data.user_agent` before step 1.

## Reproducibility
- `seed: 42` in `config.yaml`; all scripts call `set_seed`.
- Data: re-download with `scripts/download.py` (public SEC data; see `report/DATASHEET.md`).
- Model versions are pinned by name in `config.yaml`. Fine-tuned weights are written to `models_out/`.
