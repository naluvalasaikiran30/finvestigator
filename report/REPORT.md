# FinVestigator: Technical Report
*NLP Examination WS2026. [Naluvala Sai Kiran, 100008550]*


## 1. Introduction and domain choice

Investigators must reconcile figures and statements spread across many filings, and the same number often appears with different values. I chose the five largest US banks (JPMorgan Chase, Bank of America, Citigroup, Wells Fargo and Goldman Sachs) for four reasons:

Their SEC filings are public and legally usable.
The filings come in several formats: HTML, PDF and XBRL.
The banks form a regulatory network (Federal Reserve, OCC, FDIC) that suits relation extraction.
Differences between figures arise naturally: restatements, GAAP vs managed basis, segment vs firm. XBRL provides exact values to verify answers against.

## 2. Dataset

The corpus has 114 documents and 18,657 chunks:

10 10-K reports plus 2 Wells Fargo annual-report exhibits
40 8-K earnings releases (Citigroup Q2 2024 is missing)
59 XBRL fact sheets
3 manually uploaded PDFs

Filing text covers fiscal 2023–2024; XBRL figures go from fiscal 2015 to Q3 2026. Provenance, preprocessing and limitations are described in DATASHEET.md. [fill: the per-company × form table from coverage.py]

## 3. Architecture

Documents pass an ingest pipeline once and are stored as chunks, entities, relations, claims and XBRL facts. Every question then passes an answer pipeline: understand, intent, plan, retrieve, extract and combine, compare sources, verify, decide.

The design principle is structure first, generation last. Numbers become normalised claims and are computed by code. An optional LLM only rephrases verified facts, so every statement stays traceable.

## 4. Document processing (A)
Parsing: HTML, PDF and XBRL parsers. Tables are flattened to cell | cell rows so each number stays next to its label.
Chunking: chunks follow the 10-K sections, 200 words each with a 40-word overlap. The chunk-size experiment (§9) gave the same accuracy as 120 words with fewer chunks.
Classification: labels are taken from the EDGAR form types (weak labels), so no manual labelling was needed. Leave-one-company-out macro-F1 is 0.85 (BAC 0.87, C 0.73, GS 0.91, JPM 0.90, WFC 0.84).
Deduplication: SHA-256 catches exact copies. MinHash with LSH (128 hashes, b = 32 bands, r = 4 rows) catches near copies; its LSH threshold is ≈ (1/32)^(1/4) = 0.42. [fill: number of near-duplicates found, from corpus_report.json]
NER and relations: spaCy plus a gazetteer finds entities; 8 rule-based relation types, each stored with its evidence sentence, produced 1,281 relations.
Incremental indexing: documents are appended to the indexes without a rebuild. Adding the 306-page Bank of America PDF took 333 s, against 857 s for a full ingest.

## 5. Retrieval (B)
BM25: written from scratch (k1 = 1.5, b = 0.75). Its statistics are updated incrementally when documents are added.
Dense retrieval: a MiniLM bi-encoder with cosine similarity, in a FAISS HNSW index.
Graph and structured retrievers: the graph retriever follows entity relations; the structured retriever looks up claims and XBRL facts directly.
Adaptive router: DistilBERT's intent probabilities set a weight for each retriever, and weighted Reciprocal Rank Fusion (k = 60) merges the rankings. Rank fusion is used because BM25 scores and cosine similarities are on different scales.
Strategy	Hit@10	Recall@10	MRR	nDCG
Adaptive	0.93	0.65	0.39	0.52
Hybrid	0.61	0.43	0.31	0.39
BM25	0.60	0.42	0.27	0.35
Structured	0.70	0.37	0.21	0.34
Dense	0.47	0.35	0.27	0.31
Graph	0.16	0.15	0.12	0.12

[fill: the per-intent results from summary.md]

## 6. Transformer components (C)
Task	Model	Baselines	Result
Intent classification	DistilBERT, fine-tuned (67M parameters, 147 s on CPU)	keyword rules 0.93, TF-IDF + LR 0.95	accuracy 0.97 on the 61 independent questions
NLI (verification)	DeBERTa-v3-small cross-encoder, fine-tuned	lexical 0.31, pretrained 0.21	macro-F1 0.70
Semantic similarity	MiniLM-L6 bi-encoder	bge-small (same recall, 0.58), BM25	Recall@10 0.35 alone; strong in fusion

A cross-encoder reads the evidence and the statement together, which verification needs. A bi-encoder encodes each chunk once, which retrieval needs. Honest note: TF-IDF almost matches DistilBERT (one question difference); DistilBERT's advantage is robustness to new phrasings.

## 7. Multi-step reasoning (D) and contradictions (E)
Decomposition: 5 plans: single look-up, comparison, change over time, shared relation, consistency check. Worked example: "Did BAC or WFC earn more net interest income in 2024?" becomes one sub-question per bank, followed by a comparison.
Evidence dependency: removing one sub-question's evidence changed the answer or caused abstention in 38 of 38 cases (100%).
Claim normalisation: every claim records entity, metric, period, scope and basis. A decision table checks ENTITY, PERIOD, SCOPE, BASIS, rounding and SCALE before REVISION or CONTRADICTION. Real example: Bank of America's 2023 net income is $26.52B in the 2024 and 2025 filings and $26.30B in the 2026 filing, which is classified as a REVISION.

## 8. Verification (F)

Checks: entity, period, numeric match (rounding- and scale-aware), XBRL agreement, NLI entailment and coverage. The decision is answer, re-retrieve, partial or abstain.

Independent evaluation on 600 statements, half of them corrupted:

Verifier	Accuracy	F1	Recall	Corruptions detected
Numeric only	0.97	0.97	0.97	0.98
Full + fine-tuned NLI	0.85	0.82	0.71	0.99
Lexical	0.76	0.69	0.53	0.98
NLI only, fine-tuned	0.76	0.70	0.57	0.95

In the system: without the verifier, the share of confidently wrong answers stays the same (0.16). Accuracy, however, drops from 0.84 to 0.82, and false abstention rises from 0 to 0.02.

## 9. Resource-constrained optimisation (G)

Hardware: Intel Core i5-12450H, 16 GB RAM, Intel UHD graphics, no CUDA.

Experiment	Trade-off measured	Chosen
Embedding model	MiniLM = bge-small on recall (0.58); bge-small took 53 min to encode	MiniLM-L6
Flat vs HNSW	HNSW returns 99.8% of exact results; 8.4 vs 15.2 ms	HNSW, efSearch 64
Depth k	accuracy 0.57 / 0.82 / 0.84 / 0.82 at k = 3 / 5 / 10 / 20	k = 10
Chunk size	accuracy 0.85 / 0.85 / 0.84 at 120 / 200 / 400 words; 27,026 / 16,681 / 7,442 chunks	200 words
Generator × context	0.5B: 13/18 correct, 1.5B: 17/18; 12–55 s per answer	LLM off (1.5B, 4 chunks if used)

Final configuration: MiniLM-L6, HNSW, k = 10, 200-word chunks, LLM off. The whole system runs on a normal CPU laptop, with a median answer time of 0.15 s.



## 10. Evaluation

**Query set.** The set has 61 questions: exact 22, temporal 9, comparative 9, relational 8, semantic 10 and contradiction 3. Four of them are unanswerable, and 19 need several steps. I generated candidate questions with `make_eval_set.py` and checked every reference answer myself with `review_eval.py` against the source filings and XBRL facts. The set was not used for training: the intent model learned from separate template questions. No parameters were tuned on it either.

**Main results** (from `summary.md`)

| System | Accuracy | Multi-hop | Unanswerable caught | False abstention | Wrong, not abstained | Citation precision | Latency p50 |
|---|---|---|---|---|---|---|---|
| BM25 RAG | 0.46 | 0.11 | 0.75 | 0.32 | 0.25 | 0.48 | 20 ms |
| Dense RAG | 0.33 | | | 0.23 | 0.47 | 0.20 | 19 ms |
| **Full system** | **0.84** | **1.00** | **0.75** | **0** | **0.16** | **0.77** | **148 ms** |
| without router | 0.80 | 0.90 | | 0.02 | 0.18 | 0.71 | 209 ms |
| without decomposition | 0.57 | 0.16 | | | 0.42 | 0.75 | 103 ms |
| without verifier | 0.82 | | | 0.02 | 0.16 | 0.76 | 85 ms |

The full system's p95 latency is 967 ms. Fill the empty cells and the other systems' p95 values from `summary.md`.

**Ablation.** Decomposition contributes most: without it, accuracy drops by 26 points and multi-hop accuracy falls from 1.00 to 0.16. The router adds 3 points and the verifier 2. With 61 questions, one question is worth 1.6 points, so these two gains are indications, not proof. One failure (M18) was an error in the reference answer, which gives a corrected accuracy of 0.85.


## 11. Failure analysis
Categorise every failure in `results/failures.csv` (retrieval miss, claim-extraction error, period mismatch, relation-extraction miss,
over-abstention, unanswerable not detected, ...). 
**Failure Analysis :** Descriptive questions are the weak spot (5 Failures).
Wrong scope, period or evidence (3 failures).
Abstention and the gold set (2 cases).

## 12. Limitations and recommendations
**Limitations**

Data: only five US banks, US GAAP and English. Filing text covers only fiscal 2023–2024. Citigroup's Q2 2024 release is missing, and PDF extraction weakened near-duplicate detection.
Rule-based relations: precise but narrow. The 8 rules found 1,281 relations and miss relations phrased differently.
Synthetic training data: the intent model learned from template questions, and the NLI model from silver pairs that were not labelled by hand. NLI reached F1 0.70, against 0.97 for the numeric check.
Reference set: 61 questions, so one question changes accuracy by 1.6 points. I checked the answers alone, and one (M18) was wrong.

**Recommendations:** An answerability and key-concept check for descriptive questions; a separate development set; hand-labelled NLI and relation data; a larger evaluation set checked by a second person; more years and European banks.

## References
SEC EDGAR; Robertson & Zaragoza (2009) BM25; Broder (1997) MinHash; Malkov & Yashunin (2018) HNSW;
Cormack et al. (2009) RRF; Sanh et al. (2019) DistilBERT; He et al. (2021) DeBERTa; Reimers & Gurevych (2019) Sentence-BERT;
Hu et al. (2021) LoRA; Williams et al. (2018) MultiNLI.
