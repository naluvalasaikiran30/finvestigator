# FinVestigator: Technical Report
*NLP Examination WS2026. [Your name, matriculation number]*

> Template: replace every `[...]` with your own measured results and wording. Numbers come from `results/`.
> Write the analysis in your own words; the examiner will ask you to explain every choice.

## 1. Introduction and domain choice (½ page)
- Problem: investigators must reconcile figures and statements across many heterogeneous filings.
- Why financial intelligence and US banks: legally usable public data; several formats; a regulatory network
  (Federal Reserve, OCC, FDIC) that suits relation extraction; contradictions arise naturally (restatements, GAAP vs managed basis,
  average vs period-end balances, parent vs bank subsidiary, segment vs firm); XBRL makes it possible to verify ground truth.

## 2. Dataset (see DATASHEET.md)
Provenance, scope table (documents/chunks per company × form × source type), preprocessing, limitations.

## 3. Architecture
Insert the diagram from the README and describe the data flow from ingestion to the verified structured answer.
Design principle: **structure first, generation last.** Numbers are extracted into normalised claims and computed
deterministically, and an LLM only paraphrases verified facts (optional). This keeps every claim traceable.

## 4. Document processing (A)
- Parsers per format; why tables are flattened and inline-XBRL removed.
- Chunking: section-aware, [300] words. Justify with the chunk-size experiment (§9).
- Classification: weak labels from EDGAR form types; leave-one-company-out macro-F1 = [x] (`corpus_report.json`).
- Deduplication: SHA-256 for exact duplicates, MinHash + LSH for near-duplicates (estimator, S-curve, threshold ≈ (1/b)^(1/r) = [0.42]); [n] near-duplicates found, examples.
- NER + relations: hybrid gazetteer + statistical NER; rule-based relations with evidence sentences; precision on [30] hand-checked edges = [x].
- Incremental indexing: adding one document costs [x s] vs. a full rebuild of [y s].

## 5. Retrieval (B)
- BM25 **from scratch**: formula, role of k1/b/IDF, incremental statistics.
- Dense retrieval: bi-encoder, cosine similarity, FAISS Flat vs HNSW.
- Graph retrieval and structured (XBRL) retrieval.
- Adaptive router: intent distribution → weight vector → weighted Reciprocal Rank Fusion, plus metadata filters (company, year)
  with an unfiltered fallback. Why rank fusion instead of score fusion (incomparable score scales).
- Results table: Recall@10 / MRR / nDCG per strategy and per intent (`results/summary.md`). Discuss where each retriever wins.

## 6. Transformer components (C)
| Task | Model | Baseline(s) | Result |
|---|---|---|---|
| Intent classification | DistilBERT fine-tuned | keyword rules, TF-IDF+LR | [acc/F1 on independent eval queries] |
| NLI / contradiction | DeBERTa-v3-small cross-encoder (+ fine-tune/LoRA) | lexical overlap, pretrained | [F1] |
| Semantic similarity | MiniLM / bge-small bi-encoder | BM25 | [Recall@10] |
| NER | spaCy + gazetteer | gazetteer only | [optional] |

Architecture justification: why a cross-encoder for verification but a bi-encoder for retrieval; why DistilBERT;
parameter counts and training time on your GPU. **Be honest:** if TF-IDF almost matches DistilBERT on template data,
say so and use the independent queries to show where context matters.

## 7. Multi-step reasoning (D) and contradiction intelligence (E)
- Decomposition plans (compare, change, shared relation, consistency), with one worked example and its trace.
- Evidence-dependency test: removing any one sub-question's evidence changes the answer or causes abstention in
  [x]% of [n] cases (`summary.json → evidence_dependency`).
- Claim normalisation (entity, metric, period, scope, basis) and the decision table that separates genuine
  CONTRADICTION/REVISION from PERIOD/SCOPE/BASIS/SCALE/ENTITY differences. Give real examples from your corpus
  (for example JPMorgan's managed-basis vs reported revenue, average vs period-end deposits, JPMorgan Chase Bank, N.A. vs the
  holding company, or a prior-year figure revised in a later 10-K).

## 8. Verification (F)
- Checks: entity, period, numeric match (scale-aware), NLI entailment, coverage, then the decision (answer / re-retrieve / partial / abstain).
- Independent evaluation (`verifier_results.json`): precision/recall for "supported"; detection rate per corruption type; compare
  numeric-only vs NLI-only vs lexical baseline vs full verifier. Discuss which errors remain (for example a correct number cited from the wrong year).
- In-system effect: ablation without the verifier → wrong-but-confident answers rise from [x] to [y].

## 9. Resource-constrained optimisation (G)
For each experiment, include a table and plot from `results/experiments/` and a single sentence stating the trade-off:
embedding model (quality vs encode time/memory), Flat vs HNSW (recall vs latency at this corpus size),
retrieval depth k, chunk size, generator size × context length (latency, unsupported-sentence rate).
**Final configuration** and why it was chosen, citing the measured numbers. Hardware: CPU-only laptop ([CPU model], [RAM], Intel UHD graphics, no CUDA). Argue that the whole system runs on commodity hardware.

## 10. Evaluation
- Query set: [n ≥ 50] queries; intents distribution; verification procedure (who verified, against which documents);
  the set was kept separate from training and tuning.
- Main table (`summary.md`): accuracy, multi-hop accuracy, abstention on unanswerable, false abstention,
  wrong-non-abstained rate, citation precision, latency p50/p95 for baselines, full system and ablations.
- Ablation discussion: contribution of the router, decomposition and verifier.

## 11. Failure analysis
Categorise every failure in `results/failures.csv` (retrieval miss, claim-extraction error, period mismatch, relation-extraction miss,
over-abstention, unanswerable not detected, ...). Give 3–5 detailed cases. **Explain unexpected results**, for example
why the hybrid strategy can match adaptive on some intents, or why semantic "unanswerable" questions are rarely detected.

## 12. Limitations and recommendations
Limitations of the data, of the rule-based relations, of synthetic training data, and of the reference set size. Recommended next steps.

## References
SEC EDGAR; Robertson & Zaragoza (2009) BM25; Broder (1997) MinHash; Malkov & Yashunin (2018) HNSW;
Cormack et al. (2009) RRF; Sanh et al. (2019) DistilBERT; He et al. (2021) DeBERTa; Reimers & Gurevych (2019) Sentence-BERT;
Hu et al. (2021) LoRA; Williams et al. (2018) MultiNLI. [Check each reference before citing it.]
