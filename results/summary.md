# Evaluation summary
Queries: 61

## Retrieval (k=10)
| strategy   |   hit |   mrr |   ndcg |   evidence_recall |   all_evidence |   latency_ms |
|:-----------|------:|------:|-------:|------------------:|---------------:|-------------:|
| adaptive   | 0.93  | 0.388 |  0.521 |             0.645 |          0.421 |       65.447 |
| bm25       | 0.596 | 0.272 |  0.349 |             0.421 |          0.281 |       12.079 |
| dense      | 0.474 | 0.27  |  0.31  |             0.346 |          0.263 |       15.092 |
| graph      | 0.158 | 0.116 |  0.124 |             0.149 |          0.14  |        1.193 |
| hybrid     | 0.614 | 0.314 |  0.389 |             0.43  |          0.316 |       27.517 |
| structured | 0.702 | 0.208 |  0.335 |             0.373 |          0.088 |       15.322 |

## Evidence recall by intent
| intent        |   adaptive |   bm25 |   dense |   graph |   hybrid |   structured |
|:--------------|-----------:|-------:|--------:|--------:|---------:|-------------:|
| comparative   |      0.389 |  0.333 |   0.111 |   0     |    0.222 |        0.361 |
| contradiction |      0.667 |  0.333 |   0.667 |   0     |    0.667 |        0.667 |
| exact_lookup  |      0.625 |  0.35  |   0.125 |   0     |    0.2   |        0.575 |
| relational    |      1     |  0.625 |   0.875 |   0.688 |    1     |        0     |
| semantic      |      0.875 |  1     |   0.75  |   0.375 |    1     |        0     |
| temporal      |      0.417 |  0     |   0.139 |   0     |    0.056 |        0.5   |

## Answer quality
|                            |   accuracy |   accuracy_answerable |   multi_hop_accuracy |   abstention_on_unanswerable |   false_abstention_rate |   wrong_non_abstained_rate |   citation_precision |   latency_ms_mean |   latency_ms_p50 |   latency_ms_p95 |
|:---------------------------|-----------:|----------------------:|---------------------:|-----------------------------:|------------------------:|---------------------------:|---------------------:|------------------:|-----------------:|-----------------:|
| baseline_bm25_rag          |      0.459 |                 0.439 |                0.105 |                         0.75 |                   0.316 |                      0.246 |                0.482 |              52   |             19.8 |            375.4 |
| baseline_dense_rag         |      0.328 |                 0.298 |                0.105 |                         0.75 |                   0.228 |                      0.474 |                0.198 |              42.8 |             18.6 |            287.3 |
| full_system                |      0.836 |                 0.842 |                1     |                         0.75 |                   0     |                      0.158 |                0.768 |             309.7 |            147.7 |            966.9 |
| ablation_no_router(hybrid) |      0.803 |                 0.807 |                0.895 |                         0.75 |                   0.018 |                      0.175 |                0.711 |             330.2 |            209.4 |            960.7 |
| ablation_no_decomposition  |      0.574 |                 0.561 |                0.158 |                         0.75 |                   0.018 |                      0.421 |                0.751 |             278.1 |            103.1 |            963.4 |
| ablation_no_verifier       |      0.82  |                 0.825 |                1     |                         0.75 |                   0.018 |                      0.158 |                0.764 |             135.7 |             84.7 |            398.7 |

## Accuracy by intent
| intent        |   ablation_no_decomposition |   ablation_no_router(hybrid) |   ablation_no_verifier |   baseline_bm25_rag |   baseline_dense_rag |   full_system |
|:--------------|----------------------------:|-----------------------------:|-----------------------:|--------------------:|---------------------:|--------------:|
| comparative   |                       0.222 |                        1     |                  1     |               0.111 |                0.111 |         1     |
| contradiction |                       0.333 |                        0.333 |                  0.333 |               0.333 |                0.333 |         0.333 |
| exact_lookup  |                       0.909 |                        0.909 |                  0.864 |               0.591 |                0.227 |         0.909 |
| relational    |                       1     |                        1     |                  1     |               1     |                1     |         1     |
| semantic      |                       0.4   |                        0.4   |                  0.4   |               0.5   |                0.5   |         0.4   |
| temporal      |                       0     |                        0.778 |                  1     |               0     |                0     |         1     |

## Evidence dependency
{"pairs_tested": 38, "answer_changed_or_abstained_rate": 1.0}