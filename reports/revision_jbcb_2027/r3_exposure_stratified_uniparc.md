# Performance split by potential ESM-2 pretraining exposure

At most 19 of 274 receptor-binding proteins could have been in the corpus, carried by 10 of 105 phages.

| method | split | ROC-AUC (possibly exposed) | ROC-AUC (not exposed) | pairs (exp/unexp) |
|---|---|---|---|---|
| esm650-xgb | random_pair | 0.909 | 0.871 | 615/6890 |
| esm650-xgb | phage_random | 0.778 | 0.702 | 924/6620 |
| esm650-xgb | klocus_group | 0.792 | 0.555 | 617/6427 |
| esm650-xgb | phage_component | 0.598 | 0.606 | 62/2242 |
| esm650-xgb | rbp_cluster | 0.359 | 0.661 | 372/6006 |
| simple-xgb | random_pair | 0.890 | 0.862 | 615/6890 |
| simple-xgb | phage_random | 0.790 | 0.639 | 924/6620 |
| simple-xgb | klocus_group | 0.812 | 0.563 | 617/6427 |
| simple-xgb | phage_component | 0.453 | 0.430 | 62/2242 |
| simple-xgb | rbp_cluster | 0.425 | 0.590 | 372/6006 |