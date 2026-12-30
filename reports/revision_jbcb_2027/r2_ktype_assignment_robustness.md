# Reviewer request 3: robustness of the K-locus-stratified analysis to assignment errors

Hosts: 200. Re-assigned to the top-2 K-locus when the relative
bit-score margin falls below the threshold.

- margin < 20%: 6 hosts (3.0%) re-assigned
- margin < 30%: 29 hosts (14.5%) re-assigned
- margin < 50%: 140 hosts (70.0%) re-assigned

| split | threshold | hosts moved | KLs | Spearman rho | p | max |dROC| | KLs with |dROC|>0.10 | ROC range (orig -> perturbed) |
|---|---|---|---|---|---|---|---|---|
| phage_component | <20% | 6 | 14 | 1.000 | 0 | 0.000 | 0 | 0.00-1.00 -> 0.12-1.00 |
| phage_component | <30% | 29 | 13 | 1.000 | 0 | 0.000 | 0 | 0.00-1.00 -> 0.12-1.00 |
| phage_component | <50% | 140 | 9 | 0.899 | 0.000969 | 0.332 | 4 | 0.00-1.00 -> 0.00-0.83 |
| rbp_cluster | <20% | 6 | 34 | 1.000 | 0 | 0.000 | 0 | 0.04-1.00 -> 0.04-1.00 |
| rbp_cluster | <30% | 29 | 29 | 1.000 | 8.38e-209 | 0.000 | 0 | 0.04-1.00 -> 0.04-1.00 |
| rbp_cluster | <50% | 140 | 18 | 0.591 | 0.00975 | 0.582 | 9 | 0.04-1.00 -> 0.04-1.00 |