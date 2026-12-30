# Performance stratified by sequence identity to the ESM-2 pretraining corpus

Target: UniRef50 2021_04 (ESM-2 esm2_t33_650M_UR50D pretraining release). Identity is the best MMseqs2 identity over hits covering at least 50% of the query; a protein with no such hit counts as 0%.

## random_pair (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | n/a | 0.840 (n=1042) | 0.887 (n=6165) |
| esm650_logreg | yes | - | n/a | n/a | 0.649 (n=1042) | 0.777 (n=6165) |
| simple_xgb | no | - | n/a | n/a | 0.849 (n=1042) | 0.872 (n=6165) |
| simple_logreg | no | - | n/a | n/a | 0.656 (n=1042) | 0.779 (n=6165) |
| homology_1nn | no | n/a | n/a | n/a | n/a | n/a |
| kmer_markov | no | n/a | n/a | n/a | n/a | n/a |

## phage_random (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | 0.745 (n=138) | 0.660 (n=738) | 0.736 (n=6530) |
| esm650_logreg | yes | - | n/a | 0.657 (n=138) | 0.547 (n=738) | 0.737 (n=6530) |
| simple_xgb | no | - | n/a | 0.978 (n=138) | 0.592 (n=738) | 0.702 (n=6530) |
| simple_logreg | no | - | n/a | 0.650 (n=138) | 0.542 (n=738) | 0.621 (n=6530) |
| homology_1nn | no | n/a | n/a | n/a | n/a | n/a |
| kmer_markov | no | n/a | n/a | n/a | n/a | n/a |

## klocus_group (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | n/a | 0.473 (n=973) | 0.644 (n=5804) |
| esm650_logreg | yes | - | n/a | n/a | 0.354 (n=973) | 0.492 (n=5804) |
| simple_xgb | no | - | n/a | n/a | 0.491 (n=973) | 0.650 (n=5804) |
| simple_logreg | no | - | n/a | n/a | 0.502 (n=973) | 0.551 (n=5804) |
| homology_1nn | no | n/a | n/a | n/a | n/a | n/a |
| kmer_markov | no | n/a | n/a | n/a | n/a | n/a |

## phage_component (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | 0.791 (n=414) | 0.575 (n=676) | 0.664 (n=1076) |
| esm650_logreg | yes | - | n/a | 0.614 (n=414) | 0.574 (n=676) | 0.576 (n=1076) |
| simple_xgb | no | - | n/a | 0.685 (n=414) | 0.417 (n=676) | 0.522 (n=1076) |
| simple_logreg | no | - | n/a | 0.619 (n=414) | 0.570 (n=676) | 0.559 (n=1076) |
| homology_1nn | no | - | n/a | 0.485 (n=414) | 0.518 (n=676) | 0.517 (n=1076) |
| kmer_markov | no | - | n/a | 0.291 (n=414) | 0.409 (n=676) | 0.368 (n=1076) |

## rbp_cluster (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | - | 0.802 (n=552) | 0.722 (n=1386) | 0.588 (n=4440) |
| esm650_logreg | yes | - | - | 0.522 (n=552) | 0.557 (n=1386) | 0.653 (n=4440) |
| simple_xgb | no | - | - | 0.940 (n=552) | 0.528 (n=1386) | 0.584 (n=4440) |
| simple_logreg | no | - | - | 0.789 (n=552) | 0.565 (n=1386) | 0.529 (n=4440) |
| homology_1nn | no | - | - | 0.495 (n=552) | 0.521 (n=1386) | 0.548 (n=4440) |
| kmer_markov | no | - | - | 0.014 (n=552) | 0.475 (n=1386) | 0.430 (n=4440) |

## Identity as a continuous variable (per-phage ROC-AUC vs identity)

Spearman correlation between a phage's maximum identity to the corpus and the ROC-AUC obtained for that phage's pairs. Leakage predicts a positive correlation that is stronger for the ESM-2 models.

| method | pretraining | random_pair | phage_random | klocus_group | phage_component | rbp_cluster |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | +0.107 (p=0.360, n=75) | +0.264 (p=0.062, n=51) | -0.132 (p=0.277, n=70) | -0.097 (p=0.721, n=16) | -0.317 (p=0.026, n=49) |
| esm650_logreg | yes | -0.019 (p=0.874, n=75) | +0.188 (p=0.186, n=51) | +0.056 (p=0.644, n=70) | -0.328 (p=0.215, n=16) | -0.204 (p=0.159, n=49) |
| simple_xgb | no | -0.001 (p=0.995, n=75) | +0.132 (p=0.355, n=51) | -0.162 (p=0.180, n=70) | -0.126 (p=0.641, n=16) | -0.263 (p=0.068, n=49) |
| simple_logreg | no | -0.021 (p=0.859, n=75) | +0.158 (p=0.267, n=51) | -0.185 (p=0.126, n=70) | -0.311 (p=0.242, n=16) | -0.199 (p=0.170, n=49) |
| homology_1nn | no | n/a | n/a | n/a | -0.128 (p=0.636, n=16) | -0.089 (p=0.541, n=49) |
| kmer_markov | no | n/a | n/a | n/a | +0.084 (p=0.757, n=16) | +0.205 (p=0.158, n=49) |
