# Performance stratified by sequence identity to the ESM-2 pretraining corpus

Target: UniRef50 2021_04 (ESM-2 esm2_t33_650M_UR50D pretraining release). Identity is the best MMseqs2 identity over hits covering at least 50% of the query; a protein with no such hit counts as 0%.

## random_pair (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | 0.872 (n=1279) | 0.812 (n=1268) | 0.900 (n=4861) |
| esm650_logreg | yes | - | n/a | 0.774 (n=1279) | 0.663 (n=1268) | 0.787 (n=4861) |
| simple_xgb | no | - | n/a | 0.871 (n=1279) | 0.819 (n=1268) | 0.881 (n=4861) |
| simple_logreg | no | - | n/a | 0.773 (n=1279) | 0.669 (n=1268) | 0.787 (n=4861) |
| homology_1nn | no | n/a | n/a | n/a | n/a | n/a |
| kmer_markov | no | n/a | n/a | n/a | n/a | n/a |

## phage_random (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | 0.651 (n=1448) | 0.651 (n=924) | 0.755 (n=5034) |
| esm650_logreg | yes | - | n/a | 0.644 (n=1448) | 0.555 (n=924) | 0.760 (n=5034) |
| simple_xgb | no | - | n/a | 0.609 (n=1448) | 0.607 (n=924) | 0.719 (n=5034) |
| simple_logreg | no | - | n/a | 0.508 (n=1448) | 0.541 (n=924) | 0.643 (n=5034) |
| homology_1nn | no | n/a | n/a | n/a | n/a | n/a |
| kmer_markov | no | n/a | n/a | n/a | n/a | n/a |

## klocus_group (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | 0.583 (n=1151) | 0.590 (n=1223) | 0.622 (n=4581) |
| esm650_logreg | yes | - | n/a | 0.395 (n=1151) | 0.397 (n=1223) | 0.508 (n=4581) |
| simple_xgb | no | - | n/a | 0.563 (n=1151) | 0.598 (n=1223) | 0.635 (n=4581) |
| simple_logreg | no | - | n/a | 0.467 (n=1151) | 0.575 (n=1223) | 0.547 (n=4581) |
| homology_1nn | no | n/a | n/a | n/a | n/a | n/a |
| kmer_markov | no | n/a | n/a | n/a | n/a | n/a |

## phage_component (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | n/a | 0.492 (n=828) | 0.614 (n=862) | 0.742 (n=476) |
| esm650_logreg | yes | - | n/a | 0.639 (n=828) | 0.588 (n=862) | 0.539 (n=476) |
| simple_xgb | no | - | n/a | 0.370 (n=828) | 0.475 (n=862) | 0.544 (n=476) |
| simple_logreg | no | - | n/a | 0.440 (n=828) | 0.536 (n=862) | 0.523 (n=476) |
| homology_1nn | no | - | n/a | 0.568 (n=828) | 0.521 (n=862) | 0.459 (n=476) |
| kmer_markov | no | - | n/a | 0.458 (n=828) | 0.406 (n=862) | 0.271 (n=476) |

## rbp_cluster (phage side)

| method | pretraining | <30% | 30-50% | 50-70% | 70-90% | >=90% |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | - | - | 0.773 (n=800) | 0.718 (n=1972) | 0.522 (n=3606) |
| esm650_logreg | yes | - | - | 0.810 (n=800) | 0.635 (n=1972) | 0.589 (n=3606) |
| simple_xgb | no | - | - | 0.774 (n=800) | 0.572 (n=1972) | 0.544 (n=3606) |
| simple_logreg | no | - | - | 0.619 (n=800) | 0.632 (n=1972) | 0.424 (n=3606) |
| homology_1nn | no | - | - | 0.496 (n=800) | 0.515 (n=1972) | 0.575 (n=3606) |
| kmer_markov | no | - | - | 0.345 (n=800) | 0.476 (n=1972) | 0.415 (n=3606) |

## Identity as a continuous variable (per-phage ROC-AUC vs identity)

Spearman correlation between a phage's maximum identity to the corpus and the ROC-AUC obtained for that phage's pairs. Leakage predicts a positive correlation that is stronger for the ESM-2 models.

| method | pretraining | random_pair | phage_random | klocus_group | phage_component | rbp_cluster |
|---|---|---|---|---|---|---|
| esm650_xgb | yes | +0.076 (p=0.516, n=75) | +0.143 (p=0.317, n=51) | -0.185 (p=0.126, n=70) | -0.035 (p=0.897, n=16) | -0.436 (p=0.002, n=49) |
| esm650_logreg | yes | -0.008 (p=0.947, n=75) | +0.187 (p=0.189, n=51) | +0.034 (p=0.778, n=70) | -0.346 (p=0.189, n=16) | -0.231 (p=0.110, n=49) |
| simple_xgb | no | -0.029 (p=0.805, n=75) | +0.104 (p=0.468, n=51) | -0.139 (p=0.251, n=70) | +0.015 (p=0.957, n=16) | -0.215 (p=0.137, n=49) |
| simple_logreg | no | -0.011 (p=0.928, n=75) | +0.156 (p=0.273, n=51) | -0.194 (p=0.108, n=70) | -0.402 (p=0.123, n=16) | -0.251 (p=0.081, n=49) |
| homology_1nn | no | n/a | n/a | n/a | +0.133 (p=0.623, n=16) | -0.209 (p=0.150, n=49) |
| kmer_markov | no | n/a | n/a | n/a | -0.143 (p=0.598, n=16) | +0.193 (p=0.183, n=49) |
