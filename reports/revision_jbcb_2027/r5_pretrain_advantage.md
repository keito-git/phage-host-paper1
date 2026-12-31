# Does similarity to the pretraining corpus help when similarity to the supervised training data is low?

Group A: test pairs below the threshold against the training partition and at or above it against the pretraining corpus.
Group B: test pairs below the threshold against both.
Counts are pairs; `phages` is the number of distinct phages behind them.

## uniref50

### threshold 30%

| split | method | pretraining | low-train pairs | A pairs | A phages | A ROC-AUC | B pairs | B phages | B ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| random_pair | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_random | esm650_xgb | yes | 952 | 952 | 7 | 0.480 | 0 | 0 | n/a |
| phage_random | esm650_logreg | yes | 952 | 952 | 7 | 0.599 | 0 | 0 | n/a |
| phage_random | simple_xgb | no | 952 | 952 | 7 | 0.534 | 0 | 0 | n/a |
| phage_random | simple_logreg | no | 952 | 952 | 7 | 0.480 | 0 | 0 | n/a |
| klocus_group | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_component | esm650_xgb | yes | 1552 | 1552 | 13 | 0.656 | 0 | 0 | n/a |
| phage_component | esm650_logreg | yes | 1552 | 1552 | 13 | 0.580 | 0 | 0 | n/a |
| phage_component | simple_xgb | no | 1552 | 1552 | 13 | 0.494 | 0 | 0 | n/a |
| phage_component | simple_logreg | no | 1552 | 1552 | 13 | 0.597 | 0 | 0 | n/a |
| rbp_cluster | esm650_xgb | yes | 662 | 662 | 6 | 0.676 | 0 | 0 | n/a |
| rbp_cluster | esm650_logreg | yes | 662 | 662 | 6 | 0.785 | 0 | 0 | n/a |
| rbp_cluster | simple_xgb | no | 662 | 662 | 6 | 0.569 | 0 | 0 | n/a |
| rbp_cluster | simple_logreg | no | 662 | 662 | 6 | 0.304 | 0 | 0 | n/a |

### threshold 40%

| split | method | pretraining | low-train pairs | A pairs | A phages | A ROC-AUC | B pairs | B phages | B ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| random_pair | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_random | esm650_xgb | yes | 1538 | 1400 | 9 | 0.700 | 138 | 1 | n/a |
| phage_random | esm650_logreg | yes | 1538 | 1400 | 9 | 0.711 | 138 | 1 | n/a |
| phage_random | simple_xgb | no | 1538 | 1400 | 9 | 0.677 | 138 | 1 | n/a |
| phage_random | simple_logreg | no | 1538 | 1400 | 9 | 0.529 | 138 | 1 | n/a |
| klocus_group | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_component | esm650_xgb | yes | 1614 | 1476 | 13 | 0.644 | 138 | 1 | n/a |
| phage_component | esm650_logreg | yes | 1614 | 1476 | 13 | 0.617 | 138 | 1 | n/a |
| phage_component | simple_xgb | no | 1614 | 1476 | 13 | 0.496 | 138 | 1 | n/a |
| phage_component | simple_logreg | no | 1614 | 1476 | 13 | 0.566 | 138 | 1 | n/a |
| rbp_cluster | esm650_xgb | yes | 1724 | 1724 | 13 | 0.660 | 0 | 0 | n/a |
| rbp_cluster | esm650_logreg | yes | 1724 | 1724 | 13 | 0.593 | 0 | 0 | n/a |
| rbp_cluster | simple_xgb | no | 1724 | 1724 | 13 | 0.585 | 0 | 0 | n/a |
| rbp_cluster | simple_logreg | no | 1724 | 1724 | 13 | 0.505 | 0 | 0 | n/a |

## uniref90

### threshold 30%

| split | method | pretraining | low-train pairs | A pairs | A phages | A ROC-AUC | B pairs | B phages | B ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| random_pair | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_random | esm650_xgb | yes | 952 | 952 | 7 | 0.480 | 0 | 0 | n/a |
| phage_random | esm650_logreg | yes | 952 | 952 | 7 | 0.599 | 0 | 0 | n/a |
| phage_random | simple_xgb | no | 952 | 952 | 7 | 0.534 | 0 | 0 | n/a |
| phage_random | simple_logreg | no | 952 | 952 | 7 | 0.480 | 0 | 0 | n/a |
| klocus_group | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_component | esm650_xgb | yes | 1552 | 1552 | 13 | 0.656 | 0 | 0 | n/a |
| phage_component | esm650_logreg | yes | 1552 | 1552 | 13 | 0.580 | 0 | 0 | n/a |
| phage_component | simple_xgb | no | 1552 | 1552 | 13 | 0.494 | 0 | 0 | n/a |
| phage_component | simple_logreg | no | 1552 | 1552 | 13 | 0.597 | 0 | 0 | n/a |
| rbp_cluster | esm650_xgb | yes | 662 | 662 | 6 | 0.676 | 0 | 0 | n/a |
| rbp_cluster | esm650_logreg | yes | 662 | 662 | 6 | 0.785 | 0 | 0 | n/a |
| rbp_cluster | simple_xgb | no | 662 | 662 | 6 | 0.569 | 0 | 0 | n/a |
| rbp_cluster | simple_logreg | no | 662 | 662 | 6 | 0.304 | 0 | 0 | n/a |

### threshold 40%

| split | method | pretraining | low-train pairs | A pairs | A phages | A ROC-AUC | B pairs | B phages | B ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|
| random_pair | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| random_pair | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_random | esm650_xgb | yes | 1538 | 1400 | 9 | 0.700 | 138 | 1 | n/a |
| phage_random | esm650_logreg | yes | 1538 | 1400 | 9 | 0.711 | 138 | 1 | n/a |
| phage_random | simple_xgb | no | 1538 | 1400 | 9 | 0.677 | 138 | 1 | n/a |
| phage_random | simple_logreg | no | 1538 | 1400 | 9 | 0.529 | 138 | 1 | n/a |
| klocus_group | esm650_xgb | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | esm650_logreg | yes | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_xgb | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| klocus_group | simple_logreg | no | 0 | 0 | 0 | n/a | 0 | 0 | n/a |
| phage_component | esm650_xgb | yes | 1614 | 1476 | 13 | 0.644 | 138 | 1 | n/a |
| phage_component | esm650_logreg | yes | 1614 | 1476 | 13 | 0.617 | 138 | 1 | n/a |
| phage_component | simple_xgb | no | 1614 | 1476 | 13 | 0.496 | 138 | 1 | n/a |
| phage_component | simple_logreg | no | 1614 | 1476 | 13 | 0.566 | 138 | 1 | n/a |
| rbp_cluster | esm650_xgb | yes | 1724 | 1724 | 13 | 0.660 | 0 | 0 | n/a |
| rbp_cluster | esm650_logreg | yes | 1724 | 1724 | 13 | 0.593 | 0 | 0 | n/a |
| rbp_cluster | simple_xgb | no | 1724 | 1724 | 13 | 0.585 | 0 | 0 | n/a |
| rbp_cluster | simple_logreg | no | 1724 | 1724 | 13 | 0.505 | 0 | 0 | n/a |
