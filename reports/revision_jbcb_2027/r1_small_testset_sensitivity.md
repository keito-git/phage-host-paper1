# Reviewer request 2: sensitivity to very small test sets

## esm650_xgb / random_pair

- all seeds (n=5): ROC-AUC 0.882 +/- 0.020, PR-AUC 0.547 +/- 0.065
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.882 +/- 0.020, PR-AUC 0.547 +/- 0.065
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.050

## simple_xgb / random_pair

- all seeds (n=5): ROC-AUC 0.871 +/- 0.029, PR-AUC 0.548 +/- 0.067
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.871 +/- 0.029, PR-AUC 0.548 +/- 0.067
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.052

## esm650_xgb / phage_random

- all seeds (n=5): ROC-AUC 0.719 +/- 0.100, PR-AUC 0.210 +/- 0.084
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.719 +/- 0.100, PR-AUC 0.210 +/- 0.084
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.126

## simple_xgb / phage_random

- all seeds (n=5): ROC-AUC 0.690 +/- 0.081, PR-AUC 0.200 +/- 0.137
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.690 +/- 0.081, PR-AUC 0.200 +/- 0.137
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.241

## esm650_xgb / klocus_group

- all seeds (n=5): ROC-AUC 0.647 +/- 0.113, PR-AUC 0.203 +/- 0.071
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.647 +/- 0.113, PR-AUC 0.203 +/- 0.071
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.085

## simple_xgb / klocus_group

- all seeds (n=5): ROC-AUC 0.663 +/- 0.119, PR-AUC 0.222 +/- 0.089
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.663 +/- 0.119, PR-AUC 0.222 +/- 0.089
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.091

## esm650_xgb / phage_component

- all seeds (n=5): ROC-AUC 0.644 +/- 0.136, PR-AUC 0.138 +/- 0.128
- test sets with >= 5 phages (seeds [43, 45]): ROC-AUC 0.531 +/- 0.171, PR-AUC 0.072 +/- 0.066
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.492

## simple_xgb / phage_component

- all seeds (n=5): ROC-AUC 0.459 +/- 0.149, PR-AUC 0.064 +/- 0.072
- test sets with >= 5 phages (seeds [43, 45]): ROC-AUC 0.452 +/- 0.202, PR-AUC 0.061 +/- 0.055
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.148

## esm650_xgb / rbp_cluster

- all seeds (n=5): ROC-AUC 0.613 +/- 0.070, PR-AUC 0.076 +/- 0.033
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.613 +/- 0.070, PR-AUC 0.076 +/- 0.033
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.156

## simple_xgb / rbp_cluster

- all seeds (n=5): ROC-AUC 0.599 +/- 0.048, PR-AUC 0.050 +/- 0.023
- test sets with >= 5 phages (seeds [42, 43, 44, 45, 46]): ROC-AUC 0.599 +/- 0.048, PR-AUC 0.050 +/- 0.023
- widest leave-one-phage-out ROC-AUC span within a single seed: 0.145
