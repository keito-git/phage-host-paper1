# Split indices

One gzipped CSV per split scheme and seed, with columns
`host_id, phage_id, label, cluster_id, split`.

| Prefix | Scheme | Grouping unit |
|---|---|---|
| `split_id{identity}_seed{seed}` | RBP-cluster (main) | MMseqs2 RBP cluster |
| `phage_split_id{identity}_seed{seed}` | Phage-level | connected component of phages sharing an RBP cluster |
| `sweep_id{identity}_seed{seed}` | RBP-cluster, threshold sweep | MMseqs2 RBP cluster at a lower identity threshold |
| `control_random_pair_seed{seed}` | Control, no grouping | the individual pair |
| `control_phage_random_seed{seed}` | Control, phage grouping | the phage, ignoring sequence similarity |
| `control_klocus_group_seed{seed}` | Control, K-locus grouping | the host KL group |

All schemes use proportions 0.70/0.15/0.15. `reports/g3_split_leakage_verification.csv`
reports the overlap between partitions for every file listed here.

Sequence columns are omitted to keep the repository small. They are recoverable
by joining `phage_id` against `RBPbase.csv` of the upstream Zenodo record 11061100.
