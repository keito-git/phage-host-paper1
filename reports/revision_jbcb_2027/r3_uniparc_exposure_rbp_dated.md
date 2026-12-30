# Could our receptor-binding proteins have been in the ESM-2 pretraining corpus?

ESM-2 was pretrained on UniRef50 release 2021_04 (2021-09-29). UniRef is derived from
UniParc, so a sequence that is absent from UniParc, or that entered it after that
release, cannot have been in the pretraining corpus.

- sequences examined: 274
- absent from uniparc: 142 (51.8%)
- present but after cutoff: 113 (41.2%)
- present before cutoff: 11 (4.0%)
- present date unknown: 8 (2.9%)

**At most 19 of 274 (6.9%) could have been seen during pretraining.**
