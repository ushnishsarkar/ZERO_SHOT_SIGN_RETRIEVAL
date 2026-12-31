# SL-ReDu isolated Greek Sign Language

Frozen ASL-Citizen encoders on the SL-ReDu isolated GSL corpus: 21 signers, 369 signs, 7,549 queries, in the seven official
signer-independent folds. In each fold three signers provide the queries and the official training clips of the other 18
provide the gallery. No model is trained or tuned on this corpus.

| Model | Runs | Attention |
|---|---|---|
| H-G | `H-G_u0_Linfonce_X_s{0,1,2}` | within each body part |
| LF4 | `H-G_u0_Linfonce_X_LF4_s{0,1,2}` | within each part in layers 1–3, joint in layer 4 |
| Joint-H | `H-G_u0_Linfonce_s{0,1,2}` | joint in every layer |

## Steps

Download `isolated_GSL_corpus.csv`, `splits.zip` and `isolated_GSL_corpus.zip` from
https://sl-redu.e-ce.uth.gr/sl-redu_datasets/isolated_GSL_corpus/ into `data/slredu/` and use them under the provider's terms.
Unpack the videos to `data/slredu/videos/Glosses_videos/signerNN/`. One video, `signer14/s14_g275_r2_rgb.mp4`, is damaged in
the archive; delete whatever is unpacked for it. That leaves 22,631 clips.

```bash
python slredu/extract.py --workers 16          # landmarks (signret-extract environment)
python slredu/build_cache.py --workers 16      # keypoint cache
python scripts/download_checkpoints.py --match "^H-G_u0_Linfonce(_X|_X_LF4)?_s[0-2]$"
python slredu/evaluate_slredu.py               # writes slredu/new_results
python slredu/aggregate_full.py --dir slredu/new_results/full
python slredu/aggregate_sparse.py --dir slredu/new_results/sparse
```

`python slredu/make_draws.py --check` regenerates the reference draws and compares them with `draws.npz`.

## Settings

- **Full gallery:** all 18,204 to 18,770 training clips of the fold.
- **1+1 and 4+1:** 100 random draws per fold of one or four clips per sign (369 or 1,476 clips), the same for all models and
  seeds. Clips are drawn, not signers, so two references of a sign can share a signer.
- **Averages:** query, then signer (21 equally), then training seed. The additional `one_query_per_sign` results sample one
  query per sign, draw and fold, and average the folds equally.
- **No intervals:** the folds share most of their clips, and the draws reuse the same queries.

## Results

Hit@1 (%), mean and SD over three training seeds, all 7,549 queries:

| Model | 1+1 | 4+1 | Full gallery |
|---|---:|---:|---:|
| H-G | 67.98 (0.53) | 80.25 (0.51) | 87.78 (0.46) |
| LF4 | 67.06 (0.17) | 79.48 (0.13) | 87.33 (0.23) |
| Joint-H | 60.25 (0.21) | 74.36 (0.28) | 84.80 (0.35) |

All metrics, paired differences, signer-wise and leave-one-fold-out results are in `results/full/` and `results/sparse/`.
These analyses were run after the main study's results were known.
