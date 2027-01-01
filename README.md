# Sign language retrieval in low-resource dictionary settings

Code, evaluation trials and per-run results for the article *Studies on Sign Language Retrieval in Low-Resource
Dictionary Settings* (Sarkar, Rakesh, Chattopadhyay and Samanta, 2026).

Most sign languages have no large annotated corpus, only a dictionary with one or a few videos per sign. This
repository trains pose-based retrieval encoders on one sign language (ASL-Citizen, or AUTSL) and uses them,
**frozen**, to search signs of other sign languages from one or four example clips per sign, with the query's own
signer removed from the gallery. It contains everything needed to repeat the study: landmark extraction, the
encoder with its heads, embedding spaces and objectives, the learning-free and published reference methods, the
retrieval protocols with the exact trial draws used, and the analysis code behind every reported number.

| One example per sign, six unseen sign languages | Hit@1 (%) |
|---|---|
| Angle DTW (best learning-free method) | 36.0 |
| Reference encoder: spherical global head, SupCon (S-G) | 59.0 |
| S-G, InfoNCE, attention separated by articulator | 66.8 |
| Hyperbolic global head, InfoNCE, separated (H-G) | 68.0 |

Six-target mean of cross-signer one-shot Hit@1 over three training seeds; per-target values and all other
configurations are in `analysis/tables_compact.json` and `runs/`.

---

## Contents

| Path | What it holds |
|---|---|
| `prep.py`, `data.py` | landmark archives → normalised keypoint cache; sampling, features, augmentation |
| `model.py`, `geometry.py`, `metrics.py` | encoder, attention masks, heads (G, P, F, T), spaces (S, E, H), losses, retrieval metrics |
| `train.py`, `evaluate.py` | training on a source dataset; evaluation under all protocols |
| `baseline_raw.py`, `dtw_baseline.py`, `baseline_openhands.py` | learning-free and transferred reference methods |
| `eval_oneshot_vdd.py`, `eval_autsl_oraz.py` | published AUTSL protocols (Vandendriessche et al., 2025; Orazumbekov et al., 2026) |
| `prep_cislr.py`, `extract_cislr.py`, `eval_dictionary.py` | CISLR Indian Sign Language dictionary search |
| `extract_fdmse.py`, `eval_fdmse.py` | FDMSE-ISL300, the held-out Indian dataset |
| `occlusion.py`, `timing.py`, `diag_proxy_hf.py`, `tables.py`, `compile_results.py`, `backfill_targets.py` | test-time occlusion, CPU timing, diagnostics, result tables |
| `paths.py` | where the code looks for data that is not in the repository (environment variables) |
| `extractor/` | the pinned MediaPipe Holistic extractor and a driver for the released dataset indexes |
| `signclip/` | retraining of SignCLIP's method on our keypoints (patch for its code, embedding, scoring) |
| `third_party/openhands/` | OpenHands SL-GCN and ST-GCN code (Apache-2.0, unmodified) and weight conversion |
| `analysis/` | scripts that compute every reported number, and their outputs (JSON) |
| `slredu/` | evaluation on SL-ReDu Greek Sign Language: extraction, cache, fixed draws, scoring and results |
| `scripts/` | the job queues used for the study, in the order they were run |
| `tests/` | unit tests (geometry, losses, sampling, masks, DTW) |
| `cache/trials/` | the 100 trial draws of every few-shot protocol, shared by all systems |
| `data/index/` | clip list of every dataset (labels, signers, splits) for landmark extraction |
| `data/manifests/` | clips of every evaluation population in the order the trial indices refer to |
| `data/include_signer_split/` | signer IDs for INCLUDE |
| `data/preprocessing.json` | landmark extraction and preprocessing settings |
| `data/checkpoints.csv` | every training run with its configuration, seed, selected epoch and checkpoint SHA-256 |
| `data/release_assets.csv` | the checkpoint files of the GitHub release (`checkpoints-v1`) and their SHA-256 |
| `runs/<run>/` | configuration, training history and results of every run; checkpoints are downloaded into it |

## Installation

Two environments are used: one for landmark extraction (MediaPipe pins its own versions) and one for everything else.

```bash
# training, evaluation and analysis (the study used Python 3.12.4 and CUDA 11.8)
conda create -n signret python=3.12 && conda activate signret
pip install -r requirements.txt

# landmark extraction
conda create -n signret-extract python=3.12 && conda activate signret-extract
pip install -r requirements-extract.txt
```

`evaluate.py` falls back to the CPU when no GPU is present; training needs a GPU.

## Data

Videos and landmarks are not redistributed. Obtain each dataset from its source under its own terms:

| Dataset | Language | Role | Source |
|---|---|---|---|
| ASL-Citizen | American | source (training) | Desai et al., NeurIPS 2023 Datasets and Benchmarks |
| AUTSL | Turkish | target; second source | Sincan and Keles, IEEE Access 2020 |
| Slovo | Russian | target | Kapitanov et al., ICVS 2023 |
| INCLUDE | Indian | target | Sridhar et al., ACM MM 2020 |
| LSA64 | Argentinian | target | Ronchetti et al., CACIC 2016 |
| WLPSL | Pakistani | target | Kaggle release v5 (C-UDA 1.0, academic non-commercial) |
| SSL400 | Sri Lankan | target | Kaggle release v6 (CC BY-NC-SA 4.0) |
| CISLR v1.5-a | Indian | dictionary search | Hugging Face `Exploration-Lab/CISLR` (gated) |
| SL-ReDu isolated GSL | Greek | held-out evaluation | https://sl-redu.e-ce.uth.gr/ (see `slredu/README.md`) |
| FDMSE-ISL300 | Indian | held-out evaluation | from its authors on request, https://cs.rkmvu.ac.in/~isl/dataset.html |

Unless the environment variables of `paths.py` say otherwise, data goes into folders inside the repository that git
ignores: `data/landmarks/` (`HYPRET_LANDMARKS`), `data/cislr/` (`HYPRET_CISLR`) and `external/lanza/`
(`HYPRET_LANZA`).

## Reproducing the study

### 1. Landmarks

Every archive of the study was produced by `extractor/historical_extractor.py` (MediaPipe Holistic 0.10.18, model
complexity 1, smoothing on, detection and tracking confidence 0.5; all settings in `data/preprocessing.json`). The
driver runs it on a dataset's released index, so the clips, labels and signers are exactly those of the study:

```bash
conda activate signret-extract
python extractor/extract_landmarks.py --dataset asl     --videos /data/ASL-Citizen --workers 16
python extractor/extract_landmarks.py --dataset autsl   --videos /data/AUTSL       --workers 16
# likewise slovo, include, lsa64, wlpsl, ssl, fdmse
```

`--videos` is the root of the downloaded release; every clip must be found at its `relative_path` in
`data/index/<dataset>.json.gz`. Re-extracting two LSA64 clips with this driver reproduced the study's archives bit
for bit. Runs can be resumed; `--hdrtol` re-tries, with a header-tolerant variant, clips whose container frame count
disagrees with the decoded count.

### 2. Keypoint cache

```bash
conda activate signret
python prep.py --workers 16            # all datasets; or --datasets lsa64 include ...
```

This keeps 21 points per hand and 13 upper-body points, trims each clip to the span with a visible hand, normalises
by the shoulders and writes `cache/`. INCLUDE signer IDs come from `data/include_signer_split/` (27 clips have
none). Rebuilt this way, the LSA64 and INCLUDE caches were identical to those of the study.

### 3. Training

```bash
python train.py --arm S-G --seed 0                                    # reference: spherical global head, SupCon
python train.py --arm S-G --loss infonce --part_sep --seed 0          # InfoNCE, attention separated by articulator
python train.py --arm H-G --loss infonce --part_sep --seed 0          # hyperbolic variant
python train.py --arm S-G --source autsl --seed 0                     # trained on AUTSL instead of ASL-Citizen
```

Arms are `{S,E,H}-{G,P,F,T}`: space (sphere, Euclidean, Poincaré ball) and head (global, product, barycentre, token
attention). Other options: `--loss {supcon,infonce,proxynca,ce}`, `--K` clips and `--P` signs per batch, `--dim`,
`--frames`, `--init_tau`, `--fix_c` with `--init_c`, `--clip_r`, `--drop {hands,body}`. A run is written to
`runs/<tag>/`; the tag encodes its options:

| Part of the tag | Meaning |
|---|---|
| `S-G` | arm |
| `_u0` | weight of the uniformity term (0 in all main runs) |
| `_Linfonce`, `_Lproxynca`, `_Lce` | objective (none: SupCon) |
| `_X` | attention separated by articulator |
| `_D96`, `_F32`, `_T0.2`, `_K8`, `_P16` | embedding size, frames, initial temperature, clips and signs per batch |
| `_C1`, `_R4.6`, `_R1e+06` | curvature fixed at 1; norm bound 4.6 or none |
| `_NObody`, `_NOhands` | retrained on one articulator |
| `_SRCautsl` | trained on AUTSL |
| `_XH` | hand-link mask: body–hand attention blocked, the two hands may attend to each other (`--part_sep --hand_link`) |
| `_X_LF4` | attention separated by articulator in layers 1–3, joint in the last layer (`--part_sep --late_joint_last`) |
| `_V226`, `_M15` | trained on 226 randomly drawn signs (`--n_signs`), on at most 15 clips per sign (`--max_per_sign`) |
| `_BBstgcn`, `_BBslgcn` | ST-GCN or SL-GCN encoder trained from scratch on the same input (`--backbone`) |
| `_FDrel`, `_FDvel`, `_FDvalid` | input features removed: offsets to the wrist or shoulders, displacement, validity flag (`--feat_drop`) |
| `_NAtemporal`, `_NAspatial`, `_NAall` | training augmentation switched off (`--no_aug`) |
| `_TRtrain+test` | trained on the ASL-Citizen train **and** test splits (`--train_splits`): `asl_test` in its results is not held out |
| `_E80`, `_CONT_ES5` | 80 epochs from scratch; `_TRtrain+test` continued with early stopping (`--init_from`, `--es_patience`): validation never improved, so the selected checkpoint is that of `_TRtrain+test` |
| `_s0` | seed |

Each configuration was trained with three seeds (eight for the 24 joint-encoder configurations of the main grid;
one seed for the InfoNCE runs at K = 2 and two exploratory settings). `scripts/` holds the queues that produced all
1087 runs; `data/checkpoints.csv` lists them with the SHA-256 of each
selected checkpoint.

### 4. Evaluation

```bash
python scripts/download_checkpoints.py --runs S-G_u0_s0   # or train it (step 3)
python evaluate.py --run runs/S-G_u0_s0              # all targets and protocols -> runs/S-G_u0_s0/results_v2.json
```

Protocols: `whole` (every clip against all others), `1+1` and `4+1` (100 trials of one query against one or four
gallery clips per sign), and the suffix `-xs` (cross-signer: all clips of the query's signer removed from the
gallery). The trials are read from `cache/trials/`, so every system is scored on exactly the queries and galleries
of the study. Evaluating `S-G_u0_s0` on LSA64 and INCLUDE on a CPU reproduced all 26 stored protocol values within
0.05 points.

Reference methods and further protocols:

```bash
python baseline_raw.py --kind all           # raw keypoints, cosine
python dtw_baseline.py --kind isa           # angle DTW (Dong, 2026); --kind ndtw: nDTWp (Jiang et al., 2025)
python baseline_openhands.py --model slgcn  # OpenHands SL-GCN, WLASL (weights: third_party/openhands_ckpt)
python eval_oneshot_vdd.py --runs runs/S-G_u0_s0     # AUTSL one-shot protocol of Vandendriessche et al.
python eval_autsl_oraz.py --runs runs/S-G_u0_s0      # AUTSL 226-sign protocol of Orazumbekov et al.
python analysis/d22_lanza_slovo.py && python analysis/d23_lanza_protocol.py   # protocol of Lanza (2026)
```

Run any script with `--help` for its options. The protocol of Lanza needs a clone of
https://github.com/Pwindle1/sign-transfer-learning (commit 5745ff9 was used) at `HYPRET_LANZA`, and the saved
embeddings that `evaluate.py` writes. SignCLIP's method is retrained with the code and patch in `signclip/`
(see `signclip/README.md` and `scripts/run_signclip.sh`).

### 5. Indian Sign Language

```bash
python prep_cislr.py --root data/cislr --out data/cislr/eval      # gallery = dictionary videos, queries = test videos
conda activate signret-extract && python extract_cislr.py --eval-dir data/cislr/eval --workers 16
conda activate signret && python eval_dictionary.py --gallery data/cislr/eval/gallery_npz \
    --queries data/cislr/eval/queries_npz --runs runs/S-G_u0_s0 --out analysis/dictionary_eval.json
```

FDMSE-ISL300 uses the same driver as the other datasets; `--videos` must hold the front-view videos as `<signer>/<file>.mp4` (for example `s0001/s0001_f_w000001.mp4`):

```bash
conda activate signret-extract && python extractor/extract_landmarks.py --dataset fdmse --videos /data/fdmse_front
conda activate signret && python prep.py --datasets fdmse
python eval_fdmse.py --references --runs runs/S-G_u0_s0     # reference methods and the listed runs
python eval_fdmse.py --all                                  # every run
```

### 6. Reported numbers

`analysis/` computes every number of the article. Each script writes a JSON file of the same name; the files of the
study are included. What a script needs besides this repository:

- **nothing:** `analysis.py`, `headline_ci.py`, `analysis_d6d8.py`, `sensitivity_review.py`, `sensitivity_sep.py`,
  `d18_analysis.py`, `d19_analysis.py`, `run_counts_v4.py`, `v3_facts.py`, `build_tables_d6d9.py`, `build_compact.py`,
  `signclip_d15.py`. Rerun from a fresh clone, all of them reproduce the included JSON files exactly, except that
  `run_counts_v4.py` and the norm-bound table of `v3_facts.py` also cover the runs added after the files were written, and
  `build_compact.py` counts 11 instead of 10 LSA64 signers without the keypoint cache (one signer has two identities);
- **the keypoint cache** (steps 1–2): `build_tables.py`, `fdmse_facts.py`, `effective_gallery.py`, `duplicates.py`;
- **checkpoints or saved embeddings** (steps 3–4): `d16_analysis.py`, `revision_controls.py`, `fixed_vocab.py`,
  `v4_facts.py`, `v41_facts.py`, `d22_lanza_slovo.py`, `d23_lanza_protocol.py`, `d24_mask.py` (result files only),
  `d25_ssl_matched.py`;
- **CISLR** (step 5): `cislr_facts.py`, `cislr_errors.py`, `verify_cislr.py`, `d26_cislr_sweep.py`.

| Topic | Script → output |
|---|---|
| main tables (transfer, objectives, ablation grid, published protocols) | `analysis.py`, `build_tables.py`, `build_compact.py` → `tables_compact.json` |
| paired differences with crossed-bootstrap intervals | `headline_ci.py` → `headline_ci.json` |
| planned tests, t-intervals, norm bound, AUTSL one-shot | `v3_facts.py` → `v3_facts.json` |
| fixed curvature, clips per sign, part models | `revision_controls.py` → `revision_controls.json` |
| learned versus fixed curvature, relaxed norm bound | `d16_analysis.py` → `d16.json` |
| batch composition | `d18_analysis.py` → `d18.json` |
| training source (ASL-Citizen versus AUTSL) | `d19_analysis.py` → `d19.json` |
| protocol of Lanza | `d22_lanza_slovo.py`, `d23_lanza_protocol.py` → `d22.json`, `d23.json` |
| hand-link attention mask | `d24_mask.py` → `d24.json` (runs: `scripts/run_d24.sh`) |
| SSL one-shot versus four-shot on the same signs | `d25_ssl_matched.py` → `d25.json` |
| CISLR with a growing dictionary | `d26_cislr_sweep.py` → `d26.json` |
| query accounting, signer-controlled subsets, trials as a factor | `v4_facts.py`, `v41_facts.py` → `v4_facts.json`, `v41_facts.json` |
| SignCLIP method | `signclip_d15.py` → `signclip_d15.json` |
| fixed vocabulary, effective vocabulary, duplicates | `fixed_vocab.py`, `effective_gallery.py`, `duplicates.py` |
| CISLR and FDMSE-ISL300 | `cislr_facts.py`, `cislr_errors.py`, `fdmse_facts.py` |
| run counts | `run_counts_v4.py` → `run_counts_v4.json` |

```bash
python analysis/headline_ci.py
```

Script names and comments refer to the study's analysis plan by item (D3–D44); the plan itself is not part of this
repository.

### Checkpoints

The selected checkpoint of every run is attached to the GitHub release **`checkpoints-v1`** of this repository (about
14 MB per run; the three SignCLIP checkpoints are 2.6 GB each and split into parts). 513 runs have files of their
own; the other 574 are in 18 uncompressed tar files listed in `data/release_bundles.csv`, from which the script
reads only the runs asked for (each tar holds `<run>.pt` files and can also be unpacked by hand). Download them with

```bash
python scripts/download_checkpoints.py --runs S-G_u0_s0 S-G_u0_s1 S-G_u0_s2     # named runs
python scripts/download_checkpoints.py --match "^H-G_u0_Linfonce_X_s"           # a regular expression
python scripts/download_checkpoints.py --all                                    # all 1087 runs, about 24 GB
```

Each file is saved as `runs/<run>/best.pt`, where `evaluate.py` and the analysis scripts look for it, and checked
against the SHA-256 in `data/checkpoints.csv`. SignCLIP checkpoints are reassembled to
`runs/SignCLIP_noface_s<seed>/checkpoint_best.pt`; copy them to the `eval.save_path` of the SignCLIP recipe to embed
with them. A checkpoint holds `model` (state dict), `config` (the training options), `epoch` and `val`; the model is
rebuilt from `config` as in `evaluate.py`.

## Tests

```bash
python -m pytest -q tests/
```

## Citation

See `CITATION.cff`.

## Licence

MIT (see `LICENSE`). `third_party/openhands` is Apache-2.0. The datasets are not covered by this licence; use them
under their own terms.
