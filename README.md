# Videocall Deepfake Detection (CUPID + MOTIF)

Person-of-Interest (POI) deepfake detection pipeline tailored for video conferencing environments, combining **CUPID**'s canonical UV texture + frozen ViT-MAE representations with a **MOTIF**-inspired real-only **Temporal Transformer**, per-POI covariance whitening, Leave-One-Out (LOO) calibration, and 2-branch (global `[CLS]` + mouth UV) score fusion.

For the full experimental protocol, stratified breakdowns (compression, resolution, background), and analysis, see [`RESULTS_AND_EXPERIMENTS.md`](RESULTS_AND_EXPERIMENTS.md).

## Key Results (VCF + Zero-Shot Cross-Dataset DF-TIMIT HQ & LQ `crf40`)

Evaluated across **2,896 test videos** and **56 unseen POIs** (`VCF`: 24 held-out POIs / 1,296 videos; `DF-TIMIT HQ` & `LQ crf40`: 32 unseen POIs / 800 videos per tier, evaluated zero-shot using VCF-trained checkpoints):

| Model | VCF `AUC_poi` | VCF `BA` | DF-TIMIT HQ `AUC_poi` / `BA` | DF-TIMIT LQ `AUC_poi` / `BA` | **Mean `AUC_poi`** | **Mean `BA_poi`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`efficientnet_ffpp`** *(General, spatial CNN)* | 52.68 | 54.30 | 57.34 / 56.80 | 54.78 / 55.55 | 54.94 | 65.71 |
| **`lipforensics`** *(General, CVPR 2021)* | 63.12 | 57.38 | 96.94 / 90.94 | 59.00 / 56.09 | 73.02 | 78.81 |
| **`cupid_single`** *(official CUPID, static UV)* | 96.44 | 92.36 | 100.00 / 99.38 | 100.00 / 99.38 | 98.81 | 98.74 |
| **`motif_pure`** *(official MOTIF, 3DMM geometry)* | 98.94 | **95.62** | 100.00 / **99.92** | 100.00 / **99.53** | 99.65 | 99.58 |
| **`temporal_pool`** *(UV mean + MOTIF matching)* | 99.22 | 95.18 | 100.00 / 98.59 | 100.00 / 98.75 | 99.74 | **99.71** |
| **`temporal_cls_75f`** *(Ours: UV `[CLS]` TT, 3s)* | **99.36** | 94.88 | 100.00 / 96.56 | 99.97 / 96.17 | **99.78** | 99.58 |
| **`temporal_mouth_75f`** *(Ours: UV mouth TT, 3s)* | 99.06 | 93.88 | 99.81 / 90.78 | 97.31 / 86.09 | 98.73 | 98.48 |
| **`temporal_cls_25f`** *(Ours: UV `[CLS]` TT, 1s)* | 98.90 | 93.92 | 99.94 / 96.41 | 99.94 / 95.55 | 99.59 | 99.48 |
| **`fusion_cls_mouth_75f`** *(Ours: 2-branch fusion)* | 99.25 | 95.36 | 100.00 / 96.72 | 99.75 / 94.53 | 99.67 | 99.52 |

- **POI vs. General (Non-POI) under compression:** `LipForensics` reaches **96.94%** on clean DF-TIMIT HQ but collapses to **59.00%** on DF-TIMIT LQ (`crf40`) and **63.12%** on VCF (**52.54%** on `c40`), while `EfficientNet-B0 (FF++ c23)` stays near chance (**52.68–57.34%**). Our POI models remain at **99.0–100.0%** across all video-call degradations.
- **Best overall `AUC_poi`:** `temporal_cls_75f` achieves **99.36%** on VCF and **99.78%** mean `AUC_poi` across all 3 benchmarks, outperforming both official `cupid_single` and `motif_pure`.
- **UV mouth texture vs. 3D lip geometry:** on VCF, our `temporal_mouth_75f` achieves **99.06%** `AUC_poi` (and **99.50%** under heavy `c40` compression) vs. official `motif_mouth` at **92.80%** (**85.42%** on `c40`).
- **End-to-end speed (`NVIDIA L4`, 100 × 10 s VCF videos):** our full 2-branch `fusion_cls_mouth_75f` runs in **4.76 ± 0.66 s** (**2.10× real-time**, Temporal Transformer heads = **23.5 ms**), **14.4% faster** and with ~2× lower variance than official `motif_pure` (**5.56 ± 1.28 s**, **1.80× real-time**), while `cupid_single` (10f) runs in **0.68 ± 0.52 s** (**14.64× real-time**).

## Repository Layout

```text
├── configs/
│   ├── default.yaml                         # Shared Drive paths, 25 FPS sampling, model & Colab Pro settings
│   └── ablations/                           # Override configs (CLS vs. mouth patches, 75f vs. 25f windows)
├── src/
│   ├── config.py                            # YAML loader with recursive override merging
│   ├── data/                                # VCF, DF-TIMIT & DeepSpeak v2 indexers, FPS resampling, cached dataset & sampler
│   ├── frontend/                            # Resilient 3DDFA-V3 / RetinaFace UV extractor (+ CPU mock)
│   ├── models/                              # Frozen CUPID ViT-MAE, Temporal Transformer, NT-Xent + MS Miner, baselines
│   └── eval/                                # Per-POI whitening, LOO calibration, AUC / BA_max, plots, UV interpretability
├── scripts/                                 # Resumable CLI entrypoints invoked by Colab notebooks
│   ├── extract_cache.py                     # Stage 1-2: UV extraction & frozen CUPID embedding cache
│   ├── train_temporal.py                    # Stage 3: Real-only Temporal Transformer training
│   ├── evaluate_poi.py                      # Stage 4: Stratified POI & dataset-level evaluation
│   ├── evaluate_motif_baseline.py           # Official polimi-ispl/MOTIF baseline evaluation (resumable)
│   ├── evaluate_general_baselines.py        # General non-POI baselines (EfficientNet-B0 FF++ & LipForensics)
│   ├── prepare_dftimit.py                   # Prepare DF-TIMIT HQ (25 FPS) & LQ (H.264 crf40) on local SSD
│   ├── benchmark_inference_time.py          # Single-GPU end-to-end inference time benchmark (100 VCF videos)
│   └── visualize_interpretability.py        # Multi-frame 25 FPS UV residual filmstrips, curves & MP4 video
├── notebooks/                               # Thin Colab Pro (T4/L4/A100) runner notebooks
│   ├── 01_setup_and_smoke_test.ipynb
│   ├── 02_extract_uv_and_cupid_cache.ipynb
│   ├── 03_train_temporal_transformer.ipynb
│   ├── 04_evaluate_and_visualize.ipynb
│   ├── 05_evaluate_motif_baseline.ipynb
│   ├── 06_cross_dataset_dftimit.ipynb
│   ├── 07_benchmark_inference_time.ipynb
│   ├── 08_spatiotemporal_interpretability.ipynb
│   └── 09_evaluate_general_baselines.ipynb
├── tests/                                   # Local CPU unit tests
├── RESULTS_AND_EXPERIMENTS.md               # Complete experimental report, tables, and scientific analysis
├── CUPID.md                                 # Reference summary of CUPID (arXiv:2606.20302v2)
└── MOTIF.md                                 # Reference summary of MOTIF (arXiv:2610.09830v1)
```

## Google Drive Layout (for Colab Pro)

Store datasets, pretrained weights, caches, checkpoints, and results on Google Drive (never commit them to Git):

```text
MyDrive/Colab Notebooks/Videocall-Deepfake-Detection/
├── datasets/
│   ├── vcf_dataset/vcf.tar.gz               # VCF benchmark (9,600 videos, 160 identities)
│   ├── dftimit/
│   │   ├── deepfaketimit/DeepfakeTIMIT.tar.gz
│   │   └── vidtimit/*.zip                   # VidTIMIT real sequences (Zenodo record 158963)
│   └── deepspeak_v2/                        # Add once Hugging Face access is approved
├── weights/
│   ├── cupid_mae.pth
│   └── 3ddfa_v3/
├── cache/                                   # {vcf_dataset, dftimit_hq, dftimit_lq}
├── checkpoints/                             # {temporal_cls_75f, temporal_mouth_75f, temporal_cls_25f}
└── results/                                 # {vcf_dataset, dftimit_hq, dftimit_lq} + all_datasets_summary.csv
```

## Quickstart

1. **Local verification (CPU):**
   ```bash
   python -m unittest discover -s tests -v
   ```
2. **Colab Pro (T4 / L4 / A100):**
   Open the notebooks directly from GitHub in order (`01` → `09`), starting with `notebooks/01_setup_and_smoke_test.ipynb`.
