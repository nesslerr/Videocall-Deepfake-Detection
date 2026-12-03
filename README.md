# Videocall Deepfake Detection (CUPID + MOTIF)

Person-of-Interest (POI) deepfake detection pipeline tailored for video conferencing environments, combining **CUPID**'s canonical UV texture + frozen ViT-MAE representations with a **MOTIF**-inspired real-only **Temporal Transformer** and per-POI whitened similarity matching.

## Repository Layout

```text
├── configs/
│   ├── default.yaml                  # Shared Drive paths, 25 FPS sampling, model & Colab Pro settings
│   └── ablations/                    # Override configs (CLS vs. mouth patches, 75f vs. 25f windows)
├── src/
│   ├── config.py                     # YAML loader with recursive override merging
│   ├── data/                         # VCF & DeepSpeak v2 indexers, FPS resampling, cached dataset & sampler
│   ├── frontend/                     # Resilient 3DDFA-V3 / RetinaFace UV extractor (+ CPU mock)
│   ├── models/                       # Frozen CUPID ViT-MAE, Temporal Transformer, NT-Xent + MS Miner, baselines
│   └── eval/                         # Per-POI whitening, LOO calibration, AUC / BA_max, stratified plots
├── scripts/                          # Resumable CLI entrypoints invoked by Colab notebooks
│   ├── extract_cache.py              # Stage 1-2: UV extraction & frozen CUPID embedding cache
│   ├── train_temporal.py             # Stage 3: Real-only Temporal Transformer training
│   └── evaluate_poi.py               # Stage 4: Stratified POI & dataset-level evaluation
├── notebooks/                        # Thin Colab Pro (L4/A100) runner notebooks
│   ├── 01_setup_and_smoke_test.ipynb
│   ├── 02_extract_uv_and_cupid_cache.ipynb
│   ├── 03_train_temporal_transformer.ipynb
│   └── 04_evaluate_and_visualize.ipynb
├── tests/                            # Local CPU unit tests
├── PROJECT_CONTEXT.md                # Full project specification
├── CUPID.md                          # Reference summary of CUPID (arXiv:2606.20302v2)
└── MOTIF.md                          # Reference summary of MOTIF (arXiv:2610.09830v1)
```

## Google Drive Layout (for Colab Pro)

Store datasets, pretrained weights, caches, checkpoints, and results on Google Drive (never commit them to Git):

```text
MyDrive/Videocall-Deepfake-Detection/
├── datasets/
│   ├── vcf_dataset/          # {compression}/{gen_method}/{resolution}/{background_type}/*.mp4
│   └── deepspeak_v2/         # Add once Hugging Face access is approved
├── weights/
│   ├── cupid_mae.pth
│   └── 3ddfa_v3/
├── cache/
├── checkpoints/
└── results/
```

## Quickstart

1. **Local verification (CPU):**
   ```bash
   python -m unittest discover -s tests -v
   ```
2. **Colab Pro (L4/A100):**
   Push this repository to GitHub, then run the thin notebooks in order (`01` → `04`), starting with `notebooks/01_setup_and_smoke_test.ipynb`.
