# Experimental Report — Videocall Deepfake Detection (CUPID + MOTIF)

This document provides a complete, reproducible overview of the implemented method, experimental protocol, baselines (**General Non-POI**: `EfficientNet-B0 FF++`, `LipForensics`; **Official POI**: `CUPID pure`, `MOTIF pure`; and **Parameter-Free Temporal Pooling**), and evaluation results across **VCF (Video Conferencing Forensics)** and **zero-shot cross-dataset DeepfakeTIMIT (HQ & LQ `crf40`)**.

---

## 1. Project Goal and Paradigm

The goal of this project is to detect deepfakes under realistic **video conferencing** conditions (aggressive H.264 compression, low resolutions, blurred or virtual backgrounds, mobile cameras) using a **Person-of-Interest (POI)** paradigm with **real-only training**:

- **Zero deepfakes in training:** the model is trained exclusively on genuine videos, preventing overfitting to any specific manipulation generator (*open-set detection*).
- **Zero identity leakage:** test subjects never appear in the training or validation sets; they are enrolled solely at inference time via a small set of pristine reference videos ($\mathcal{D}_{\text{ref}}$).
- **Architectural idea (CUPID + MOTIF):**
  - From **CUPID** (`polimi-ispl/CUPID`), we adopt the spatial representation based on **3D canonical UV texture maps** extracted via 3DDFA-V3 and encoded by a **frozen ViT-MAE** (pose- and background-invariant, with dense semantic correspondence between UV coordinates and facial regions such as the mouth).
  - From **MOTIF** (`polimi-ispl/MOTIF`), we adopt **temporal modeling via a Temporal Transformer** trained with a multi-layer identity-contrastive objective, **per-POI covariance whitening**, **Leave-One-Out (LOO) calibration**, and **2-branch score fusion** (global face + mouth dynamics).

---

## 2. Datasets and Experimental Protocols

### 2.1 Primary Benchmark: VCF (`mirmashel/vcf_dataset`)
The **VCF** dataset simulates real video calls using the *Microsoft Video Conferencing Dataset (VCD)* (talking-head webcam/smartphone clips) paired with source faces from *LaPa* using **real-time face-swap** tools (*Deep-Live-Cam*, *SimSwap*):

- **Total size:** 9,600 videos, **160 identities** (12 real videos + 48 fake videos per identity), native 30 FPS (~10 seconds, 300 frames/video).
- **Video conferencing degradation & scenario axes:**
  - **H.264 compression:** `raw`, `c23` (moderate), `c40` (heavy).
  - **Resolution:** `1080×1920`, `540×960`, `360×640`, `270×480`.
  - **Background type:** `th` (standard talking head), `th-bb` (background blur), `th-ob` (opaque/virtual background, e.g., Teams), `th-m` (mobile talking head).
  - **Manipulation type:** `face_swap` (real-time).

#### Identity-Disjoint Split (Zero Leakage)
The 160 VCF identities are split deterministically (`seed = 42`, manifest saved in `identity_splits.json`) prior to any feature extraction or training:

| Split | Identities | Real Videos | Fake Videos Used | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Train (70%)** | 112 | 1,344 | **0** *(excluded)* | Real-only training of the Temporal Transformer |
| **Validation (15%)** | 24 | 288 | **0** *(excluded)* | Checkpoint selection (`best.pt`) & early stopping |
| **Test / Held-out POI (15%)** | 24 | 288 *(6 ref + 6 test / POI)* | 1,152 *(48 / POI)* | Final evaluation (**1,296 test videos**: 144 real + 1,152 fake) |

> **`--skip-train-fakes` optimization:** since fake videos of the 136 train/val subjects are never used in either training or testing, feature extraction was run only on the **3,072** needed videos (`1,920` reals + `1,152` fakes of the 24 test POIs), cutting extraction time and storage by ~3× with zero loss of experimental coverage.

---

### 2.2 Zero-Shot Cross-Dataset Benchmark: DeepfakeTIMIT + VidTIMIT (HQ & LQ `crf40`)
To match the exact **CUPID** and **MOTIF** evaluation protocol and test cross-dataset generalization without any retraining, we also evaluated all models **zero-shot** (using the VCF-trained Temporal Transformer checkpoints) on **DeepfakeTIMIT** paired with **VidTIMIT** genuine videos:

- **Subjects & videos:** **32 unseen subjects**, each with **10 genuine spoken-sentence videos** from VidTIMIT (encoded at 25 FPS from original JPEG sequences via `scripts/prepare_dftimit.py`, excluding `head*` calibration rotations) and **20 face-swap fake videos** from DeepfakeTIMIT (10 `lower_quality` 64×64 + 10 `higher_quality` 128×128).
- **Two video-compression tiers (matching CUPID & MOTIF):**
  - **DF-TIMIT HQ:** original high-quality videos (960 total).
  - **DF-TIMIT LQ (`crf40`):** all 960 videos re-encoded with H.264 at `crf40` to simulate low-bitrate video calls.
- **Zero-shot POI split:** for each of the 32 subjects, **5 real videos** are used for enrollment ($\mathcal{D}_{\text{ref}}$) and **5 real + 20 fake = 25 videos** are used for testing (**800 test videos per tier**, 1,600 total across HQ and LQ).

---

## 3. Pipeline and Implemented Method

### Stage 1 & 2 — Canonical UV Frontend and Frozen CUPID Embeddings
Implemented in `src/data/sampling.py`, `src/frontend/uv_extractor.py`, `src/models/cupid_encoder.py`, and `scripts/extract_cache.py` (Notebooks `02` & `06`):

1. **Timestamp-aware resampling to 25.0 FPS:** every video is resampled to **25.0 FPS** (`250` frames/video on VCF), matching MOTIF's frame rate.
2. **3D UV texture unwrapping:** **RetinaFace** + **3DDFA-V3** (`FastestUVExtractor` with `nvdiffrast`) projects each frame onto a canonical $224 \times 224 \times 3$ UV texture map.
3. **Frozen CUPID ViT-MAE encoding (`cupid_mae.pth`):** UV maps (ImageNet-normalized) are passed through CUPID's frozen ViT-MAE encoder (`eval()`, `no_grad()`, no masking). Per frame, we cache in compressed `.npz` (`float16`):
   - The global **`[CLS]` token** $\in \mathbb{R}^{192}$.
   - The **24 mouth-region UV patch tokens** (`rows [8, 11], cols [4, 9]` on the $14 \times 14$ grid, visually verified in Notebook `01`) $\in \mathbb{R}^{24 \times 192}$.

**Extraction quality telemetry:**
- **VCF:** `3,072 / 3,072` videos cached, **`0` failures**, **`1.000` (100%) frame coverage (`std = 0.0`)** across all 12 `(compression, resolution)` buckets including `c40` at `270×480`.
- **DF-TIMIT HQ & LQ:** `960 / 960` HQ and `960 / 960` LQ videos cached, **`0` failures**.

---

### Stage 3 — Real-Only Temporal Transformer (MOTIF-Inspired)
Implemented in `src/models/temporal_transformer.py`, `src/models/losses.py`, `src/data/cache_dataset.py`, and `scripts/train_temporal.py` (Notebook `03`):

- **Windowing:** overlapping temporal sequences (~50% overlap):
  - Main configuration: **$L = 75$ frames (3.0 s @ 25 FPS)**, stride `37` (`8,064` train windows, `1,728` val windows on VCF).
  - Low-latency ablation: **$L = 25$ frames (1.0 s @ 25 FPS)**, stride `12` (`26,880` train windows, `5,760` val windows on VCF).
- **Architecture:** per-frame linear projection $\mathbb{R}^{D} \to \mathbb{R}^{192}$, learnable `[CLS]` token + temporal positional embeddings, **12 Transformer blocks** (`hidden_dim = 192`, `num_heads = 3`, `mlp_ratio = 4.0`, `dropout = 0.1`) attending exclusively over time, producing an $\ell_2$-normalized `[CLS]` embedding $\in \mathbb{S}^{191}$.
- **Temporal masking (training only):** randomly masks **50%** of frames in **contiguous spans** (`span = 15` frames for `75f`; `span = 5` frames for `25f`).
- **Objective & batching:** **Multi-Layer NT-Xent contrastive loss** (temperature $\eta = 0.1$) across depths $\mathcal{K} = \{3, 6, 9, 12\}$ with a **Multi-Similarity Hard Pair Miner** ($\epsilon = 0.1$), trained with an **Identity-Balanced Batch Sampler** (`8 identities × 4 distinct videos × 2 windows = 64` windows/batch) so positive pairs are cross-video.
- **Optimization:** AdamW (`lr = 1e-4`, `weight_decay = 0.1`, $\beta = (0.9, 0.95)$), 10-epoch linear warmup + cosine decay, gradient clipping `1.0`, `bf16` mixed precision on L4 GPU, early stopping (`patience = 15`).

---

### Stage 4 — POI Scoring, Whitening, LOO Calibration, and 2-Branch Fusion
Implemented in `src/eval/matching.py`, `src/eval/metrics.py`, and `scripts/evaluate_poi.py` (Notebooks `04`, `05`, `06`):

#### 1. Per-POI Covariance Whitening
Estimates the covariance matrix $\boldsymbol{\Sigma}_b$ of a subject's reference descriptors $\mathcal{R}_b$ (regularized with $\epsilon = 10^{-4}$) and maps descriptors via:

$$
\omega_b(\mathbf{z}) = \frac{\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}}{\|\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}\|_2}
$$

This suppresses high-variance nuisance directions (lighting, compression, session shifts) while amplifying low-variance, stable identity directions.

#### 2. Max-Cosine Matching
Scores a query video $V$, with window descriptors $\mathcal{Q}_b(V)$, by maximum similarity in whitened space:

$$
S_b(V; \mathcal{R}_b) = \max_{\mathbf{r} \in \mathcal{R}_b} \max_{\mathbf{q} \in \mathcal{Q}_b(V)} \langle \omega_b(\mathbf{r}), \omega_b(\mathbf{q}) \rangle
$$

#### 3. Leave-One-Out (LOO) Z-Score Calibration
Using *only* the subject's genuine reference videos, each video $V_i \in \mathcal{D}_{\text{ref}}$ is scored against the remaining $\mathcal{R}_b^{(-i)}$ to estimate genuine intra-POI mean $\mu_b$ and std $\sigma_b$. Query scores are then converted to z-scores:

$$
z_b(V) = \frac{S_b(V; \mathcal{R}_b) - \mu_b}{\sigma_b}
$$

#### 4. 2-Branch Fusion (`fusion_cls_mouth_75f`)
Simple arithmetic mean of the LOO-calibrated z-scores from the global `[CLS]` branch and the mouth UV branch:

$$
z_{\text{fusion}}(V) = \frac{1}{2}\Big(z_{\text{cls}}(V) + z_{\text{mouth}}(V)\Big)
$$

---

## 4. Models and Baselines Evaluated

| Model | Type | Input & Window | Training Data | Matching |
| :--- | :--- | :--- | :--- | :--- |
| **`efficientnet_ffpp`** | General non-POI baseline (spatial CNN) | 10 uniform frames, `224×224` MTCNN face crop | FaceForensics++ `c23` (real+fake) | Mean $P(\text{real})$, zero POI ref |
| **`lipforensics`** | General non-POI baseline (spatio-temporal, CVPR 2021) | 25-frame clips @ 25 FPS, `88×88` gray mouth crops | FaceForensics++ (real+fake) | Mean $P(\text{real})$, zero POI ref |
| **`cupid_single`** | Official CUPID baseline (static UV) | 10 uniform frames, `[CLS]` | VoxCeleb2 (5,994 IDs, frozen) | Plain max-cosine |
| **`motif_pure`** | Official MOTIF baseline (pure 3DMM fusion) | 75f (3s), 3DMM coeffs + 3D lip vertices | VoxCeleb2 (5,994 IDs, official) | Whitening + Max-cosine + LOO + Fusion |
| **`motif_global`** | Official MOTIF global branch only | 75f (3s), 150-d 3DMM coeffs | VoxCeleb2 (5,994 IDs, official) | Whitening + Max-cosine + LOO |
| **`motif_mouth`** | Official MOTIF mouth branch only | 75f (3s), 968 3D lip vertices | VoxCeleb2 (5,994 IDs, official) | Whitening + Max-cosine + LOO |
| **`temporal_pool`** | Parameter-free temporal baseline | 75f (3s), mean UV `[CLS]` | None (frozen CUPID) | Whitening + Max-cosine + LOO |
| **`temporal_cls_75f`** | **Ours:** UV Global Temporal Transformer | 75f (3s), UV `[CLS]` (192-d) | Real-only VCF (112 IDs) | Whitening + Max-cosine + LOO |
| **`temporal_mouth_75f`** | **Ours:** UV Mouth Temporal Transformer | 75f (3s), mean of 24 mouth UV patches | Real-only VCF (112 IDs) | Whitening + Max-cosine + LOO |
| **`temporal_cls_25f`** | **Ours:** Low-latency ablation (1s) | 25f (1s), UV `[CLS]` (192-d) | Real-only VCF (112 IDs) | Whitening + Max-cosine + LOO |
| **`fusion_cls_mouth_75f`** | **Ours:** Full 2-branch UV fusion | Fusion of `temporal_cls_75f` + `temporal_mouth_75f` | Real-only VCF (112 IDs) | Mean of LOO z-scores |
| **`temporal_eyes_75f`** | **Ours:** UV Eyes Temporal Transformer | 75f (3s), mean of 30 eye UV patches (`rows [3,5], cols [2,11]`) | Real-only VCF (112 IDs) | Whitening + Max-cosine + LOO |
| **`temporal_pool_eyes`** | **Ours:** Zero-train UV Eyes pooling | 75f (3s), mean of 30 eye UV patches | None (frozen CUPID) | Whitening + Max-cosine + LOO |
| **`fusion_cls_eyes_75f`** | **Ours:** 2-branch Global + Eyes UV fusion | `0.5 × temporal_cls_75f + 0.5 × temporal_eyes_75f` | Real-only VCF (112 IDs) | Mean of LOO z-scores |
| **`fusion_cls_mouth_eyes_75f`** | **Ours:** 3-branch Global + Mouth + Eyes UV fusion | Equal mean of `cls` + `mouth` + `eyes` (75f) | Real-only VCF (112 IDs) | Mean of LOO z-scores |
| **`cross_uv_cls_motif`** | **Ours:** Cross-modal late fusion | `0.5 × temporal_cls_75f + 0.5 × motif_pure` | VCF (112 IDs) + VoxCeleb2 | Equal-weight mean of LOO z-scores |
| **`cross_uv_pool_motif`** | **Ours:** Zero-train cross-modal fusion | `0.5 × temporal_pool + 0.5 × motif_pure` | **Zero-shot** (VoxCeleb2 only) | Equal-weight mean of LOO z-scores |
| **`cross_uv_fusion_motif`** | **Ours:** 3-branch cross-modal fusion | `0.5 × fusion_cls_mouth_75f + 0.5 × motif_pure` | VCF (112 IDs) + VoxCeleb2 | Equal-weight mean of LOO z-scores |

*(Note: Official `motif_pure` was evaluated via `scripts/evaluate_motif_baseline.py` using `polimi-ispl/MOTIF` + `heyGio/MOTIF` on the exact same reference and test video sets as all other models, with `0` failures across all 2,896 test videos.)*

### Reference Enrollment & Descriptor Budget (VCF: 6 Ref Videos × 10 s = 250 Frames @ 25 FPS)

| Family | Frames / Video | Reference Set $\mathcal{D}_{\text{ref}}$ (6 Ref Videos) | Query Video (10 s) | Matching Matrix |
| :--- | :---: | :--- | :--- | :--- |
| **`cupid_single`** *(CUPID pure)* | 10 uniform frames | `6 × 10 = 60` frame vectors `(60, 192)` *(100 with 10 ref videos in CUPID paper)* | `10` frame vectors `(10, 192)` | Plain max-cosine (`60 × 10`) |
| **`motif_pure`** *(MOTIF pure)* | 250 frames @ 25 FPS *(3DMM + 3D lip vertices)* | `6 × 6 = 36` window vectors `(36, 192)` per branch (`global`, `mouth`) | `6` window vectors `(6, 192)` per branch | Whitening + max-cosine (`36 × 6`) + LOO + fusion |
| **Ours (`75f` models & `temporal_pool`)** | 250 frames @ 25 FPS *(UV → frozen CUPID `[CLS]` + mouth)* | `6 × 6 = 36` window vectors `(36, 192)` per branch *(identical budget to MOTIF)* | `6` window vectors `(6, 192)` per branch | Whitening + max-cosine (`36 × 6`) + LOO (+ fusion) |
| **Ours (`temporal_cls_25f`)** | 250 frames @ 25 FPS *(1 s windows, stride 12)* | `6 × 20 = 120` window vectors `(120, 192)` | `20` window vectors `(20, 192)` | Whitening + max-cosine (`120 × 20`) + LOO |

> **Why FaceForensics++ (FF++) is not used as a POI benchmark:** Unlike VCF (12 real videos/subject) and DF-TIMIT (10 real videos/subject), FF++ consists of 1,000 independent single-clip YouTube videos without multi-video per-subject identity labels, making cross-video POI enrollment ($\mathcal{D}_{\text{ref}}$), per-POI covariance whitening, and LOO calibration impossible (which is why neither CUPID nor MOTIF evaluates on FF++). Moreover, most general detectors (e.g., `LipForensics`, `EfficientNet-B0 FF++`) are trained directly on FF++, whereas VCF and DF-TIMIT provide a fair open-set / cross-dataset comparison.

---

## 5. Evaluation Results

### Metric Definitions
- **`AUC_poi` / `BA_poi`:** ROC-AUC and maximum Balanced Accuracy ($\text{BA}_{\max}$) computed **per POI** and averaged across test subjects (idealized per-person threshold).
- **`AUC` / `BA`:** dataset-level ROC-AUC and $\text{BA}_{\max}$ computed across **all test subjects with a single shared threshold** (realistic deployment setting).
- **`BA_gap = BA_poi - BA`:** cross-subject calibration gap (**lower is better**).

---

### 5.1 Master Cross-Dataset Summary (VCF + DF-TIMIT HQ + DF-TIMIT LQ `crf40`)

| Model | Category | VCF `AUC_poi` / `BA_poi` | VCF `AUC` / `BA` | DF-TIMIT HQ `AUC_poi` / `AUC` / `BA` | DF-TIMIT LQ `AUC_poi` / `AUC` / `BA` | **Mean `AUC_poi` / `BA_poi`** | **Mean `AUC` / `BA`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`efficientnet_ffpp`** | General (Spatial) | 52.68 / 63.06 | 52.24 / 54.30 | 57.34 / 56.65 / 56.80 | 54.78 / 55.71 / 55.55 | 54.94 / 65.71 | 54.87 / 55.55 |
| **`lipforensics`** | General (Temporal) | 63.12 / 71.05 | 58.40 / 57.38 | 96.94 / 96.38 / 90.94 | 59.00 / 57.46 / 56.09 | 73.02 / 78.81 | 70.75 / 68.14 |
| **`cupid_single`** | Official POI (UV) | 96.44 / 96.22 | 94.05 / 92.36 | 100.00 / 99.97 / 99.38 | 100.00 / 99.95 / 99.38 | 98.81 / 98.74 | 97.99 / 97.04 |
| **`motif_pure`** | Official POI (3DMM) | 98.94 / 98.74 | 98.75 / **95.62** | 100.00 / **100.00** / **99.92** | 100.00 / **99.98** / **99.53** | 99.65 / 99.58 | 99.57 / 98.36 |
| **`temporal_pool`** | Ours (Zero-Train UV) | 99.22 / **99.13** | 99.10 / 95.18 | 100.00 / 99.84 / 98.59 | 100.00 / 99.94 / 98.75 | 99.74 / **99.71** | 99.63 / 97.51 |
| **`temporal_cls_75f`** | Ours (UV `[CLS]` TT) | 99.36 / 98.83 | 98.84 / 94.88 | 100.00 / 99.20 / 96.56 | 99.97 / 99.17 / 96.17 | 99.78 / 99.58 | 99.07 / 95.87 |
| **`temporal_mouth_75f`** | Ours (UV Mouth TT) | 99.06 / 98.87 | 98.68 / 93.88 | 99.81 / 96.12 / 90.78 | 97.31 / 91.79 / 86.09 | 98.73 / 98.48 | 95.53 / 90.25 |
| **`temporal_eyes_75f`** | Ours (UV Eyes TT) | 99.26 / 98.74 | 97.93 / 92.93 | 100.00 / 95.69 / 92.50 | 99.41 / 95.79 / 87.66 | 99.56 / 99.24 | 96.47 / 91.03 |
| **`temporal_pool_eyes`** | Ours (Zero-Train Eyes) | 99.05 / 98.91 | 98.54 / 94.88 | 100.00 / 98.13 / 96.80 | 100.00 / 97.71 / 96.41 | 99.68 / 99.64 | 98.13 / 96.03 |
| **`temporal_cls_25f`** | Ours (UV `[CLS]` 1s) | 98.90 / 98.74 | 98.26 / 93.92 | 99.94 / 98.88 / 96.41 | 99.94 / 98.34 / 95.55 | 99.59 / 99.48 | 98.49 / 95.29 |
| **`fusion_cls_mouth_75f`** | Ours (2-Branch UV) | 99.25 / 98.96 | 99.02 / 95.36 | 100.00 / 99.17 / 96.72 | 99.75 / 97.84 / 94.53 | 99.67 / 99.52 | 98.68 / 95.54 |
| **`fusion_cls_eyes_75f`** | Ours (Global + Eyes UV) | **99.41** / 98.96 | 98.68 / 94.97 | 100.00 / 98.38 / 96.25 | 99.97 / 99.17 / 94.92 | **99.79** / 99.63 | 98.74 / 95.38 |
| **`fusion_cls_mouth_eyes_75f`** | Ours (3-Branch UV) | 99.36 / 99.05 | 98.87 / 95.44 | 100.00 / 98.41 / 96.80 | 99.91 / 98.43 / 94.61 | 99.76 / 99.63 | 98.57 / 95.62 |
| **`cross_uv_cls_motif`** | Ours (Cross-Modal UV+3D) | 99.26 / 99.09 | 99.00 / 95.57 | 100.00 / 99.96 / 99.30 | 100.00 / 99.95 / 99.38 | 99.75 / 99.70 | 99.63 / 98.08 |
| **`cross_uv_pool_motif`** | **Ours (Zero-Train UV+3D)** | 99.19 / 99.09 | **99.15** / **96.27** | **100.00 / 100.00 / 100.00** | **100.00 / 100.00 / 100.00** | 99.73 / 99.70 | **99.72 / 98.76** |

---

### 5.2 VCF Detailed Comparison (24 Held-Out Test POIs, 1,296 Test Videos)

#### Overall VCF Metrics
| Model | `AUC_poi` (%) | `BA_poi` (%) | Dataset `AUC` (%) | Dataset `BA` (%) | `BA_gap` (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`efficientnet_ffpp`** *(General)* | 52.68 | 63.06 | 52.24 | 54.30 | 8.77 |
| **`lipforensics`** *(General)* | 63.12 | 71.05 | 58.40 | 57.38 | 13.67 |
| **`cupid_single`** | 96.44 | 96.22 | 94.05 | 92.36 | 3.86 |
| **`motif_pure`** | 98.94 | 98.74 | 98.75 | 95.62 | 3.13 |
| **`motif_global`** | 98.86 | 98.87 | 98.84 | **96.35** | **2.52** |
| **`motif_mouth`** | 92.80 | 92.88 | 91.15 | 86.28 | 6.60 |
| **`temporal_pool`** | 99.22 | **99.13** | **99.10** | 95.18 | 3.95 |
| **`temporal_cls_75f`** | 99.36 | 98.83 | 98.84 | 94.88 | 3.95 |
| **`temporal_mouth_75f`** | 99.06 | 98.87 | 98.68 | 93.88 | 4.99 |
| **`temporal_eyes_75f`** | 99.26 | 98.74 | 97.93 | 92.93 | 5.82 |
| **`temporal_pool_eyes`** | 99.05 | 98.91 | 98.54 | 94.88 | 4.04 |
| **`temporal_cls_25f`** | 98.90 | 98.74 | 98.26 | 93.92 | 4.82 |
| **`fusion_cls_mouth_75f`** | 99.25 | 98.96 | 99.02 | 95.36 | 3.60 |
| **`fusion_cls_eyes_75f`** | **99.41** | 98.96 | 98.68 | 94.97 | 3.99 |
| **`fusion_cls_mouth_eyes_75f`** | 99.36 | 99.05 | 98.87 | 95.44 | 3.60 |
| **`cross_uv_cls_motif`** | 99.26 | 99.09 | 99.00 | 95.57 | 3.52 |
| **`cross_uv_pool_motif`** | 99.19 | 99.09 | **99.15** | 96.27 *(best full system)* | 2.82 *(best full system)* |
| **`cross_uv_fusion_motif`** | 99.19 | **99.13** | 99.11 | 95.44 | 3.69 |

#### VCF Stratified by H.264 Compression (`AUC_poi` / `BA_poi` %)
| Model | `raw` (432 vids) | `c23` (440 vids) | `c40` — heaviest (424 vids) |
| :--- | :---: | :---: | :---: |
| **`efficientnet_ffpp`** *(General)* | 53.60 / 72.14 | 54.77 / 70.75 | 51.04 / 70.61 |
| **`lipforensics`** *(General)* | 70.27 / 80.90 | 63.45 / 77.47 | 52.54 / 72.01 |
| **`cupid_single`** | 95.70 / 97.14 | 98.96 / 98.83 | 96.33 / 96.74 |
| **`motif_pure`** | 98.96 / 98.96 | 99.61 / 99.61 | 98.78 / 99.18 |
| **`motif_global`** | 98.96 / 98.96 | 98.96 / 98.96 | 98.23 / 98.64 |
| **`motif_mouth`** | 98.00 / 98.18 | 99.48 / 99.35 | 85.42 / 90.04 |
| **`temporal_pool`** | 99.22 / 99.22 | 99.48 / 99.48 | 99.18 / 99.18 |
| **`temporal_cls_75f`** | **99.74 / 99.74** | **100.00 / 100.00** | 99.05 / 99.18 |
| **`temporal_mouth_75f`** | 98.96 / 98.96 | 99.35 / 99.35 | 99.50 / 99.46 |
| **`temporal_eyes_75f`** | **99.74 / 99.74** | 99.74 / 99.87 | 98.96 / 98.91 |
| **`temporal_cls_25f`** | 98.70 / 98.96 | 99.22 / 99.22 | 99.05 / 99.05 |
| **`fusion_cls_mouth_75f`** | 99.48 / 99.48 | 99.74 / 99.74 | 99.46 / 99.46 |
| **`fusion_cls_eyes_75f`** | **99.74 / 99.74** | 99.87 / 99.87 | **99.59 / 99.59** |
| **`fusion_cls_mouth_eyes_75f`** | 99.61 / 99.61 | 99.87 / 99.87 | **99.59 / 99.59** |
| **`cross_uv_cls_motif`** | 99.22 / 99.22 | 99.61 / 99.61 | 99.32 / 99.32 |
| **`cross_uv_pool_motif`** | 99.22 / 99.22 | 99.48 / 99.48 | 99.18 / 99.18 |

#### VCF Stratified by Resolution (`AUC_poi` / `BA_poi` %)
| Model | `1080×1920` (324) | `540×960` (321) | `360×640` (326) | `270×480` — lowest (325) |
| :--- | :---: | :---: | :---: | :---: |
| **`efficientnet_ffpp`** *(General)* | 48.17 / 71.78 | 55.62 / 75.38 | 58.96 / 74.79 | 50.06 / 71.70 |
| **`lipforensics`** *(General)* | 71.09 / 83.33 | 69.26 / 82.95 | 58.89 / 75.21 | 65.45 / 80.21 |
| **`cupid_single`** | 94.13 / 96.40 | 98.86 / 98.86 | 99.17 / 99.17 | 93.06 / 96.01 |
| **`motif_pure`** | 98.99 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 98.61 / 98.78 |
| **`motif_global`** | 98.11 / 98.86 | **100.00 / 100.00** | **100.00 / 100.00** | 98.96 / 98.96 |
| **`motif_mouth`** | 98.48 / 98.67 | 96.02 / 97.54 | 90.14 / 93.13 | 90.57 / 94.44 |
| **`temporal_pool`** | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** | **99.31 / 99.31** |
| **`temporal_cls_75f`** | **100.00 / 100.00** | **100.00 / 100.00** | 99.86 / 99.79 | **99.31 / 99.31** |
| **`temporal_mouth_75f`** | 98.61 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 98.96 / 98.96 |
| **`temporal_eyes_75f`** | 99.87 / 99.81 | **100.00 / 100.00** | **100.00 / 100.00** | 97.80 / 98.26 |
| **`temporal_cls_25f`** | 99.37 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 99.13 / 99.13 |
| **`fusion_cls_mouth_75f`** | 99.49 / 99.24 | **100.00 / 100.00** | 99.86 / 99.79 | **99.31 / 99.31** |
| **`fusion_cls_eyes_75f`** | 99.87 / 99.81 | **100.00 / 100.00** | 99.86 / 99.79 | **99.31 / 99.31** |
| **`fusion_cls_mouth_eyes_75f`** | 99.62 / 99.43 | **100.00 / 100.00** | **100.00 / 100.00** | **99.31 / 99.31** |
| **`cross_uv_cls_motif`** | 99.87 / 99.81 | **100.00 / 100.00** | **100.00 / 100.00** | **99.31 / 99.31** |
| **`cross_uv_pool_motif`** | 99.87 / 99.81 | **100.00 / 100.00** | **100.00 / 100.00** | **99.31 / 99.31** |

#### VCF Stratified by Background Type (`AUC_poi` / `BA_poi` %)
| Model | `th` — standard (486) | `th-bb` — blur (270) | `th-ob` — virtual (270) | `th-m` — mobile (270) |
| :--- | :---: | :---: | :---: | :---: |
| **`efficientnet_ffpp`** *(General)* | 53.70 / 64.47 | 46.94 / 60.00 | 59.10 / 66.25 | 50.17 / 60.42 |
| **`lipforensics`** *(General)* | 72.72 / 75.58 | 54.65 / 64.58 | 57.78 / 68.54 | 59.65 / 71.88 |
| **`cupid_single`** | 94.79 / 93.87 | 99.72 / 99.17 | **100.00 / 100.00** | 92.57 / 93.75 |
| **`motif_pure`** | 97.18 / 96.64 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |
| **`motif_global`** | 96.99 / 97.11 | 99.93 / 99.79 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`motif_mouth`** | 93.67 / 93.63 | 93.40 / 95.00 | 84.79 / 84.79 | 98.61 / 97.50 |
| **`temporal_pool`** | 97.99 / 97.92 | 99.86 / 99.58 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_cls_75f`** | **98.65** / 97.92 | 99.38 / 98.13 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_mouth_75f`** | 97.49 / 96.99 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_eyes_75f`** | 98.26 / 97.34 | 99.58 / 98.75 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_cls_25f`** | 97.26 / 97.22 | 99.65 / 98.96 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`fusion_cls_mouth_75f`** | 98.15 / 97.69 | 99.72 / 99.17 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`fusion_cls_eyes_75f`** | 98.61 / 97.80 | 99.65 / 98.96 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`fusion_cls_mouth_eyes_75f`** | 98.42 / 97.80 | 99.79 / 99.38 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`cross_uv_cls_motif`** | 98.11 / 97.80 | 99.86 / 99.58 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`cross_uv_pool_motif`** | 97.84 / 97.57 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |

---

### 5.3 Zero-Shot Cross-Dataset Results on DeepfakeTIMIT (32 Unseen POIs, 800 Test Videos / Tier)

| Model | HQ `AUC_poi` | HQ `BA_poi` | HQ `AUC` | HQ `BA` | LQ (`crf40`) `AUC_poi` | LQ `BA_poi` | LQ `AUC` | LQ `BA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`efficientnet_ffpp`** *(General)* | 57.34 | 68.36 | 56.65 | 56.80 | 54.78 | 65.70 | 55.71 | 55.55 |
| **`lipforensics`** *(General)* | 96.94 | 96.25 | 96.38 | 90.94 | 59.00 | 69.14 | 57.46 | 56.09 |
| **`cupid_single`** | 100.00 | 100.00 | 99.97 | 99.38 | 100.00 | 100.00 | 99.95 | 99.38 |
| **`motif_pure`** | 100.00 | 100.00 | **100.00** | **99.92** | 100.00 | 100.00 | **99.98** | **99.53** |
| **`temporal_pool`** | 100.00 | 100.00 | 99.84 | 98.59 | 100.00 | 100.00 | 99.94 | 98.75 |
| **`temporal_cls_75f`** | 100.00 | 100.00 | 99.20 | 96.56 | 99.97 | 99.92 | 99.17 | 96.17 |
| **`temporal_mouth_75f`** | 99.81 | 99.77 | 96.12 | 90.78 | 97.31 | 96.80 | 91.79 | 86.09 |
| **`temporal_eyes_75f`** | 100.00 | 100.00 | 95.69 | 92.50 | 99.41 | 98.98 | 95.79 | 87.66 |
| **`temporal_pool_eyes`** | 100.00 | 100.00 | 98.13 | 96.80 | 100.00 | 100.00 | 97.71 | 96.41 |
| **`temporal_cls_25f`** | 99.94 | 99.84 | 98.88 | 96.41 | 99.94 | 99.84 | 98.34 | 95.55 |
| **`fusion_cls_mouth_75f`** | 100.00 | 100.00 | 99.17 | 96.72 | 99.75 | 99.61 | 97.84 | 94.53 |
| **`fusion_cls_eyes_75f`** | 100.00 | 100.00 | 98.38 | 96.25 | 99.97 | 99.92 | 99.17 | 94.92 |
| **`fusion_cls_mouth_eyes_75f`** | 100.00 | 100.00 | 98.41 | 96.80 | 99.91 | 99.84 | 98.43 | 94.61 |
| **`cross_uv_cls_motif`** | 100.00 | 100.00 | 99.96 | 99.30 | 100.00 | 100.00 | 99.95 | 99.38 |
| **`cross_uv_pool_motif`** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** | **100.00** |
| **`cross_uv_fusion_motif`** | 100.00 | 100.00 | 99.96 | 99.30 | 99.97 | 99.92 | 99.80 | 98.12 |

---

### 5.4 Single-GPU End-to-End Inference Time Benchmark (`NVIDIA L4`, 100 × 10 s VCF Videos)

To compare computational cost fairly on identical hardware (Notebook `07_benchmark_inference_time.ipynb`, `scripts/benchmark_inference_time.py`), all 5 pipelines were timed end-to-end from the **exact same 100 raw 10-second VCF `.mp4` files** (spanning all resolutions `270×480` to `1080×1920` and compressions `raw`/`c23`/`c40`) on a single **NVIDIA L4** GPU after 1 warmup clip, with POI reference sets pre-enrolled once:

| Model | Frames / Video | Mean (s) | Std (s) | Median (s) | Min (s) | Max (s) | Real-Time Factor (10 s clip) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cupid_single`** | 10 | **0.683** | **0.521** | **0.467** | **0.289** | **3.614** | **14.64×** |
| **`motif_pure`** *(official)* | 250 | 5.558 | 1.281 | 4.957 | 4.637 | 10.611 | 1.80× |
| **`temporal_pool`** | 250 | 4.735 | 0.656 | 4.353 | 4.212 | 6.060 | 2.11× |
| **`temporal_cls_75f`** | 250 | 4.746 | 0.656 | 4.364 | 4.224 | 6.071 | 2.11× |
| **`fusion_cls_mouth_75f`** | 250 | 4.758 | 0.657 | 4.376 | 4.235 | 6.082 | 2.10× *(TT heads: 23.5 ms)* |

> **Methodological note on `cupid_single` vs. CUPID Table III:** In the original CUPID paper (Table III, GPU model not specified), `cupid_single` reports `0.155 ± 0.043 s/video` on DeepSpeak. In our benchmark on VCF, `cupid_single` averages `0.683 ± 0.521 s` (median `0.467 s`, min `0.289 s`, max `3.614 s`) because we time the **full raw-MP4 pipeline** including OpenCV random seeking (`cv2.VideoCapture.set`) in Full-HD `1080×1920` H.264 videos (which adds ~1–2 s of CPU keyframe decoding on high-resolution clips). Because all 5 models above are timed end-to-end from the exact same 100 raw `.mp4` files on the same NVIDIA L4, their relative comparison is strictly apples-to-apples.

---

### 5.5 Spatio-Temporal Interpretability & Critical Visual Diagnosis (`Notebook 08`)

To extend CUPID's single-frame interpretability to full videos, we implemented per-frame canonical UV residual decoding across all **250 consecutive 25 FPS frames** (`src/eval/interpretability.py`, `scripts/visualize_interpretability.py`, `notebooks/08_spatiotemporal_interpretability.ipynb`), computing $\mathbf{M}_t = |\mathbf{U}_t^{(\mathcal{T})} - \mathbf{U}^{(\mathcal{R})}|$ for a genuine vs. Deep-Live-Cam fake test video of the same held-out test POI (`0296bcc0`, `c23`, `1080×1920`):

- **Spatial localization (`filmstrip_0296bcc0.png`):** On a shared color scale (`0.00–0.17`), the interior of the genuine UV map remains almost completely dark (`~0.00–0.02`) across all timestamps, whereas the Deep-Live-Cam fake activates consistently over the **eyebrows/eyes**, **cheeks/nose bridge**, and **upper lip / mouth contour** inside the cyan mouth box.
- **Temporal anomaly localization (`temporal_curves_0296bcc0.png`):**
  - Full-face UV residual energy stays cleanly higher for Fake (`0.030–0.047`) than Real (`0.017–0.032`) over 0–10 s, with clear temporal peaks during wide mouth opening / head movement (`t ≈ 2.0 s`) and `t = 8–10 s`.
  - **Mouth-region UV residual energy** (`rows [8,11], cols [4,9]`) achieves **100% frame-by-frame separation across all 250 consecutive frames** with zero overlap (`Real: 0.010–0.025` vs. `Fake: 0.025–0.042`).
  - Per-window 2-branch Temporal Transformer LOO z-scores sit near the genuine baseline (`z ≈ +2`) for Real vs. `z ≈ -118 to -130` for Fake across all 6 overlapping 3-second windows.
- **Critical Visual Diagnosis from the 25 FPS UV Video (`spatiotemporal_0296bcc0.mp4`):**
  - Watching the unwrapped canonical UV video over time reveals an essential geometric limitation: **because 3DDFA-V3 canonical UV unwrapping deliberately factors out head pose and 3D expression geometry, almost nothing moves spatially inside the UV map across consecutive frames** — only subtle inner-mouth/teeth visibility, illumination/shading, blinking, and deepfake blending flicker vary over time.
  - This visual finding **directly explains our quantitative `temporal_pool` ablation**: **roughly 95% of the gain over `cupid_single` (`96.44% → 99.22%` `AUC_poi` and `94.05% → 99.10%` dataset `AUC` on VCF)** comes from **dense 250-frame temporal averaging (denoising low-res/H.264 per-frame jitter) + MOTIF's per-POI covariance whitening and LOO calibration**, rather than the 12-layer Temporal Transformer learning complex motion dynamics in UV space (`temporal_cls_75f` adds only `+0.14%` `AUC_poi` over zero-training `temporal_pool`).

---

### 5.6 Zero-GPU Cross-Modal Late Fusion: UV Appearance + 3DMM Dynamics (`Notebook 10`)

Motivated directly by the visual and quantitative diagnosis above — canonical UV maps preserve **2D facial appearance** while discarding 3D pose/expression motion, whereas MOTIF preserves **3D facial mesh dynamics** while discarding pixel texture — we evaluated **parameter-free equal-weight late fusion** (`scripts/evaluate_cross_modal_fusion.py`, `notebooks/10_cross_modal_fusion.ipynb`) combining already-computed LOO-calibrated z-scores:

$$
z_{\text{cross}}(V) = \alpha \, z_{\text{UV}}(V) + (1 - \alpha) \, z_{\text{MOTIF}}(V), \qquad \alpha = 0.5
$$

#### Cross-Modal Summary Across All 3 Benchmarks (2,896 Test Videos, $\alpha = 0.5$)
| Model | Mean `AUC_poi` | Mean `BA_poi` | Mean Dataset `AUC` | Mean Dataset `BA` | Mean `BA_gap` ↓ | VCF `BA` | DF-TIMIT HQ `BA` | DF-TIMIT LQ `BA` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cupid_single`** *(Official UV)* | 98.81 | 98.74 | 97.99 | 97.04 | 1.70 | 92.36 | 99.38 | 99.38 |
| **`motif_pure`** *(Official 3DMM)* | 99.65 | 99.58 | 99.57 | 98.36 | 1.22 | 95.62 | 99.92 | 99.53 |
| **`temporal_pool`** *(Zero-Train UV)* | 99.74 | **99.71** | 99.63 | 97.51 | 2.20 | 95.18 | 98.59 | 98.75 |
| **`temporal_cls_75f`** *(UV `[CLS]` TT)* | **99.78** | 99.58 | 99.07 | 95.87 | 3.71 | 94.88 | 96.56 | 96.17 |
| **`cross_uv_cls_motif`** *(UV TT + MOTIF)* | 99.75 | 99.70 | 99.63 | 98.08 | 1.61 | 95.57 | 99.30 | 99.38 |
| **`cross_uv_pool_motif`** *(Zero-Train UV + MOTIF)* | 99.73 | 99.70 | **99.72** | **98.76** | **0.94** | **96.27** | **100.00** | **100.00** |
| **`cross_uv_fusion_motif`** *(2-Branch UV + MOTIF)* | 99.72 | 99.68 | 99.63 | 97.62 | 2.06 | 95.44 | 99.30 | 98.12 |

#### Diagnostic Weight Sensitivity Sweep for `cross_uv_pool_motif` ($\alpha \cdot \text{UV-Pool} + (1 - \alpha) \cdot \text{MOTIF}$)
| $\alpha_{\text{UV}}$ | VCF `AUC_poi` | VCF `BA` | DF-TIMIT HQ `BA` | DF-TIMIT LQ `BA` |
| :---: | :---: | :---: | :---: | :---: |
| `0.00` *(pure `motif_pure`)* | 98.94 | 95.62 | 99.92 | 99.53 |
| `0.25` | 99.09 | 96.09 | **100.00** | 99.92 |
| **`0.50` *(equal weight, zero tuning)*** | 99.19 | **96.27** | **100.00** | **100.00** |
| `0.75` | **99.23** | 96.09 | **100.00** | **100.00** |
| `1.00` *(pure `temporal_pool`)* | 99.22 | 95.18 | 98.59 | 98.75 |

**Key findings from Stage 10:**
- **Strict cross-modal synergy without any tuning or VCF training:** Equal-weight **`cross_uv_pool_motif`** ($\alpha = 0.50$) outperforms **both** single-modality endpoints (`motif_pure` and `temporal_pool`) on **every single dataset** in global `BA` and `AUC`:
  - **VCF:** **`96.27%` global `BA`** (`+0.65` pts over `motif_pure`, `+1.09` pts over `temporal_pool`), **`99.15%` dataset `AUC`** (#1 overall), and **`2.82%` `BA_gap`** (lowest full-system calibration gap on VCF; `92.73%` global `BA` on `c40` and `92.61%` on `270×480`).
  - **DF-TIMIT HQ & LQ (`crf40`):** **`100.00%` on every single metric** (`AUC_poi`, `BA_poi`, global `AUC`, global `BA`, `BA_gap = 0.00%`) across all 1,600 zero-shot videos — zero errors under a single shared threshold even at `crf40`.
  - **Overall Mean:** **#1 Mean Dataset `AUC` (`99.72%`)**, **#1 Mean Dataset `BA` (`98.76%`)**, and **#1 Mean `BA_gap` (`0.94%`)** — the only method achieving sub-1% cross-subject calibration error across all 3 benchmarks, while being **100% zero-shot** (no VCF training).
- **Why `cross_uv_pool_motif` beats `cross_uv_cls_motif` on global `BA`:** Both `temporal_pool` (frozen CUPID ViT-MAE) and `motif_pure` were trained on ~5,994 VoxCeleb2 identities, yielding mutually well-calibrated LOO z-scores; by contrast, `temporal_cls_75f` was trained on 112 VCF identities, though fusing it with MOTIF still cuts its DF-TIMIT `BA_gap` by **~5×** (`3.44% → 0.70%` HQ, `3.75% → 0.62%` LQ).

---

### 5.7 Regional UV Patch Ablation: Eyes vs. Mouth vs. Global (`Notebook 11`)

To evaluate which local canonical UV region carries the strongest discriminative signal for face-swap deepfake detection, we extracted a separate eye-region cache (`rows [3, 5], cols [2, 11]` = 30 patches covering both eyes and eyebrows on the $14 \times 14$ UV grid, visually verified in Notebook `11`, `0` failures across all `3,072` VCF + `960` HQ + `960` LQ videos) and trained **`temporal_eyes_75f`** under the exact same real-only protocol as `temporal_mouth_75f` (`best val_loss = 1.9797` at epoch 13, early stop epoch 28), alongside zero-train **`temporal_pool_eyes`** and multi-region UV fusions:

| Model | VCF `AUC_poi` / `BA` | DF-TIMIT HQ `AUC_poi` / `BA` | DF-TIMIT LQ `AUC_poi` / `BA` | **Mean `AUC_poi`** | **Mean `BA_poi`** | **Mean `AUC`** | **Mean `BA`** | **Mean `BA_gap` ↓** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`temporal_cls_75f`** *(Global)* | 99.36 / 94.88 | 100.00 / 96.56 | 99.97 / 96.17 | 99.78 | 99.58 | 99.07 | 95.87 | 3.71 |
| **`temporal_mouth_75f`** *(Mouth)* | 99.06 / 93.88 | 99.81 / 90.78 | 97.31 / 86.09 | 98.73 | 98.48 | 95.53 | 90.25 | 8.22 |
| **`temporal_eyes_75f`** *(Eyes)* | 99.26 / 92.93 | 100.00 / 92.50 | 99.41 / 87.66 | 99.56 | 99.24 | 96.47 | 91.03 | 8.22 |
| **`temporal_pool`** *(Zero-Train Global)* | 99.22 / 95.18 | 100.00 / **98.59** | **100.00 / 98.75** | 99.74 | **99.71** | **99.63** | **97.51** | **2.20** |
| **`temporal_pool_eyes`** *(Zero-Train Eyes)* | 99.05 / 94.88 | 100.00 / 96.80 | 100.00 / 96.41 | 99.68 | 99.64 | 98.13 | 96.03 | 3.61 |
| **`fusion_cls_mouth_75f`** *(Global + Mouth)* | 99.25 / 95.36 | 100.00 / 96.72 | 99.75 / 94.53 | 99.67 | 99.52 | 98.68 | 95.54 | 3.99 |
| **`fusion_cls_eyes_75f`** *(Global + Eyes)* | **99.41** / 94.97 | 100.00 / 96.25 | 99.97 / 94.92 | **99.79** | 99.63 | 98.74 | 95.38 | 4.25 |
| **`fusion_cls_mouth_eyes_75f`** *(3-Branch)* | 99.36 / **95.44** | 100.00 / 96.80 | 99.91 / 94.61 | 99.76 | 99.63 | 98.57 | 95.62 | 4.01 |

**Key findings from Stage 11 (Regional UV Ablation):**
- **Eyes outperform Mouth across all 3 benchmarks on face-swap detection:** **`temporal_eyes_75f`** beats `temporal_mouth_75f` by **+0.83% Mean `AUC_poi`** (`99.56%` vs. `98.73%`), **+0.94% Mean `AUC`** (`96.47%` vs. `95.53%`), and **+0.78% Mean `BA`** (`91.03%` vs. `90.25%`), with the largest advantage on zero-shot compressed **DF-TIMIT LQ (`crf40`)** (`99.41%` vs. `97.31%` `AUC_poi`, `+4.00%` global `AUC`). This aligns with our visual UV residual maps (Section 5.5), where face-swap artifacts concentrate strongly around the eyebrows/periocular boundary, whereas the mouth undergoes larger articulation variance during speech.
- **New #1 per-POI discrimination via Global + Eyes fusion:** **`fusion_cls_eyes_75f`** achieves the highest **`AUC_poi`** of any model in the entire project on VCF (**`99.41%`**) and across all 3 benchmarks (**`99.79%` Mean `AUC_poi`**), while the 3-branch **`fusion_cls_mouth_eyes_75f`** reaches the highest VCF global **`BA`** among all pure-UV models (**`95.44%`**, `BA_gap = 3.60%`).
- **Regional confirmation of the zero-train `temporal_pool` finding:** Zero-train **`temporal_pool_eyes`** outperforms the trained **`temporal_eyes_75f`** Transformer by **+5.00% Mean global `BA`** (`96.03%` vs. `91.03%`) and cuts `Mean BA_gap` by more than half (`8.22% → 3.61%`), independently confirming that parameter-free temporal averaging of frozen VoxCeleb2-pretrained UV tokens preserves far better cross-dataset calibration than a 112-ID VCF-trained Transformer.

---

## 6. Key Scientific Takeaways and Discussion

1. **General (Non-POI) detectors collapse under video-conferencing degradations, validating the POI paradigm:**
   - While spatio-temporal **`LipForensics`** performs strongly on clean studio **DF-TIMIT HQ (`96.94%` `AUC_poi`)**, heavy H.264 **`crf40` compression** causes a catastrophic **`-37.94`-point collapse** (`59.00%` `AUC_poi`, `56.09%` `BA`). On real-world video-call **VCF**, `LipForensics` drops to **`63.12%` `AUC_poi`** overall (`70.27%` `raw` → `63.45%` `c23` → **`52.54%` `c40`**), and spatial **`EfficientNet-B0 (FF++ c23)`** stays near chance across all three benchmarks (`52.68%` VCF, `57.34%` HQ, `54.78%` LQ).
   - By contrast, all POI methods maintain **`96.4% – 100.0%` `AUC_poi`** even under `c40`, `270×480`, and virtual backgrounds — outperforming `LipForensics` by **+36.2 points on VCF overall**, **+47.0 points on VCF `c40`**, and **+41.0 points on DF-TIMIT LQ**.
2. **Our CUPID+MOTIF hybrid outperforms BOTH official `cupid_single` and official `motif_pure` on VCF `AUC_poi` and overall `Mean AUC_poi`:**
   - On VCF, **`temporal_cls_75f` (`99.36%`)**, **`fusion_cls_mouth_75f` (`99.25%`)**, and **`temporal_pool` (`99.22%`)** all beat both official **`cupid_single` (`96.44%`)** and official **`motif_pure` (`98.94%`)**.
   - Across all 3 benchmarks (`VCF`, `DF-TIMIT HQ`, `DF-TIMIT LQ`), **`temporal_cls_75f`** achieves the **#1 `Mean AUC_poi` (`99.78%`)**, while **`temporal_pool`** achieves the **#1 `Mean BA_poi` (`99.71%`)**.
2. **Canonical UV mouth texture (`temporal_mouth_75f`) dramatically outperforms pure 3D lip geometry (`motif_mouth`) under video-call degradations:**
   - On VCF overall, our **`temporal_mouth_75f`** reaches **`99.06%` `AUC_poi` / `93.88%` `BA`** versus MOTIF's 3D-vertex **`motif_mouth`** at **`92.80%` `AUC_poi` / `86.28%` `BA`** (**+6.26% `AUC_poi`, +7.60% `BA`**).
   - Under the harshest compression (**`c40`**), `motif_mouth` drops to **`85.42%` `AUC_poi`**, whereas our UV-texture **`temporal_mouth_75f`** achieves **`99.50%` `AUC_poi`** (**+14.08%**) — the highest `c40` score of any model! Similarly, on virtual background **`th-ob`**, `temporal_mouth_75f` hits **`100.00%`** vs `motif_mouth`'s **`84.79%`** (**+15.21%**). This confirms that canonical UV texture is far more resilient than dense 3D lip-vertex geometry when video streams are heavily compressed or low-resolution.
3. **2-Branch UV Fusion (`fusion_cls_mouth_75f`) improves VCF calibration over both individual UV branches:**
   - On VCF, fusing `temporal_cls_75f` + `temporal_mouth_75f` raises shared-threshold **`BA`** to **`95.36%`** and reduces **`BA_gap`** to **`3.60%`** (beating both individual branches and `temporal_pool`).
4. **Effect of training scale on cross-dataset threshold calibration (`BA` / `BA_gap`):**
   - While our `temporal_cls_75f` achieves near-perfect zero-shot per-POI ranking on DF-TIMIT (**`100.00%` HQ / `99.97%` LQ `AUC_poi`**), official **`motif_pure`** achieves tighter shared-threshold **`BA`** (**`95.62%`** on VCF, **`99.92%` / `99.53%`** on DF-TIMIT HQ/LQ) because its Temporal Transformers were pretrained on **5,994 diverse VoxCeleb2 identities** (~50× more identities than our 112 VCF training identities).
   - Likewise, **`temporal_pool`** (zero VCF-trained parameters, relying solely on CUPID's 5,994-ID pretrained ViT-MAE + MOTIF whitening/LOO) retains **`100.00%` `AUC_poi` / `98.75%` `BA`** on DF-TIMIT LQ, confirming that training the Temporal Transformer on a larger multi-identity real corpus (e.g., DeepSpeak v2 or a VoxCeleb2 subset) is the main lever to close the cross-dataset `BA` calibration gap.
5. **Why `temporal_pool` is so strong — and the most principled architectural direction:**
   - **What actually drives the gain on video-call face-swaps:** Combining visual inspection of `spatiotemporal_0296bcc0.mp4` with the `temporal_pool` control ablation shows that **most of the `+2.8%` `AUC_poi` / `+5.0%` dataset `AUC` jump over `cupid_single`** comes from **dense temporal aggregation (250 frames vs. 10) + MOTIF per-POI whitening & LOO calibration**, because canonical UV unwrapping removes most geometric motion before the Temporal Transformer ever sees the sequence. Remarkably, this zero-training **`temporal_pool`** pipeline runs **14.8% faster than official `motif_pure` (`4.73 s` vs. `5.56 s`)** while beating both official `cupid_single` and `motif_pure` on VCF (`99.22%` `AUC_poi`) and achieving the **#1 `Mean BA_poi` (`99.71%`)** across all 3 benchmarks.
   - **Faster & more predictable than official `motif_pure`:** on a single NVIDIA L4, our full 2-branch **`fusion_cls_mouth_75f` (`4.76 ± 0.66 s`, `2.10×` real-time)** is **14.4% faster**, has **~2× lower variance**, and **43% lower worst-case latency** (`6.08 s` vs. `10.61 s`) than official **`motif_pure` (`5.56 ± 1.28 s`, `1.80×` real-time)**. Both 12-layer Temporal Transformers + whitening/LOO/fusion add only **`23.5 ms` (0.49% of total runtime)** on top of the UV+CUPID frontend.
   - **Window latency (`75f` vs `25f`):** 3-second windows (`75f`) consistently beat 1-second windows (`25f`) on both VCF (`99.36%` vs `98.90%` `AUC_poi`) and DF-TIMIT (`100.00%` vs `99.94%`), while `25f` remains a strong low-latency trade-off (`99.59%` `Mean AUC_poi` at 3× lower initial decision latency).
   - **True Cross-Modal Fusion (`UV Appearance + 3DMM Dynamics`) achieves the best overall system performance with zero VCF training:** Confirmed in Stage 10 (`Notebook 10`), equal-weight late fusion **`cross_uv_pool_motif`** (`0.5 × temporal_pool + 0.5 × motif_pure`) exhibits strict synergy over both parent modalities — reaching **#1 VCF global `BA` (`96.27%`)**, **#1 VCF dataset `AUC` (`99.15%`)**, **perfect `100.00%` global `BA` / `0.00%` `BA_gap` on both DF-TIMIT HQ and LQ (`crf40`)**, and **#1 Mean Dataset `BA` (`98.76%`) / Mean `BA_gap` (`0.94%`)**. Future evaluation on **DeepSpeak v2** (once access is granted) will test this cross-modal synergy on **Lip-Sync** and **Reenactment** manipulations.

---

## 7. File Map and Reproducibility

- **Configs:** `configs/default.yaml`, `configs/ablations/{global_cls_75f, mouth_patches_75f, eye_patches_75f, window_25f}.yaml`
- **Modular package:**
  - `src/data/` (`datasets.py`, `sampling.py`, `cache_dataset.py`)
  - `src/frontend/uv_extractor.py`
  - `src/models/` (`cupid_encoder.py`, `temporal_transformer.py`, `losses.py`, `baselines.py`)
  - `src/eval/` (`matching.py`, `metrics.py`, `plotting.py`, `interpretability.py`)
- **CLI entrypoints:** `scripts/extract_cache.py`, `scripts/train_temporal.py`, `scripts/evaluate_poi.py`, `scripts/evaluate_motif_baseline.py`, `scripts/evaluate_general_baselines.py`, `scripts/evaluate_cross_modal_fusion.py`, `scripts/prepare_dftimit.py`, `scripts/benchmark_inference_time.py`, `scripts/visualize_interpretability.py`
- **Colab notebooks:** `notebooks/01_setup_and_smoke_test.ipynb` → `11_eyes_uv_ablation.ipynb`
- **Google Drive outputs (`.../Videocall-Deepfake-Detection/`):**
  - Caches & splits: `cache/{vcf_dataset, vcf_dataset_eyes, dftimit_hq, dftimit_hq_eyes, dftimit_lq, dftimit_lq_eyes}/`
  - Checkpoints: `checkpoints/{temporal_cls_75f, temporal_mouth_75f, temporal_eyes_75f, temporal_cls_25f}/{best.pt, history.json, resolved_config.yaml}`
  - Results & plots: `results/{vcf_dataset, dftimit_hq, dftimit_lq}/`, `results/vcf_dataset/inference_benchmark.csv`, `results/vcf_dataset/interpretability/`, `results/cross_modal_fusion_summary.csv`, `results/cross_modal_fusion_alpha_sweep.csv`, and master table `results/all_datasets_summary.csv`
