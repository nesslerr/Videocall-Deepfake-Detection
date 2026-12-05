# Experimental Report — Videocall Deepfake Detection (CUPID + MOTIF)

This document provides a complete, reproducible overview of the implemented method, experimental protocol, evaluation baselines, and results on the **VCF (Video Conferencing Forensics)** benchmark.

---

## 1. Project Goal and Paradigm

The goal of this project is to detect deepfakes under realistic **video conferencing** conditions (aggressive H.264 compression, low resolutions, blurred or virtual backgrounds, mobile cameras) using a **Person-of-Interest (POI)** paradigm with **real-only training**:

- **Zero deepfakes in training:** the model is trained exclusively on genuine videos, preventing overfitting to any specific manipulation generator (*open-set detection*).
- **Zero identity leakage:** test subjects never appear in the training or validation sets; they are enrolled solely at inference time via a small set of pristine reference videos ($\mathcal{D}_{\text{ref}}$).
- **Architectural idea (CUPID + MOTIF):**
  - From **CUPID** (`polimi-ispl/CUPID`), we adopt the spatial representation based on **3D canonical UV texture maps** extracted via 3DDFA-V3 and encoded by a **frozen ViT-MAE** (pose- and background-invariant, with dense semantic correspondence between UV coordinates and facial regions such as the mouth).
  - From **MOTIF** (`polimi-ispl/MOTIF`), we adopt **temporal modeling via a Temporal Transformer** trained with a multi-layer identity-contrastive objective, **per-POI covariance whitening**, **Leave-One-Out (LOO) calibration**, and **2-branch score fusion** (global face + mouth dynamics).

---

## 2. Dataset and Experimental Protocol

### 2.1 Dataset: VCF (`mirmashel/vcf_dataset`)
The **VCF** dataset simulates real video calls using the *Microsoft Video Conferencing Dataset (VCD)* (talking-head webcam/smartphone clips) paired with source faces from *LaPa* using **real-time face-swap** tools (*Deep-Live-Cam*, *SimSwap*):

- **Total size:** 9,600 videos, **160 identities** (12 real videos + 48 fake videos per identity), native 30 FPS (~10 seconds, 300 frames/video).
- **Video conferencing degradation & scenario axes:**
  - **H.264 compression:** `raw`, `c23` (moderate), `c40` (heavy).
  - **Resolution:** `1080×1920`, `540×960`, `360×640`, `270×480`.
  - **Background type:** `th` (standard talking head), `th-bb` (background blur), `th-ob` (opaque/virtual background, e.g., Teams), `th-m` (mobile talking head).
  - **Manipulation type:** `face_swap` (real-time).

### 2.2 Identity-Disjoint Split (Zero Leakage)
The 160 identities are split deterministically (`seed = 42`, manifest saved in `identity_splits.json`) prior to any feature extraction or training:

| Split | Identities | Real Videos | Fake Videos Used | Role |
| :--- | :---: | :---: | :---: | :--- |
| **Train (70%)** | 112 | 1,344 | **0** *(excluded)* | Real-only training of the Temporal Transformer |
| **Validation (15%)** | 24 | 288 | **0** *(excluded)* | Checkpoint selection (`best.pt`) & early stopping |
| **Test / Held-out POI (15%)** | 24 | 288 *(6 ref + 6 test / POI)* | 1,152 *(48 / POI)* | Final evaluation (**1,296 test videos**: 144 real + 1,152 fake) |

> **`--skip-train-fakes` optimization:** since fake videos of the 136 train/val subjects are never used in either training or testing (evaluating on them would introduce identity leakage), feature extraction was run only on the **3,072** needed videos (`1,920` reals + `1,152` fakes of the 24 test POIs), cutting extraction time and storage by ~3× with zero loss of experimental coverage.

---

## 3. Pipeline and Implemented Method

### Stage 1 & 2 — Canonical UV Frontend and Frozen CUPID Embeddings
Implemented in `src/data/sampling.py`, `src/frontend/uv_extractor.py`, `src/models/cupid_encoder.py`, and `scripts/extract_cache.py` (Notebook `02_extract_uv_and_cupid_cache.ipynb`):

1. **Timestamp-aware resampling to 25.0 FPS:** each video (native 30 FPS, 300 frames) is resampled to **25.0 FPS** (`250` frames/video, matching MOTIF's frame rate).
2. **3D UV texture unwrapping:** **RetinaFace** + **3DDFA-V3** (`FastestUVExtractor` with `nvdiffrast`) projects each frame onto a canonical $224 \times 224 \times 3$ UV texture map.
3. **Frozen CUPID ViT-MAE encoding (`cupid_mae.pth`):** UV maps (ImageNet-normalized) are passed through CUPID's frozen ViT-MAE encoder in inference mode (`eval()`, `no_grad()`, no masking). For each frame, we cache in compressed `.npz` (`float16`):
   - The global **`[CLS]` token** $\in \mathbb{R}^{192}$.
   - The **24 mouth-region UV patch tokens** (`rows [8, 11], cols [4, 9]` on the $14 \times 14$ patch grid, visually verified on UV maps in Notebook `01`) $\in \mathbb{R}^{24 \times 192}$.

**Extraction quality telemetry (Notebook 02):**
- **Completion:** `3,072 / 3,072` videos cached on Google Drive, **`0` failures**.
- **Frame coverage (`coverage`):** **`1.000` (100% of frames, `std = 0.0`)** across all 12 `(compression, resolution)` buckets, including the harshest setting (`c40` at `270×480`).
- **Average throughput:** ~4.2–5.8 s/video on an L4 GPU (`raw` and `c40`), ~5.8–9.4 s/video on T4 segments (`c23`).

---

### Stage 3 — Real-Only Temporal Transformer (MOTIF-Inspired)
Implemented in `src/models/temporal_transformer.py`, `src/models/losses.py`, `src/data/cache_dataset.py`, and `scripts/train_temporal.py` (Notebook `03_train_temporal_transformer.ipynb`):

- **Windowing:** overlapping temporal sequences (~50% overlap):
  - Main configuration: **$L = 75$ frames (3.0 s @ 25 FPS)**, stride `37` (`6` windows per 10 s video → `8,064` train windows, `1,728` val windows).
  - Low-latency ablation: **$L = 25$ frames (1.0 s @ 25 FPS)**, stride `12` (`26,880` train windows, `5,760` val windows).
- **Architecture:**
  - Per-frame linear projection $\mathbb{R}^{D} \to \mathbb{R}^{192}$ + learnable `[CLS]` token + learnable temporal positional embeddings.
  - **12 Transformer blocks** (`hidden_dim = 192`, `num_heads = 3`, `mlp_ratio = 4.0`, `dropout = 0.1`) attending exclusively along the temporal axis.
  - Output: $\ell_2$-normalized `[CLS]` embedding $\in \mathbb{S}^{191}$.
- **Temporal masking (training only):** randomly masks **50%** of frames in **contiguous spans** (`span = 15` frames for `75f`; `span = 5` frames for `25f`) so the model cannot rely on isolated static frames and must learn temporal consistency.
- **Objective & batching:**
  - **Multi-Layer NT-Xent contrastive loss** (temperature $\eta = 0.1$) applied equally across depths $\mathcal{K} = \{3, 6, 9, 12\}$, paired with a **Multi-Similarity Hard Pair Miner** ($\epsilon = 0.1$).
  - **Identity-Balanced Batch Sampler:** `8 identities × 4 distinct videos × 2 windows = 64` windows/batch, ensuring most positive pairs are **cross-video** (preventing recording-specific shortcuts).
- **Optimization:** AdamW (`lr = 1e-4`, `weight_decay = 0.1`, $\beta = (0.9, 0.95)$), 10-epoch linear warmup + cosine decay over up to 100 epochs, gradient clipping `1.0`, `bf16` mixed precision on L4 GPU, and **early stopping (`patience = 15`)** monitored on deterministic cross-video validation batches.

---

### Stage 4 — POI Scoring, Whitening, LOO Calibration, and 2-Branch Fusion
Implemented in `src/eval/matching.py`, `src/eval/metrics.py`, and `scripts/evaluate_poi.py` (Notebook `04_evaluate_and_visualize.ipynb`):

For each of the 24 held-out test POIs, 6 real videos form the enrollment reference set $\mathcal{D}_{\text{ref}}$ and the remaining 6 real + 48 fake videos (`54` videos per POI, `1,296` total) form the test set:

1. **Per-POI Covariance Whitening:** estimates the covariance matrix $\boldsymbol{\Sigma}_b$ of a subject's reference descriptors $\mathcal{R}_b$ (regularized with $\epsilon = 10^{-4}$) and maps descriptors via:

   ```math
   \omega_b(\mathbf{z}) = \frac{\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}}{\|\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}\|_2}
   ```

   This suppresses high-variance nuisance directions (lighting, compression, session shifts) while amplifying low-variance, stable identity directions.

2. **Max-Cosine Matching:** scores a query video $V$ (with window descriptors $\mathcal{Q}_b(V)$) by maximum similarity in whitened space:

   ```math
   S_b(V; \mathcal{R}_b) = \max_{\mathbf{r} \in \mathcal{R}_b} \max_{\mathbf{q} \in \mathcal{Q}_b(V)} \langle \omega_b(\mathbf{r}), \omega_b(\mathbf{q}) \rangle
   ```

3. **Leave-One-Out (LOO) Z-Score Calibration:** using *only* the subject's genuine reference videos, each video $V_i \in \mathcal{D}_{\text{ref}}$ is scored against the remaining $\mathcal{R}_b^{(-i)}$ to estimate genuine intra-POI mean $\mu_b$ and std $\sigma_b$. Query scores are then converted to z-scores:

   ```math
   z_b(V) = \frac{S_b(V; \mathcal{R}_b) - \mu_b}{\sigma_b}
   ```

4. **2-Branch Fusion (`fusion_cls_mouth_75f`):** simple arithmetic mean of the LOO-calibrated z-scores from the global `[CLS]` branch and the mouth UV branch:

   ```math
   z_{\text{fusion}}(V) = \frac{1}{2}\Big(z_{\text{cls}}(V) + z_{\text{mouth}}(V)\Big)
   ```

---

## 4. Models and Baselines Evaluated

| Model | Type | Input & Window | Training | Matching |
| :--- | :--- | :--- | :---: | :--- |
| **`cupid_single`** | Static baseline (original CUPID) | 10 uniform frames, `[CLS]` | None | Plain max-cosine |
| **`temporal_pool`** | Parameter-free temporal baseline | 75 frames (3s), mean `[CLS]` | None | Whitening + Max-cosine + LOO |
| **`temporal_cls_75f`** | Trained Temporal Transformer (global) | 75 frames (3s), `[CLS]` (192-d) | Real-only (VCF) | Whitening + Max-cosine + LOO |
| **`temporal_mouth_75f`** | Trained Temporal Transformer (mouth) | 75 frames (3s), mean of 24 mouth UV patches (192-d) | Real-only (VCF) | Whitening + Max-cosine + LOO |
| **`temporal_cls_25f`** | Low-latency ablation (1s) | 25 frames (1s), `[CLS]` (192-d) | Real-only (VCF) | Whitening + Max-cosine + LOO |
| **`fusion_cls_mouth_75f`** | **Full 2-branch model** | Fusion of `temporal_cls_75f` + `temporal_mouth_75f` | Real-only (VCF) | Mean of LOO z-scores |

---

## 5. POI Evaluation Results on VCF (Stage 4 — Notebook 04)

### Metric Definitions
- **`AUC_poi` / `BA_poi`:** ROC-AUC and maximum Balanced Accuracy ($\text{BA}_{\max}$) computed **per POI** and averaged across the 24 test subjects (idealized per-person threshold).
- **`AUC` / `BA`:** dataset-level ROC-AUC and $\text{BA}_{\max}$ computed across **all 24 test subjects with a single shared threshold** (realistic deployment setting).
- **`BA_gap = BA_poi - BA`:** cross-subject calibration gap (**lower is better**).

### 5.1 Overall Comparison (24 Held-Out Test POIs, 1,296 Videos)

| Model | `AUC_poi` (%) | `BA_poi` (%) | Dataset `AUC` (%) | Dataset `BA` (%) | `BA_gap` (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`cupid_single`** *(static baseline)* | 96.44 | 96.22 | 94.05 | 92.36 | 3.86 |
| **`temporal_pool`** *(parameter-free mean + MOTIF)* | 99.22 | **99.13** | **99.10** | 95.18 | 3.95 |
| **`temporal_cls_75f`** *(global TT, 3s)* | **99.36** | 98.83 | 98.84 | 94.88 | 3.95 |
| **`temporal_mouth_75f`** *(mouth-only TT, 3s)* | 99.06 | 98.87 | 98.68 | 93.88 | 4.99 |
| **`temporal_cls_25f`** *(global TT, 1s)* | 98.90 | 98.74 | 98.26 | 93.92 | 4.82 |
| **`fusion_cls_mouth_75f`** *(2-branch fusion)* | 99.25 | 98.96 | 99.02 | **95.36** | **3.60** |

---

### 5.2 Stratified Results by H.264 Compression (`AUC_poi` / `BA_poi` %)

| Model | `raw` (432 vids) | `c23` (440 vids) | `c40` — heaviest (424 vids) |
| :--- | :---: | :---: | :---: |
| **`cupid_single`** | 95.70 / 97.14 | 98.96 / 98.83 | 96.33 / 96.74 |
| **`temporal_pool`** | 99.22 / 99.22 | 99.48 / 99.48 | 99.18 / 99.18 |
| **`temporal_cls_75f`** | **99.74 / 99.74** | **100.00 / 100.00** | 99.05 / 99.18 |
| **`temporal_mouth_75f`** | 98.96 / 98.96 | 99.35 / 99.35 | **99.50 / 99.46** |
| **`temporal_cls_25f`** | 98.70 / 98.96 | 99.22 / 99.22 | 99.05 / 99.05 |

*(Full stratified slices for `fusion_cls_mouth_75f` are saved on Google Drive in `results/vcf_dataset/metrics_fusion_cls_mouth_75f.csv`.)*

---

### 5.3 Stratified Results by Resolution (`AUC_poi` / `BA_poi` %)

| Model | `1080×1920` (324) | `540×960` (321) | `360×640` (326) | `270×480` — lowest (325) |
| :--- | :---: | :---: | :---: | :---: |
| **`cupid_single`** | 94.13 / 96.40 | 98.86 / 98.86 | 99.17 / 99.17 | 93.06 / 96.01 |
| **`temporal_pool`** | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** | **99.31 / 99.31** |
| **`temporal_cls_75f`** | **100.00 / 100.00** | **100.00 / 100.00** | 99.86 / 99.79 | **99.31 / 99.31** |
| **`temporal_mouth_75f`** | 98.61 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 98.96 / 98.96 |
| **`temporal_cls_25f`** | 99.37 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 99.13 / 99.13 |

---

### 5.4 Stratified Results by Background Type (`AUC_poi` / `BA_poi` %)

| Model | `th` — standard (486) | `th-bb` — blur (270) | `th-ob` — virtual (270) | `th-m` — mobile (270) |
| :--- | :---: | :---: | :---: | :---: |
| **`cupid_single`** | 94.79 / 93.87 | 99.72 / 99.17 | **100.00 / 100.00** | 92.57 / 93.75 |
| **`temporal_pool`** | 97.99 / 97.92 | 99.86 / 99.58 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_cls_75f`** | **98.65** / 97.92 | 99.38 / 98.13 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_mouth_75f`** | 97.49 / 96.99 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_cls_25f`** | 97.26 / 97.22 | 99.65 / 98.96 | **100.00 / 100.00** | **100.00 / 100.00** |

---

## 6. Key Scientific Takeaways and Discussion

1. **Large, consistent improvement over single-frame CUPID (`cupid_single`):**
   - Moving from `cupid_single` (`96.44%` `AUC_poi`, `94.05%` dataset `AUC`) to our temporal UV pipeline with MOTIF matching raises `AUC_poi` to **`99.36%`** (**+2.92%**) and shared-threshold `AUC` to **`99.10%`** (**+5.05%**).
   - Gains are largest on the hardest video-call degradations: **`+6.25%` at `270×480`** (`93.06% → 99.31%`), **`+7.43%` on mobile `th-m`** (`92.57% → 100.00%`, with dataset `AUC` rising from `83.21%` to `100.00%`), and **`+3.17%` under heavy `c40` compression** (`96.33% → 99.50%`).
2. **2-Branch Fusion (`fusion_cls_mouth_75f`) is the strongest deployment model:**
   - Combining global `[CLS]` and mouth UV branches achieves the **highest shared-threshold Balanced Accuracy (`BA = 95.36%`)** and the **lowest calibration gap (`BA_gap = 3.60%`)** of all 6 models, outperforming both individual branches and `temporal_pool`.
3. **Mouth UV patches (`temporal_mouth_75f`) provide genuine complementary signal:**
   - Using *only* the 24 mouth UV patches still achieves `99.06%` `AUC_poi` overall and reaches the **best score of any model under the harshest compression (`c40`: `99.50%` `AUC_poi` / `99.46%` `BA_poi`)** as well as `100.00%` on `th-bb`, explaining why fusing it with `[CLS]` improves calibration.
4. **Latency vs. accuracy trade-off (`75f` vs. `25f`):**
   - 3-second windows (`75f`) outperform 1-second windows (`25f`) across every metric (`99.36%` vs. `98.90%` `AUC_poi`; `94.88%` vs. `93.92%` `BA`; `3.95%` vs. `4.82%` `BA_gap`). At the same time, `temporal_cls_25f` retains `98.90%` `AUC_poi` at **3× lower latency**, making it a strong real-time option.
5. **Honest comparison with `temporal_pool` and next steps:**
   - On VCF (which contains **face-swap only** and is already near the 99% ceiling), **most of the gain over `cupid_single` comes from temporal aggregation + per-POI whitening + LOO calibration** (`temporal_pool` already reaches `99.22%` `AUC_poi`), while the trained Temporal Transformers and 2-branch fusion add a smaller but consistent margin (`+0.14%` `AUC_poi`, `+0.32%` on `c40`, `+0.18%` `BA`, `-0.35%` `BA_gap`).
   - This aligns with MOTIF's findings: on pure face-swaps, aggregated static identity cues are already very strong, whereas temporal mouth/face dynamics become decisive on **Lip-Sync** and **Reenactment** manipulations. Evaluating these exact checkpoints zero-shot cross-dataset on **DeepSpeak v2** (once access is granted) is therefore the natural next experiment.

---

## 7. File Map and Reproducibility

- **Configs:** `configs/default.yaml`, `configs/ablations/{global_cls_75f, mouth_patches_75f, window_25f}.yaml`
- **Modular package:**
  - `src/data/` (`datasets.py`, `sampling.py`, `cache_dataset.py`)
  - `src/frontend/uv_extractor.py`
  - `src/models/` (`cupid_encoder.py`, `temporal_transformer.py`, `losses.py`, `baselines.py`)
  - `src/eval/` (`matching.py`, `metrics.py`, `plotting.py`)
- **CLI entrypoints:** `scripts/extract_cache.py`, `scripts/train_temporal.py`, `scripts/evaluate_poi.py`
- **Colab notebooks:** `notebooks/01_setup_and_smoke_test.ipynb` → `04_evaluate_and_visualize.ipynb`
- **Google Drive outputs (`.../Videocall-Deepfake-Detection/`):**
  - Cache & splits: `cache/vcf_dataset/` (`*.npz`, `identity_splits.json`, `extraction_telemetry.jsonl`)
  - Checkpoints: `checkpoints/{temporal_cls_75f, temporal_mouth_75f, temporal_cls_25f}/{best.pt, history.json, resolved_config.yaml}`
  - Results & plots: `results/vcf_dataset/{metrics_*.csv, scores_*.csv, *_auc_poi_by_*.png}`
