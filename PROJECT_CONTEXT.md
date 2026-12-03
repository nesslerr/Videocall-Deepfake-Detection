# Project #M1: Deepfake Detection in Video Conferencing — Agent Context

## 1. Project Overview

This project implements a Person-of-Interest (POI) deepfake detection pipeline tailored for video conferencing environments, designed to run cleanly on **Google Colab** (with **Google Drive** persistence) and built with **Antigravity** to cover the full pipeline end-to-end: per-frame UV extraction via 3DDFA-V3, frozen CUPID ViT-MAE embedding extraction, **temporal sequence modeling (Temporal Transformer)**, and POI evaluation across video conferencing benchmarks.

* **Core Design Principle:** Combine visual identity representations in normalized UV texture space from **CUPID** (which normalizes pose and expression and preserves appearance/residual interpretability, but processes frames independently without temporal dynamics) with **temporal sequence modeling** inspired by **MOTIF** (which models temporal dynamics via a Temporal Transformer on real videos only, but discards visual/UV texture).
* **Honest Hypothesis & Scope:** Rather than assuming temporal UV modeling is a guaranteed win over single-frame CUPID or geometric temporal baselines, treat temporal UV modeling (and window length / frame sampling / mouth-region focus) as an explicit hypothesis to test empirically—accounting for 3DDFA-V3 fitting jitter, variable/low frame rates (e.g., resampling by timestamp / fixed FPS), compression, and inference latency.

## 2. End-to-End Pipeline & Technical Specifications

### Stage 1: Timestamp-Aware Sampling & Per-Frame UV Extraction (`3DDFA-V3`)

* **Reference Repo & Weights:** `polimi-ispl/CUPID`, `cupid_mae.pth`, and **3DDFA-V3** assets for 3DMM fitting and canonical 2D UV texture unwrapping.
* **Frame Rate & Window Handling:** Support timestamp-based sampling / fixed FPS normalization (e.g., 25 FPS) and configurable window lengths / strides to avoid frame-rate mismatch between reference clips and test videos (e.g., 60 FPS vs. 30 FPS or variable conferencing FPS).
* **Per-Frame Extraction:** Detect/align the face crop, fit 3DDFA-V3, and unwrap facial appearance onto canonical UV texture maps $I_{\text{UV}}$.
* **Resilient Error Logging:** Low resolutions (`270p`), heavy compression (`c40`), virtual/blurred backgrounds, or head turns can cause detection or fitting failures. Log failed/skipped frames without crashing batch runs.

### Stage 2: Frozen CUPID Encoder & Offline Feature Caching

* **Encoder Mode:** Run CUPID's ViT-based MAE encoder in `eval()` mode with `torch.no_grad()` on **full UV texture maps without MAE masking** (do not feed raw frame-difference images into the frozen UV encoder).
* **Caching & Telemetry:** Cache extracted embeddings/tokens (global `[CLS]` and/or localized UV patch tokens such as the mouth region, plus frame indices and metadata) on Google Drive. Log extraction throughput, encoder latency, and frame-level coverage across resolutions and compression tiers.

### Stage 3: Temporal Sequence Modeling (Temporal Transformer)

* **Real-Only POI Paradigm:** Train temporal sequence models exclusively on **real videos** (no deepfake training samples, no target POI data leakage), preserving open-set / POI-agnostic generalization.
* **Sequence Inputs & Ablations:** Model sequences of cached UV embeddings (e.g., global tokens vs. mouth-region UV patches, across different window lengths / frame-sampling budgets) using a **Temporal Transformer** (and/or lightweight temporal pooling/baselines for comparison).
* **POI Verification at Test Time:** Enroll each POI using pristine reference clips ($\mathcal{D}_{\text{ref}}$) and score test videos against the POI's reference representations using similarity/distance metrics and decision thresholds.

## 3. Datasets

### Dataset 1: `faridlab/deepspeak_v2` (Hugging Face)

* **Scope:** Large webcam real and deepfake dataset (>40 GB / >52 hours) covering face-swap (FaceFusion, INSwapper, SimSwap), reenactment/avatar (LivePortrait, HelloMeme, Memo), and lip-sync (Diff2Lip, LatentSync).
* **Fields & Hygiene:** Inspect `video-file`, `type` (`"real"` or `"fake"`), and identity/manipulation metadata. Shuffle/group properly and avoid shortcut leakage on filenames, session IDs, or codec artifacts.

### Dataset 2: `mirmashel/vcf_dataset` (Video Conference DeepFakes)

* **Structure:** `{compression}/{gen_method}/{resolution}/{background_type}/{video_name}.mp4`
* **Axes:**
  * `compression`: `raw`, `c23`, `c40` (H.264)
  * `gen_method`: `targets` (real), `deeplivecam`, `deeplivecam_enhance`, `simswap_224`, `simswap_512`
  * `resolution`: `1080x1920`, `540x960`, `360x640`, `270x480`
  * `background_type`: `th`, `th-bb`, `th-m`, `th-ob`

## 4. Evaluation Protocol & Metrics

Because POI detectors output continuous similarity/anomaly scores rather than fixed `[0, 1]` probabilities:

* **AUC:** Area Under the ROC Curve.
* **Balanced Accuracy (BA):**

  $$
  \text{BA}(\tau) = \frac{\text{TPR}(\tau) + \text{TNR}(\tau)}{2}, \quad \text{BA}_{\max} = \max_{\tau} \text{BA}(\tau)
  $$

  * Report **per-POI** ($\text{BA}_{\text{poi}}$: threshold sweep per subject, then averaged) and **dataset-level** ($\text{BA}$: single shared threshold).
* **Stratified Breakdown & Efficiency:** Report metrics across **resolution**, **H.264 compression (`raw` / `c23` / `c40`)**, **background type**, and **manipulation type** (face-swap, lip-sync, avatar), alongside per-video inference time and frame coverage.

## 6. Execution Plan with Antigravity & Colab

1. **Setup & Smoke Test:** Configure Google Drive persistence, `polimi-ispl/CUPID` (`cupid_mae.pth`), 3DDFA-V3, and dataset access; run a small end-to-end check on a few real/fake clips to validate UV maps, shapes, and caching.
2. **UV & CUPID Embedding Cache:** Run resumable batch extraction of UV maps and frozen CUPID embeddings on `faridlab/deepspeak_v2` and `mirmashel/vcf_dataset` with coverage and timing logs saved to Drive.
3. **Temporal Transformer & Ablations:** Train the real-only Temporal Transformer over cached UV embedding sequences, compare against single-frame/pooled CUPID baselines and window/sampling/patch ablations, and track latency.
4. **Evaluation & Deliverables:** Compute AUC and $\text{BA}_{\max}$ ($\text{BA}_{\text{poi}}$ and dataset-level $\text{BA}$) across all conferencing slices and generate plots/tables for the report and presentation.