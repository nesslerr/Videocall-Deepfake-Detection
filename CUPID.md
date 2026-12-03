# CUPID: Reconstructing UV Texture Maps for Interpretable Person-of-Interest Deepfake Detection

> **Source PDF:** `2606.20302v2.pdf` (arXiv:2606.20302v2 [cs.CV], 9 Jul 2026)  
> **Authors:** Giovanni Affatato, Sara Mandelli, Edoardo Daniele Cannas, Paolo Bestagini, Stefano Tubaro (DEIB, Politecnico di Milano)  
> **Official Code:** `polimi-ispl/CUPID`

---

## 1. Core Idea & Problem Setting

**CUPID** (*reConstructing UV texture maps for Person-of-Interest Deepfake detection*) is a **visual-only**, **Person-of-Interest (POI)** video deepfake detector that combines **3DMM-derived canonical UV texture maps** with a **ViT-based Masked Autoencoder (MAE)** trained with a **multi-layer identity-contrastive objective**.

### Constraints & Paradigm
- **Real-only training:** Trained exclusively on real videos (no deepfake samples during training).
- **Open-set manipulations:** Forgery techniques are unknown at training time.
- **POI-agnostic training:** No data from target POIs is seen during training; POIs are enrolled only at inference time via a small set of pristine reference videos $\mathcal{D}_{\text{ref}} = \{V_1, \dots, V_{N_{\text{vid}}}\}$.
- **No temporal modeling:** Frames are processed independently; UV space normalizes pose and expression, making per-frame identity descriptors largely redundant across time.

---

## 2. Input Representation: 3DMM & UV Texture Maps

1. **Face Detection & Alignment:** **RetinaFace** extracts and aligns face crops from uniformly sampled frames.
2. **3D Face Reconstruction:** **3DDFA-V3** fits a 3D Morphable Model (3DMM) to each aligned face image $\mathbf{I}$, estimating shape, scale, rotation, and translation parameters $\Theta = [s, \mathbf{R}, \mathbf{t}, \boldsymbol{\alpha}]$ and 2D projection $\mathbf{S}_{\text{2D}} = s\mathbf{T}\mathbf{R}\mathbf{S}(\boldsymbol{\alpha}) + \mathbf{t}$.
3. **Canonical UV Unwrapping:** Projects pixel color from $\mathbf{I}$ onto a canonical 2D UV coordinate space:
   $$[\mathbf{I}_{\text{UV}}]_{u,v} = [\mathbf{I}]_{x,y}, \quad \text{where } \text{UV}(u,v) = (x,y)$$
   - **Resolution:** $224 \times 224 \times 3$.
   - **Key property:** Dense semantic correspondence—specific UV coordinates always correspond to the same anatomical facial region (eyes, nose, mouth) regardless of pose, expression, or identity.
   - **Benefits:** Disentangles identity appearance from pose/expression, improves robustness to post-processing (compression, resizing), and enables spatially aligned pixel-wise interpretability maps.

---

## 3. Architecture Details

Built on an asymmetric **ViT-based Masked Autoencoder (MAE)**:

| Component | Specification |
| :--- | :--- |
| Input UV map | $224 \times 224 \times 3$ |
| Patch size | $16 \times 16$ non-overlapping patches |
| Token count ($M$) | $197$ tokens ($14 \times 14 = 196$ patch tokens + $1$ learnable `[CLS]` token) |
| Token dimension ($C$) | $192$ |
| Positional embeddings | Learnable |
| **Encoder** ($E$) | $L = 12$ Transformer blocks, $3$ attention heads per block, hidden dim $192$ |
| **Decoder** ($D$) | $4$ Transformer blocks, $3$ attention heads per block, hidden dim $192$ |
| Reconstruction head | Linear head predicting $3 \times 16^2 = 768$ RGB pixel values per patch |

- **During training:** Randomly masks $\rho = 0.5$ (50%) of input patches; encoder processes only visible tokens; decoder inserts learnable mask tokens and reconstructs the full UV map $\hat{\mathbf{I}}_{\text{UV}}$.
- **During deployment/inference:** **No masking is applied**—full UV texture maps are fed to the encoder to obtain last-layer token embeddings $\mathbf{Z}_i \in \mathbb{R}^{197 \times 192}$ and unit-norm `[CLS]` embeddings $\mathbf{z}_i \in \mathbb{R}^{192}$.

---

## 4. Training Objective & Configuration

### Joint Loss Function
$$\mathcal{L} = \tau \cdot \mathcal{L}_{\text{rec}} + (1 - \tau) \cdot \mathcal{L}_{\text{cont}} + \lambda \cdot \mathcal{L}_{\text{perc}}$$
with $\tau = 0.5$ and $\lambda = 0.1$.

1. **Masked Reconstruction Loss ($\mathcal{L}_{\text{rec}}$):** Per-pixel MSE (Frobenius norm squared) computed **only on masked patches** $\mathcal{M}$:
   $$\mathcal{L}_{\text{rec}} = \frac{1}{|\mathcal{M}|} \sum_{p \in \mathcal{M}} \left\| [\hat{\mathbf{I}}_{\text{UV}}]_p - [\mathbf{I}_{\text{UV}}]_p \right\|_F^2$$
2. **Multi-Layer Contrastive Loss ($\mathcal{L}_{\text{cont}}$):** NT-Xent loss applied to unit-norm `[CLS]` tokens $\mathbf{z}_k \in \mathbb{R}^{192}$ extracted from selected encoder layers $\mathcal{K} = \{3, 6, 9, 12\}$ with layer weights $\mathbf{w} = (0.1, 0.2, 0.3, 0.4)$ and temperature $t = 0.1$:
   $$\mathcal{L}_{\text{NT-Xent}}^{(k,a)} = -\frac{1}{|\mathcal{P}(a)|} \sum_{j \in \mathcal{P}(a)} \log \frac{\exp(\mathbf{z}_k^{(a)} \cdot \mathbf{z}_k^{(j)} / t)}{\sum_{m \in \mathcal{B} \setminus \{a\}} \exp(\mathbf{z}_k^{(a)} \cdot \mathbf{z}_k^{(m)} / t)}, \quad \mathcal{L}_{\text{cont}} = \sum_{a \in \mathcal{B}} \sum_{k \in \mathcal{K}} w_k \cdot \mathcal{L}_{\text{NT-Xent}}^{(k,a)}$$
   - Uses a **Multi-Similarity Miner** (margin $\epsilon = 0.1$) independently at each layer $k \in \mathcal{K}$ to mine hard positive/negative pairs.
3. **Perceptual Loss ($\mathcal{L}_{\text{perc}}$):** Suppresses MAE patch-boundary grid artifacts by computing mean $L_1$ distance between frozen **VGG-16** feature maps of $\hat{\mathbf{I}}_{\text{UV}}$ and $\mathbf{I}_{\text{UV}}$ at layers $\mathcal{F} = \{\text{conv1\_2}, \text{conv2\_2}, \text{conv3\_3}, \text{conv4\_3}\}$:
   $$\mathcal{L}_{\text{perc}} = \frac{1}{|\mathcal{F}|} \sum_{l \in \mathcal{F}} \left\| \phi_l(\hat{\mathbf{I}}_{\text{UV}}) - \phi_l(\mathbf{I}_{\text{UV}}) \right\|_1$$

### Training Data & Hyperparameters
- **Dataset:** **VoxCeleb2** ($224 \times 224$ face crops; 5,994 train IDs, 118 val IDs), **excluding the 500 identities used in FakeAVCeleb** to prevent identity leakage. Balanced by sampling **21 videos per identity**.
- **Batching:** $N_{\text{id}} = 8$ identities $\times N_{\text{vid}} = 5$ videos/ID $\times N_{\text{frm}} = 5$ frames/video $= 200$ UV maps per batch (shuffled). Each epoch samples a random **50% subset of identities**.
- **Optimizer:** AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.95$, base $\text{lr} = 10^{-4}$, weight decay $0.1$), cosine annealing with **10-epoch linear warmup**, gradient clipping max norm $1.0$. Up to 100 epochs with **early stopping** (patience 10 epochs).
- **Augmentations (Albumentations, per frame):**
  - $p = 0.3$: one of color jitter, Gaussian noise, or Gaussian blur.
  - $p = 0.5$: JPEG compression with quality $q \in [30, 90]$.

---

## 5. Inference, Scoring & Interpretability

### POI Enrollment & Similarity Scoring
1. **Reference Set ($\mathcal{D}_{\text{ref}}$):** $N_{\text{vid}} = 10$ pristine videos of the POI, uniformly sampling $N_{\text{frm}} = 10$ frames per video $\Rightarrow N_r = 100$ reference frames.
2. **Test Video ($V$):** Uniformly sample $N_t = 10$ frames (fixed budget, independent of video duration).
3. **Feature Extraction:** Pass full unmasked UV maps through the frozen encoder $E$ to get:
   - Full last-layer token embeddings: $\mathcal{R} = \{\mathbf{Z}_i^{\text{R}}\}_{i=1}^{N_r}$, $\mathcal{T} = \{\mathbf{Z}_j^{\text{T}}\}_{j=1}^{N_t}$ ($\in \mathbb{R}^{197 \times 192}$).
   - Unit-norm `[CLS]` embeddings: $\mathcal{R}_{\text{CLS}} = \{\mathbf{z}_i^{\text{R}}\}_{i=1}^{N_r}$, $\mathcal{T}_{\text{CLS}} = \{\mathbf{z}_j^{\text{T}}\}_{j=1}^{N_t}$ ($\in \mathbb{R}^{192}$).
4. **Pairwise Similarity Test:**
   $$s_{ij} = \langle \mathbf{z}_i^{\text{R}}, \mathbf{z}_j^{\text{T}} \rangle, \quad S(V, \mathcal{D}_{\text{ref}}) = \max_{i, j} s_{ij}$$
   Classified as `real` if $S(V, \mathcal{D}_{\text{ref}}) \ge \gamma$, else `fake`.

### Latent-Space Residual Interpretability
Uses the full last-layer token embeddings and the **unmasked MAE decoder** $D$:
1. **Reference Centroid (Canonical Prototype):** $\overline{\mathbf{R}} = \frac{1}{N_r} \sum_{i=1}^{N_r} \mathbf{Z}_i^{\text{R}}$.
2. **Pairwise Latent Displacements:**
   - Test-to-reference: $\boldsymbol{\delta}_{ij}^{(\mathcal{T})} = \mathbf{Z}_j^{\text{T}} - \mathbf{Z}_i^{\text{R}}$ for $(i,j) \in \mathcal{P}_{\mathcal{T}}$.
   - Reference-to-reference (intra-subject variability): $\boldsymbol{\delta}_{ij}^{(\mathcal{R})} = \mathbf{Z}_j^{\text{R}} - \mathbf{Z}_i^{\text{R}}$ for $i \ne j$.
3. **Centroid-Anchored Decoding & Averaging:**
   $$\boldsymbol{\Delta}_{ij}^{(X)} = \overline{\mathbf{R}} + \boldsymbol{\delta}_{ij}^{(X)}, \quad \mathbf{U}^{(X)} = \frac{1}{|\mathcal{P}_X|} \sum_{(i,j) \in \mathcal{P}_X} D\!\left(\boldsymbol{\Delta}_{ij}^{(X)}\right), \quad X \in \{\mathcal{T}, \mathcal{R}\}$$
4. **Interpretability Residual Map:**
   $$\mathbf{M}^{(\mathcal{T})} = \left| \mathbf{U}^{(\mathcal{T})} - \mathbf{U}^{(\mathcal{R})} \right|$$
   Subtracting $\mathbf{U}^{(\mathcal{R})}$ normalizes out subject-specific natural variability, illumination/3DMM-fitting nuisances, and nonlinear decoder distortions, localizing forged regions in canonical UV space.

---

## 6. Experimental Protocol & Key Findings

### Datasets & Evaluation Metrics
- **Test Datasets:** DF-TIMIT, FakeAVCeleb (video-manipulated subsets only), KoDF, DeepSpeak.
  - **Important:** **LipSync-only manipulations are excluded** in CUPID's evaluation because LipSync mainly alters the mouth while leaving static identity cues largely unchanged.
  - **Quality settings:** **HQ** (original) and **LQ** (H.264 re-encoded at `crf40`).
- **Metrics:**
  - **POI-level** ($\text{AUC}_{\text{poi}}, \text{BA}_{\text{poi}}$): Computed per subject (allowing per-POI threshold optimization for $\text{BA}_{\max}$), then averaged across subjects.
  - **Dataset-level** ($\text{AUC}, \text{BA}$): Pooled across all subjects with a single shared threshold.

### Quantitative Highlights (Tables I & II)
| Setting | Method | DF-TIMIT | FakeAVCeleb | DeepSpeak | KoDF | **Mean (AUC / BA)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **HQ (POI-level)** | LipForensics (best general) | 97.92 / 98.12 | 96.69 / 94.36 | 91.69 / 91.50 | 91.92 / 89.33 | 94.55 / 93.33 |
| **HQ (POI-level)** | POI-Forensics (video-only) | 89.58 / 93.33 | 78.59 / 80.68 | 71.79 / 75.63 | 83.48 / 81.28 | 80.86 / 82.73 |
| **HQ (POI-level)** | **CUPID** | **100.00 / 100.00** | **90.02 / 89.36** | **88.12 / 85.61** | 78.94 / 78.24 | **89.27 / 88.30** |
| **LQ (POI-level)** | RealForensics (best general) | 76.98 / 84.43 | 66.22 / 70.44 | 60.89 / 68.10 | 79.60 / 77.29 | 70.92 / 75.07 |
| **LQ (POI-level)** | POI-Forensics (video-only) | 89.48 / 93.23 | 78.33 / 80.24 | 69.01 / 72.74 | **82.66 / 80.54** | 79.87 / 81.69 |
| **LQ (POI-level)** | **CUPID** | **100.00 / 100.00** | **87.47 / 86.34** | **79.19 / 77.99** | 77.63 / 77.48 | **86.07 / 85.45** |
| **HQ (Dataset-level)** | **CUPID** | 100.00 / 100.00 | 88.63 / 80.52 | 84.21 / 76.78 | 78.94 / 74.79 | **87.94 / 83.02** |
| **LQ (Dataset-level)** | **CUPID** | 99.97 / 99.32 | 85.41 / 77.58 | 73.47 / 66.77 | 77.94 / 74.44 | **84.20 / 79.53** |

### Key Takeaways & Ablations (Main Paper + Supplementary S1–S3)
- **Compression Robustness:** CUPID drops only **3.2 points** in mean $\text{AUC}_{\text{poi}}$ from HQ to LQ (`crf40`), vs. **~24.3 points** average drop for general detectors.
- **Resizing Robustness:** Smooth degradation down to $0.1\times$ resize factor; outperforms POI-Forensics across downscaling sweeps (even overtaking it on KoDF below $0.3\times$).
- **Threshold Stability:** Per-subject optimal threshold distribution is very compact ($\sigma \in [0.014, 0.042]$), with a smaller $\text{BA}_{\text{poi}} - \text{BA}$ gap ($5.28$ HQ / $5.92$ LQ) than POI-Forensics ($7.01$ / $6.96$) and general detectors ($7.57$ / $10.05$).
- **Inference Speed:** **$0.155 \pm 0.043\text{ s/video}$** across 2,092 DeepSpeak videos (**32× faster** than POI-Forensics at $4.961 \pm 5.141\text{ s/video}$), because it runs a fixed 10 forward passes per video regardless of duration.
- **Reference Set Size:** Prioritizing **more distinct reference videos ($N_{\text{vid}}$)** yields large gains (+5 to +13 AUC points from 1 to 10 videos), whereas sampling more frames per video ($N_{\text{frm}}$) gives minimal detection gain (10 frames/video was chosen mainly to stabilize the interpretability centroid/residuals).
- **Ablation Insights (Tables S1–S2):**
  - **UV maps vs. face-aligned crops:** UV maps consistently outperform aligned crops across all conditions (+2.3 to +2.4 AUC).
  - **Contrastive vs. reconstruction:** Contrastive loss is the main driver on aggressive identity swaps (DF-TIMIT, FakeAVCeleb), while reconstruction loss captures complementary local cues and is strongest on high-fidelity swaps/reenactments (DeepSpeak LQ, KoDF HQ) and more resilient to compression.
  - **Augmentations:** Combining both losses with Albumentations (`baseline`) achieves the best overall LQ and dataset-level HQ trade-off.

---

## 7. Limitations & Relevance to Our Project (`PROJECT_CONTEXT.md`)

- **No Temporal Expressivity / LipSync Blind Spot:** CUPID explicitly notes as its primary limitation that it is identity-centric and does **not** model temporal expressivity, leading them to exclude LipSync manipulations. **Our project directly tests extending frozen CUPID UV embeddings (global `[CLS]` and localized mouth-region UV patch tokens) with a real-only Temporal Transformer.**
- **Demographic Shift:** Weaker performance on KoDF (Korean subjects underrepresented in VoxCeleb2).
- **Exact Interface for Stage 1 & 2 of Our Pipeline:**
  - Extract $224 \times 224 \times 3$ canonical UV maps via RetinaFace + 3DDFA-V3.
  - Run frozen `cupid_mae.pth` in `eval()` + `torch.no_grad()` **without MAE masking**.
  - Output per frame: $197$ tokens of dim $192$ (token `0` = `[CLS]`, tokens `1..196` = $14 \times 14$ spatial UV grid where specific patch indices always correspond to fixed facial regions like the mouth).
