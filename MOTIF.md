# MOTIF: Person-of-Interest Deepfake Detection Beyond 3DMM Coefficients

> **Source PDF:** `2610.09830v1.pdf` (arXiv:2610.09830v1 [cs.CV], 7 Oct 2026)  
> **Authors:** Giovanni Affatato, Sara Mandelli, Paolo Bestagini, Stefano Tubaro (DEIB, Politecnico di Milano)  
> **Official Code:** `polimi-ispl/MOTIF`

---

## 1. Core Idea & Problem Setting

**MOTIF** (*MOrphable model for Temporal Identity Forensics*) is a **visual-only**, **Person-of-Interest (POI)** video deepfake detector built on **3DMM facial geometry** and **Temporal Transformers** trained exclusively on real videos.

Beyond proposing a detector, the paper conducts a controlled dissection of 3DMM representations (holding encoder, training corpus, and enrollment fixed) to answer three questions:
1. **Which 3DMM coefficient groups carry the detection signal?** → Shape and expression/pose blocks are largely redundant (shape alone recovers almost all accuracy of the full vector, likely because per-frame 3DMM fitting leaks expression dynamics into shape coefficients).
2. **Does temporal evolution add over a time-invariant summary?** → Yes, a real but bounded gain (+0.9 to +1.6 mean AUC), largest on reenactment.
3. **Does the dense reconstructed 3D surface carry extra identity information?** → Yes! Extracting a separate branch from **3D lip vertices** adds complementary signal precisely where coefficients are weakest (e.g., +9.1 AUC on FakeAVCeleb Lip-Sync, +3.6 AUC on KoDF Reenactment).

### Constraints & Paradigm
- **Real-only training:** No deepfake/manipulated videos used during training.
- **Open-set manipulations:** Covers Face-Swap (FS), Reenactment (RE), Lip-Sync (LS), and FS+LS without seeing them in training.
- **POI-agnostic training:** No target POI data in training; POIs are enrolled at inference from pristine reference videos $\mathcal{D}_{\text{ref}}$.
- **Purely geometric (no pixels/UV texture):** Keeps no pixel appearance—relies solely on 3DMM coefficients and reconstructed 3D lip vertices.

---

## 2. Input Representations & Windowing

Per-frame 3D face reconstruction is performed with **3DDFA-V3**. Videos are segmented into overlapping temporal windows of **$L = 75$ frames** (**3 seconds at 25 FPS**) with **50% overlap**.

### Branch 1: Global Descriptor ($\mathbf{X}_t^{\text{global}} \in \mathbb{R}^{L \times 150}$)
Per-frame concatenated 3DMM coefficient vector $\mathbf{c}_t \in \mathbb{R}^{D_c}$ ($D_c = 150$):
- **Shape coefficients:** $\boldsymbol{\alpha}_t^{\text{id}} \in \mathbb{R}^{80}$ (neutral facial geometry)
- **Expression coefficients:** $\boldsymbol{\alpha}_t^{\text{exp}} \in \mathbb{R}^{64}$ (facial gestures)
- **Head pose:** $\boldsymbol{\rho}_t \in \mathbb{R}^{3}$ (rotation angles)
- **Translation:** $\mathbf{d}_t \in \mathbb{R}^{3}$ (rigid translation relative to camera)

Each dimension is standardized using the mean and standard deviation estimated on real training videos.

### Branch 2: Mouth Descriptor ($\mathbf{X}_t^{\text{mouth}} \in \mathbb{R}^{L \times 2904}$)
- Reconstructs the dense 3D face mesh from the 3DDFA-V3 fit on each frame and retains only the **$|\mathcal{M}| = 968$ lip vertices** $\Rightarrow D_v = 3 \times 968 = 2,904$ coordinates per frame.
- **Per-window temporal mean subtraction:** Subtracts the temporal mean of the lip vertices over the 75-frame window before per-dimension scaling. This removes the subject's static neutral lip shape and isolates **pure lip motion dynamics**.

---

## 3. Architecture & Training Configuration

### Temporal Transformer Architecture
Both branches (`global` and `mouth`) use the **exact same Temporal Transformer architecture** $E_b : \mathbb{R}^{L \times D_b} \to \mathbb{S}^{C-1}$, trained **separately with no shared weights** (differing only in input dimension $D_b$):

| Component | Specification |
| :--- | :--- |
| Window length ($L$) | $75$ frames (3 s @ 25 FPS), 50% overlap |
| Tokenizer | Linear layer mapping each frame $\mathbb{R}^{D_b} \to \mathbb{R}^{192}$ |
| Token sequence | Learnable `[CLS]` token prepended + learnable positional embeddings |
| Transformer backbone | $12$ Transformer blocks, hidden dim $C = 192$, $3$ attention heads |
| Attention axis | **Over time only** (relates distant frames within the window) |
| Output embedding | $\ell_2$-normalized `[CLS]` embedding of the last block ($\in \mathbb{S}^{191}$) |

### Training Objective & Setup
- **Loss:** Multi-layer **NT-Xent** identity-contrastive loss (temperature $\eta = 0.1$), applied with **equal weight** to `[CLS]` embeddings at encoder depths $\mathcal{K} = \{3, 6, 9, 12\}$:
  $$\mathcal{L}^{(k,a)} = -\frac{1}{|\mathcal{P}(a)|} \sum_{j \in \mathcal{P}(a)} \log \frac{\exp(\langle \mathbf{z}_a^{(k)}, \mathbf{z}_j^{(k)} \rangle / \eta)}{\sum_{m \in \mathcal{B} \setminus \{a\}} \exp(\langle \mathbf{z}_a^{(k)}, \mathbf{z}_m^{(k)} \rangle / \eta)}$$
- **Hard Mining:** **Multi-Similarity Miner** ($\epsilon = 0.1$).
- **Temporal Masking (training only):** Contiguous spans of **15 frames** covering **50%** of the window are removed during the contrastive pass so positive pairs cannot be trivially matched.
- **Sampling & Batching:** Identity-balanced sampler: **$8$ subjects $\times 4$ videos $\times 2$ windows** ($= 64$ windows/batch). Most positive pairs are **cross-video** (preventing shortcuts on recording-specific cues).
- **Training Data:** **VoxCeleb2** (5,994 train IDs), **removing the 500 FakeAVCeleb identities**. Checkpoint selected by lowest contrastive loss on held-out VoxCeleb2 test split (118 IDs, 942 videos).
- **Optimizer:** AdamW ($\text{lr} = 10^{-4}$, weight decay $0.1$), cosine schedule with **10 warmup epochs**.

---

## 4. Reference-Set Matching, Whitening & Score Fusion

### 1. Per-POI Covariance Whitening & Matching
Reference embeddings $\mathcal{R}_b = \{E_b(\mathbf{X}) : \mathbf{X} \in \mathcal{W}_b(V_i), V_i \in \mathcal{D}_{\text{ref}}\}$ of a subject are anisotropic (wide along nuisance/recording directions, narrow along stable identity directions). Plain cosine similarity dilutes disagreements along narrow identity directions.
- Compute covariance $\boldsymbol{\Sigma}_b$ of $\mathcal{R}_b$ and apply a **per-POI whitening map**:
  $$\omega_b(\mathbf{z}) = \frac{\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}}{\left\| \boldsymbol{\Sigma}_b^{-1/2} \mathbf{z} \right\|_2}$$
- Score a query video $V$ (with window embeddings $\mathcal{Q}_b(V)$) by **maximum cosine similarity in whitened space**:
  $$S_b(V; \mathcal{R}_b) = \max_{\mathbf{r} \in \mathcal{R}_b} \max_{\mathbf{q} \in \mathcal{Q}_b(V)} \left\langle \omega_b(\mathbf{r}), \omega_b(\mathbf{q}) \right\rangle$$

### 2. Leave-One-Out (LOO) Calibration & Score Fusion
Because global and mouth branch scores live on different per-subject scales:
1. Score each reference video $V_i \in \mathcal{D}_{\text{ref}}$ against the remaining reference set $\mathcal{R}_b^{(-i)}$ (leave-one-out) to obtain mean $\mu_b$ and std $\sigma_b$ of genuine intra-POI scores.
2. Convert the query score into z-score units of genuine variability:
   $$z_b(V) = \frac{S_b(V; \mathcal{R}_b) - \mu_b}{\sigma_b}$$
3. **Fusion:** Simple arithmetic mean $\frac{1}{2}\big(z_{\text{global}}(V) + z_{\text{mouth}}(V)\big)$, requiring consistency in both whole-face and mouth dynamics.

---

## 5. Experimental Protocol & Key Results

### Manipulation Categories & Datasets
Evaluated on **DF-TIMIT**, **FakeAVCeleb**, **DeepSpeak**, and **KoDF** at **HQ** (original) and **LQ** (H.264 `crf40`), reporting **per-POI AUC / $\text{BA}_{\max}$ (%)** across four manipulation categories:
- **FS (Face-swap):** DF-TIMIT, FakeAVCeleb (FaceSwap, FSGAN), DeepSpeak (FaceFusion, INSwapper, SimSwap), KoDF (FaceSwap, DeepFaceLab, FSGAN).
- **FS+LS:** FakeAVCeleb (FaceSwap/FSGAN + Wav2Lip).
- **RE (Reenactment):** DeepSpeak (LivePortrait, HelloMeme, Memo), KoDF (FOMM).
- **LS (Lip-sync):** FakeAVCeleb (Wav2Lip), DeepSpeak (Diff2Lip, LatentSync), KoDF (Wav2Lip).

### Key Ablation Results (Tables II & III, HQ)
- **Coefficient Dissection (excluding DF-TIMIT where all hit 100%):**
  - Static (`S`, clip-averaged repeated) vs. Dynamic (`D`, per-frame trajectory):
    - `Shape (S)`: 89.4 / 90.1 → `Shape (D)`: **90.4 / 90.8** (+1.0 AUC)
    - `Expression+Pose (S)`: 88.8 / 89.6 → `Expression+Pose (D)`: **89.7 / 90.3** (+0.9 AUC)
    - `Full (S)`: 89.0 / 90.0 → `Full (D)`: **90.6 / 90.9** (+1.6 AUC)
  - *Insight:* Because 3DDFA-V3 regresses each frame independently and shape/expression bases deform the same mesh, per-frame shape coefficients absorb expression dynamics.
- **Global vs. Mouth vs. Fusion (all 4 datasets, HQ Overall Mean AUC / BA):**
  - `G-only`: 92.9 / 93.2 (FakeAVCeleb LS: 58.3 / 77.1; KoDF RE: 86.8 / 86.7)
  - `M-only`: 84.7 / 86.6 (FakeAVCeleb LS: **68.2 / 79.0**)
  - `Fusion`: **93.1 / 93.3** (FakeAVCeleb LS: **67.4 / 79.7** [+9.1]; KoDF RE: **90.4 / 90.6** [+3.6]; KoDF LS: **98.0 / 97.4**)

### State-of-the-Art Comparison (Table IV, Overall Mean AUC / BA across all 4 datasets)
| Quality | Method | DF-TIMIT (FS) | FakeAVCeleb (All) | DeepSpeak (All) | KoDF (All) | **Overall Mean** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **HQ** | LipForensics (best general) | 97.9 / 98.1 | 96.3 / 93.8 | 93.6 / 92.6 | 93.1 / 90.8 | 95.2 / 93.8 |
| **HQ** | POI-Forensics (video-only) | 89.6 / 93.3 | 66.7 / 73.1 | 62.0 / 68.4 | 84.5 / 81.8 | 75.7 / 79.2 |
| **HQ** | ID-Reveal (3DMM POI) | 97.6 / 97.4 | 67.1 / 72.1 | 72.9 / 75.8 | 83.0 / 80.1 | 80.1 / 81.4 |
| **HQ** | **MOTIF (Ours)** | **100.0 / 100.0** | **78.8 / 79.4** | **89.4 / 89.6** | **94.8 / 91.1** | **90.8 / 90.0** |
| **LQ** | LipForensics (best general) | 73.3 / 82.2 | 64.2 / 68.0 | 59.1 / 65.9 | 85.1 / 82.8 | 70.4 / 74.7 |
| **LQ** | POI-Forensics (video-only) | 88.4 / 92.8 | 66.9 / 72.8 | 59.2 / 65.8 | 83.8 / 81.2 | 74.6 / 78.1 |
| **LQ** | ID-Reveal (3DMM POI) | 97.8 / 98.1 | 63.2 / 69.3 | 66.8 / 70.3 | 80.3 / 77.9 | 77.0 / 78.9 |
| **LQ** | **MOTIF (Ours)** | **100.0 / 100.0** | **75.2 / 75.8** | **78.0 / 78.0** | **91.6 / 87.6** | **86.2 / 85.3** |

- **Compression Robustness:** MOTIF drops only **4.6 AUC points** from HQ to LQ (`crf40`) vs. **24.6 points** average drop for general detectors, beating the second-best method in LQ by **+9.2 points**.
- Beats both POI-Forensics and ID-Reveal in **every single dataset, manipulation category, and quality level**.

---

## 6. Limitations & Relevance to Our Project (`PROJECT_CONTEXT.md`)

- **No Visual Appearance / UV Texture:** MOTIF discards pixels entirely, relying only on 3DMM geometry (coefficients + lip vertices).
- **Per-Frame 3DMM Fitting Jitter:** Authors explicitly note that per-frame 3DDFA-V3 fitting causes shape coefficients to absorb expression dynamics; clip-consistent fitting is left for future work. This is a key confounder to watch for in our project as well.
- **Direct Blueprint for Stage 3 of Our Pipeline:**
  - **Temporal Transformer:** 12 blocks, $C = 192$, 3 heads, attention over time, linear per-frame tokenizer, learnable `[CLS]` + positional embeddings.
  - **Windowing:** Fixed FPS normalization (e.g., 25 FPS) with configurable window length (MOTIF default: $L = 75$ frames = 3 s, 50% overlap).
  - **Training Objective:** Real-only multi-layer NT-Xent ($\eta = 0.1$, layers $\{3,6,9,12\}$), Multi-Similarity Miner ($\epsilon = 0.1$), cross-video positive pairs, and contiguous temporal span masking (50% masked, 15-frame spans) during training.
  - **Scoring & Fusion:** Per-POI covariance whitening ($\boldsymbol{\Sigma}_b^{-1/2}$) before max-cosine matching, plus leave-one-out z-score calibration if fusing a global UV-embedding branch with a localized mouth-region UV-patch branch.
