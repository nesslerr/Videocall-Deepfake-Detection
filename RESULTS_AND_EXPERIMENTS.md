# Report Sperimentale — Videocall Deepfake Detection (CUPID + MOTIF)

Questo documento raccoglie in modo completo e riproducibile il metodo implementato, il setup sperimentale, le baseline di confronto e tutti i risultati ottenuti sul benchmark **VCF (Video Conferencing Forensics)**.

---

## 1. Obiettivo del Progetto e Paradigma

L'obiettivo del progetto è rilevare deepfake in scenari realistici di **videochiamata** (compressione H.264 aggressiva, basse risoluzioni, sfondi sfocati o virtuali, camera mobile) adottando il paradigma **Person-of-Interest (POI)** con **training esclusivamente su video reali (*real-only*)**:

- **Zero deepfake in training:** il modello non vede mai manipolazioni durante l'addestramento, evitando l'overfitting su specifici generatori (*open-set detection*).
- **Zero leakage di identità:** i soggetti valutati in test non compaiono mai nel training né nella validation; vengono registrati (*enrolled*) solo a tempo di inferenza tramite un piccolo set di video reali di riferimento ($\mathcal{D}_{\text{ref}}$).
- **Idea architetturale (CUPID + MOTIF):**
  - Da **CUPID** (`polimi-ispl/CUPID`) riprendiamo la rappresentazione spaziale basata su **mappe UV canoniche 3D** estratte con 3DDFA-V3 e codificate da un **ViT-MAE congelato** (invariante a posa e sfondo, con corrispondenza anatomica densa tra coordinate UV e regioni del volto come la bocca).
  - Da **MOTIF** (`polimi-ispl/MOTIF`) riprendiamo la **modellazione temporale tramite Temporal Transformer** allenato con loss contrastiva multi-layer, il **per-POI covariance whitening**, la **calibrazione Leave-One-Out (LOO)** e la **fusione a 2 branch** (volto globale + dinamica della bocca).

---

## 2. Dataset e Protocollo Sperimentale

### 2.1 Dataset: VCF (`mirmashel/vcf_dataset`)
Il dataset **VCF** simula videochiamate reali a partire dal *Microsoft Video Conferencing Dataset (VCD)* (clip *talking head* di persone che parlano davanti a webcam/smartphone) combinato con sorgenti da *LaPa* tramite strumenti di **face-swap real-time** (*Deep-Live-Cam*, *SimSwap*):

- **Dimensione totale:** 9.600 video, **160 identità** (12 video reali + 48 video fake per identità), 30 FPS nativi (~10 secondi, 300 frame/video).
- **Assi di degradazione e scenario videocall:**
  - **Compressione H.264:** `raw`, `c23` (media), `c40` (pesante).
  - **Risoluzione:** `1080×1920`, `540×960`, `360×640`, `270×480`.
  - **Tipo di background:** `th` (talking head standard), `th-bb` (background blur), `th-ob` (opaque/virtual background stile Teams), `th-m` (mobile).
  - **Manipolazione:** `face_swap` (real-time).

### 2.2 Split Identity-Disjoint (Zero Leakage)
Le 160 identità sono state divise in modo deterministico (`seed = 42`, manifest salvato in `identity_splits.json`) prima di qualunque estrazione o addestramento:

| Split | Identità | Video Reali | Video Fake Usati | Ruolo |
| :--- | :---: | :---: | :---: | :--- |
| **Train (70%)** | 112 | 1.344 | **0** *(esclusi)* | Training *real-only* del Temporal Transformer |
| **Validation (15%)** | 24 | 288 | **0** *(esclusi)* | Selezione checkpoint (`best.pt`) & early stopping |
| **Test / Held-out POI (15%)** | 24 | 288 *(6 ref + 6 test / POI)* | 1.152 *(48 / POI)* | Valutazione finale (**1.296 video di test**: 144 reali + 1.152 fake) |

> **Ottimizzazione `--skip-train-fakes`:** poiché i video fake dei 136 soggetti di train/val non vengono mai usati né in training né in test (usarli in test causerebbe identity leakage), l'estrazione è stata eseguita esattamente sui **3.072 video** utili (`1.920` reali + `1.152` fake dei 24 POI di test), riducendo di ~3× tempo di calcolo e spazio su disco senza alcuna perdita di dati sperimentali.

---

## 3. Pipeline e Metodo Implementato

### Stage 1 & 2 — Frontend UV Canonico ed Embedding CUPID Congelati
Implementato in `src/data/sampling.py`, `src/frontend/uv_extractor.py`, `src/models/cupid_encoder.py` e `scripts/extract_cache.py` (Notebook `02_extract_uv_and_cupid_cache.ipynb`):

1. **Ricampionamento temporale a 25.0 FPS:** ogni video (30 FPS nativi, 300 frame) viene ricampionato con indici basati sui timestamp a **25.0 FPS** (`250` frame/video, allineato al protocollo MOTIF).
2. **Estrazione mappe UV 3D:** **RetinaFace** + **3DDFA-V3** (`FastestUVExtractor` con `nvdiffrast`) proietta ciascun frame in una mappa di texture UV canonica $224 \times 224 \times 3$.
3. **Encoding con CUPID ViT-MAE congelato (`cupid_mae.pth`):** le mappe UV (normalizzate con statistiche ImageNet) passano nell'encoder ViT-MAE di CUPID in modalità inferenza (`eval()`, `no_grad()`, senza masking). Per ogni frame salviamo in formato compatto `.npz` (`float16`):
   - Il token globale **`[CLS]`** $\in \mathbb{R}^{192}$.
   - Le **24 patch UV della regione bocca** (`rows [8, 11], cols [4, 9]` sulla griglia $14 \times 14$, verificate visivamente sulle mappe UV in Notebook `01`) $\in \mathbb{R}^{24 \times 192}$.

**Risultati di qualità dell'estrazione (Notebook 02):**
- **Completamento:** `3.072 / 3.072` video estratti e salvati su Drive, **`0` fallimenti**.
- **Copertura frame (`coverage`):** **`1.000` (100% dei frame, `std = 0.0`)** in tutte e 12 le combinazioni `(compression, resolution)`, inclusa la condizione più severa (`c40` a `270×480`).
- **Velocità media:** ~4.2–5.8 s/video su GPU L4 (`raw` e `c40`), ~5.8–9.4 s/video nei blocchi eseguiti su T4 (`c23`).

---

### Stage 3 — Temporal Transformer Real-Only (Ispirato a MOTIF)
Implementato in `src/models/temporal_transformer.py`, `src/models/losses.py`, `src/data/cache_dataset.py` e `scripts/train_temporal.py` (Notebook `03_train_temporal_transformer.ipynb`):

- **Windowing:** sequenze temporali sovrapposte al ~50%:
  - Configurazione principale: **$L = 75$ frame (3.0 s @ 25 FPS)**, stride `37` (`6` finestre per video da 10 s → `8.064` finestre di train, `1.728` di validation).
  - Ablazione bassa latenza: **$L = 25$ frame (1.0 s @ 25 FPS)**, stride `12` (`26.880` finestre di train, `5.760` di validation).
- **Architettura:**
  - Proiezione lineare per frame $\mathbb{R}^{D} \to \mathbb{R}^{192}$ + token `[CLS]` apprendibile + positional embedding temporali apprendibili.
  - **12 blocchi Transformer** (`hidden_dim = 192`, `num_heads = 3`, `mlp_ratio = 4.0`, `dropout = 0.1`) con attenzione esclusivamente lungo l'asse temporale.
  - Output: token `[CLS]` $\ell_2$-normalizzato $\in \mathbb{S}^{191}$.
- **Masking temporale (solo in training):** rimozione casuale del **50%** dei frame in **blocchi contigui** (`span = 15` frame per `75f`; `span = 5` frame per `25f`) per impedire al modello di affidarsi a frame isolati e forzarlo a modellare la dinamica temporale.
- **Funzione di loss e batching:**
  - **Multi-Layer NT-Xent contrastive loss** (temperatura $\eta = 0.1$) applicata con peso uniforme ai layer $\mathcal{K} = \{3, 6, 9, 12\}$, abbinata a **Multi-Similarity Hard Pair Miner** ($\epsilon = 0.1$).
  - **Identity-Balanced Batch Sampler:** `8 identità × 4 video diversi × 2 finestre = 64` finestre/batch, così che la maggior parte delle coppie positive siano **cross-video** (evitando shortcut legati al singolo video).
- **Ottimizzazione:** AdamW (`lr = 1e-4`, `weight_decay = 0.1`, $\beta = (0.9, 0.95)$), 10 epoche di linear warmup + cosine decay su max 100 epoche, gradient clipping `1.0`, precisione `bf16` su GPU L4, **early stopping con `patience = 15`** sul `val_loss` (calcolato su batch validation cross-video deterministici).

---

### Stage 4 — Scoring POI, Whitening, LOO Calibration e Fusione 2-Branch
Implementato in `src/eval/matching.py`, `src/eval/metrics.py` e `scripts/evaluate_poi.py` (Notebook `04_evaluate_and_visualize.ipynb`):

Per ciascuno dei 24 POI di test, 6 video reali vengono usati come reference set $\mathcal{D}_{\text{ref}}$ e i restanti 6 reali + 48 fake (`54` video per POI, `1.296` totali) costituiscono il test set:

1. **Per-POI Covariance Whitening:** sui descrittori di riferimento $\mathcal{R}_b$ di un soggetto si stima la matrice di covarianza $\boldsymbol{\Sigma}_b$ (regolarizzata con $\epsilon = 10^{-4}$) e si applica:
   $$\omega_b(\mathbf{z}) = \frac{\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}}{\|\boldsymbol{\Sigma}_b^{-1/2} \mathbf{z}\|_2}$$
   Questo attenua le direzioni di disturbo (luce, compressione, variazione di sessione) ed enfatizza le direzioni stabili dell'identità del soggetto.
2. **Max-Cosine Matching:** dato un video di query $V$ con descrittori di finestra $\mathcal{Q}_b(V)$, lo score grezzo è:
   $$S_b(V; \mathcal{R}_b) = \max_{\mathbf{r} \in \mathcal{R}_b} \max_{\mathbf{q} \in \mathcal{Q}_b(V)} \langle \omega_b(\mathbf{r}), \omega_b(\mathbf{q}) \rangle$$
3. **Leave-One-Out (LOO) Z-Score Calibration:** usando *solo* i video reali di riferimento di quel soggetto, si calcola lo score di ciascun video $V_i \in \mathcal{D}_{\text{ref}}$ contro i rimanenti $\mathcal{R}_b^{(-i)}$ ottenendo media $\mu_b$ e deviazione standard $\sigma_b$ della variabilità genuina del POI. Ogni video di test viene poi espresso in unità di z-score:
   $$z_b(V) = \frac{S_b(V; \mathcal{R}_b) - \mu_b}{\sigma_b}$$
4. **Fusione 2-Branch (`fusion_cls_mouth_75f`):** media aritmetica degli z-score calibrati del branch globale (`[CLS]`) e del branch bocca (`mouth_mean`):
   $$z_{\text{fusion}}(V) = \frac{1}{2}\Big(z_{\text{cls}}(V) + z_{\text{mouth}}(V)\Big)$$

---

## 4. Modelli e Baseline Confrontati

| Modello | Tipo | Input & Finestra | Training | Matching |
| :--- | :--- | :--- | :---: | :--- |
| **`cupid_single`** | Baseline statica (CUPID originale) | 10 frame uniformi, `[CLS]` | Nessuno | Max-cosine semplice |
| **`temporal_pool`** | Baseline temporale parameter-free | 75 frame (3s), media `[CLS]` | Nessuno | Whitening + Max-cosine + LOO |
| **`temporal_cls_75f`** | Nostro Temporal Transformer (globale) | 75 frame (3s), `[CLS]` (192-d) | Real-only (VCF) | Whitening + Max-cosine + LOO |
| **`temporal_mouth_75f`** | Nostro Temporal Transformer (bocca) | 75 frame (3s), media 24 patch UV bocca (192-d) | Real-only (VCF) | Whitening + Max-cosine + LOO |
| **`temporal_cls_25f`** | Ablazione bassa latenza (1s) | 25 frame (1s), `[CLS]` (192-d) | Real-only (VCF) | Whitening + Max-cosine + LOO |
| **`fusion_cls_mouth_75f`** | **Nostro modello completo (2-branch)** | Fusione `temporal_cls_75f` + `temporal_mouth_75f` | Real-only (VCF) | Media z-score LOO |

---

## 5. Risultati del Training (Stage 3 — Notebook 03)

> **Nota sul valore della loss (~1.95):** con batch `8 ID × 4 video × 2 finestre = 64`, ogni ancora ha **7 positivi** nel denominatore della NT-Xent. Di conseguenza, il limite inferiore matematico teorico con separazione perfetta è $\ln(7) \approx \mathbf{1.9459}$. Valori vicini a `1.95` indicano quindi una quasi-saturazione del clustering identitario.

| Run | Input & Finestra | `train_loss` (Ep. 1 → Fine) | Miglior `val_loss` | Epoca Migliore | Early Stop | Osservazione |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`temporal_cls_75f`** | `[CLS]`, 75f | `2.0198 → 1.9496` | `2.0315` | 32 | 47 | Parte già basso (CUPID `[CLS]` è pre-addestrato su identità), leggero overfitting dopo ep. 32 |
| **`temporal_mouth_75f`** | Patch bocca, 75f | `2.9842 → 1.9663` | **`2.0078`** | 7 | 22 | **Curva di apprendimento più marcata** e **miglior `val_loss` assoluto** tra i 3 run |
| **`temporal_cls_25f`** | `[CLS]`, 25f | `1.9934 → 1.9490` | `2.0637` | 15 | 30 | `val_loss` più alto dei run a 75f (meno contesto temporale) |

---

## 6. Risultati della Valutazione POI su VCF (Stage 4 — Notebook 04)

### Definizione delle Metriche
- **`AUC_poi` / `BA_poi`:** ROC-AUC e Balanced Accuracy massima ($\text{BA}_{\max}$) calcolate **separatamente per ciascun POI** e poi mediate sui 24 soggetti (scenario ideale con soglia ottimizzata per persona).
- **`AUC` / `BA`:** ROC-AUC e $\text{BA}_{\max}$ calcolate **sull'intero dataset** usando **un'unica soglia globale condivisa** tra tutti i 24 soggetti (scenario realistico di deployment).
- **`BA_gap = BA_poi - BA`:** misura il divario di calibrazione tra soglia per-POI e soglia globale (**più basso è meglio**).

### 6.1 Confronto Overall (24 POI held-out, 1.296 video di test)

| Modello | `AUC_poi` (%) | `BA_poi` (%) | Dataset `AUC` (%) | Dataset `BA` (%) | `BA_gap` (%) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`cupid_single`** *(baseline statica)* | 96.44 | 96.22 | 94.05 | 92.36 | 3.86 |
| **`temporal_pool`** *(baseline media + MOTIF)* | 99.22 | **99.13** | **99.10** | 95.18 | 3.95 |
| **`temporal_cls_75f`** *(TT globale, 3s)* | **99.36** | 98.83 | 98.84 | 94.88 | 3.95 |
| **`temporal_mouth_75f`** *(TT solo bocca, 3s)* | 99.06 | 98.87 | 98.68 | 93.88 | 4.99 |
| **`temporal_cls_25f`** *(TT globale, 1s)* | 98.90 | 98.74 | 98.26 | 93.92 | 4.82 |
| **`fusion_cls_mouth_75f`** *(fusione 2-branch)* | 99.25 | 98.96 | 99.02 | **95.36** | **3.60** |

---

### 6.2 Risultati Stratificati per Compressione H.264 (`AUC_poi` / `BA_poi` %)

| Modello | `raw` (432 vid) | `c23` (440 vid) | `c40` — più severa (424 vid) |
| :--- | :---: | :---: | :---: |
| **`cupid_single`** | 95.70 / 97.14 | 98.96 / 98.83 | 96.33 / 96.74 |
| **`temporal_pool`** | 99.22 / 99.22 | 99.48 / 99.48 | 99.18 / 99.18 |
| **`temporal_cls_75f`** | **99.74 / 99.74** | **100.00 / 100.00** | 99.05 / 99.18 |
| **`temporal_mouth_75f`** | 98.96 / 98.96 | 99.35 / 99.35 | **99.50 / 99.46** |
| **`temporal_cls_25f`** | 98.70 / 98.96 | 99.22 / 99.22 | 99.05 / 99.05 |

*(I dettagli stratificati completi di `fusion_cls_mouth_75f` sono salvati su Drive in `results/vcf_dataset/metrics_fusion_cls_mouth_75f.csv`.)*

---

### 6.3 Risultati Stratificati per Risoluzione (`AUC_poi` / `BA_poi` %)

| Modello | `1080×1920` (324) | `540×960` (321) | `360×640` (326) | `270×480` — più bassa (325) |
| :--- | :---: | :---: | :---: | :---: |
| **`cupid_single`** | 94.13 / 96.40 | 98.86 / 98.86 | 99.17 / 99.17 | 93.06 / 96.01 |
| **`temporal_pool`** | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** | **99.31 / 99.31** |
| **`temporal_cls_75f`** | **100.00 / 100.00** | **100.00 / 100.00** | 99.86 / 99.79 | **99.31 / 99.31** |
| **`temporal_mouth_75f`** | 98.61 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 98.96 / 98.96 |
| **`temporal_cls_25f`** | 99.37 / 99.24 | **100.00 / 100.00** | **100.00 / 100.00** | 99.13 / 99.13 |

---

### 6.4 Risultati Stratificati per Tipo di Background (`AUC_poi` / `BA_poi` %)

| Modello | `th` — standard (486) | `th-bb` — blur (270) | `th-ob` — virtuale (270) | `th-m` — mobile (270) |
| :--- | :---: | :---: | :---: | :---: |
| **`cupid_single`** | 94.79 / 93.87 | 99.72 / 99.17 | **100.00 / 100.00** | 92.57 / 93.75 |
| **`temporal_pool`** | 97.99 / 97.92 | 99.86 / 99.58 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_cls_75f`** | **98.65** / 97.92 | 99.38 / 98.13 | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_mouth_75f`** | 97.49 / 96.99 | **100.00 / 100.00** | **100.00 / 100.00** | **100.00 / 100.00** |
| **`temporal_cls_25f`** | 97.26 / 97.22 | 99.65 / 98.96 | **100.00 / 100.00** | **100.00 / 100.00** |

---

## 7. Analisi Critica e Conclusioni Principali

1. **Guadagno netto e robusto rispetto a CUPID single-frame (`cupid_single`):**
   - Passare da `cupid_single` (`96.44%` `AUC_poi`, `94.05%` `AUC` globale) alla nostra pipeline temporale UV + matching MOTIF porta l'`AUC_poi` fino a **`99.36%`** (**+2.92%**) e l'`AUC` a soglia condivisa fino a **`99.10%`** (**+5.05%**).
   - Il miglioramento è massimo proprio negli scenari di videochiamata più difficili: **`+6.25%` a risoluzione `270×480`** (`93.06% → 99.31%`), **`+7.43%` su video mobile `th-m`** (`92.57% → 100.00%`, con dataset `AUC` da `83.21%` a `100.00%`), e **`+3.17%` sotto compressione pesante `c40`** (`96.33% → 99.50%`).
2. **La fusione 2-branch (`fusion_cls_mouth_75f`) è il miglior modello in deployment realistico:**
   - Ottiene la **più alta Balanced Accuracy a soglia condivisa (`BA = 95.36%`)** e il **minor gap di calibrazione (`BA_gap = 3.60%`)** tra tutti i 6 modelli, superando sia i due branch singoli che `temporal_pool`.
3. **Le patch UV della bocca (`temporal_mouth_75f`) portano segnale complementare reale:**
   - Guardando *solo* la regione della bocca (senza il resto del volto) raggiunge comunque `99.06%` `AUC_poi` overall, e ottiene il **miglior risultato assoluto nella compressione più severa `c40` (`99.50%` `AUC_poi` / `99.46%` `BA_poi`)** e su `th-bb` (`100.00%`). Questo spiega perché la sua fusione con il branch `[CLS]` migliori la calibrazione complessiva.
4. **Trade-off latenza vs accuratezza (`75f` vs `25f`):**
   - Le finestre da **3 secondi (`75f`)** superano quelle da **1 secondo (`25f`)** su ogni metrica (`99.36%` vs `98.90%` `AUC_poi`; `94.88%` vs `93.92%` `BA`; `3.95%` vs `4.82%` `BA_gap`), confermando il trend visto in validation. Tuttavia `temporal_cls_25f` mantiene `98.90%` `AUC_poi` con **3× meno latenza**, risultando un'ottima opzione per applicazioni real-time strette.
5. **Confronto onesto con `temporal_pool` e sviluppi futuri:**
   - Su VCF — che contiene solo manipolazioni **face-swap** ed è già vicino al tetto del 99% — **la maggior parte del salto rispetto a `cupid_single` deriva dall'aggregazione temporale + per-POI whitening + calibrazione LOO** (`temporal_pool` raggiunge già `99.22%` `AUC_poi`), mentre i Temporal Transformer allenati e la fusione aggiungono un margine ulteriore ma contenuto (`+0.14%` `AUC_poi`, `+0.32%` su `c40`, `+0.18%` `BA`, `-0.35%` `BA_gap`).
   - Questo risultato è coerente con quanto osservato nel paper MOTIF: sui face-swap puri i segnali statici aggregati sono già molto forti, mentre la dinamica temporale (in particolare della bocca) fa la vera differenza su **Lip-Sync** e **Reenactment**. Il passo successivo naturale sarà valutare questi stessi checkpoint *zero-shot cross-dataset* su **DeepSpeak v2** non appena l'accesso al dataset sarà approvato.

---

## 8. Mappa dei File e Riproducibilità

- **Configurazioni:** `configs/default.yaml`, `configs/ablations/{global_cls_75f, mouth_patches_75f, window_25f}.yaml`
- **Codice modulare:**
  - `src/data/` (`datasets.py`, `sampling.py`, `cache_dataset.py`)
  - `src/frontend/uv_extractor.py`
  - `src/models/` (`cupid_encoder.py`, `temporal_transformer.py`, `losses.py`, `baselines.py`)
  - `src/eval/` (`matching.py`, `metrics.py`, `plotting.py`)
- **Script CLI:** `scripts/extract_cache.py`, `scripts/train_temporal.py`, `scripts/evaluate_poi.py`
- **Notebook Colab:** `notebooks/01_setup_and_smoke_test.ipynb` → `04_evaluate_and_visualize.ipynb`
- **Output su Google Drive (`.../Videocall-Deepfake-Detection/`):**
  - Cache & split: `cache/vcf_dataset/` (`*.npz`, `identity_splits.json`, `extraction_telemetry.jsonl`)
  - Checkpoint: `checkpoints/{temporal_cls_75f, temporal_mouth_75f, temporal_cls_25f}/{best.pt, history.json, resolved_config.yaml}`
  - Risultati & grafici: `results/vcf_dataset/{metrics_*.csv, scores_*.csv, *_auc_poi_by_*.png}`
