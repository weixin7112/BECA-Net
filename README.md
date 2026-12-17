[README.md](https://github.com/user-attachments/files/36482482/README.md)
# BECA-Net

BECA-Net (Biochemical-Evolutionary Context-Anchored Network) is a sequence-only deep learning framework for predicting **protein post-translational modification (PTM) sites** without requiring AlphaFold2 3D structural inputs.

The model integrates a **100% frozen ESM-2 3B protein language model** with **site-to-protein global relative contrast** and **center-anchored multi-scale biochemical encoding (BioCSRE)**, processed through a unified sequence trunk:

- **Frozen ESM-2 3B + Full-Protein Relative Contrast** (`[unit(site - prot_mean), unit(domain±64), unit(prot_mean), pos9]`)
- **BioCSRE** (10-D physicochemical encoding with multi-scale Gaussian distance decay, `σ = {2, 5, 12}`)
- **Multi-Scale CNN + BiGRU + Distance-Decayed MHSA**
- **Center-Anchored Attention Pooling** (interpretable per-residue attention weights)
- **Cross-Acylation Multi-Task Learning** (joint Kcr, Ksucc, and Kac modeling)

The final prediction probability is obtained from a five-fold cross-validation ensemble evaluated at a fixed classification threshold of **0.50** (without OOF threshold tuning or LoRA fine-tuning).

## Repository structure

```text
BECA-Net/
├── 01_Main_Acylation_Kcr_Ksucc_Kac/
│   ├── code/
│   ├── data/
│   ├── model/
│   ├── results/
│   ├── Kac_Original_Data_and_Models/
│   └── Kac_ProtocolB_Data_and_Models/
├── 02_External_Dataset4_Kmal/
│   ├── code/
│   ├── data/
│   ├── model/
│   └── results/
├── 03_External_Dataset5_Phos_ST/
│   ├── code/
│   ├── data/
│   ├── model/
│   └── results/
└── README.md
```

- `01_Main_Acylation_Kcr_Ksucc_Kac/`: main tri-acylation benchmark (Kcr, Ksucc, Kac Protocol B), five-module ablation study (`Full`, `F-A1`–`F-A5`), statistical significance analysis, plus archived original Kac leakage diagnostic and Kac Protocol B four-baseline reproduction
- `02_External_Dataset4_Kmal/`: independent external benchmark on lysine malonylation (Kmal, Settings 1–3)
- `03_External_Dataset5_Phos_ST/`: independent cross-PTM / cross-residue external benchmark on serine/threonine (S/T) phosphorylation

Each benchmark directory is organized into four subdirectories:

- `code/`: Python source modules and executable notebooks (`BECA_Net_Acylation.ipynb`, `BECA_Net_Kmal.ipynb`, `BECA_Net_Phos_ST.ipynb`)
- `data/`: training and independent-test datasets
- `model/`: model definitions, five-fold OOF/test predictions, and center-anchored attention profiles
- `results/`: evaluation tables, statistical significance tests, and execution logs

## Datasets

Five benchmark datasets are included across lysine acylation and S/T phosphorylation:

### 1. Main Tri-Acylation Benchmark (`01_Main_Acylation_Kcr_Ksucc_Kac/data/`)

- **Dataset 1 — Lysine Crotonylation (Kcr):**
  - Training set: 12,184 samples (Positive: 6,803; Negative: 5,381)
  - Independent test set: 5,978 samples (Positive: 2,989; Negative: 2,989)
- **Dataset 2 — Lysine Succinylation (Ksucc):**
  - Training set: 8,950 samples (Positive: 4,576; Negative: 4,374)
  - Independent test set (Table 2, imbalanced): 3,226 samples (Positive: 253; Negative: 2,973)
  - Independent test set (Table 3, balanced): 100× repeated 1:1 subsampling (506 samples per draw)
- **Dataset 3 — Lysine Acetylation (Kac, zero-leakage Protocol B):**
  - Training set: 4,407 samples (Positive: 642; Negative: 3,765)
  - Independent test set: 1,092 samples (Positive: 150; Negative: 942)
  - Original Kac split (5,311 dev / 1,092 test) and Protocol B baseline data are preserved separately in `Kac_Original_Data_and_Models/` and `Kac_ProtocolB_Data_and_Models/`.

### 2. External Benchmark 1 — Lysine Malonylation (`02_External_Dataset4_Kmal/data/`)

Derived from the KmalPred (*BMC Biology*, 2026) full-length protein benchmark (2,107 training proteins / 639 independent test proteins; 35-aa windows):

- **Setting 1 (canonical balanced, terminal trimmed):** Training 8,442 (4,221 / 4,221); Test 1,136 (568 / 568) + 100× balanced evaluation
- **Setting 2 (terminal retained, balanced):** Training 9,110 (4,555 / 4,555); Test 1,278 (639 / 639) + 100× balanced evaluation
- **Setting 3 (imbalanced):** Training ratios 1:1, 1:2, 1:3, and 1:4.5 evaluated on 1:8 (5,112 samples) and natural 1:30.2 (17,718 samples) test sets

### 3. External Benchmark 2 — S/T Phosphorylation (`03_External_Dataset5_Phos_ST/data/`)

33-aa sequence windows centered on Serine (S) or Threonine (T) with zero train-test sequence overlap:

- **Training set:** 8,616 samples (Positive: 4,308; Negative: 4,308)
- **Independent test set:** 2,158 samples (Positive: 1,079; Negative: 1,079)

## Main model settings

| Parameter | Setting |
|---|---|
| PLM backbone | `facebook/esm2_t36_3B_UR50D` (100% frozen) |
| Hidden dimension (`d`) | 256 |
| Multi-scale CNN kernels | 3, 5, 7, 11 |
| Sequence trunk | 2 × (Multi-Scale CNN + BiGRU + 8-head Distance-Decayed MHSA) |
| BioCSRE Gaussian scales (`σ`) | 2.0, 5.0, 12.0 |
| Full-protein relative contrast | 7,689-D (`3 × 2560 + 9`) |
| Optimizer | AdamW |
| Learning rate | 1.7e-4 (cosine schedule with warmup) |
| Weight decay | 0.025 |
| Regularization | Dropout 0.22, Token Mask 0.06, R-Drop KL 0.12, EMA 0.988 |
| Loss function | BCE + Pairwise Ranking Loss (`rank_w = 0.18`, label smoothing `0.02`) |
| Cross-validation | 5-fold protein-grouped CV |
| Classification threshold | 0.50 (fixed, no OOF threshold tuning) |
| Base random seed | 42 |

## Requirements

The code is implemented in Python with PyTorch and Hugging Face Transformers. Main dependencies include:

```text
python
torch
transformers
huggingface_hub
numpy
pandas
scipy
scikit-learn
openpyxl
```

You can check the versions in your environment with:

```python
import sys
import torch
import transformers
import numpy as np
import pandas as pd
import sklearn

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("scikit-learn:", sklearn.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

## Usage

### 1. Open the notebook

Choose the notebook corresponding to the benchmark you wish to run:

```text
01_Main_Acylation_Kcr_Ksucc_Kac/code/BECA_Net_Acylation.ipynb
02_External_Dataset4_Kmal/code/BECA_Net_Kmal.ipynb
03_External_Dataset5_Phos_ST/code/BECA_Net_Phos_ST.ipynb
```

Each notebook can be executed directly on Kaggle (`GPU T4 × 2`) or a local CUDA GPU machine.

### 2. Prepare the data

Place the corresponding dataset files from `data/` in the paths expected by the notebook or command-line script. Pretrained `facebook/esm2_t36_3B_UR50D` weights are downloaded automatically from Hugging Face Hub on first run.

### 3. Run the workflow

Execute the notebook cells in order (or run the entry-point script in `code/`).

The workflow includes:

1. Zero-leakage data preparation and SHA-256 verification
2. Frozen ESM-2 3B full-protein / window representation caching
3. Five-fold cross-validation training with EMA and R-Drop
4. Five-fold probability ensemble inference at fixed threshold `0.50`
5. Independent-test evaluation across all metrics and center-anchored attention extraction
6. Statistical significance testing (paired bootstrap `N = 2,000` and McNemar's test via `evaluate_significance.py`)

## Reproducibility

To ensure strict reproducibility and zero data leakage:

- all cross-validation splits for full-protein benchmarks are strictly protein-grouped so no protein spans training and validation folds;
- training random seeds are fixed (`42 + 10 * fold`);
- the independent test set is never used for training, early stopping, or threshold tuning;
- all final predictions are evaluated at the standard fixed threshold of **0.50**.

## Evaluation metrics

The following metrics are reported across benchmarks:

- Accuracy (ACC)
- Balanced Accuracy (BACC)
- Sensitivity (SN)
- Specificity (SP)
- Matthews Correlation Coefficient (MCC)
- F1-score (F1) and Cohen's Kappa
- Area under the ROC curve (AUROC)
- Area under the precision-recall curve (AUPRC)

## Summary of independent-test results (fixed threshold `0.50`)

| Benchmark | Test size | ACC | MCC | AUROC | AUPRC |
|---|---:|---:|---:|---:|---:|
| Kcr (Dataset 1) | 5,978 | 0.8561 | 0.7138 | 0.9269 | 0.9155 |
| Ksucc Table 2 (Dataset 2, imbalanced) | 3,226 | 0.7533 | 0.3408 | 0.8615 | 0.3191 |
| Ksucc Table 3 (Dataset 2, 100× balanced) | 506 × 100 | 0.7923 ± 0.0130 | 0.5867 ± 0.0248 | 0.8627 ± 0.0131 | 0.8314 ± 0.0205 |
| Kac Protocol B (Dataset 3, zero-leakage) | 1,092 | 0.8837 | 0.4941 | 0.8506 | 0.5513 |
| Kmal Setting 1 (External 1, 1:1 balanced) | 1,136 | 0.7746 | 0.5501 | 0.8403 | 0.8129 |
| Kmal Setting 2 (External 1, terminal kept) | 1,278 | 0.7621 | 0.5244 | 0.8372 | 0.8118 |
| Kmal Setting 3 `1:4.5` (External 1, 1:8 test) | 5,112 | 0.8509 | 0.4144 | 0.8629 | 0.4470 |
| S/T Phosphorylation (External 2, 1:1) | 2,158 | 0.8401 | 0.6812 | 0.9257 | 0.9245 |

## Citation

If you use BECA-Net in your research, please cite the corresponding manuscript:

> BECA-Net: A Biochemical-Evolutionary Context-Anchored Network for Sequence-Only Protein Post-Translational Modification Site Prediction.

A full citation will be added after publication.

## Contact

For questions about the code, data, or models, please contact the corresponding author through the information provided in the manuscript.
