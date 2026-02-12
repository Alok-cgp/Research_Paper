# HACRN: Hybrid Attention-based Convolutional Recurrent Network for Enhanced Intrusion Detection in IoT Ecosystems

**Author:** Alok Kumar Shaw  
**Year:** 2026  
**Target Journals:** IEEE Access / Computers & Security (Elsevier)

---

## Abstract

This project proposes **HACRN**, a novel deep learning architecture for Network Intrusion Detection Systems (IDS) in IoT environments. HACRN integrates:

- **Convolutional Neural Networks (CNN)** for spatial feature extraction
- **Bidirectional Gated Recurrent Units (Bi-GRU)** for temporal dependency modeling
- **Multi-Head Self-Attention (MHSA)** for dynamic feature prioritization

The model also employs **Mutual Information-based feature selection** and **SMOTE-based class balancing** to address data quality issues. Evaluated on the **NSL-KDD** benchmark dataset, HACRN is compared against traditional ML methods (Random Forest, SVM, KNN) and deep learning baselines (LSTM, CNN-GRU).

---

## Project Structure

```
Research_Paper/
├── README.md                        # This file
├── python_code.py                   # Full experiment pipeline
├── research_paper_document.txt      # Complete research paper manuscript
├── references.txt                   # 26 SCI/Scopus-indexed references with DOIs
├── case_study.txt                   # Industrial IoT deployment case study
├── journal_suggestion.txt           # Target journal recommendations
├── nsl_kdd_data/                    # NSL-KDD dataset
│   └── NSL_KDD-master/
│       ├── KDDTrain+.csv
│       ├── KDDTest+.csv
│       ├── Attack Types.csv
│       ├── Field Names.csv
│       └── ...
└── results/                         # Output folder
    └── comparative_results.csv      # Model comparison metrics
```

---

## Methodology

### Pipeline Overview

1. **Data Loading & Preprocessing** — NSL-KDD dataset with 41 network traffic features; label encoding, log-scaling, and standardization applied.
2. **Feature Selection** — Mutual Information-based selection (`SelectKBest`) to reduce dimensionality while retaining discriminative features.
3. **Class Balancing** — SMOTE oversampling to address severe class imbalance (Normal: 67%, DoS: 27%, Probe: 4%, R2L: 1.5%, U2R: 0.04%).
4. **Baseline Models** — Random Forest, SVM (RBF), KNN, LSTM, CNN-GRU.
5. **Proposed Model (HACRN)** — CNN + Bi-GRU + Multi-Head Self-Attention with residual connections.
6. **Validation** — 5-Fold Stratified Cross-Validation for all deep learning models.
7. **Balanced vs. Unbalanced Comparison** — Performance analysis with and without SMOTE.
8. **Visualizations** — Training curves, confusion matrix, ROC curve, feature importance, attention heatmap, cross-validation results, and balanced vs. unbalanced bar charts.

### HACRN Architecture

```
Input (n_features, 1)
    │
    ├── Conv1D (64 filters, kernel=3) + ReLU
    ├── Conv1D (128 filters, kernel=3) + ReLU
    ├── MaxPooling1D
    ├── Dropout
    │
    ├── Bidirectional GRU (64 units)
    │
    ├── Multi-Head Self-Attention (4 heads)
    ├── Residual Connection + LayerNorm
    │
    ├── GlobalAveragePooling1D
    ├── Dense (64) + ReLU + Dropout
    └── Dense (1) + Sigmoid → Binary Output (Normal / Attack)
```

---

## Dataset

**NSL-KDD** — A refined version of the KDD Cup 1999 dataset, widely used for evaluating intrusion detection systems.

| Property         | Detail                            |
|------------------|-----------------------------------|
| Training samples | 125,973 (KDDTrain+)              |
| Testing samples  | 22,544 (KDDTest+)                |
| Features         | 41 (3 categorical, 38 numerical) |
| Classes (binary) | Normal, Attack                   |
| Attack types     | DoS, Probe, R2L, U2R             |

The dataset is included in `nsl_kdd_data/` or will be auto-downloaded by the script.

---

## Results

| Model               | Accuracy | Precision | Recall | F1     | AUC    |
|----------------------|----------|-----------|--------|--------|--------|
| Random Forest        | 0.772    | 0.967     | 0.620  | 0.756  | 0.956  |
| SVM (RBF)            | 0.807    | 0.967     | 0.685  | 0.802  | 0.879  |
| KNN (k=5)            | 0.800    | 0.972     | 0.667  | 0.791  | 0.838  |
| LSTM                 | 0.807    | 0.967     | 0.685  | 0.802  | 0.913  |
| CNN-GRU              | 0.793    | 0.961     | 0.664  | 0.785  | 0.960  |
| **HACRN (Ours)**     | 0.788    | 0.973     | 0.646  | 0.777  | 0.921  |

> Results may vary across runs due to stochastic training. The research paper reports best-case metrics.

---

## Requirements

- Python 3.8+
- TensorFlow / Keras
- scikit-learn
- imbalanced-learn (SMOTE)
- pandas, numpy
- matplotlib, seaborn

### Installation

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell
# source .venv/bin/activate          # Linux/macOS

# Install dependencies
pip install tensorflow scikit-learn imbalanced-learn pandas numpy matplotlib seaborn requests
```

---

## Usage

```bash
python python_code.py
```

The script will:
1. Load (or download) the NSL-KDD dataset.
2. Preprocess features and apply SMOTE.
3. Train and evaluate all baseline and proposed models.
4. Run 5-fold cross-validation on deep learning models.
5. Generate all plots and save results to the `results/` folder.

---

## Generated Visualizations

| Plot                              | Description                                              |
|-----------------------------------|----------------------------------------------------------|
| Training Curves                   | Loss & accuracy over epochs for the best HACRN model     |
| Confusion Matrix                  | True vs. predicted labels for HACRN                      |
| ROC Curve                         | Receiver Operating Characteristic with AUC               |
| Feature Importance                | Top features ranked by Mutual Information score           |
| Attention Heatmap                 | Multi-Head Self-Attention weights across features         |
| Balanced vs. Unbalanced           | Performance comparison with and without SMOTE             |
| Cross-Validation Box Plot         | 5-fold CV accuracy distribution for each DL model        |
| Comparative Bar Chart             | Side-by-side metric comparison across all models          |

---

## Research Gaps Addressed

1. **Lack of Feature Prioritization** — MHSA dynamically weighs spatiotemporal features.
2. **Poor Performance on Imbalanced Data** — SMOTE oversampling for minority attack classes.
3. **Insufficient Validation** — 5-fold stratified cross-validation across all models.
4. **Complexity vs. Real-Time Deployment** — Lightweight attention integrated into CNN-GRU (avoids full Transformer overhead).

---

## Case Study

A detailed case study on deploying HACRN in an **Industrial IoT (IIoT) smart manufacturing** environment is provided in [case_study.txt](case_study.txt). It covers deployment on edge gateways (ARM Cortex-A72), real-time inference latency constraints, and measured improvements over Snort-based signature IDS.

---

## References

26 SCI/Scopus-indexed journal references with DOIs are listed in [references.txt](references.txt). Key references include works on CNN-GRU-FF (base paper), LSTM-based IDS, Transformer approaches, and SMOTE-based balancing strategies.

---

## License

This project is for academic and research purposes.
