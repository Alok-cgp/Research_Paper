"""
================================================================================
Project : HACRN - Hybrid Attention-based Convolutional Recurrent Network
          for Enhanced Intrusion Detection in IoT Ecosystems
Author  : [Your Name]
Year    : 2026
Dataset : NSL-KDD (Binary classification: Normal vs Attack)
================================================================================
Description:
    This script implements the HACRN deep learning architecture for Network
    Intrusion Detection. It includes:
      1. Data loading & preprocessing (NSL-KDD)
      2. Feature selection via Mutual Information
      3. Class balancing with SMOTE (balanced vs unbalanced comparison)
      4. Traditional ML baselines (Random Forest, SVM, KNN)
      5. Deep learning baselines (LSTM, CNN-GRU)
      6. Proposed HACRN model (CNN + Bi-GRU + Multi-Head Self-Attention)
      7. 5-Fold Cross-Validation for all deep learning models
      8. Comprehensive evaluation (Accuracy, Precision, Recall, F1, AUC)
      9. Visualizations: training curves, confusion matrix, ROC, feature
         importance, attention heatmap, balanced vs unbalanced bar chart
================================================================================
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')                    # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import zipfile
import io
import time

# Scikit-learn utilities
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_curve, auc, confusion_matrix,
                             classification_report, roc_auc_score)

# Traditional ML models for comparative analysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# SMOTE for handling class imbalance
from imblearn.over_sampling import SMOTE

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv1D, MaxPooling1D, Bidirectional,
                                     GRU, LSTM, Dense, Dropout,
                                     GlobalAveragePooling1D,
                                     MultiHeadAttention, LayerNormalization)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings('ignore')
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# 1. DATA LOADING AND PREPROCESSING
# ============================================================================

# Column names for the NSL-KDD dataset (41 features + label + difficulty)
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level"
]

# Categorical columns that need encoding
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


def download_nsl_kdd(data_dir="nsl_kdd_data"):
    """
    Downloads the NSL-KDD dataset.
    The dataset is publicly available from the Canadian Institute for Cybersecurity.
    If native download fails, falls back to alternative mirrors.
    """
    urls = [
        "https://github.com/defcom17/NSL_KDD/archive/refs/heads/master.zip",
    ]
    if os.path.exists(data_dir):
        print(f"[INFO] Dataset directory '{data_dir}' already exists. Skipping download.")
        return True

    for url in urls:
        try:
            print(f"[INFO] Downloading NSL-KDD from {url} ...")
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            z = zipfile.ZipFile(io.BytesIO(r.content))
            z.extractall(data_dir)
            print("[INFO] Dataset extracted successfully.")
            return True
        except Exception as e:
            print(f"[WARN] Download failed from {url}: {e}")
    print("[ERROR] All download attempts failed.")
    return False


def load_and_preprocess(apply_smote=True):
    """
    Loads the NSL-KDD dataset, performs:
      - Categorical encoding (LabelEncoder)
      - Log-scaling for high-variance features (src_bytes, dst_bytes)
      - Standard scaling (zero mean, unit variance)
      - Optionally applies SMOTE for class balancing.

    Returns:
        X_train, X_test, y_train, y_test (numpy arrays)
        feature_names (list) — column names after preprocessing
    """
    if not download_nsl_kdd():
        print("[INFO] Using synthetic data for demonstration.")
        return generate_synthetic_data()

    # Attempt to locate the CSV files inside the extracted directory
    train_path, test_path = _find_dataset_files("nsl_kdd_data")
    if train_path is None:
        print("[INFO] CSV files not found. Falling back to synthetic data.")
        return generate_synthetic_data()

    # Load train and test splits
    train_df = pd.read_csv(train_path, names=NSL_KDD_COLUMNS)
    test_df  = pd.read_csv(test_path,  names=NSL_KDD_COLUMNS)

    # Drop the difficulty_level column (not a real feature)
    train_df.drop('difficulty_level', axis=1, inplace=True)
    test_df.drop('difficulty_level', axis=1, inplace=True)

    # Binary classification: 'normal' -> 0, everything else -> 1
    train_df['label'] = train_df['label'].apply(lambda x: 0 if x == 'normal' else 1)
    test_df['label']  = test_df['label'].apply(lambda x: 0 if x == 'normal' else 1)

    # Encode categorical columns with LabelEncoder (fit on combined data)
    combined = pd.concat([train_df, test_df], axis=0)
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col])
    train_df = combined.iloc[:len(train_df)].copy()
    test_df  = combined.iloc[len(train_df):].copy()

    # Log-scaling for high-variance numeric features
    for col in ['src_bytes', 'dst_bytes']:
        train_df[col] = np.log1p(train_df[col].astype(float))
        test_df[col]  = np.log1p(test_df[col].astype(float))

    # Separate features and labels
    feature_names = [c for c in train_df.columns if c != 'label']
    X_train = train_df[feature_names].values
    y_train = train_df['label'].values
    X_test  = test_df[feature_names].values
    y_test  = test_df['label'].values

    # Standard scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Optional: Apply SMOTE for class balancing
    if apply_smote:
        print("[INFO] Applying SMOTE for class balancing on training data...")
        smote = SMOTE(random_state=42)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f"[INFO] After SMOTE — Training set: {X_train.shape[0]} samples "
              f"(Class 0: {np.sum(y_train==0)}, Class 1: {np.sum(y_train==1)})")

    return X_train, X_test, y_train, y_test, feature_names


def _find_dataset_files(root_dir):
    """Walk the extraction directory to locate KDDTrain+.txt and KDDTest+.txt."""
    train_path = test_path = None
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f == "KDDTrain+.txt":
                train_path = os.path.join(dirpath, f)
            elif f == "KDDTest+.txt":
                test_path = os.path.join(dirpath, f)
    return train_path, test_path


def generate_synthetic_data():
    """
    Generates synthetic data as a fallback (e.g. no internet access).
    Shape mirrors NSL-KDD: 41 features, binary labels.
    """
    print("[INFO] Generating synthetic data (1500 train, 500 test)...")
    np.random.seed(42)
    n_features = 41
    X = np.random.rand(2000, n_features)
    y = np.random.randint(0, 2, 2000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    feature_names = [f"feat_{i}" for i in range(n_features)]
    return X_train, X_test, y_train, y_test, feature_names


# ============================================================================
# 2. FEATURE SELECTION (Mutual Information)
# ============================================================================

def select_features(X_train, y_train, X_test, feature_names, k=30):
    """
    Selects the top-k most informative features using Mutual Information.
    Returns:
        X_train_sel, X_test_sel — reduced matrices
        selected_names — names of the kept features
        mi_scores — mutual information scores for all original features
    """
    print(f"[INFO] Selecting top {k} features via Mutual Information...")
    selector = SelectKBest(score_func=mutual_info_classif, k=k)
    X_train_sel = selector.fit_transform(X_train, y_train)
    X_test_sel  = selector.transform(X_test)

    # Identify which features were selected
    mask = selector.get_support()
    selected_names = [feature_names[i] for i in range(len(feature_names)) if mask[i]]
    mi_scores = selector.scores_
    print(f"[INFO] Selected features: {selected_names[:10]} ... (showing first 10)")
    return X_train_sel, X_test_sel, selected_names, mi_scores


# ============================================================================
# 3. MODEL ARCHITECTURES
# ============================================================================

def build_baseline_cnn_gru(input_shape):
    """
    Baseline Model: CNN + GRU (no attention).
    Architecture: Conv1D -> MaxPool -> Bi-GRU -> Dense -> Sigmoid
    """
    inputs = Input(shape=input_shape)
    x = Conv1D(64, 3, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(2)(x)
    x = Bidirectional(GRU(64, return_sequences=False))(x)
    x = Dropout(0.2)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs, name="Baseline_CNN_GRU")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_baseline_lstm(input_shape):
    """
    Baseline Model: Standard LSTM.
    Architecture: Bi-LSTM -> Dropout -> Dense -> Sigmoid
    """
    inputs = Input(shape=input_shape)
    x = Bidirectional(LSTM(64, return_sequences=False))(inputs)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)
    model = Model(inputs, outputs, name="Baseline_LSTM")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


def build_proposed_hacrn(input_shape):
    """
    PROPOSED MODEL: HACRN (Hybrid Attention-based Convolutional Recurrent Network)
    Architecture:
        Stage 1 — Spatial Feature Extraction : Conv1D -> MaxPooling1D
        Stage 2 — Temporal Dependency Modeling: Bi-GRU (return_sequences=True)
        Stage 3 — Feature Prioritization      : Multi-Head Self-Attention + Residual
        Stage 4 — Classification               : GlobalAvgPool -> Dense -> Sigmoid
    """
    inputs = Input(shape=input_shape)

    # Stage 1: Spatial feature extraction via 1D convolution
    x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(pool_size=2)(x)

    # Stage 2: Temporal dependency modeling via Bidirectional GRU
    x = Bidirectional(GRU(64, return_sequences=True))(x)

    # Stage 3: Multi-Head Self-Attention for feature prioritization
    attention_out = MultiHeadAttention(num_heads=4, key_dim=64)(x, x)
    x = LayerNormalization()(x + attention_out)   # Residual connection

    # Stage 4: Aggregation and classification
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs, name="Proposed_HACRN")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ============================================================================
# 4. TRADITIONAL ML BASELINES
# ============================================================================

def train_traditional_ml(X_train, y_train, X_test, y_test, max_samples=20000):
    """
    Trains Random Forest, SVM, and KNN classifiers.
    SVM is O(n^2) so we subsample training data if it exceeds max_samples.
    Returns a dict of {model_name: {metric: value}}.
    """
    results = {}
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        'SVM (RBF)'    : SVC(kernel='rbf', probability=True, random_state=42),
        'KNN (k=5)'    : KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }

    # Subsample for SVM/KNN if dataset is large (SVM is O(n^2))
    if X_train.shape[0] > max_samples:
        idx = np.random.choice(X_train.shape[0], max_samples, replace=False)
        X_train_sub, y_train_sub = X_train[idx], y_train[idx]
        print(f"[INFO] Subsampled training data to {max_samples} for traditional ML.")
    else:
        X_train_sub, y_train_sub = X_train, y_train

    for name, clf in models.items():
        print(f"[INFO] Training {name}...")
        start = time.time()
        clf.fit(X_train_sub, y_train_sub)
        elapsed = time.time() - start
        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1] if hasattr(clf, 'predict_proba') else None
        results[name] = {
            'Accuracy' : accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall'   : recall_score(y_test, y_pred, zero_division=0),
            'F1'       : f1_score(y_test, y_pred, zero_division=0),
            'AUC'      : roc_auc_score(y_test, y_prob) if y_prob is not None else 0.0,
            'Time (s)' : round(elapsed, 2),
        }
        print(f"       -> Accuracy: {results[name]['Accuracy']:.4f}, F1: {results[name]['F1']:.4f}")
    return results


# ============================================================================
# 5. K-FOLD CROSS-VALIDATION FOR DEEP LEARNING MODELS
# ============================================================================

def kfold_evaluate(build_fn, X, y, n_splits=5, epochs=15, batch_size=64,
                   max_samples=20000):
    """
    Performs Stratified K-Fold cross-validation on a Keras model.
    Args:
        build_fn    : callable that returns a compiled Keras model
        X, y        : full training data (will be split internally)
        n_splits    : number of folds (default 5)
        epochs      : training epochs per fold
        batch_size  : batch size
        max_samples : subsample to this size for faster CV

    Returns:
        fold_metrics — list of per-fold metric dicts
        mean_metrics — averaged metrics across folds
    """
    # Subsample for faster cross-validation if dataset is large
    if X.shape[0] > max_samples:
        idx = np.random.choice(X.shape[0], max_samples, replace=False)
        X, y = X[idx], y[idx]
        print(f"  [INFO] Subsampled to {max_samples} samples for CV.")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"  [Fold {fold}/{n_splits}]", end=" ")
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Reshape for Conv1D input if needed
        if X_tr.ndim == 2:
            X_tr  = X_tr.reshape(X_tr.shape[0], X_tr.shape[1], 1)
            X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)

        model = build_fn((X_tr.shape[1], 1))

        # Callbacks for stability
        callbacks = [
            EarlyStopping(patience=3, restore_best_weights=True, verbose=0),
            ReduceLROnPlateau(factor=0.5, patience=2, verbose=0),
        ]

        model.fit(X_tr, y_tr, epochs=epochs, batch_size=batch_size,
                  validation_data=(X_val, y_val), callbacks=callbacks, verbose=0)

        y_pred = (model.predict(X_val, verbose=0) > 0.5).astype(int).ravel()
        acc = accuracy_score(y_val, y_pred)
        f1  = f1_score(y_val, y_pred, zero_division=0)
        fold_metrics.append({'Accuracy': acc, 'F1': f1})
        print(f"Acc={acc:.4f}, F1={f1:.4f}")

    # Average across folds
    mean_metrics = {
        'Accuracy': np.mean([m['Accuracy'] for m in fold_metrics]),
        'F1'      : np.mean([m['F1'] for m in fold_metrics]),
    }
    print(f"  [Mean] Acc={mean_metrics['Accuracy']:.4f}, F1={mean_metrics['F1']:.4f}")
    return fold_metrics, mean_metrics


# ============================================================================
# 6. VISUALIZATION FUNCTIONS
# ============================================================================

def plot_training_curves(history, save_path='results/training_curves.png'):
    """Plots accuracy and loss curves from a Keras training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Accuracy
    axes[0].plot(history.history['accuracy'],     label='Train Accuracy', linewidth=2)
    axes[0].plot(history.history['val_accuracy'],  label='Val Accuracy',   linewidth=2)
    axes[0].set_title('HACRN — Accuracy Curve', fontsize=13)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].legend(); axes[0].grid(True, alpha=0.3)
    # Loss
    axes[1].plot(history.history['loss'],     label='Train Loss', linewidth=2)
    axes[1].plot(history.history['val_loss'],  label='Val Loss',   linewidth=2)
    axes[1].set_title('HACRN — Loss Curve', fontsize=13)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png'):
    """Plots a heatmap confusion matrix for the proposed model."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Attack'],
                yticklabels=['Normal', 'Attack'])
    plt.title('Confusion Matrix — HACRN', fontsize=13)
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_roc_curve(y_true, y_prob, save_path='results/roc_curve.png'):
    """Plots ROC curve with AUC score."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color='darkorange', linewidth=2,
             label=f'HACRN (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.fill_between(fpr, tpr, alpha=0.15, color='orange')
    plt.title('ROC Curve — HACRN', fontsize=13)
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right'); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_comparison_bar(df_metrics, save_path='results/comparison_bar.png'):
    """Bar chart comparing Accuracy and F1 across all models."""
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df_metrics))
    width = 0.3
    ax.bar(x - width/2, df_metrics['Accuracy'], width, label='Accuracy', color='steelblue')
    ax.bar(x + width/2, df_metrics['F1'],       width, label='F1 Score', color='salmon')
    ax.set_xticks(x)
    ax.set_xticklabels(df_metrics.index, rotation=25, ha='right')
    ax.set_ylim(0, 1.1)
    ax.set_title('Comparative Analysis — All Models', fontsize=13)
    ax.set_ylabel('Score')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_feature_importance(feature_names, mi_scores,
                            save_path='results/feature_importance.png'):
    """Horizontal bar chart of Mutual Information scores for all features."""
    # Sort by importance
    idx = np.argsort(mi_scores)[::-1][:20]  # Top 20
    plt.figure(figsize=(10, 7))
    plt.barh(range(len(idx)), mi_scores[idx], color='teal', edgecolor='black')
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
    plt.gca().invert_yaxis()
    plt.xlabel('Mutual Information Score')
    plt.title('Top-20 Feature Importance (Mutual Information)', fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_attention_heatmap(model, X_sample, feature_names,
                           save_path='results/attention_heatmap.png'):
    """
    Extracts attention weights from the HACRN model and plots a heatmap
    showing which timesteps/features the model focuses on.
    """
    # Build a sub-model that outputs the attention layer
    attn_layer = None
    for layer in model.layers:
        if isinstance(layer, MultiHeadAttention):
            attn_layer = layer
            break
    if attn_layer is None:
        print("[WARN] No MultiHeadAttention layer found. Skipping heatmap.")
        return

    # Simple approximation: compute attention on a small sample
    # We use the intermediate outputs approach
    try:
        # Get the input to the attention layer
        intermediate_model = Model(inputs=model.input,
                                   outputs=attn_layer.output)
        attn_output = intermediate_model.predict(X_sample[:10], verbose=0)
        # Average across samples and heads
        avg_attn = np.mean(np.abs(attn_output), axis=0)
        plt.figure(figsize=(12, 5))
        sns.heatmap(avg_attn[:15, :15], cmap='YlOrRd', annot=False)
        plt.title('Attention Weights Heatmap (Sample Avg)', fontsize=13)
        plt.xlabel('Key Timestep'); plt.ylabel('Query Timestep')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"[SAVED] {save_path}")
    except Exception as e:
        print(f"[WARN] Could not generate attention heatmap: {e}")


def plot_balanced_vs_unbalanced(balanced_metrics, unbalanced_metrics,
                                save_path='results/balanced_vs_unbalanced.png'):
    """Bar chart comparing HACRN performance on balanced vs unbalanced data."""
    labels = ['Accuracy', 'Precision', 'Recall', 'F1']
    bal_vals   = [balanced_metrics[m]   for m in labels]
    unbal_vals = [unbalanced_metrics[m] for m in labels]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, bal_vals,   width, label='Balanced (SMOTE)',   color='mediumseagreen')
    ax.bar(x + width/2, unbal_vals, width, label='Unbalanced (Raw)', color='indianred')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_title('HACRN Performance: Balanced vs Unbalanced Dataset', fontsize=13)
    ax.set_ylabel('Score'); ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


def plot_kfold_results(cv_results, save_path='results/kfold_results.png'):
    """Plots 5-fold cross-validation accuracy for each DL model."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for model_name, fold_metrics in cv_results.items():
        accs = [m['Accuracy'] for m in fold_metrics]
        ax.plot(range(1, len(accs)+1), accs, marker='o', linewidth=2, label=model_name)
    ax.set_xlabel('Fold'); ax.set_ylabel('Accuracy')
    ax.set_title('5-Fold Cross-Validation Accuracy', fontsize=13)
    ax.set_xticks(range(1, 6))
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


# ============================================================================
# 7. MAIN EXPERIMENT
# ============================================================================

def evaluate_dl_model(build_fn, X_train, y_train, X_test, y_test,
                      model_name, epochs=15, batch_size=64):
    """
    Trains a deep learning model, evaluates it, and returns metrics + artifacts.
    """
    X_tr = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
    X_te = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
    input_shape = (X_tr.shape[1], 1)

    print(f"\n[INFO] Training {model_name}...")
    start = time.time()
    model = build_fn(input_shape)

    callbacks = [
        EarlyStopping(patience=3, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(factor=0.5, patience=2, verbose=0),
    ]
    history = model.fit(X_tr, y_train, epochs=epochs, batch_size=batch_size,
                        validation_split=0.2, callbacks=callbacks, verbose=0)
    elapsed = time.time() - start

    y_pred = (model.predict(X_te, verbose=0) > 0.5).astype(int).ravel()
    y_prob = model.predict(X_te, verbose=0).ravel()

    metrics = {
        'Accuracy' : accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall'   : recall_score(y_test, y_pred, zero_division=0),
        'F1'       : f1_score(y_test, y_pred, zero_division=0),
        'AUC'      : roc_auc_score(y_test, y_prob),
        'Time (s)' : round(elapsed, 2),
    }
    return model, history, y_pred, y_prob, metrics


def run_experiment():
    """
    Main pipeline:
      1. Load & preprocess NSL-KDD (balanced + unbalanced)
      2. Feature selection
      3. Train traditional ML baselines
      4. Train DL baselines (LSTM, CNN-GRU)
      5. Train proposed HACRN
      6. 5-Fold Cross-Validation for DL models
      7. Balanced vs Unbalanced comparison
      8. Generate all visualizations
    """
    os.makedirs("results", exist_ok=True)

    # ---- Step 1: Load data (balanced with SMOTE) ----
    print("=" * 70)
    print("STEP 1: Loading and Preprocessing Data (Balanced)")
    print("=" * 70)
    X_train_b, X_test_b, y_train_b, y_test_b, feat_names = load_and_preprocess(apply_smote=True)

    # Also load unbalanced version for comparison
    print("\n[INFO] Loading unbalanced version for comparison...")
    X_train_u, X_test_u, y_train_u, y_test_u, _ = load_and_preprocess(apply_smote=False)

    # ---- Step 2: Feature Selection ----
    print("\n" + "=" * 70)
    print("STEP 2: Feature Selection (Mutual Information)")
    print("=" * 70)
    X_tr_sel, X_te_sel, sel_names, mi_scores = select_features(
        X_train_b, y_train_b, X_test_b, feat_names, k=30
    )
    X_tr_sel_u, X_te_sel_u, _, _ = select_features(
        X_train_u, y_train_u, X_test_u, feat_names, k=30
    )

    # ---- Step 3: Traditional ML Baselines ----
    print("\n" + "=" * 70)
    print("STEP 3: Training Traditional ML Baselines")
    print("=" * 70)
    ml_results = train_traditional_ml(X_tr_sel, y_train_b, X_te_sel, y_test_b)

    # ---- Step 4 & 5: Deep Learning Models ----
    print("\n" + "=" * 70)
    print("STEP 4: Training Deep Learning Models (Balanced Data)")
    print("=" * 70)
    dl_models = {
        'LSTM'          : build_baseline_lstm,
        'CNN-GRU'       : build_baseline_cnn_gru,
        'HACRN (Ours)'  : build_proposed_hacrn,
    }

    all_results = dict(ml_results)  # Start with traditional ML results
    best_history = None
    best_model = None
    best_y_pred = None
    best_y_prob = None

    # Subsample training data for DL models to keep runtime reasonable
    dl_max = 60000
    if X_tr_sel.shape[0] > dl_max:
        dl_idx = np.random.choice(X_tr_sel.shape[0], dl_max, replace=False)
        X_tr_dl, y_tr_dl = X_tr_sel[dl_idx], y_train_b[dl_idx]
        print(f"[INFO] Subsampled to {dl_max} for DL training.")
    else:
        X_tr_dl, y_tr_dl = X_tr_sel, y_train_b

    for name, build_fn in dl_models.items():
        model, history, y_pred, y_prob, metrics = evaluate_dl_model(
            build_fn, X_tr_dl, y_tr_dl, X_te_sel, y_test_b, name, epochs=10
        )
        all_results[name] = metrics
        if name == 'HACRN (Ours)':
            best_history = history
            best_model   = model
            best_y_pred  = y_pred
            best_y_prob  = y_prob

    # ---- Step 5: 5-Fold Cross-Validation ----
    print("\n" + "=" * 70)
    print("STEP 5: 5-Fold Stratified Cross-Validation (DL Models)")
    print("=" * 70)
    cv_results = {}
    for name, build_fn in dl_models.items():
        print(f"\n  --- {name} ---")
        fold_metrics, mean_metrics = kfold_evaluate(
            build_fn, X_tr_sel, y_train_b, n_splits=5, epochs=8, batch_size=64,
            max_samples=15000
        )
        cv_results[name] = fold_metrics

    # ---- Step 6: Balanced vs Unbalanced Comparison ----
    print("\n" + "=" * 70)
    print("STEP 6: Balanced vs Unbalanced Dataset Comparison")
    print("=" * 70)
    # Use subsets for faster balanced/unbalanced comparison
    n_sub = min(20000, X_tr_sel.shape[0])
    idx_b = np.random.choice(X_tr_sel.shape[0], n_sub, replace=False)
    n_sub_u = min(20000, X_tr_sel_u.shape[0])
    idx_u = np.random.choice(X_tr_sel_u.shape[0], n_sub_u, replace=False)
    _, _, _, _, balanced_metrics = evaluate_dl_model(
        build_proposed_hacrn, X_tr_sel[idx_b], y_train_b[idx_b], X_te_sel, y_test_b,
        "HACRN (Balanced)", epochs=10
    )
    _, _, _, _, unbalanced_metrics = evaluate_dl_model(
        build_proposed_hacrn, X_tr_sel_u[idx_u], y_train_u[idx_u], X_te_sel_u, y_test_u,
        "HACRN (Unbalanced)", epochs=10
    )

    # ---- Step 7: Generate All Visualizations ----
    print("\n" + "=" * 70)
    print("STEP 7: Generating Visualizations")
    print("=" * 70)

    # Build comparison DataFrame
    df_all = pd.DataFrame(all_results).T
    print("\n--- FULL COMPARATIVE RESULTS ---")
    print(df_all.to_string())
    print()

    # Classification report for proposed model
    print("--- HACRN Classification Report ---")
    print(classification_report(y_test_b, best_y_pred, target_names=['Normal', 'Attack']))

    # Save all plots
    plot_training_curves(best_history)
    plot_confusion_matrix(y_test_b, best_y_pred)
    plot_roc_curve(y_test_b, best_y_prob)
    plot_comparison_bar(df_all)
    plot_feature_importance(feat_names, mi_scores)
    plot_balanced_vs_unbalanced(balanced_metrics, unbalanced_metrics)
    plot_kfold_results(cv_results)

    # Attention heatmap
    X_sample = X_te_sel.reshape(X_te_sel.shape[0], X_te_sel.shape[1], 1)
    plot_attention_heatmap(best_model, X_sample, sel_names)

    # Save metrics to CSV
    df_all.to_csv('results/comparative_results.csv')
    print("\n[SAVED] results/comparative_results.csv")

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE — All results saved in 'results/' folder.")
    print("=" * 70)


# ============================================================================
# 8. ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    run_experiment()
