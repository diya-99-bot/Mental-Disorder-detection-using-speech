# =============================================================================
# FILE: 5_train_models.py
# PURPOSE: Train all 4 ML models (SVM, Random Forest, Logistic Regression,
#          Dense Neural Network) on text, audio, and multimodal features
#          for EACH disorder. Uses 5-fold cross-validation.
#          Saves trained models to disk.
#
# HOW TO USE:
#   Run AFTER Step 4 (feature selection).
#   Command: python 5_train_models.py
#
#   OUTPUT:
#     D:/dataset/models/      — folder of saved .pkl model binary files
#     D:/dataset/cv_results.csv — cross-validation accuracy scores sheet
# =============================================================================

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, f1_score, roc_auc_score, accuracy_score

# =============================================================================
# !! CORRECTED PATHS TO MATCH YOUR STEP 4 OUTPUT LOCATIONS !!
# =============================================================================
TEXT_FEATURES_PATH  = "D:/dataset/feature_selection/final_text_features.csv"
AUDIO_FEATURES_PATH = "D:/dataset/feature_selection/final_audio_features.csv"
MULTI_FEATURES_PATH = "D:/dataset/feature_selection/final_multi_features.csv"
LABELS_PATH         = "D:/dataset/labels.csv"

SELECTED_TEXT_JSON  = "D:/dataset/feature_selection/selected_features_text.json"
SELECTED_AUDIO_JSON = "D:/dataset/feature_selection/selected_features_audio.json"
SELECTED_MULTI_JSON = "D:/dataset/feature_selection/selected_features_multi.json"

MODELS_DIR          = "D:/dataset/models"
OUTPUT_CV_PATH      = "D:/dataset/cv_results.csv"
# =============================================================================

DISORDERS = [
    "Depression", "Anxiety_Disorder", "Bipolar_Disorder", "Schizophrenia",
    "PTSD", "ASD", "Social_Anxiety", "OCD", "Eating_Disorders", "ADHD", "BPD"
]

N_FOLDS = 5   # 5-fold cross-validation as per paper standards


# ---------------------------------------------------------------------------
# SECTION A: Define all 4 machine learning pipelines
# ---------------------------------------------------------------------------
def get_models():
    """
    Returns a dict of model_name -> sklearn Pipeline (scaler + model).
    Scaling is processed inside the cross-validation loops to eliminate data leakage.
    """
    models = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(
                kernel="linear",
                C=1.0,
                probability=True,        # Required for AUC-ROC calculation
                random_state=42,
                class_weight="balanced"  # Automatically balances sparse disorder targets
            ))
        ]),

        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            ))
        ]),

        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                solver="lbfgs",
                C=1.0,
                random_state=42,
                class_weight="balanced"
            ))
        ]),

        "DenseLayers": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32),  # Multi-layer Perceptron dense architecture
                activation="relu",
                max_iter=500,
                random_state=42,
                early_stopping=True,          # Prevents validation overfitting splits
                validation_fraction=0.1
            ))
        ]),
    }
    return models


# ---------------------------------------------------------------------------
# SECTION B: Stratified Cross-Validation Execution Engine
# ---------------------------------------------------------------------------
def run_cross_validation(X, y, models, n_folds=5):
    """
    Runs K-fold validation across models. 
    Tracks Accuracy, ROC-AUC, F1-Score (Positives), and F1-Score (Negatives).
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    scorers = {
        "accuracy":  make_scorer(accuracy_score),
        "auc_roc":   make_scorer(roc_auc_score, response_method="predict_proba"),
        "f1_1s":     make_scorer(f1_score, pos_label=1, zero_division=0),
        "f1_0s":     make_scorer(f1_score, pos_label=0, zero_division=0),
    }

    results = {}
    for model_name, model in models.items():
        if len(np.unique(y)) < 2:
            results[model_name] = {"accuracy": 0.0, "auc_roc": 0.0, "f1_1s": 0.0, "f1_0s": 0.0}
            continue

        try:
            cv_scores = cross_validate(
                model, X, y,
                cv=cv,
                scoring=scorers,
                return_train_score=False,
                n_jobs=-1
            )
            results[model_name] = {
                "accuracy": np.mean(cv_scores["test_accuracy"]),
                "auc_roc":  np.mean(cv_scores["test_auc_roc"]),
                "f1_1s":    np.mean(cv_scores["test_f1_1s"]),
                "f1_0s":    np.mean(cv_scores["test_f1_0s"]),
            }
        except Exception as e:
            print(f"        {model_name}: ERROR execution evaluation — {e}")
            results[model_name] = {"accuracy": 0.0, "auc_roc": 0.0, "f1_1s": 0.0, "f1_0s": 0.0}

    return results


def train_final_model(X, y, model):
    """Trains final model weights on the entire set for persistence loading."""
    if len(np.unique(y)) < 2:
        return None
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# SECTION C: Core Modality Evaluation Loops
# ---------------------------------------------------------------------------
def main():
    print("=" * 60)
    print("STEP 5: TRAINING MODELS & ACCURACY EXTRACTION")
    print("=" * 60)

    # Verification Checks
    for name, p in [("Text Matrix", TEXT_FEATURES_PATH), ("Audio Matrix", AUDIO_FEATURES_PATH), ("Labels", LABELS_PATH)]:
        if not os.path.exists(p):
            print(f"CRITICAL ERROR: File missing at path: {p}")
            return

    os.makedirs(MODELS_DIR, exist_ok=True)

    # Read matrices
    df_text   = pd.read_csv(TEXT_FEATURES_PATH,  index_col="participant_id")
    df_audio  = pd.read_csv(AUDIO_FEATURES_PATH, index_col="participant_id")
    df_multi  = pd.read_csv(MULTI_FEATURES_PATH, index_col="participant_id")
    df_labels = pd.read_csv(LABELS_PATH,         index_col="participant_id")

    # Load RFE feature structures
    with open(SELECTED_TEXT_JSON)  as f: selected_text  = json.load(f)
    with open(SELECTED_AUDIO_JSON) as f: selected_audio = json.load(f)
    with open(SELECTED_MULTI_JSON) as f: selected_multi = json.load(f)

    # Align samples cleanly
    common_ids = df_text.index.intersection(df_audio.index).intersection(df_labels.index)
    df_text   = df_text.loc[common_ids].fillna(0)
    df_audio  = df_audio.loc[common_ids].fillna(0)
    df_multi  = df_multi.loc[common_ids].fillna(0)
    df_labels = df_labels.loc[common_ids]

    disorder_cols = [c for c in df_labels.columns if c in DISORDERS]
    all_cv_rows = []

    for disorder in disorder_cols:
        y = df_labels[disorder].values
        print(f"\n{'─'*60}")
        print(f"TARGET MODELING: {disorder} (Class Distribution: {y.sum()} Pos / {len(y)} Total)")
        print(f"{'─'*60}")

        # ── TEXT MODALITY PIPELINE ──
        print(f"  [Evaluating Text Columns...]")
        text_cols = [c for c in selected_text.get(disorder, []) if c in df_text.columns]
        X_text = df_text[text_cols].values
        
        models = get_models()
        cv_text = run_cross_validation(X_text, y, models, N_FOLDS)
        for model_name, scores in cv_text.items():
            print(f"    {model_name:20s} Accuracy: {scores['accuracy']:.3f} | AUC: {scores['auc_roc']:.3f} | F1-Positive: {scores['f1_1s']:.3f}")
            all_cv_rows.append({"disorder": disorder, "modality": "text", "model": model_name, **scores})

        # Save Text Model
        for model_name, model_obj in models.items():
            final_m = train_final_model(X_text, y, model_obj)
            if final_m:
                with open(os.path.join(MODELS_DIR, f"{disorder}_text_{model_name}.pkl"), "wb") as f:
                    pickle.dump({"model": final_m, "features": text_cols, "modality": "text"}, f)

        # ── AUDIO MODALITY PIPELINE ──
        print(f"\n  [Evaluating Audio Columns...]")
        audio_cols = [c for c in selected_audio.get(disorder, []) if c in df_audio.columns]
        X_audio = df_audio[audio_cols].values
        
        models = get_models()
        cv_audio = run_cross_validation(X_audio, y, models, N_FOLDS)
        for model_name, scores in cv_audio.items():
            print(f"    {model_name:20s} Accuracy: {scores['accuracy']:.3f} | AUC: {scores['auc_roc']:.3f} | F1-Positive: {scores['f1_1s']:.3f}")
            all_cv_rows.append({"disorder": disorder, "modality": "audio", "model": model_name, **scores})

        # Save Audio Model
        for model_name, model_obj in models.items():
            final_m = train_final_model(X_audio, y, model_obj)
            if final_m:
                with open(os.path.join(MODELS_DIR, f"{disorder}_audio_{model_name}.pkl"), "wb") as f:
                    pickle.dump({"model": final_m, "features": audio_cols, "modality": "audio"}, f)

        # ── MULTIMODAL FUSION PIPELINE ──
        print(f"\n  [Evaluating Multimodal Fusion...]")
        multi_feats = selected_multi.get(disorder, [])
        text_part   = [c for c in multi_feats if c in df_text.columns]
        audio_part  = [c for c in multi_feats if c in df_audio.columns]
        X_multi = np.hstack([df_text[text_part].values, df_audio[audio_part].values])
        
        models = get_models()
        cv_multi = run_cross_validation(X_multi, y, models, N_FOLDS)
        for model_name, scores in cv_multi.items():
            print(f"    {model_name:20s} Accuracy: {scores['accuracy']:.3f} | AUC: {scores['auc_roc']:.3f} | F1-Positive: {scores['f1_1s']:.3f}")
            all_cv_rows.append({"disorder": disorder, "modality": "multimodal", "model": model_name, **scores})

        # Save Multimodal Model
        for model_name, model_obj in models.items():
            final_m = train_final_model(X_multi, y, model_obj)
            if final_m:
                with open(os.path.join(MODELS_DIR, f"{disorder}_multimodal_{model_name}.pkl"), "wb") as f:
                    pickle.dump({"model": final_m, "features": text_part + audio_part, "modality": "multimodal"}, f)

    # Output persistent metric files
    df_cv = pd.DataFrame(all_cv_rows)
    df_cv.to_csv(OUTPUT_CV_PATH, index=False)
    
    print(f"\n{'='*60}")
    print("SUCCESS: PIPELINE MODEL TRAINING COMPLETE")
    print(f"  Accuracy cross-validation logs compiled to: {OUTPUT_CV_PATH}")
    print(f"  Trained model weights serialized to: {MODELS_DIR}/")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()