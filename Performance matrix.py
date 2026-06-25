# =============================================================================
# FILE: 7_performance_metrics.py
# PURPOSE: Calculate explicit Precision, Recall, F1-Scores, and plot actual
#          ROC-AUC curves for all 11 disorders across modalities.
#
# HOW TO USE:
#   Run in your VS Code terminal:
#   python 7_performance_metrics.py
# =============================================================================

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, roc_curve, auc
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

# Path Configurations
TEXT_FEATURES_PATH  = "D:/dataset/feature_selection/final_text_features.csv"
AUDIO_FEATURES_PATH = "D:/dataset/feature_selection/final_audio_features.csv"
LABELS_PATH         = "D:/dataset/labels.csv"
SELECTED_MULTI_JSON = "D:/dataset/feature_selection/selected_features_multi.json"
METRICS_OUT_PATH    = "D:/dataset/detailed_performance_metrics.csv"
ROC_PLOT_OUT_PATH   = "D:/dataset/multimodal_roc_curves.png"

DISORDERS = [
    "Depression", "Anxiety_Disorder", "Bipolar_Disorder", "Schizophrenia",
    "PTSD", "ASD", "Social_Anxiety", "OCD", "Eating_Disorders", "ADHD", "BPD"
]

def get_best_model_for_disorder(disorder):
    """Assigns the highest performing classifier model based on your Step 6 findings."""
    if disorder in ["Bipolar_Disorder", "Depression", "Eating_Disorders", "OCD", "BPD"]:
        return LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0, random_state=42, class_weight="balanced")
    elif disorder == "Social_Anxiety":
        return RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1)
    else: # ADHD, ASD, Anxiety_Disorder, Schizophrenia, PTSD use SVM
        return SVC(kernel="linear", C=1.0, probability=True, random_state=42, class_weight="balanced")

def main():
    print("=" * 70)
    print("STEP 7: CALCULATING DETAILED METRICS & GENERATING ROC CURVES")
    print("=" * 70)

    # Load features and labels
    df_text = pd.read_csv(TEXT_FEATURES_PATH, index_col="participant_id")
    df_audio = pd.read_csv(AUDIO_FEATURES_PATH, index_col="participant_id")
    df_labels = pd.read_csv(LABELS_PATH, index_col="participant_id")

    with open(SELECTED_MULTI_JSON) as f:
        selected_multi = json.load(f)

    # Clean alignment
    common_ids = df_text.index.intersection(df_audio.index).intersection(df_labels.index)
    df_text, df_audio, df_labels = df_text.loc[common_ids], df_audio.loc[common_ids], df_labels.loc[common_ids]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    detailed_rows = []

    # Initialize plotting for ROC-AUC curves
    plt.figure(figsize=(10, 8))
    colors = plt.cm.get_cmap('tab20', len(DISORDERS))

    print(f"\n{'DISORDER':20s} | {'PRECISION':9s} | {'RECALL':8s} | {'F1-SCORE':8s} | {'ROC-AUC':8s}")
    print("-" * 65)

    for idx, disorder in enumerate(DISORDERS):
        if disorder not in df_labels.columns:
            continue

        y = df_labels[disorder].values
        if len(np.unique(y)) < 2:
            continue

        # Reconstruct the optimal Multimodal configuration for this specific disorder
        multi_feats = selected_multi.get(disorder, [])
        text_part = [c for c in multi_feats if c in df_text.columns]
        audio_part = [c for c in multi_feats if c in df_audio.columns]
        X = np.hstack([df_text[text_part].fillna(0).values, df_audio[audio_part].fillna(0).values])

        oof_preds = np.zeros_like(y)
        oof_probs = np.zeros(len(y))

        # Out-of-fold validation execution to collect predictions cleanly
        for train_idx, val_idx in cv.split(X, y):
            scaler = StandardScaler()
            X_train, X_val = scaler.fit_transform(X[train_idx]), scaler.transform(X[val_idx])
            
            clf = get_best_model_for_disorder(disorder)
            clf.fit(X_train, y[train_idx])
            
            oof_preds[val_idx] = clf.predict(X_val)
            oof_probs[val_idx] = clf.predict_proba(X_val)[:, 1]

        # Calculate exact Precision, Recall, and F1-Scores for the positive class (1)
        precision, recall, f1, _ = precision_recall_fscore_support(y, oof_preds, pos_label=1, average='binary', zero_division=0)
        
        # Calculate explicit ROC Curve vectors
        fpr, tpr, _ = roc_curve(y, oof_probs)
        roc_auc = auc(fpr, tpr)

        print(f"{disorder:20s} | {precision:.3f}     | {recall:.3f}   | {f1:.3f}   | {roc_auc:.3f}")

        detailed_rows.append({
            "Disorder": disorder,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(roc_auc, 4)
        })

        # Add line to the ROC Curve visualization
        plt.plot(fpr, tpr, color=colors(idx), lw=2, label=f'{disorder} (AUC = {roc_auc:.2f})')

    print("-" * 65)

    # Save out tabular reporting log
    pd.DataFrame(detailed_rows).to_csv(METRICS_OUT_PATH, index=False)
    print(f"[Metrics Saved] Tabular metrics exported to: {METRICS_OUT_PATH}")

    # Finalize and save the ROC graph
    plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=11)
    plt.title('Receiver Operating Characteristic (ROC) Curves - Multimodal Fusion', fontsize=13, fontweight='bold', pad=12)
    plt.legend(loc="lower right", fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig(ROC_PLOT_OUT_PATH, dpi=300)
    plt.close()
    print(f"[Plot Saved] ROC-AUC curves diagram saved to: {ROC_PLOT_OUT_PATH}\n")

if __name__ == "__main__":
    main()