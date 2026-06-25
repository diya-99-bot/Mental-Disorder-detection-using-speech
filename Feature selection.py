# =============================================================================
# FILE: 4_feature_selection.py
# PURPOSE: Aligns text, audio, and label data matrices by participant_id,
#          then applies Recursive Feature Elimination (RFE) to isolate the 
#          best feature subsets for each of the 11 psychiatric targets.
#
# HOW TO USE:
#   1. Save this script as '4_feature_selection.py'
#   2. Run: python 4_feature_selection.py
#
# OUTPUT: Optimized JSON feature listings and minimized feature CSV sheets.
# =============================================================================

import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# =============================================================================
# !! EXPLICITLY CLEANED WINDOWS PATHS USING FORWARD SLASHES !!
# =============================================================================
TEXT_FEATURES_PATH  = "D:/dataset/text_features.csv"
AUDIO_FEATURES_PATH = "D:/dataset/d/outputs/features/recording_level_features.csv"
LABELS_PATH         = "D:/dataset/labels.csv"
OUTPUT_DIR          = "D:/dataset/feature_selection/"

N_TEXT_FEATURES     = 20   # Paper baseline selection count for text
N_AUDIO_FEATURES    = 15   # Paper baseline selection count for audio
# =============================================================================

DISORDERS = [
    "Depression", "Anxiety_Disorder", "Bipolar_Disorder", "Schizophrenia",
    "PTSD", "ASD", "Social_Anxiety", "OCD", "Eating_Disorders", "ADHD", "BPD"
]


def load_audio_features(path):
    """
    Loads recording_level_features.csv, cleans string format tokens 
    like '300_AUDIO' into neat integer indexes, and strips non-feature meta columns.
    """
    df = pd.read_csv(path)

    # Extract numeric participant ID from string format (e.g., "300_AUDIO" -> 300)
    df["participant_id"] = df["file_id"].astype(str).str.extract(r"(\d+)").astype(int)
    df = df.set_index("participant_id")

    # Drop non-feature structural columns
    cols_to_drop = ["file_id", "num_segments", "total_speech_sec"]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    print(f"  Audio features loaded: {df.shape[0]} participants, {df.shape[1]} features")
    return df


def run_rfe(X, y, n_features, model_type="logistic"):
    """Runs Recursive Feature Elimination, pruning low-importance parameters safely."""
    # Drop columns with zero variance (static values cause model convergence failures)
    zero_var = X.columns[X.std() == 0].tolist()
    if zero_var:
        X = X.drop(columns=zero_var)
        
    n_features = min(n_features, X.shape[1])

    # Safeguard against extreme class imbalance for sparse target targets
    if y.sum() < 5:
        print(f"      [Guardrail] Only {y.sum()} positives found — selecting top baseline features directly.")
        return list(X.columns[:n_features])

    if model_type == "logistic":
        estimator = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    else:
        estimator = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    selector = RFE(estimator, n_features_to_select=n_features, step=5)
    selector.fit(X, y)
    return X.columns[selector.support_].tolist()


def main():
    print("=" * 60)
    print("STEP 4: CLINICAL FEATURE SELECTION PIPELINE")
    print("=" * 60)

    # Verification Checks
    for path_name, path_val in [("Text Features", TEXT_FEATURES_PATH), 
                                ("Audio Features", AUDIO_FEATURES_PATH), 
                                ("Labels Spreadsheet", LABELS_PATH)]:
        if not os.path.exists(path_val):
            print(f"ERROR: Cannot find {path_name} at target path: {path_val}")
            return

    # Load data structures
    print("\nLoading aligned text feature matrix...")
    df_text = pd.read_csv(TEXT_FEATURES_PATH, index_col="participant_id")
    print(f"  Text features read: {df_text.shape}")

    print("\nLoading structural audio features...")
    df_audio = load_audio_features(AUDIO_FEATURES_PATH)

    print("\nLoading binary mental health labels...")
    df_labels = pd.read_csv(LABELS_PATH, index_col="participant_id")

    # Align to common intersecting participants across all files
    common_ids = df_text.index.intersection(df_audio.index).intersection(df_labels.index)
    print(f"\nTotal common intersecting participants verified across ALL logs: {len(common_ids)}")

    if len(common_ids) == 0:
        print("CRITICAL ERROR: No intersecting participant matches found between matrices!")
        return

    df_text   = df_text.loc[common_ids]
    df_audio  = df_audio.loc[common_ids]
    df_labels = df_labels.loc[common_ids]

    # Handle explicit null safety
    df_text.fillna(0, inplace=True)
    df_audio.fillna(0, inplace=True)

    disorder_cols = [c for c in df_labels.columns if c in DISORDERS]

    selected_text  = {}
    selected_audio = {}
    selected_multi = {}

    for disorder in disorder_cols:
        print(f"\n{'─'*60}")
        print(f" Target Disorder Profile: {disorder} (Positives: {df_labels[disorder].sum()}/{len(df_labels)})")
        y = df_labels[disorder]

        # Text Feature Engineering Loop (Logistic Regression Recommendation)
        print(f"    Processing Text RFE (Targeting Top {N_TEXT_FEATURES} features)...")
        text_feats = run_rfe(df_text, y, N_TEXT_FEATURES, "logistic")
        selected_text[disorder] = text_feats

        # Audio Feature Engineering Loop (Random Forest Recommendation)
        print(f"    Processing Audio RFE (Targeting Top {N_AUDIO_FEATURES} features)...")
        audio_feats = run_rfe(df_audio, y, N_AUDIO_FEATURES, "rf")
        selected_audio[disorder] = audio_feats

        # Multimodal Fusion Configuration (Top 20 Text features + Top 10 Audio features)
        selected_multi[disorder] = text_feats + audio_feats[:10]
        print(f"    Unified Multimodal Profile Size: {len(selected_multi[disorder])} features")

    # Save output dictionaries
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    with open(os.path.join(OUTPUT_DIR, "selected_features_text.json"), "w") as f:
        json.dump(selected_text, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "selected_features_audio.json"), "w") as f:
        json.dump(selected_audio, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "selected_features_multi.json"), "w") as f:
        json.dump(selected_multi, f, indent=2)

    # Compile the unique union across all selected subsets to filter the global CSV columns
    all_text_feats  = list(set(f for v in selected_text.values() for f in v if f in df_text.columns))
    all_audio_feats = list(set(f for v in selected_audio.values() for f in v if f in df_audio.columns))

    df_text[all_text_feats].to_csv(os.path.join(OUTPUT_DIR, "final_text_features.csv"))
    df_audio[all_audio_feats].to_csv(os.path.join(OUTPUT_DIR, "final_audio_features.csv"))

    # Concatenate optimized text and audio indices side-by-side to construct multimodal profiles
    all_multi_text  = list(set([f for v in selected_multi.values() for f in v if f in df_text.columns]))
    all_multi_audio = list(set([f for v in selected_multi.values() for f in v if f in df_audio.columns]))
    
    df_multi = pd.concat([df_text[all_multi_text], df_audio[all_multi_audio]], axis=1)
    df_multi.to_csv(os.path.join(OUTPUT_DIR, "final_multi_features.csv"))

    print(f"\n{'='*60}")
    print("SUCCESS: PIPELINE FEATURE SELECTION COMPLETE")
    print(f"  Saved clean structural logs out to: {OUTPUT_DIR}")
    print(f"  --> final_text_features.csv : {df_text[all_text_feats].shape}")
    print(f"  --> final_audio_features.csv: {df_audio[all_audio_feats].shape}")
    print(f"  --> final_multi_features.csv: {df_multi.shape}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()