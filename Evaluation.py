# =============================================================================
# FILE: 6_evaluate.py
# PURPOSE: Read cross-validation results and print an absolute accuracy summary
#          table for all 11 disorders, showcasing the best modality/model combinations.
#
# HOW TO USE:
#   Run AFTER Step 5 completes.
#   Command: python 6_evaluate.py
# =============================================================================

import os
import pandas as pd

# =============================================================================
# !! PATH CONFIGURATIONS MATCHING YOUR TESTING TARGETS !!
# =============================================================================
CV_RESULTS_PATH = "D:/dataset/cv_results.csv"
SUMMARY_OUT_PATH = "D:/dataset/final_accuracy_summary.csv"
# =============================================================================

def main():
    print("=" * 60)
    print("STEP 6: MODEL PERFORMANCE EVALUATION & REPORTING")
    print("=" * 60)

    if not os.path.exists(CV_RESULTS_PATH):
        print(f"CRITICAL ERROR: Performance log matrix missing at {CV_RESULTS_PATH}")
        print("Please ensure Step 5 (5_train_models.py) finishes running successfully first.")
        return

    # Load performance metrics
    df = pd.read_csv(CV_RESULTS_PATH)

    if df.empty:
        print("ERROR: Cross-validation results file is empty.")
        return

    print(f"\n[Success] Loaded validation matrices tracking {len(df)} total model permutations.")
    
    # Sort to easily extract the highest performing configurations
    df_sorted = df.sort_values(by=["disorder", "accuracy", "auc_roc"], ascending=[True, False, False])

    summary_rows = []
    
    print("\n" + "="*85)
    print(f"{'DISORDER':20s} | {'BEST MODALITY':12s} | {'BEST CLASSIFIER':18s} | {'ACCURACY':8s} | {'AUC-ROC':8s}")
    print("="*85)

    # Group by disorder to find the peak metrics
    for disorder, group in df_sorted.groupby("disorder"):
        best_config = group.iloc[0]
        
        print(f"{disorder:20s} | {best_config['modality']:12s} | {best_config['model']:18s} | "
              f"{best_config['accuracy']:.3f}    | {best_config['auc_roc']:.3f}")
        
        summary_rows.append({
            "Disorder": disorder,
            "Best_Modality": best_config['modality'],
            "Best_Classifier": best_config['model'],
            "Peak_CrossVal_Accuracy": round(best_config['accuracy'], 4),
            "Peak_AUC_ROC": round(best_config['auc_roc'], 4),
            "F1_Score_Positives": round(best_config['f1_1s'], 4)
        })

    print("="*85)

    # Save summary dataframe to a file
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(SUMMARY_OUT_PATH, index=False)
    print(f"\n[Finished] Summary analysis compiled successfully!")
    print(f"Saved printable performance spreadsheets to: {SUMMARY_OUT_PATH}\n")

if __name__ == "__main__":
    main()