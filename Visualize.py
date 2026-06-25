# =============================================================================
# FILE: 7_visualize.py
# PURPOSE: Read final accuracy results and generate publication-quality visual
#          plots evaluating the 11 mental health disorders.
#
# HOW TO USE:
#   Run AFTER Step 6 completes.
#   Command: python 7_visualize.py
# =============================================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Path configurations
SUMMARY_PATH = "D:/dataset/final_accuracy_summary.csv"
CV_RESULTS_PATH = "D:/dataset/cv_results.csv"
ACCURACY_PLOT_OUT = "D:/dataset/disorder_accuracy_chart.png"
MODALITY_COMPARE_OUT = "D:/dataset/modality_comparison_chart.png"

def main():
    print("=" * 60)
    print("STEP 7: GENERATING PERFORMANCE PLOTS")
    print("=" * 60)

    if not os.path.exists(SUMMARY_PATH) or not os.path.exists(CV_RESULTS_PATH):
        print("ERROR: Missing summary evaluation files inside D:/dataset/.")
        print("Please ensure Step 5 and Step 6 have completed successfully.")
        return

    # Load dataframes
    df_summary = pd.read_csv(SUMMARY_PATH)
    df_cv = pd.read_csv(CV_RESULTS_PATH)

    # Set aesthetic styles
    sns.set_theme(style="whitegrid")
    
    # -------------------------------------------------------------------------
    # PLOT 1: Peak Cross-Validation Accuracy By Disorder
    # -------------------------------------------------------------------------
    plt.figure(figsize=(14, 7))
    
    # Sort by accuracy to make the bar plot clean and readable
    df_summary_sorted = df_summary.sort_values(by="Peak_CrossVal_Accuracy", ascending=False)
    
    ax1 = sns.barplot(
        x="Disorder", 
        y="Peak_CrossVal_Accuracy", 
        hue="Best_Modality", 
        data=df_summary_sorted, 
        palette="viridis",
        dodge=False
    )
    
    plt.title("Peak Predictive Accuracy Across Mental Health Targets", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Target Condition / Disorder", fontsize=12, labelpad=10)
    plt.ylabel("Mean Accuracy (5-Fold Stratified CV)", fontsize=12, labelpad=10)
    plt.ylim(0.65, 1.05)
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="Optimal Modality Choice", loc="lower left", frameon=True)
    
    # Annotate numerical data markers on top of each bar
    for p in ax1.patches:
        height = p.get_height()
        if height > 0:
            ax1.annotate(f"{height:.3f}", 
                        (p.get_x() + p.get_width() / 2., height), 
                        ha='center', va='center', 
                        xytext=(0, 8), 
                        textcoords='offset points', 
                        fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_OUT, dpi=300)
    plt.close()
    print(f"  [Plot Saved] Peak Summary Chart: {ACCURACY_PLOT_OUT}")

    # -------------------------------------------------------------------------
    # PLOT 2: Comprehensive Modality Breakdown (Text vs Audio vs Multimodal)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(15, 7))
    
    # Group raw cross-validation entries to get the max accuracy achieved per modality per disorder
    df_modality_max = df_cv.groupby(["disorder", "modality"])["accuracy"].max().reset_index()
    
    ax2 = sns.barplot(
        x="disorder",
        y="accuracy",
        hue="modality",
        data=df_modality_max,
        palette="muted"
    )
    
    plt.title("Modality Comparison Across Input Vector Layer Profiles", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Target Condition / Disorder", fontsize=12, labelpad=10)
    plt.ylabel("Maximum Cross-Validation Accuracy", fontsize=12, labelpad=10)
    plt.ylim(0.5, 1.05)
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="Data Streams Assessed", loc="lower left", frameon=True)
    
    plt.tight_layout()
    plt.savefig(MODALITY_COMPARE_OUT, dpi=300)
    plt.close()
    print(f"  [Plot Saved] Modality Breakdown Chart: {MODALITY_COMPARE_OUT}")
    print("\nSUCCESS: All visualization plots exported cleanly to D:/dataset/")

if __name__ == "__main__":
    main()