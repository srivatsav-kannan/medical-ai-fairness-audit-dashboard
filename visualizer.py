import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def create_combined_visual(file_list):
    SKIN_MAP = {12: "Light skin", 34: "Olive skin", 56: "Dark skin"}

    # Create figure with subplots: rows = files, cols = skin tones
    n_files = len(file_list)
    fig, axes = plt.subplots(n_files, 3, figsize=(15, 5 * n_files))

    # Ensure axes is 2D even with single file
    if n_files == 1:
        axes = axes.reshape(1, -1)

    for file_idx, file_name in enumerate(file_list):
        df = pd.read_csv(file_name)

        # Handle both 'skin_tone_code' and 'skin_tone' columns
        if 'skin_tone_code' in df.columns:
            tone_col = 'skin_tone_code'
        elif 'skin_tone' in df.columns:
            # Map skin_tone strings to codes if needed
            reverse_map = {v: k for k, v in SKIN_MAP.items()}
            if df['skin_tone'].dtype == 'object':
                df['skin_tone_code'] = df['skin_tone'].map(reverse_map)
                tone_col = 'skin_tone_code'
            else:
                tone_col = 'skin_tone'
        else:
            raise ValueError(f"No skin tone column found in {file_name}")

        unique_tones = sorted(df[tone_col].unique())

        print(f"\n{'=' * 70}")
        print(f"FILE: {file_name}")
        print('=' * 70)

        for idx, tone_code in enumerate(unique_tones):
            group_data = df[df[tone_col] == tone_code]
            y_true = group_data['y_true'].values
            y_pred = group_data['y_pred'].values
            cm = confusion_matrix(y_true, y_pred)

            # Plot
            ax = axes[file_idx, idx]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=['Neg', 'Pos'],
                        yticklabels=['Neg', 'Pos'],
                        cbar=False)

            # Title includes file name on first row
            if file_idx == 0:
                title = f'{SKIN_MAP[tone_code]}\n{file_name.replace(".csv", "")}\n(n={len(group_data)})'
            else:
                title = f'{file_name.replace(".csv", "")}\n(n={len(group_data)})'

            ax.set_title(title, fontsize=9)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')

            # Print numeric results
            tn, fp, fn, tp = cm.ravel()
            print(f"\n{SKIN_MAP[tone_code]} (n={len(group_data)}):")
            print(f"  TN: {tn:3d}  |  FP: {fp:3d}")
            print(f"  FN: {fn:3d}  |  TP: {tp:3d}")
            print(f"  TPR: {tp / (tp + fn):.3f}  |  FPR: {fp / (fp + tn):.3f}")
            print(f"  Precision: {tp / (tp + fp) if (tp + fp) > 0 else 0:.3f}")
            print(f"  Accuracy: {(tp + tn) / (tp + tn + fp + fn):.3f}")

    # Add row labels on the left
    for file_idx, file_name in enumerate(file_list):
        fig.text(0.01, 1 - (file_idx + 0.5) / n_files,
                 file_name.replace('_', ' ').replace('.csv', ''),
                 va='center', ha='left', rotation=90, fontsize=12, weight='bold')

    plt.tight_layout(rect=[0.03, 0, 1, 1])
    plt.savefig('all_confusion_matrices.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved all_confusion_matrices.png")
    plt.close()


# List of files to visualize
files = [
    'ddi_fairness_audit_resnet.csv',
    'ddi_fairness_audit_debiased.csv',
    'rl_simple_audit'
]

# Filter only files that exist
import os

existing_files = [f for f in files if os.path.exists(f)]

if existing_files:
    create_combined_visual(existing_files)
else:
    print("No CSV files found!")