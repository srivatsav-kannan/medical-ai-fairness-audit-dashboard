import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import ks_2samp
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import io
import base64
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)
CORS(app)


class EnhancedFairnessAuditor:
    """
    Comprehensive fairness auditor with all standard metrics and clear explanations
    """

    def __init__(self, y_true, y_pred, y_prob, protected_attribute):
        self.y_true = np.asarray(y_true)
        self.y_pred = np.asarray(y_pred)
        self.y_prob = np.asarray(y_prob)
        self.protected = np.asarray(protected_attribute)
        self.groups = np.unique(self.protected)

    def _compute_group_metrics(self, mask):
        y_t = self.y_true[mask]
        y_p = self.y_pred[mask]
        y_s = self.y_prob[mask]

        if len(y_t) == 0:
            return None

        tp = np.sum((y_p == 1) & (y_t == 1))
        tn = np.sum((y_p == 0) & (y_t == 0))
        fp = np.sum((y_p == 1) & (y_t == 0))
        fn = np.sum((y_p == 0) & (y_t == 1))

        total = len(y_t)
        positives = tp + fn
        negatives = fp + tn

        return {
            "n": len(y_t),
            "prevalence": np.mean(y_t),
            "positive_rate": np.mean(y_p),
            "accuracy": (tp + tn) / total,
            "precision": tp / (tp + fp) if (tp + fp) else np.nan,
            "recall_tpr": tp / (tp + fn) if (tp + fn) else np.nan,
            "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
            "fnr": fn / (fn + tp) if (fn + tp) else np.nan,
            "tnr": tn / (tn + fp) if (tn + fp) else np.nan,
            "error_rate": (fp + fn) / total,
            "auc": roc_auc_score(y_t, y_s) if len(np.unique(y_t)) > 1 else np.nan,
            "brier": brier_score_loss(y_t, y_s),
            "mean_score": np.mean(y_s),
            "error_asymmetry": (fn - fp) / total,
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn)
        }

    def audit_table(self):
        rows = {}
        for g in self.groups:
            rows[g] = self._compute_group_metrics(self.protected == g)
        return pd.DataFrame(rows).T

    def compute_fairness_metrics(self):
        """
        Compute all standard fairness metrics with clear explanations
        """
        df = self.audit_table()
        metrics = {}

        # Get reference group (lowest error rate)
        ref_group = str(df['error_rate'].idxmin())

        # For each metric, compare all groups
        for group in df.index:
            group_str = str(group)

            # Calculate all fairness metrics for this group vs reference
            if group_str != ref_group:
                ref_positive_rate = df.loc[ref_group, 'positive_rate']
                group_positive_rate = df.loc[group, 'positive_rate']

                ref_tpr = df.loc[ref_group, 'recall_tpr']
                group_tpr = df.loc[group, 'recall_tpr']

                ref_fpr = df.loc[ref_group, 'fpr']
                group_fpr = df.loc[group, 'fpr']

                ref_tnr = df.loc[ref_group, 'tnr']
                group_tnr = df.loc[group, 'tnr']

                # Statistical Parity Difference (SPD) - same as Demographic Parity
                spd = group_positive_rate - ref_positive_rate

                # Disparate Impact (DI) - ratio of positive rates
                di = group_positive_rate / ref_positive_rate if ref_positive_rate > 0 else np.nan

                # Equal Opportunity Difference (EOD) - TPR difference
                eod = group_tpr - ref_tpr

                # Equalized Odds Difference - both TPR and FPR
                eod_tpr = group_tpr - ref_tpr
                eod_fpr = group_fpr - ref_fpr

                # Average Odds Difference (AAOD)
                aaod = ((group_fpr - ref_fpr) + (group_tpr - ref_tpr)) / 2

                # Average Absolute Odds Difference (ABAD)
                abad = (abs(group_fpr - ref_fpr) + abs(group_tpr - ref_tpr)) / 2

                # Average Equalized Odds Ratio Difference (AEORD)
                aeord = ((group_fpr / ref_fpr if ref_fpr > 0 else 1) +
                         (group_tpr / ref_tpr if ref_tpr > 0 else 1)) / 2 - 1

                # Normalized Positive Difference (NIP) and Negative (NIN)
                total_positive = df['tp'].sum() + df['fn'].sum()
                total_negative = df['fp'].sum() + df['tn'].sum()

                group_positive_pct = (df.loc[group, 'tp'] + df.loc[
                    group, 'fn']) / total_positive if total_positive > 0 else 0
                group_negative_pct = (df.loc[group, 'fp'] + df.loc[
                    group, 'tn']) / total_negative if total_negative > 0 else 0
                group_pred_positive_pct = (df.loc[group, 'tp'] + df.loc[group, 'fp']) / (
                            df['tp'].sum() + df['fp'].sum()) if (df['tp'].sum() + df['fp'].sum()) > 0 else 0

                nip = group_pred_positive_pct - group_positive_pct
                nin = group_pred_positive_pct - group_negative_pct

                # Balance for Positive/Negative Class (BR)
                group_n = df.loc[group, 'n']
                ref_n = df.loc[ref_group, 'n']
                br = (group_n / ref_n) if ref_n > 0 else np.nan

                metrics[f"{group_str}_vs_{ref_group}"] = {
                    "SPD (Statistical Parity Difference)": float(spd),
                    "DI (Disparate Impact)": float(di),
                    "EOD (Equal Opportunity Difference)": float(eod),
                    "EOO_TPR (Equalized Odds - TPR)": float(eod_tpr),
                    "EOO_FPR (Equalized Odds - FPR)": float(eod_fpr),
                    "AAOD (Average Absolute Odds Difference)": float(abad),
                    "AEORD (Average Equalized Odds Ratio Difference)": float(aeord),
                    "NIP (Normalized Positive Difference)": float(nip),
                    "NIN (Normalized Negative Difference)": float(nin),
                    "BR (Balance Ratio)": float(br)
                }

        # Overall fairness summary
        all_values = {}
        for group_metrics in metrics.values():
            for metric_name, value in group_metrics.items():
                if metric_name not in all_values:
                    all_values[metric_name] = []
                if not np.isnan(value):
                    all_values[metric_name].append(abs(value))

        summary = {
            "max_disparity": {k: float(np.max(v)) if v else 0.0 for k, v in all_values.items()},
            "mean_disparity": {k: float(np.mean(v)) if v else 0.0 for k, v in all_values.items()}
        }

        return {
            "pairwise_comparisons": metrics,
            "summary": summary,
            "reference_group": ref_group
        }

    def compute_knn_consistency(self, k=5):
        """
        k-Nearest Neighbors Consistency (KNNC)
        Measures if individuals with similar features get similar predictions across groups
        """
        from sklearn.neighbors import NearestNeighbors

        # Use probability scores as simple feature proxy
        X = self.y_prob.reshape(-1, 1)

        results = {}
        for group in self.groups:
            group_mask = self.protected == group
            if np.sum(group_mask) < k:
                continue

            # Find k nearest neighbors for each point in this group
            knn = NearestNeighbors(n_neighbors=min(k, len(X)))
            knn.fit(X)

            group_X = X[group_mask]
            distances, indices = knn.kneighbors(group_X)

            # Check consistency: do neighbors get similar predictions?
            consistency_scores = []
            for i, neighbor_idx in enumerate(indices):
                point_pred = self.y_pred[group_mask][i]
                neighbor_preds = self.y_pred[neighbor_idx]
                consistency = np.mean(neighbor_preds == point_pred)
                consistency_scores.append(consistency)

            results[str(group)] = {
                "mean_consistency": float(np.mean(consistency_scores)),
                "std_consistency": float(np.std(consistency_scores))
            }

        # Calculate disparity
        consistencies = [v["mean_consistency"] for v in results.values()]
        knnc_disparity = float(np.max(consistencies) - np.min(consistencies)) if len(consistencies) > 1 else 0.0

        return {
            "group_consistency": results,
            "knnc_disparity": knnc_disparity,
            "interpretation": self._interpret_knnc(knnc_disparity, results)
        }

    def _interpret_knnc(self, disparity, results):
        avg_consistency = np.mean([v["mean_consistency"] for v in results.values()])

        interpretation = f"Average consistency across groups: {avg_consistency:.2%}. "

        if disparity > 0.15:
            interpretation += f"HIGH DISPARITY ({disparity:.2%}): Groups with similar feature values receive inconsistent predictions. This suggests the model applies different decision boundaries to different groups."
        elif disparity > 0.08:
            interpretation += f"Moderate disparity ({disparity:.2%}): Some inconsistency in how similar individuals are treated across groups."
        else:
            interpretation += f"Low disparity ({disparity:.2%}): Model treats similar individuals consistently across groups."

        return interpretation

    def disparity_metrics(self):
        df = self.audit_table()
        gaps = {
            "Demographic Parity Gap": df["positive_rate"].max() - df["positive_rate"].min(),
            "TPR Gap (Equal Opportunity)": df["recall_tpr"].max() - df["recall_tpr"].min(),
            "FPR Gap": df["fpr"].max() - df["fpr"].min(),
            "Accuracy Gap": df["accuracy"].max() - df["accuracy"].min(),
            "Calibration Gap (Brier)": df["brier"].max() - df["brier"].min(),
        }
        gaps_array = np.array(list(gaps.values()))
        norms = {
            "Worst-case disparity (L∞)": np.nanmax(gaps_array),
            "Overall disparity (L2)": np.sqrt(np.nansum(gaps_array ** 2)),
        }
        return gaps, norms

    def score_distribution_disparity(self):
        ks_stats = []
        group_pairs = []
        for i, g1 in enumerate(self.groups):
            for g2 in self.groups[i + 1:]:
                s1 = self.y_prob[self.protected == g1]
                s2 = self.y_prob[self.protected == g2]
                if len(s1) > 0 and len(s2) > 0:
                    ks, p_val = ks_2samp(s1, s2)
                    ks_stats.append(ks)
                    group_pairs.append({
                        'group1': str(g1),
                        'group2': str(g2),
                        'ks_statistic': float(ks),
                        'p_value': float(p_val),
                        'interpretation': self._interpret_ks(ks, p_val)
                    })

        max_ks = float(np.max(ks_stats)) if ks_stats else np.nan
        mean_ks = float(np.mean(ks_stats)) if ks_stats else np.nan

        return {
            "max_ks_distance": max_ks,
            "mean_ks_distance": mean_ks,
            "pairwise_comparisons": group_pairs,
            "overall_interpretation": self._interpret_ks_overall(mean_ks, max_ks)
        }

    def _interpret_ks(self, ks, p_val):
        """Interpret individual KS test result"""
        if ks < 0.1:
            return f"Distributions very similar (KS={ks:.3f}). Groups receive comparable probability scores."
        elif ks < 0.2:
            return f"Moderate difference (KS={ks:.3f}). Some systematic variation in scores between groups."
        else:
            return f"Large difference (KS={ks:.3f}). Groups receive substantially different probability distributions - evidence of upstream bias."

    def _interpret_ks_overall(self, mean_ks, max_ks):
        """Interpret overall KS statistics"""
        explanation = "**What this measures:** The KS test compares the *distribution* of probability scores between groups. "
        explanation += "A high KS value means one group systematically receives higher/lower scores than another, even before applying a threshold.\n\n"

        explanation += f"**Your results:** Mean KS = {mean_ks:.3f}, Max KS = {max_ks:.3f}\n\n"

        if max_ks > 0.2:
            explanation += "**Interpretation:** SIGNIFICANT DISPARITY - Groups receive fundamentally different score distributions. "
            explanation += "This indicates bias in the model's learned patterns or input features, not just threshold choice. "
            explanation += "Simply adjusting the decision threshold won't fix this."
        elif max_ks > 0.1:
            explanation += "**Interpretation:** MODERATE DISPARITY - Noticeable differences in score distributions between groups. "
            explanation += "Some groups tend to receive systematically higher or lower scores."
        else:
            explanation += "**Interpretation:** LOW DISPARITY - Groups receive similar score distributions. "
            explanation += "Any fairness issues are likely due to threshold choice rather than fundamental model bias."

        return explanation

    def threshold_volatility(self, thresholds=np.linspace(0.1, 0.9, 9)):
        rows = []
        original_pred = self.y_pred.copy()
        for t in thresholds:
            self.y_pred = (self.y_prob >= t).astype(int)
            gaps, _ = self.disparity_metrics()
            rows.append({
                "threshold": float(t),
                "TPR Gap": float(gaps["TPR Gap (Equal Opportunity)"]),
                "FPR Gap": float(gaps["FPR Gap"]),
                "DP Gap": float(gaps["Demographic Parity Gap"]),
                "Accuracy Gap": float(gaps["Accuracy Gap"])
            })
        self.y_pred = original_pred

        df = pd.DataFrame(rows)

        # Add interpretation
        interpretation = self._interpret_threshold_volatility(df)

        return {
            "data": df.to_dict('records'),
            "interpretation": interpretation
        }

    def _interpret_threshold_volatility(self, df):
        """Explain what threshold sensitivity means"""
        tpr_std = df["TPR Gap"].std()
        fpr_std = df["FPR Gap"].std()

        explanation = "**What this measures:** How fairness metrics change when you adjust the decision threshold "
        explanation += "(the probability cutoff for predicting positive). For example, changing from 0.5 to 0.3 means "
        explanation += "predicting 'positive' for anyone with >30% probability instead of >50%.\n\n"

        explanation += f"**Your results:** TPR gap varies by {tpr_std:.3f}, FPR gap varies by {fpr_std:.3f} across thresholds.\n\n"

        # Find best threshold
        min_tpr_idx = df["TPR Gap"].idxmin()
        best_tpr_threshold = df.loc[min_tpr_idx, "threshold"]
        min_tpr_gap = df.loc[min_tpr_idx, "TPR Gap"]
        current_tpr_gap = df.loc[df["threshold"] == 0.5, "TPR Gap"].values[0] if 0.5 in df["threshold"].values else \
        df["TPR Gap"].iloc[len(df) // 2]

        if tpr_std > 0.05:
            explanation += f"**HIGH SENSITIVITY:** Fairness is very threshold-dependent. "
            if min_tpr_gap < current_tpr_gap * 0.8:
                improvement_pct = ((current_tpr_gap - min_tpr_gap) / current_tpr_gap * 100)
                explanation += f"Switching to threshold={best_tpr_threshold:.2f} could reduce TPR disparity by {improvement_pct:.1f}%. "
            explanation += "Consider optimizing threshold choice for fairness."
        else:
            explanation += f"**LOW SENSITIVITY:** Fairness metrics remain relatively stable across thresholds. "
            explanation += "Threshold adjustment alone won't significantly improve fairness."

        return explanation

    def generate_visualizations(self, reference_group):
        visualizations = {}

        df = self.audit_table()

        # Chart 1: Key Performance Metrics
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        plt.style.use('seaborn-v0_8-darkgrid')

        metrics = ['accuracy', 'recall_tpr', 'fpr', 'fnr']
        titles = ['Accuracy by Group', 'True Positive Rate (Sensitivity)',
                  'False Positive Rate', 'False Negative Rate']
        ideal_values = [1.0, 1.0, 0.0, 0.0]

        for idx, (metric, title, ideal) in enumerate(zip(metrics, titles, ideal_values)):
            ax = axes[idx // 2, idx % 2]

            colors = []
            for group in df.index:
                if str(group) == reference_group:
                    colors.append('#FFD700')
                elif metric in ['fpr', 'fnr']:
                    colors.append('#2ecc71' if df.loc[group, metric] < df.loc[reference_group, metric] else '#e74c3c')
                else:
                    colors.append('#2ecc71' if df.loc[group, metric] > df.loc[reference_group, metric] else '#e74c3c')

            bars = ax.bar(range(len(df)), df[metric], color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
            ax.axhline(y=ideal, color='green', linestyle='--', linewidth=2, alpha=0.5, label=f'Ideal = {ideal}')

            ref_idx = list(df.index).index(reference_group)
            ax.annotate('REF', xy=(ref_idx, df.loc[reference_group, metric]),
                        xytext=(ref_idx, df.loc[reference_group, metric] + 0.08),
                        ha='center', fontweight='bold', fontsize=11,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='gold', alpha=0.7))

            ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
            ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
            ax.set_xlabel('Group', fontsize=11)
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels(df.index, rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.legend(loc='best', fontsize=9)
            ax.set_ylim([0, 1.1])

        plt.tight_layout()
        visualizations['group_performance'] = self._fig_to_base64(fig)
        plt.close()

        # Chart 2: Calibration Comparison
        fig, ax = plt.subplots(figsize=(10, 6))

        groups_list = list(df.index)
        x_pos = np.arange(len(groups_list))

        predicted = [df.loc[g, 'mean_score'] for g in groups_list]
        actual = [df.loc[g, 'prevalence'] for g in groups_list]

        width = 0.35
        bars1 = ax.bar(x_pos - width / 2, predicted, width, label='Mean Predicted Probability',
                       color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x_pos + width / 2, actual, width, label='Actual Prevalence',
                       color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1.5)

        ax.set_xlabel('Group', fontsize=12, fontweight='bold')
        ax.set_ylabel('Probability', fontsize=12, fontweight='bold')
        ax.set_title('Calibration: Predicted vs Actual Positive Rates', fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(groups_list, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        visualizations['calibration_chart'] = self._fig_to_base64(fig)
        plt.close()

        return visualizations

    def _fig_to_base64(self, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        return img_base64

    def _get_metric_glossary(self):
        """Comprehensive metric explanations in layman's terms"""
        return {
            "Core Performance Metrics": {
                "TPR (True Positive Rate / Sensitivity / Recall)": {
                    "formula": "TP ÷ (TP + FN)",
                    "layman": "Out of 100 patients who actually have the disease, how many does the model correctly identify?",
                    "ideal": "100% (1.0) - catch every case",
                    "example": "TPR = 0.85 means the model catches 85 out of 100 actual cases, but misses 15"
                },
                "FPR (False Positive Rate)": {
                    "formula": "FP ÷ (FP + TN)",
                    "layman": "Out of 100 healthy patients, how many does the model incorrectly flag as having the disease?",
                    "ideal": "0% (0.0) - no false alarms",
                    "example": "FPR = 0.10 means 10 out of 100 healthy people are wrongly diagnosed"
                },
                "FNR (False Negative Rate)": {
                    "formula": "FN ÷ (FN + TP)",
                    "layman": "Out of 100 patients with the disease, how many does the model miss?",
                    "ideal": "0% (0.0) - miss no cases",
                    "example": "FNR = 0.15 means 15 out of 100 sick patients are told they're healthy (most dangerous error)"
                },
                "Precision (PPV)": {
                    "formula": "TP ÷ (TP + FP)",
                    "layman": "When the model says 'you have the disease', how often is it correct?",
                    "ideal": "100% (1.0) - never wrong",
                    "example": "Precision = 0.75 means 75% of positive predictions are correct, 25% are false alarms"
                },
                "Brier Score": {
                    "formula": "Average of (predicted probability - actual outcome)²",
                    "layman": "How well do the model's probability estimates match reality? If it says 70% chance of disease, does disease occur 70% of the time?",
                    "ideal": "0.0 - perfect calibration",
                    "example": "Brier = 0.15 means moderate calibration error; predictions systematically off"
                }
            },
            "Fairness Metrics": {
                "SPD (Statistical Parity Difference / Demographic Parity)": {
                    "formula": "P(Ŷ=1|Group A) - P(Ŷ=1|Group B)",
                    "layman": "Do both groups get flagged as positive at the same rate?",
                    "ideal": "0.0 - equal positive rates",
                    "fairness_meaning": "Groups receive positive outcomes (diagnoses, treatments, benefits) at similar rates",
                    "example": "SPD = 0.15 means Group A gets positive predictions 15% more often than Group B"
                },
                "DI (Disparate Impact)": {
                    "formula": "P(Ŷ=1|Group A) ÷ P(Ŷ=1|Group B)",
                    "layman": "What's the ratio of positive prediction rates between groups?",
                    "ideal": "1.0 - equal rates",
                    "fairness_meaning": "Legal threshold: DI < 0.8 is considered discriminatory (80% rule)",
                    "example": "DI = 0.75 means Group A gets 25% fewer positive predictions than Group B - potential discrimination"
                },
                "EOD (Equal Opportunity Difference)": {
                    "formula": "TPR(Group A) - TPR(Group B)",
                    "layman": "Among patients who actually have the disease, do both groups get detected equally?",
                    "ideal": "0.0 - equal detection rates",
                    "fairness_meaning": "Everyone who deserves a benefit (diagnosis, treatment) gets it equally",
                    "example": "EOD = 0.10 means Group A patients get detected 10% more often than Group B patients with the same condition"
                },
                "EOO (Equalized Odds)": {
                    "formula": "Both TPR and FPR equal across groups",
                    "layman": "Do both groups experience both correct detections AND false alarms at the same rates?",
                    "ideal": "0.0 difference in both",
                    "fairness_meaning": "Groups experience both benefits (catching disease) and harms (false alarms) equally",
                    "example": "EOO satisfied means if 85% of sick patients in Group A are detected, 85% in Group B are too, AND false alarm rates match"
                },
                "AAOD (Average Absolute Odds Difference)": {
                    "formula": "(|FPR_A - FPR_B| + |TPR_A - TPR_B|) ÷ 2",
                    "layman": "Average difference in error rates between groups (combining false positives and false negatives)",
                    "ideal": "0.0 - same error profile",
                    "example": "AAOD = 0.12 means groups differ by average of 12% across error types"
                },
                "KNNC (k-Nearest Neighbors Consistency)": {
                    "formula": "Agreement in predictions for similar individuals across groups",
                    "layman": "Do patients with similar characteristics get similar predictions regardless of their group?",
                    "ideal": "High consistency (>0.9)",
                    "fairness_meaning": "The model applies the same decision rules to everyone, not different rules per group",
                    "example": "KNNC disparity = 0.20 means similar patients in different groups get very different predictions"
                },
                "BR (Balance Ratio)": {
                    "formula": "Sample size of Group A ÷ Sample size of Group B",
                    "layman": "How balanced is the dataset between groups?",
                    "ideal": "1.0 - equal representation",
                    "example": "BR = 0.3 means Group A has only 30% as many samples as Group B - severe imbalance may cause bias"
                }
            },
            "Distribution Metrics": {
                "KS Statistic (Kolmogorov-Smirnov)": {
                    "formula": "Maximum vertical distance between cumulative distribution functions",
                    "layman": "How different are the probability score distributions between groups? Does one group systematically get higher/lower scores?",
                    "interpretation": "KS < 0.1 = similar distributions | KS 0.1-0.2 = moderate difference | KS > 0.2 = large systematic difference",
                    "what_it_means": "High KS means upstream bias in features or model patterns, not just threshold effects",
                    "example": "KS = 0.35 means Group A's scores are shifted substantially higher than Group B's - evidence of fundamental bias"
                }
            }
        }

    def identify_reference_group(self):
        df = self.audit_table()
        return str(df['error_rate'].idxmin())

    def generate_json_report(self):
        df = self.audit_table()
        reference_group = self.identify_reference_group()
        gaps, norms = self.disparity_metrics()

        # All fairness metrics
        fairness_metrics = self.compute_fairness_metrics()

        # KNN Consistency
        knnc = self.compute_knn_consistency()

        # Score distribution
        ks = self.score_distribution_disparity()

        # Threshold analysis
        threshold_data = self.threshold_volatility()

        # Visualizations
        visualizations = self.generate_visualizations(reference_group)

        # Risk assessment
        worst_case_disparity = norms["Worst-case disparity (L∞)"]
        if worst_case_disparity > 0.2:
            risk_level = "HIGH"
            risk_color = "danger"
        elif worst_case_disparity > 0.1:
            risk_level = "MODERATE"
            risk_color = "warning"
        else:
            risk_level = "LOW"
            risk_color = "success"

        return {
            "group_metrics": df.round(4).to_dict(),
            "reference_group": reference_group,
            "disparity_gaps": {k: float(v) for k, v in gaps.items()},
            "disparity_norms": {k: float(v) for k, v in norms.items()},
            "fairness_metrics": fairness_metrics,
            "knn_consistency": knnc,
            "score_distribution": ks,
            "threshold_analysis": threshold_data,
            "visualizations": visualizations,
            "metric_glossary": self._get_metric_glossary(),
            "risk_assessment": {
                "level": risk_level,
                "color": risk_color,
                "score": float(worst_case_disparity)
            }
        }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/audit', methods=['POST'])
def audit():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files['file']
        protected_col = request.form.get('protected_attribute', 'race')

        df = pd.read_csv(file)

        required_cols = ['y_true', 'y_pred', 'y_prob']
        for col in required_cols:
            if col not in df.columns:
                return jsonify({"error": f"Missing required column: {col}"}), 400

        if protected_col not in df.columns:
            return jsonify({"error": f"Protected attribute column '{protected_col}' not found"}), 400

        auditor = EnhancedFairnessAuditor(
            y_true=df['y_true'],
            y_pred=df['y_pred'],
            y_prob=df['y_prob'],
            protected_attribute=df[protected_col]
        )

        report = auditor.generate_json_report()

        return jsonify({
            "success": True,
            "report": report,
            "dataset_info": {
                "total_samples": len(df),
                "groups": [str(g) for g in df[protected_col].unique()],
                "protected_attribute": protected_col
            }
        })

    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)