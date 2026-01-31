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
    Comprehensive fairness auditor with all standard metrics and threshold-aware analysis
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

    def disparity_metrics(self):
        df = self.audit_table()
        gaps = {
            "Positive Rate Gap": df["positive_rate"].max() - df["positive_rate"].min(),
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
        """
        Conditional score distribution analysis - separates positive and negative cases
        to reveal where bias exists in the model's scoring patterns
        """
        # Conditional KS tests (separates positives and negatives)
        conditional_ks = self._compute_conditional_ks()

        return {
            "conditional_ks": conditional_ks
        }

    def _compute_conditional_ks(self):
        """
        Prevalence-Normalized Score Alignment - compares score distributions separately for y=1 and y=0
        """
        results = {
            "positive_class": [],
            "negative_class": []
        }

        ref_group = str(self.audit_table()['error_rate'].idxmin())

        for g in self.groups:
            if str(g) == ref_group:
                continue

            g_str = str(g)

            # Scores for positive class (y=1)
            s_ref_pos = self.y_prob[(self.protected == ref_group) & (self.y_true == 1)]
            s_g_pos = self.y_prob[(self.protected == g) & (self.y_true == 1)]

            # Scores for negative class (y=0)
            s_ref_neg = self.y_prob[(self.protected == ref_group) & (self.y_true == 0)]
            s_g_neg = self.y_prob[(self.protected == g) & (self.y_true == 0)]

            if len(s_ref_pos) > 0 and len(s_g_pos) > 0:
                ks_pos, p_pos = ks_2samp(s_ref_pos, s_g_pos)

                # Determine which group is more confident
                mean_ref = np.mean(s_ref_pos)
                mean_g = np.mean(s_g_pos)
                more_confident = ref_group if mean_ref > mean_g else g_str
                confidence_diff = abs(mean_ref - mean_g)

                results["positive_class"].append({
                    'group': g_str,
                    'reference': ref_group,
                    'ks_statistic': float(ks_pos),
                    'p_value': float(p_pos),
                    'mean_prob_group': float(mean_g),
                    'mean_prob_reference': float(mean_ref),
                    'more_confident_group': more_confident,
                    'confidence_difference': float(confidence_diff),
                    'interpretation': self._interpret_conditional_ks(ks_pos, "positive", more_confident,
                                                                     confidence_diff)
                })

            if len(s_ref_neg) > 0 and len(s_g_neg) > 0:
                ks_neg, p_neg = ks_2samp(s_ref_neg, s_g_neg)

                # Determine which group is more confident (in negative predictions, lower is more confident it's negative)
                mean_ref = np.mean(s_ref_neg)
                mean_g = np.mean(s_g_neg)
                more_confident = ref_group if mean_ref < mean_g else g_str
                confidence_diff = abs(mean_ref - mean_g)

                results["negative_class"].append({
                    'group': g_str,
                    'reference': ref_group,
                    'ks_statistic': float(ks_neg),
                    'p_value': float(p_neg),
                    'mean_prob_group': float(mean_g),
                    'mean_prob_reference': float(mean_ref),
                    'more_confident_group': more_confident,
                    'confidence_difference': float(confidence_diff),
                    'interpretation': self._interpret_conditional_ks(ks_neg, "negative", more_confident,
                                                                     confidence_diff)
                })

        # Summary
        max_ks_pos = max([x['ks_statistic'] for x in results["positive_class"]]) if results["positive_class"] else 0.0
        max_ks_neg = max([x['ks_statistic'] for x in results["negative_class"]]) if results["negative_class"] else 0.0

        results["summary"] = {
            "max_ks_positive_class": float(max_ks_pos),
            "max_ks_negative_class": float(max_ks_neg),
            "interpretation": self._interpret_conditional_ks_summary(max_ks_pos, max_ks_neg)
        }

        return results

    def _interpret_conditional_ks(self, ks, class_type, more_confident_group, conf_diff):
        """Interpret conditional KS test with confidence information"""
        if ks < 0.1:
            return f"Similar confidence distributions for {class_type} cases across groups"
        elif ks < 0.2:
            return f"Moderate confidence disparity: {more_confident_group} receives {conf_diff:.3f} higher average probability for {class_type} cases"
        else:
            return f"Large confidence disparity: {more_confident_group} systematically receives {conf_diff:.3f} higher probabilities for {class_type} cases"

    def _interpret_conditional_ks_summary(self, max_ks_pos, max_ks_neg):
        """Overall interpretation of conditional KS results"""
        explanation = "<strong>Understanding Confidence Disparities:</strong> This analysis examines the model's <em>confidence levels</em> (predicted probabilities) for each group, even when the actual diagnostic outcome is the same. Large disparities indicate the model is systematically more or less confident about certain groups, which can lead to unfair treatment when thresholds are applied.<br><br>"

        if max_ks_pos > 0.2 and max_ks_neg > 0.2:
            explanation += f"<strong>Finding:</strong> Both positive (diseased) and negative (healthy) cases show large confidence distribution differences across groups (KS = {max_ks_pos:.3f} and {max_ks_neg:.3f}). "
            explanation += "Even when patients have the same diagnostic outcome, the model assigns systematically different probability scores to different groups. "
            explanation += "This indicates pervasive distributional bias in the learned representations—the model 'thinks differently' about groups regardless of their actual health status."
        elif max_ks_pos > 0.2:
            explanation += f"<strong>Finding:</strong> Large confidence disparities for positive (diseased) cases only (KS = {max_ks_pos:.3f}). "
            explanation += "When patients actually have the condition, the model assigns systematically different confidence levels to different groups. "
            explanation += "This directly impacts equal opportunity and can cause some groups to be diagnosed with less certainty."
        elif max_ks_neg > 0.2:
            explanation += f"<strong>Finding:</strong> Large confidence disparities for negative (healthy) cases only (KS = {max_ks_neg:.3f}). "
            explanation += "When patients are actually healthy, the model assigns systematically different confidence levels to different groups. "
            explanation += "This can lead to different false positive rates across groups."
        elif max_ks_pos > 0.1 or max_ks_neg > 0.1:
            explanation += f"<strong>Finding:</strong> Moderate confidence distribution differences (positive KS = {max_ks_pos:.3f}, negative KS = {max_ks_neg:.3f}). "
            explanation += "Some systematic confidence patterns differ across groups, though not severely."
        else:
            explanation += f"<strong>Finding:</strong> Minimal confidence distribution differences (positive KS = {max_ks_pos:.3f}, negative KS = {max_ks_neg:.3f}). "
            explanation += "The model produces similar confidence levels across groups for both outcomes. "
            explanation += "Any fairness issues are more likely due to threshold choice than fundamental distributional bias."

        return explanation

    def comprehensive_threshold_analysis(self, thresholds=np.linspace(0.1, 0.9, 17)):
        """
        Complete threshold-aware fairness analysis:
        1. Threshold-Averaged Fairness
        2. Fairness Stability Index
        3. Traditional threshold sweep
        """
        original_pred = self.y_pred.copy()

        # Data collection for all thresholds
        threshold_data = []
        for t in thresholds:
            self.y_pred = (self.y_prob >= t).astype(int)
            gaps, _ = self.disparity_metrics()
            threshold_data.append({
                "threshold": float(t),
                "TPR_gap": float(gaps["TPR Gap (Equal Opportunity)"]),
                "FPR_gap": float(gaps["FPR Gap"]),
                "Positive_rate_gap": float(gaps["Positive Rate Gap"]),
                "Accuracy_gap": float(gaps["Accuracy Gap"])
            })

        df = pd.DataFrame(threshold_data)

        # Find minimum achievable disparities
        min_tpr_gap = df["TPR_gap"].min()
        min_fpr_gap = df["FPR_gap"].min()
        min_pos_rate_gap = df["Positive_rate_gap"].min()

        threshold_at_min_tpr = df.loc[df["TPR_gap"].idxmin(), "threshold"]
        threshold_at_min_fpr = df.loc[df["FPR_gap"].idxmin(), "threshold"]
        threshold_at_min_pos_rate = df.loc[df["Positive_rate_gap"].idxmin(), "threshold"]

        # THRESHOLD-AVERAGED FAIRNESS - Integral over threshold space
        t_range = thresholds[-1] - thresholds[0]
        avg_tpr_gap = float(np.trapz(df["TPR_gap"], df["threshold"]) / t_range)
        avg_fpr_gap = float(np.trapz(df["FPR_gap"], df["threshold"]) / t_range)
        avg_pos_rate_gap = float(np.trapz(df["Positive_rate_gap"], df["threshold"]) / t_range)

        # FAIRNESS STABILITY INDEX - Maximum slope (rate of change)
        tpr_slopes = np.abs(np.diff(df["TPR_gap"]) / np.diff(df["threshold"]))
        fpr_slopes = np.abs(np.diff(df["FPR_gap"]) / np.diff(df["threshold"]))
        pos_rate_slopes = np.abs(np.diff(df["Positive_rate_gap"]) / np.diff(df["threshold"]))

        fsi_tpr = float(np.max(tpr_slopes)) if len(tpr_slopes) > 0 else 0.0
        fsi_fpr = float(np.max(fpr_slopes)) if len(fpr_slopes) > 0 else 0.0
        fsi_pos_rate = float(np.max(pos_rate_slopes)) if len(pos_rate_slopes) > 0 else 0.0

        # Restore original predictions
        self.y_pred = original_pred

        return {
            "threshold_sweep": df.to_dict('records'),
            "best_thresholds": {
                "min_tpr_gap": float(min_tpr_gap),
                "min_fpr_gap": float(min_fpr_gap),
                "min_pos_rate_gap": float(min_pos_rate_gap),
                "threshold_at_min_tpr": float(threshold_at_min_tpr),
                "threshold_at_min_fpr": float(threshold_at_min_fpr),
                "threshold_at_min_pos_rate": float(threshold_at_min_pos_rate)
            },
            "threshold_averaged_fairness": {
                "avg_tpr_gap": avg_tpr_gap,
                "avg_fpr_gap": avg_fpr_gap,
                "avg_pos_rate_gap": avg_pos_rate_gap,
                "interpretation": self._interpret_threshold_averaged_fairness(
                    avg_tpr_gap, avg_fpr_gap, avg_pos_rate_gap
                )
            },
            "fairness_stability_index": {
                "fsi_tpr": fsi_tpr,
                "fsi_fpr": fsi_fpr,
                "fsi_pos_rate": fsi_pos_rate,
                "interpretation": self._interpret_fairness_stability(
                    fsi_tpr, fsi_fpr, fsi_pos_rate
                )
            },
            "overall_threshold_interpretation": self._interpret_overall_threshold_analysis(
                df, min_tpr_gap, fsi_tpr
            )
        }

    def _interpret_threshold_averaged_fairness(self, avg_tpr, avg_fpr, avg_pos_rate):
        """Interpret threshold-invariant fairness metrics"""
        explanation = f"<strong>Average gaps across all thresholds:</strong><br>"
        explanation += f"• TPR: {avg_tpr:.4f} | FPR: {avg_fpr:.4f} | Positive Rate: {avg_pos_rate:.4f}<br><br>"

        max_avg = max(avg_tpr, avg_fpr, avg_pos_rate)
        if max_avg > 0.15:
            explanation += "High threshold-invariant unfairness. The model shows substantial disparities across the entire threshold range, suggesting fundamental distributional differences in learned confidence patterns."
        elif max_avg > 0.08:
            explanation += "Moderate threshold-invariant unfairness. Noticeable fairness gaps persist on average, though specific thresholds may improve performance."
        else:
            explanation += "Low threshold-invariant unfairness. The model maintains relatively fair performance across thresholds."

        return explanation

    def _interpret_fairness_stability(self, fsi_tpr, fsi_fpr, fsi_pos_rate):
        """Interpret fairness stability index"""
        explanation = f"<strong>Maximum rate of fairness change:</strong><br>"
        explanation += f"• TPR: {fsi_tpr:.4f} | FPR: {fsi_fpr:.4f} | Positive Rate: {fsi_pos_rate:.4f}<br><br>"

        max_fsi = max(fsi_tpr, fsi_fpr, fsi_pos_rate)
        if max_fsi > 0.5:
            explanation += "High sensitivity to threshold changes. "
            explanation += "Fairness varies dramatically with threshold choice, suggesting the model's confidence distributions are fundamentally different across groups. "
            explanation += "This indicates that apparent fairness at certain thresholds may be coincidental rather than reflecting truly fair learned representations."
        elif max_fsi > 0.2:
            explanation += "Moderate threshold sensitivity. Fairness varies with threshold choice, suggesting some underlying distributional disparities in model confidence."
        else:
            explanation += "Low threshold sensitivity. Fairness remains stable across thresholds, indicating more consistent confidence patterns across groups."

        return explanation

    def _interpret_overall_threshold_analysis(self, df, min_tpr_gap, fsi_tpr):
        """Synthesize all threshold analysis components"""
        # Determine overall assessment
        if fsi_tpr > 0.5:
            explanation = "<strong>Assessment: High Threshold Sensitivity</strong><br>"
            explanation += "Fairness varies dramatically with threshold choice. This suggests the model's learned confidence distributions are fundamentally different across groups—the model assigns systematically different probability scores even when outcomes are the same. "
            explanation += "Apparent fairness at certain thresholds may be coincidental rather than reflecting truly fair learned patterns."
        elif min_tpr_gap < 0.05:
            explanation = "<strong>Assessment: Threshold-Optimizable</strong><br>"
            explanation += "While confidence distributions show some differences, fairness is achievable through threshold selection. The model's probability assignments support fair outcomes with proper calibration."
        else:
            explanation = "<strong>Assessment: Moderate Distributional Differences</strong><br>"
            explanation += "Threshold choice affects fairness, but significant confidence disparities remain even at optimal thresholds. This suggests underlying differences in how the model represents different groups."

        return explanation

    def generate_visualizations(self, reference_group, threshold_analysis):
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

        # Chart 2: Calibration Comparison (moved to threshold analysis)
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
        ax.set_title('Calibration: Predicted Probabilities vs Actual Prevalence', fontsize=14, fontweight='bold',
                     pad=15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(groups_list, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()
        visualizations['calibration_chart'] = self._fig_to_base64(fig)
        plt.close()

        # Chart 3: Threshold Sensitivity Visualization
        if threshold_analysis and 'threshold_sweep' in threshold_analysis:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            threshold_df = pd.DataFrame(threshold_analysis['threshold_sweep'])

            metrics_to_plot = [
                ('TPR_gap', 'TPR Gap (Equal Opportunity)', '#e74c3c'),
                ('FPR_gap', 'FPR Gap (Equal Odds Component)', '#3498db'),
                ('Positive_rate_gap', 'Positive Rate Gap (Demographic Parity)', '#f39c12'),
                ('Accuracy_gap', 'Accuracy Gap', '#9b59b6')
            ]

            for idx, (metric, title, color) in enumerate(metrics_to_plot):
                ax = axes[idx // 2, idx % 2]

                ax.plot(threshold_df['threshold'], threshold_df[metric],
                        color=color, linewidth=2.5, marker='o', markersize=4)

                # Mark minimum point
                min_idx = threshold_df[metric].idxmin()
                min_val = threshold_df.loc[min_idx, metric]
                min_thresh = threshold_df.loc[min_idx, 'threshold']

                ax.scatter([min_thresh], [min_val], color='green', s=200,
                           marker='*', edgecolors='black', linewidths=2, zorder=5,
                           label=f'Best: {min_val:.4f} @ t={min_thresh:.2f}')

                # Mark current threshold (0.5)
                current_idx = np.argmin(np.abs(threshold_df['threshold'] - 0.5))
                current_val = threshold_df.loc[current_idx, metric]
                ax.scatter([0.5], [current_val], color='red', s=150,
                           marker='D', edgecolors='black', linewidths=2, zorder=5,
                           label=f'Current (0.5): {current_val:.4f}')

                ax.axhline(y=0.05, color='gray', linestyle='--', linewidth=1.5,
                           alpha=0.7, label='Fairness threshold (0.05)')

                ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
                ax.set_xlabel('Decision Threshold', fontsize=11, fontweight='bold')
                ax.set_ylabel('Gap Value', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.legend(loc='best', fontsize=9)
                ax.set_xlim([threshold_df['threshold'].min() - 0.05, threshold_df['threshold'].max() + 0.05])

            plt.tight_layout()
            visualizations['threshold_sensitivity'] = self._fig_to_base64(fig)
            plt.close()

        # NEW: Pairwise confidence distribution comparisons for y=0
        visualizations['confidence_dist_negative'] = self._create_pairwise_confidence_charts(reference_group, outcome=0)

        # NEW: Pairwise confidence distribution comparisons for y=1
        visualizations['confidence_dist_positive'] = self._create_pairwise_confidence_charts(reference_group, outcome=1)

        return visualizations

    def _create_pairwise_confidence_charts(self, reference_group, outcome):
        """Create pairwise confidence distribution comparison charts"""
        charts = {}

        for g in self.groups:
            if str(g) == reference_group:
                continue

            g_str = str(g)

            # Get scores for the specific outcome
            s_ref = self.y_prob[(self.protected == reference_group) & (self.y_true == outcome)]
            s_g = self.y_prob[(self.protected == g) & (self.y_true == outcome)]

            if len(s_ref) == 0 or len(s_g) == 0:
                continue

            # Create figure
            fig, ax = plt.subplots(figsize=(10, 6))

            # Plot histograms
            bins = np.linspace(0, 1, 30)
            ax.hist(s_ref, bins=bins, alpha=0.5, label=f'{reference_group} (mean={np.mean(s_ref):.3f})',
                    color='#3498db', edgecolor='black', linewidth=1.2)
            ax.hist(s_g, bins=bins, alpha=0.5, label=f'{g_str} (mean={np.mean(s_g):.3f})',
                    color='#e74c3c', edgecolor='black', linewidth=1.2)

            # Add mean lines
            ax.axvline(np.mean(s_ref), color='#3498db', linestyle='--', linewidth=2,
                       label=f'{reference_group} mean')
            ax.axvline(np.mean(s_g), color='#e74c3c', linestyle='--', linewidth=2,
                       label=f'{g_str} mean')

            outcome_label = "Diseased (y=1)" if outcome == 1 else "Healthy (y=0)"
            ax.set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
            ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
            ax.set_title(f'Confidence Distribution for {outcome_label} Cases\n{g_str} vs {reference_group}',
                         fontsize=14, fontweight='bold', pad=15)
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')

            plt.tight_layout()
            charts[g_str] = self._fig_to_base64(fig)
            plt.close()

        return charts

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
                    "layman": "How different are the model's confidence levels (predicted probabilities) between groups for cases with the same outcome?",
                    "interpretation": "KS < 0.1 = similar confidence | KS 0.1-0.2 = moderate confidence disparity | KS > 0.2 = large systematic confidence difference",
                    "what_it_means": "High KS means the model is systematically more or less confident about certain groups, even when their actual outcomes are identical. This reveals bias in learned representations.",
                    "example": "KS = 0.35 for diseased patients means the model assigns very different probability scores to different groups with the disease"
                },
                "Conditional KS (by outcome class)": {
                    "formula": "Separate KS tests for y=1 (diseased) and y=0 (healthy) cases",
                    "layman": "Do groups receive similar confidence levels when they HAVE the disease? What about when they DON'T have it?",
                    "interpretation": "Reveals WHERE bias exists in the model's confidence patterns - in scoring diseased patients, healthy patients, or both",
                    "what_it_means": "High conditional KS for diseased patients affects TPR fairness; for healthy patients affects FPR fairness. This separates representation bias from mere outcome imbalance.",
                    "example": "Conditional KS (diseased) = 0.30 means when patients have the disease, the model is much more/less confident about certain groups"
                }
            },
            "Threshold Analysis Metrics": {
                "Threshold-Averaged Fairness": {
                    "formula": "∫[gap(t)]dt over all thresholds",
                    "layman": "Instead of measuring fairness at one threshold (like 0.5), what's the average fairness across all possible thresholds?",
                    "interpretation": "Removes arbitrary threshold choice. Measures threshold-invariant unfairness in the probability distributions",
                    "what_it_means": "If this is high, the model's learned confidence patterns are fundamentally unfair regardless of where you draw the decision line",
                    "example": "Avg TPR gap = 0.12 means on average across all thresholds, groups differ by 12% in detection rates due to confidence disparities"
                },
                "Fairness Stability Index (FSI)": {
                    "formula": "max |d(gap)/dt| - maximum slope of fairness curve",
                    "layman": "How much does fairness change when you tweak the threshold slightly? Is fairness fragile?",
                    "interpretation": "FSI > 0.5 = highly unstable confidence patterns; FSI < 0.2 = stable fairness",
                    "what_it_means": "High FSI indicates the model's confidence distributions are fundamentally different across groups. Small threshold changes cause large fairness swings.",
                    "example": "FSI = 0.8 means a 0.01 threshold change can cause 0.8% fairness swing - confidence patterns differ dramatically across groups"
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

        # Score distribution (with conditional KS)
        ks = self.score_distribution_disparity()

        # Comprehensive threshold analysis
        threshold_analysis = self.comprehensive_threshold_analysis()

        # Visualizations (now includes pairwise confidence distributions)
        visualizations = self.generate_visualizations(reference_group, threshold_analysis)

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
            "score_distribution": ks,
            "threshold_analysis": threshold_analysis,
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