import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import ks_2samp
from typing import Dict, Tuple
import json


class StreamlinedModelComparison:
    """
    Clean comparison table between baseline and debiased models
    """

    def __init__(self, baseline_csv: str, debiased_csv: str, protected_col: str = 'skin_tone'):
        self.baseline_df = pd.read_csv(baseline_csv)
        self.debiased_df = pd.read_csv(debiased_csv)
        self.protected_col = protected_col
        self.groups = np.unique(self.baseline_df[protected_col])

    def _compute_group_metrics(self, df: pd.DataFrame, group_mask: np.ndarray) -> Dict:
        """Compute all metrics for a specific group"""
        y_t = df.loc[group_mask, 'y_true'].values
        y_p = df.loc[group_mask, 'y_pred'].values
        y_s = df.loc[group_mask, 'y_prob'].values

        if len(y_t) == 0:
            return None

        tp = np.sum((y_p == 1) & (y_t == 1))
        tn = np.sum((y_p == 0) & (y_t == 0))
        fp = np.sum((y_p == 1) & (y_t == 0))
        fn = np.sum((y_p == 0) & (y_t == 1))
        total = len(y_t)

        return {
            "accuracy": float((tp + tn) / total),
            "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
            "tpr": float(tp / (tp + fn)) if (tp + fn) else np.nan,
            "fpr": float(fp / (fp + tn)) if (fp + tn) else np.nan,
            "fnr": float(fn / (fn + tp)) if (fn + tp) else np.nan,
            "auc": float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) > 1 else np.nan,
            "brier": float(brier_score_loss(y_t, y_s)),
            "positive_rate": float(np.mean(y_p)),
            "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn)
        }

    def _compute_overall_metrics(self, df: pd.DataFrame) -> Dict:
        """Compute overall model performance"""
        y_t = df['y_true'].values
        y_p = df['y_pred'].values
        y_s = df['y_prob'].values

        tp = np.sum((y_p == 1) & (y_t == 1))
        tn = np.sum((y_p == 0) & (y_t == 0))
        fp = np.sum((y_p == 1) & (y_t == 0))
        fn = np.sum((y_p == 0) & (y_t == 1))
        total = len(y_t)

        return {
            "overall_accuracy": float((tp + tn) / total),
            "overall_precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
            "overall_tpr": float(tp / (tp + fn)) if (tp + fn) else np.nan,
            "overall_fpr": float(fp / (fp + tn)) if (fp + tn) else np.nan,
            "overall_auc": float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) > 1 else np.nan,
            "overall_brier": float(brier_score_loss(y_t, y_s))
        }

    def _compute_fairness_gaps(self, df: pd.DataFrame) -> Dict:
        """Compute fairness gaps (max - min across groups)"""
        group_metrics = {}
        for group in self.groups:
            mask = df[self.protected_col] == group
            group_metrics[str(group)] = self._compute_group_metrics(df, mask)

        gaps = {}
        for metric in ['accuracy', 'tpr', 'fpr', 'fnr', 'precision', 'positive_rate']:
            values = [m[metric] for m in group_metrics.values() if m and not np.isnan(m[metric])]
            if values:
                gaps[f"{metric}_gap"] = float(np.max(values) - np.min(values))
            else:
                gaps[f"{metric}_gap"] = np.nan

        return gaps, group_metrics

    def _compute_fairness_metrics(self, group_metrics: Dict) -> Dict:
        """Compute standard fairness metrics"""
        # Find reference group (lowest error rate)
        error_rates = {g: 1 - m['accuracy'] for g, m in group_metrics.items() if m}
        ref_group = min(error_rates, key=error_rates.get)
        ref_metrics = group_metrics[ref_group]

        # Compute max disparities across all groups
        spd_values = []
        di_values = []
        eod_values = []
        aaod_values = []

        for group, metrics in group_metrics.items():
            if group == ref_group or not metrics:
                continue

            spd = abs(metrics['positive_rate'] - ref_metrics['positive_rate'])
            di = abs((metrics['positive_rate'] / ref_metrics['positive_rate']) - 1.0) if ref_metrics[
                                                                                             'positive_rate'] > 0 else np.nan
            eod = abs(metrics['tpr'] - ref_metrics['tpr'])
            aaod = (abs(metrics['fpr'] - ref_metrics['fpr']) + abs(metrics['tpr'] - ref_metrics['tpr'])) / 2

            spd_values.append(spd)
            di_values.append(di)
            eod_values.append(eod)
            aaod_values.append(aaod)

        return {
            'max_spd': float(np.max(spd_values)) if spd_values else np.nan,
            'max_di_deviation': float(np.max([d for d in di_values if not np.isnan(d)])) if di_values else np.nan,
            'max_eod': float(np.max(eod_values)) if eod_values else np.nan,
            'max_aaod': float(np.max(aaod_values)) if aaod_values else np.nan
        }

    def _compute_ks_statistics(self, df: pd.DataFrame) -> Dict:
        """Compute max KS statistics across all group pairs"""
        # Find reference group
        ref_group = None
        min_error = float('inf')
        for g in self.groups:
            mask = df[self.protected_col] == g
            error = 1 - ((df.loc[mask, 'y_pred'] == df.loc[mask, 'y_true']).sum() / mask.sum())
            if error < min_error:
                min_error = error
                ref_group = g

        ks_pos_values = []
        ks_neg_values = []

        for g in self.groups:
            if g == ref_group:
                continue

            # True Positives
            ref_pos = df.loc[(df[self.protected_col] == ref_group) &
                             (df['y_true'] == 1) & (df['y_prob'] >= 0.5), 'y_prob'].values
            g_pos = df.loc[(df[self.protected_col] == g) &
                           (df['y_true'] == 1) & (df['y_prob'] >= 0.5), 'y_prob'].values

            # True Negatives
            ref_neg = df.loc[(df[self.protected_col] == ref_group) &
                             (df['y_true'] == 0) & (df['y_prob'] < 0.5), 'y_prob'].values
            g_neg = df.loc[(df[self.protected_col] == g) &
                           (df['y_true'] == 0) & (df['y_prob'] < 0.5), 'y_prob'].values

            if len(ref_pos) > 0 and len(g_pos) > 0:
                ks_pos, _ = ks_2samp(ref_pos, g_pos)
                ks_pos_values.append(ks_pos)

            if len(ref_neg) > 0 and len(g_neg) > 0:
                ks_neg, _ = ks_2samp(ref_neg, g_neg)
                ks_neg_values.append(ks_neg)

        return {
            'max_ks_positive': float(np.max(ks_pos_values)) if ks_pos_values else np.nan,
            'max_ks_negative': float(np.max(ks_neg_values)) if ks_neg_values else np.nan
        }

    def _compute_threshold_metrics(self, df: pd.DataFrame, thresholds=np.linspace(0.1, 0.9, 17)) -> Dict:
        """Compute threshold-based fairness metrics"""
        original_pred = df['y_pred'].copy()
        tpr_gaps = []
        fpr_gaps = []

        for t in thresholds:
            df['y_pred'] = (df['y_prob'] >= t).astype(int)
            gaps, _ = self._compute_fairness_gaps(df)
            tpr_gaps.append(gaps.get('tpr_gap', np.nan))
            fpr_gaps.append(gaps.get('fpr_gap', np.nan))

        df['y_pred'] = original_pred

        # Threshold-averaged fairness
        t_range = thresholds[-1] - thresholds[0]
        avg_tpr_gap = float(np.trapz([x for x in tpr_gaps if not np.isnan(x)],
                                     [thresholds[i] for i, x in enumerate(tpr_gaps) if
                                      not np.isnan(x)]) / t_range) if any(not np.isnan(x) for x in tpr_gaps) else np.nan
        avg_fpr_gap = float(np.trapz([x for x in fpr_gaps if not np.isnan(x)],
                                     [thresholds[i] for i, x in enumerate(fpr_gaps) if
                                      not np.isnan(x)]) / t_range) if any(not np.isnan(x) for x in fpr_gaps) else np.nan

        # Fairness Stability Index
        tpr_slopes = np.abs(np.diff([x for x in tpr_gaps if not np.isnan(x)]))
        fpr_slopes = np.abs(np.diff([x for x in fpr_gaps if not np.isnan(x)]))

        fsi_tpr = float(np.max(tpr_slopes)) if len(tpr_slopes) > 0 else np.nan
        fsi_fpr = float(np.max(fpr_slopes)) if len(fpr_slopes) > 0 else np.nan

        return {
            'threshold_avg_tpr_gap': avg_tpr_gap,
            'threshold_avg_fpr_gap': avg_fpr_gap,
            'fsi_tpr': fsi_tpr,
            'fsi_fpr': fsi_fpr
        }

    def generate_comparison_table(self) -> pd.DataFrame:
        """Generate single comprehensive comparison table"""

        print("Computing baseline metrics...")
        baseline_overall = self._compute_overall_metrics(self.baseline_df)
        baseline_gaps, _ = self._compute_fairness_gaps(self.baseline_df)
        baseline_fairness_metrics, baseline_group_metrics = self._compute_fairness_gaps(self.baseline_df)
        baseline_fairness = self._compute_fairness_metrics(baseline_group_metrics)
        baseline_ks = self._compute_ks_statistics(self.baseline_df)
        baseline_threshold = self._compute_threshold_metrics(self.baseline_df)

        print("Computing debiased metrics...")
        debiased_overall = self._compute_overall_metrics(self.debiased_df)
        debiased_gaps, _ = self._compute_fairness_gaps(self.debiased_df)
        debiased_fairness_metrics, debiased_group_metrics = self._compute_fairness_gaps(self.debiased_df)
        debiased_fairness = self._compute_fairness_metrics(debiased_group_metrics)
        debiased_ks = self._compute_ks_statistics(self.debiased_df)
        debiased_threshold = self._compute_threshold_metrics(self.debiased_df)

        # Combine all metrics
        all_metrics = {
            **baseline_overall,
            **baseline_gaps,
            **baseline_fairness,
            **baseline_ks,
            **baseline_threshold
        }

        # Define metric metadata
        metric_definitions = self._get_metric_definitions()

        # Build comparison table
        rows = []
        for metric_name in all_metrics.keys():
            baseline_val = all_metrics[metric_name]

            # Get corresponding debiased value
            if metric_name in debiased_overall:
                debiased_val = debiased_overall[metric_name]
            elif metric_name in debiased_gaps:
                debiased_val = debiased_gaps[metric_name]
            elif metric_name in debiased_fairness:
                debiased_val = debiased_fairness[metric_name]
            elif metric_name in debiased_ks:
                debiased_val = debiased_ks[metric_name]
            elif metric_name in debiased_threshold:
                debiased_val = debiased_threshold[metric_name]
            else:
                debiased_val = np.nan

            # Determine if improvement, degradation, or no change
            change_status = self._determine_change(metric_name, baseline_val, debiased_val)

            # Get definition
            definition = metric_definitions.get(metric_name, "")

            rows.append({
                'Metric': self._format_metric_name(metric_name),
                'Baseline': f"{baseline_val:.4f}" if not np.isnan(baseline_val) else "N/A",
                'Debiased': f"{debiased_val:.4f}" if not np.isnan(debiased_val) else "N/A",
                'Change': change_status,
                'Absolute Difference': f"{abs(debiased_val - baseline_val):.4f}" if not np.isnan(
                    baseline_val) and not np.isnan(debiased_val) else "N/A",
                'Percent Change': f"{((debiased_val - baseline_val) / baseline_val * 100):.2f}%" if not np.isnan(
                    baseline_val) and not np.isnan(debiased_val) and baseline_val != 0 else "N/A",
                'Definition': definition
            })

        df = pd.DataFrame(rows)
        return df

    def _determine_change(self, metric_name: str, baseline_val: float, debiased_val: float) -> str:
        """Determine if metric improved, degraded, or stayed the same"""
        if np.isnan(baseline_val) or np.isnan(debiased_val):
            return "N/A"

        diff = debiased_val - baseline_val
        threshold = 0.001  # Consider changes < 0.1% as "no change"

        # Metrics where LOWER is better
        lower_is_better = [
            'overall_fpr', 'overall_brier', 'fpr_gap', 'fnr_gap',
            'max_spd', 'max_di_deviation', 'max_eod', 'max_aaod',
            'max_ks_positive', 'max_ks_negative',
            'threshold_avg_tpr_gap', 'threshold_avg_fpr_gap',
            'fsi_tpr', 'fsi_fpr', 'accuracy_gap', 'tpr_gap', 'precision_gap', 'positive_rate_gap'
        ]

        # Metrics where HIGHER is better
        higher_is_better = [
            'overall_accuracy', 'overall_precision', 'overall_tpr', 'overall_auc'
        ]

        if abs(diff) < threshold:
            return "⚪ No Change"

        if metric_name in lower_is_better:
            if diff < 0:
                return "✅ Improved"
            else:
                return "❌ Degraded"
        elif metric_name in higher_is_better:
            if diff > 0:
                return "✅ Improved"
            else:
                return "❌ Degraded"
        else:
            # Unknown metric, just report direction
            return f"{'↑' if diff > 0 else '↓'} Changed"

    def _format_metric_name(self, metric_name: str) -> str:
        """Format metric name for display"""
        name_map = {
            'overall_accuracy': 'Overall Accuracy',
            'overall_precision': 'Overall Precision',
            'overall_tpr': 'Overall TPR (Sensitivity)',
            'overall_fpr': 'Overall FPR',
            'overall_auc': 'Overall AUROC',
            'overall_brier': 'Overall Brier Score',
            'accuracy_gap': 'Accuracy Gap',
            'tpr_gap': 'TPR Gap (Equal Opportunity)',
            'fpr_gap': 'FPR Gap',
            'fnr_gap': 'FNR Gap',
            'precision_gap': 'Precision Gap',
            'positive_rate_gap': 'Positive Rate Gap',
            'max_spd': 'Max Statistical Parity Difference',
            'max_di_deviation': 'Max Disparate Impact Deviation',
            'max_eod': 'Max Equal Opportunity Difference',
            'max_aaod': 'Max Avg Absolute Odds Difference',
            'max_ks_positive': 'Max KS Statistic (Positive Class)',
            'max_ks_negative': 'Max KS Statistic (Negative Class)',
            'threshold_avg_tpr_gap': 'Threshold-Averaged TPR Gap',
            'threshold_avg_fpr_gap': 'Threshold-Averaged FPR Gap',
            'fsi_tpr': 'Fairness Stability Index (TPR)',
            'fsi_fpr': 'Fairness Stability Index (FPR)'
        }
        return name_map.get(metric_name, metric_name.replace('_', ' ').title())

    def _get_metric_definitions(self) -> Dict[str, str]:
        """Get definitions for all metrics"""
        return {
            'overall_accuracy': 'Proportion of correct predictions across all samples',
            'overall_precision': 'Among positive predictions, proportion that are correct',
            'overall_tpr': 'Among actual positives, proportion correctly identified (Sensitivity/Recall)',
            'overall_fpr': 'Among actual negatives, proportion incorrectly flagged as positive',
            'overall_auc': 'Area Under ROC Curve - overall discrimination ability',
            'overall_brier': 'Mean squared difference between predicted probabilities and outcomes (lower = better calibration)',
            'accuracy_gap': 'Maximum difference in accuracy between any two groups (lower = more fair)',
            'tpr_gap': 'Maximum difference in detection rates between groups - measures Equal Opportunity (lower = more fair)',
            'fpr_gap': 'Maximum difference in false alarm rates between groups (lower = more fair)',
            'fnr_gap': 'Maximum difference in miss rates between groups (lower = more fair)',
            'precision_gap': 'Maximum difference in precision between groups (lower = more fair)',
            'positive_rate_gap': 'Maximum difference in positive prediction rates between groups (lower = more fair)',
            'max_spd': 'Largest Statistical Parity Difference - max deviation in positive rates (lower = more fair)',
            'max_di_deviation': 'Largest deviation from equal Disparate Impact ratio (lower = more fair, >0.2 may indicate discrimination)',
            'max_eod': 'Largest Equal Opportunity Difference - max TPR disparity (lower = more fair)',
            'max_aaod': 'Largest Average Absolute Odds Difference - combines TPR and FPR disparities (lower = more fair)',
            'max_ks_positive': 'Largest KS statistic for true positive score distributions - measures systematic confidence bias for diseased cases (lower = more similar)',
            'max_ks_negative': 'Largest KS statistic for true negative score distributions - measures systematic confidence bias for healthy cases (lower = more similar)',
            'threshold_avg_tpr_gap': 'Average TPR disparity across all decision thresholds - measures threshold-invariant unfairness (lower = more fundamentally fair)',
            'threshold_avg_fpr_gap': 'Average FPR disparity across all decision thresholds - measures threshold-invariant unfairness (lower = more fundamentally fair)',
            'fsi_tpr': 'Fairness Stability Index for TPR - max rate of change in fairness with threshold (lower = more stable fairness)',
            'fsi_fpr': 'Fairness Stability Index for FPR - max rate of change in fairness with threshold (lower = more stable fairness)'
        }

    def print_summary(self, df: pd.DataFrame):
        """Print a summary of improvements/degradations"""
        improvements = len(df[df['Change'] == '✅ Improved'])
        degradations = len(df[df['Change'] == '❌ Degraded'])
        no_change = len(df[df['Change'] == '⚪ No Change'])

        print("\n" + "=" * 80)
        print("COMPARISON SUMMARY")
        print("=" * 80)
        print(f"✅ Improvements: {improvements}")
        print(f"❌ Degradations: {degradations}")
        print(f"⚪ No Change: {no_change}")

        if improvements > degradations:
            print(f"\n🎉 Overall: DEBIASED MODEL IS BETTER ({improvements} improvements vs {degradations} degradations)")
        elif degradations > improvements:
            print(
                f"\n⚠️  Overall: BASELINE MODEL IS BETTER ({degradations} degradations vs {improvements} improvements)")
        else:
            print(f"\n⚖️  Overall: MIXED RESULTS ({improvements} improvements, {degradations} degradations)")

        print("=" * 80 + "\n")


# ============================================================================
# USAGE
# ============================================================================

if __name__ == "__main__":
    # File paths
    BASELINE_CSV = "ddi_fairness_audit_resnet.csv"
    DEBIASED_CSV = "rl_simple_audit.csv"
    PROTECTED_ATTRIBUTE = "skin_tone"  # or "Skin Color"

    print("Creating comparison analyzer...")
    comparator = StreamlinedModelComparison(
        baseline_csv=BASELINE_CSV,
        debiased_csv=DEBIASED_CSV,
        protected_col=PROTECTED_ATTRIBUTE
    )

    print("Generating comparison table...")
    comparison_table = comparator.generate_comparison_table()

    # Print summary
    comparator.print_summary(comparison_table)

    # Save to CSV
    comparison_table.to_csv('model_comparison_table.csv', index=False)
    print("✅ Comparison table saved to: model_comparison_table.csv")

    # Save to Excel with formatting
    try:
        with pd.ExcelWriter('model_comparison_table.xlsx', engine='openpyxl') as writer:
            comparison_table.to_excel(writer, index=False, sheet_name='Comparison')

            # Get workbook and worksheet
            workbook = writer.book
            worksheet = writer.sheets['Comparison']

            # Auto-adjust column widths
            for idx, col in enumerate(comparison_table.columns):
                max_length = max(
                    comparison_table[col].astype(str).map(len).max(),
                    len(col)
                )
                worksheet.column_dimensions[chr(65 + idx)].width = min(max_length + 2, 50)

            # Color code the Change column
            from openpyxl.styles import PatternFill

            green_fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
            red_fill = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
            gray_fill = PatternFill(start_color='E0E0E0', end_color='E0E0E0', fill_type='solid')

            change_col_idx = list(comparison_table.columns).index('Change') + 1
            for row_idx, row in enumerate(comparison_table.itertuples(), start=2):
                cell = worksheet.cell(row=row_idx, column=change_col_idx)
                if '✅' in cell.value:
                    cell.fill = green_fill
                elif '❌' in cell.value:
                    cell.fill = red_fill
                elif '⚪' in cell.value:
                    cell.fill = gray_fill

        print("✅ Formatted Excel saved to: model_comparison_table.xlsx")
    except ImportError:
        print("⚠️  Install openpyxl for Excel export: pip install openpyxl")

    # Display first few rows
    print("\nFirst 10 rows of comparison table:")
    print(comparison_table.head(10).to_string(index=False))

    print(f"\nFull table has {len(comparison_table)} metrics")