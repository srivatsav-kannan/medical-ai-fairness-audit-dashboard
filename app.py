import os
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

    FAIRNESS_SCORE_NORMALIZERS = {
        "TPR Gap (Equal Opportunity)": 1.0,
        "FPR Gap": 1.0,
        "Accuracy Gap": 1.0,
        "Calibration Gap (Brier)": 1.0,
        "Error Rate Gap": 1.0,
        "Error Asymmetry Gap": 2.0,
        "Worst-case disparity (L∞)": 1.0,
        "Overall disparity (L2)": 2.0,
        "EOD (Equal Opportunity Difference)": 1.0,
        "Error Rate Difference": 1.0,
        "Error Asymmetry Difference": 2.0,
        "AAOD (Average Absolute Odds Difference)": 1.0,
        "KS Positive": 1.0,
        "KS Negative": 1.0,
        "Avg TPR Gap": 1.0,
        "Avg FPR Gap": 1.0,
    }

    def __init__(self, y_true, y_pred, y_prob, protected_attribute):
        self.y_true = np.asarray(y_true)
        self.y_pred = np.asarray(y_pred)
        self.y_prob = np.asarray(y_prob)
        self.protected = np.asarray(protected_attribute).astype(str)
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

        return {
            "n": int(len(y_t)),  # Convert to int for whole numbers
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

    def overall_metrics(self):
        return self._compute_group_metrics(np.ones(len(self.y_true), dtype=bool))

    def compute_fairness_metrics(self):
        df = self.audit_table()
        metrics = {}
        ref_group = str(df['error_rate'].idxmin())

        for group in df.index:
            group_str = str(group)
            if group_str != ref_group:
                ref_tpr = df.loc[ref_group, 'recall_tpr']
                group_tpr = df.loc[group, 'recall_tpr']
                ref_fpr = df.loc[ref_group, 'fpr']
                group_fpr = df.loc[group, 'fpr']
                ref_error_rate = df.loc[ref_group, 'error_rate']
                group_error_rate = df.loc[group, 'error_rate']
                ref_error_asymmetry = df.loc[ref_group, 'error_asymmetry']
                group_error_asymmetry = df.loc[group, 'error_asymmetry']

                eod = group_tpr - ref_tpr
                abad = (abs(group_fpr - ref_fpr) + abs(group_tpr - ref_tpr)) / 2
                aeord = ((group_fpr / ref_fpr if ref_fpr > 0 else 1) +
                         (group_tpr / ref_tpr if ref_tpr > 0 else 1)) / 2 - 1
                error_rate_diff = group_error_rate - ref_error_rate
                error_asymmetry_diff = group_error_asymmetry - ref_error_asymmetry

                metrics[f"{group_str}_vs_{ref_group}"] = {
                    "EOD (Equal Opportunity Difference)": float(eod),
                    "Error Rate Difference": float(error_rate_diff),
                    "Error Asymmetry Difference": float(error_asymmetry_diff),
                    "AAOD (Average Absolute Odds Difference)": float(abad),
                    "AEORD (Average Equalized Odds Ratio Difference)": float(aeord)
                }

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
            "TPR Gap (Equal Opportunity)": df["recall_tpr"].max() - df["recall_tpr"].min(),
            "FPR Gap": df["fpr"].max() - df["fpr"].min(),
            "Accuracy Gap": df["accuracy"].max() - df["accuracy"].min(),
            "Calibration Gap (Brier)": df["brier"].max() - df["brier"].min(),
            "Error Rate Gap": df["error_rate"].max() - df["error_rate"].min(),
            "Error Asymmetry Gap": df["error_asymmetry"].max() - df["error_asymmetry"].min(),
        }
        gaps_array = np.array([
            gaps["TPR Gap (Equal Opportunity)"],
            gaps["FPR Gap"],
            gaps["Accuracy Gap"],
            gaps["Calibration Gap (Brier)"],
        ])
        norms = {
            "Worst-case disparity (L∞)": np.nanmax(gaps_array),
            "Overall disparity (L2)": np.sqrt(np.nansum(gaps_array ** 2)),
        }
        return gaps, norms

    def compute_fairness_score(self, gaps, norms, fairness_metrics, ks_results, threshold_analysis):
        max_disparities = fairness_metrics["summary"]["max_disparity"]
        ks_summary = ks_results["conditional_ks"]["summary"]
        avg_fairness = threshold_analysis["threshold_averaged_fairness"]

        metric_values = {
            "TPR Gap (Equal Opportunity)": gaps.get("TPR Gap (Equal Opportunity)", np.nan),
            "FPR Gap": gaps.get("FPR Gap", np.nan),
            "Accuracy Gap": gaps.get("Accuracy Gap", np.nan),
            "Calibration Gap (Brier)": gaps.get("Calibration Gap (Brier)", np.nan),
            "Error Rate Gap": gaps.get("Error Rate Gap", np.nan),
            "Error Asymmetry Gap": gaps.get("Error Asymmetry Gap", np.nan),
            "Worst-case disparity (L∞)": norms.get("Worst-case disparity (L∞)", np.nan),
            "Overall disparity (L2)": norms.get("Overall disparity (L2)", np.nan),
            "EOD (Equal Opportunity Difference)": max_disparities.get("EOD (Equal Opportunity Difference)", np.nan),
            "Error Rate Difference": max_disparities.get("Error Rate Difference", np.nan),
            "Error Asymmetry Difference": max_disparities.get("Error Asymmetry Difference", np.nan),
            "AAOD (Average Absolute Odds Difference)": max_disparities.get("AAOD (Average Absolute Odds Difference)", np.nan),
            "KS Positive": ks_summary.get("max_ks_positive_class", np.nan),
            "KS Negative": ks_summary.get("max_ks_negative_class", np.nan),
            "Avg TPR Gap": avg_fairness.get("avg_tpr_gap", np.nan),
            "Avg FPR Gap": avg_fairness.get("avg_fpr_gap", np.nan),
        }

        normalized_components = []
        for metric_name, normalizer in self.FAIRNESS_SCORE_NORMALIZERS.items():
            value = metric_values.get(metric_name, np.nan)
            if np.isnan(value):
                continue
            normalized_components.append(float(np.clip(value / normalizer, 0.0, 1.0)))

        if not normalized_components:
            return np.nan

        return float(np.clip(np.mean(normalized_components), 0.0, 1.0))

    def score_distribution_disparity(self):
        conditional_ks = self._compute_conditional_ks()
        return {"conditional_ks": conditional_ks}

    def _compute_conditional_ks(self):
        """
        TRUE PREDICTION Score Alignment - compares scores for CORRECT predictions only:
        - For y=0: Only True Negatives (prob < 0.5, correctly predicted healthy)
        - For y=1: Only True Positives (prob >= 0.5, correctly predicted diseased)
        """
        results = {"positive_class": [], "negative_class": []}
        ref_group = str(self.audit_table()['error_rate'].idxmin())

        for g in self.groups:
            g_str = str(g)
            if g_str == ref_group:
                continue

            # TRUE POSITIVES only (y=1 AND prob >= 0.5)
            s_ref_pos = self.y_prob[(self.protected == ref_group) & (self.y_true == 1) & (self.y_prob >= 0.5)]
            s_g_pos = self.y_prob[(self.protected == g) & (self.y_true == 1) & (self.y_prob >= 0.5)]
            # TRUE NEGATIVES only (y=0 AND prob < 0.5)
            s_ref_neg = self.y_prob[(self.protected == ref_group) & (self.y_true == 0) & (self.y_prob < 0.5)]
            s_g_neg = self.y_prob[(self.protected == g) & (self.y_true == 0) & (self.y_prob < 0.5)]

            if len(s_ref_pos) > 0 and len(s_g_pos) > 0:
                ks_pos, p_pos = ks_2samp(s_ref_pos, s_g_pos)
                mean_ref = np.mean(s_ref_pos)
                mean_g = np.mean(s_g_pos)
                more_confident = ref_group if mean_ref > mean_g else g_str
                confidence_diff = abs(mean_ref - mean_g)
                results["positive_class"].append({
                    'group': g_str, 'reference': ref_group,
                    'ks_statistic': float(ks_pos), 'p_value': float(p_pos),
                    'mean_prob_group': float(mean_g), 'mean_prob_reference': float(mean_ref),
                    'more_confident_group': more_confident,
                    'confidence_difference': float(confidence_diff),
                    'interpretation': self._interpret_conditional_ks(ks_pos, "positive", more_confident,
                                                                     confidence_diff)
                })

            if len(s_ref_neg) > 0 and len(s_g_neg) > 0:
                ks_neg, p_neg = ks_2samp(s_ref_neg, s_g_neg)
                mean_ref = np.mean(s_ref_neg)
                mean_g = np.mean(s_g_neg)
                # For negative class: LOWER prob = more confident
                more_confident = ref_group if mean_ref < mean_g else g_str
                confidence_diff = abs(mean_ref - mean_g)
                results["negative_class"].append({
                    'group': g_str, 'reference': ref_group,
                    'ks_statistic': float(ks_neg), 'p_value': float(p_neg),
                    'mean_prob_group': float(mean_g), 'mean_prob_reference': float(mean_ref),
                    'more_confident_group': more_confident,
                    'confidence_difference': float(confidence_diff),
                    'interpretation': self._interpret_conditional_ks(ks_neg, "negative", more_confident,
                                                                     confidence_diff)
                })

        max_ks_pos = max([x['ks_statistic'] for x in results["positive_class"]]) if results["positive_class"] else 0.0
        max_ks_neg = max([x['ks_statistic'] for x in results["negative_class"]]) if results["negative_class"] else 0.0

        results["summary"] = {
            "max_ks_positive_class": float(max_ks_pos),
            "max_ks_negative_class": float(max_ks_neg),
            "interpretation": self._interpret_conditional_ks_summary(max_ks_pos, max_ks_neg)
        }
        return results

    def _interpret_conditional_ks(self, ks, class_type, more_confident_group, conf_diff):
        if ks < 0.1:
            return f"Similar confidence distributions for {class_type} cases across groups"
        elif ks < 0.2:
            if class_type == "negative":
                return f"Moderate confidence disparity: {more_confident_group} shows {conf_diff:.3f} greater confidence for {class_type} cases (lower probabilities indicate higher confidence for negative predictions)"
            else:
                return f"Moderate confidence disparity: {more_confident_group} receives {conf_diff:.3f} higher average probability for {class_type} cases"
        else:
            if class_type == "negative":
                return f"Large confidence disparity: {more_confident_group} systematically shows {conf_diff:.3f} greater confidence for {class_type} cases (lower probabilities indicate higher confidence for negative predictions)"
            else:
                return f"Large confidence disparity: {more_confident_group} systematically receives {conf_diff:.3f} higher probabilities for {class_type} cases"

    def _interpret_conditional_ks_summary(self, max_ks_pos, max_ks_neg):
        explanation = "<strong>Confidence Disparities in Correct Predictions:</strong> This analysis examines whether the model assigns systematically different probability scores to different groups when making correct predictions. We compare: (1) True Positives (diseased patients correctly identified, prob ≥ 0.5), and (2) True Negatives (healthy patients correctly identified, prob < 0.5). Large disparities reveal whether the model is systematically less confident about certain groups even when it gets the answer right.<br><br>"

        if max_ks_pos > 0.2 and max_ks_neg > 0.2:
            explanation += f"<strong>Finding:</strong> Both positive (diseased) and negative (healthy) cases show large confidence distribution differences across groups (KS = {max_ks_pos:.3f} and {max_ks_neg:.3f}). "
            explanation += "Even when patients have the same diagnostic outcome, the model assigns systematically different probability scores to different groups. "
            explanation += "This indicates pervasive distributional bias in the learned representations—the model 'thinks differently' about groups regardless of their actual health status."
        elif max_ks_pos > 0.2:
            explanation += f"<strong>Finding:</strong> Large confidence disparities for true positive cases (KS = {max_ks_pos:.3f}). "
            explanation += "When the model correctly identifies diseased patients, it assigns systematically different confidence levels to different groups. "
            explanation += "This means some groups get diagnosed with lower certainty even when the model gets it right, directly impacting equal opportunity."
        elif max_ks_neg > 0.2:
            explanation += f"<strong>Finding:</strong> Large confidence disparities for true negative cases (KS = {max_ks_neg:.3f}). "
            explanation += "When the model correctly identifies healthy patients, it assigns systematically different confidence levels to different groups. "
            explanation += "This can lead to different trust levels in negative diagnoses across groups."
        elif max_ks_pos > 0.1 or max_ks_neg > 0.1:
            explanation += f"<strong>Finding:</strong> Moderate confidence distribution differences (positive KS = {max_ks_pos:.3f}, negative KS = {max_ks_neg:.3f}). "
            explanation += "Some systematic confidence patterns differ across groups, though not severely."
        else:
            explanation += f"<strong>Finding:</strong> Minimal confidence distribution differences (positive KS = {max_ks_pos:.3f}, negative KS = {max_ks_neg:.3f}). "
            explanation += "The model produces similar confidence levels across groups when making correct predictions. "
            explanation += "Any fairness issues are more likely due to differential error rates rather than confidence bias in correct predictions."
        return explanation

    def comprehensive_threshold_analysis(self, thresholds=np.linspace(0.1, 0.9, 17)):
        original_pred = self.y_pred.copy()
        threshold_data = []
        for t in thresholds:
            self.y_pred = (self.y_prob >= t).astype(int)
            gaps, _ = self.disparity_metrics()
            threshold_data.append({
                "threshold": float(t),
                "TPR_gap": float(gaps["TPR Gap (Equal Opportunity)"]),
                "FPR_gap": float(gaps["FPR Gap"]),
                "Accuracy_gap": float(gaps["Accuracy Gap"])
            })

        df = pd.DataFrame(threshold_data)
        min_tpr_gap = df["TPR_gap"].min()
        min_fpr_gap = df["FPR_gap"].min()
        threshold_at_min_tpr = df.loc[df["TPR_gap"].idxmin(), "threshold"]
        threshold_at_min_fpr = df.loc[df["FPR_gap"].idxmin(), "threshold"]

        t_range = thresholds[-1] - thresholds[0]
        avg_tpr_gap = float(np.trapz(df["TPR_gap"], df["threshold"]) / t_range)
        avg_fpr_gap = float(np.trapz(df["FPR_gap"], df["threshold"]) / t_range)

        tpr_slopes = np.abs(np.diff(df["TPR_gap"]) / np.diff(df["threshold"]))
        fpr_slopes = np.abs(np.diff(df["FPR_gap"]) / np.diff(df["threshold"]))

        fsi_tpr = float(np.max(tpr_slopes)) if len(tpr_slopes) > 0 else 0.0
        fsi_fpr = float(np.max(fpr_slopes)) if len(fpr_slopes) > 0 else 0.0

        self.y_pred = original_pred

        return {
            "threshold_sweep": df.to_dict('records'),
            "best_thresholds": {
                "min_tpr_gap": float(min_tpr_gap), "min_fpr_gap": float(min_fpr_gap),
                "threshold_at_min_tpr": float(threshold_at_min_tpr),
                "threshold_at_min_fpr": float(threshold_at_min_fpr)
            },
            "threshold_averaged_fairness": {
                "avg_tpr_gap": avg_tpr_gap, "avg_fpr_gap": avg_fpr_gap,
                "interpretation": self._interpret_threshold_averaged_fairness(avg_tpr_gap, avg_fpr_gap)
            },
            "fairness_stability_index": {
                "fsi_tpr": fsi_tpr, "fsi_fpr": fsi_fpr,
                "interpretation": self._interpret_fairness_stability(fsi_tpr, fsi_fpr)
            }
        }

    def _interpret_threshold_averaged_fairness(self, avg_tpr, avg_fpr):
        max_avg = max(avg_tpr, avg_fpr)
        if max_avg > 0.15:
            return "High threshold-invariant unfairness. The model shows substantial disparities across the entire threshold range, suggesting fundamental distributional differences in learned confidence patterns."
        elif max_avg > 0.08:
            return "Moderate threshold-invariant unfairness. Noticeable fairness gaps persist on average, though specific thresholds may improve performance."
        else:
            return "Low threshold-invariant unfairness. The model maintains relatively fair performance across thresholds."

    def _interpret_fairness_stability(self, fsi_tpr, fsi_fpr):
        max_fsi = max(fsi_tpr, fsi_fpr)
        if max_fsi > 0.5:
            return "High sensitivity to threshold changes. Fairness varies dramatically with threshold choice, suggesting the model's confidence distributions are fundamentally different across groups. This indicates that apparent fairness at certain thresholds may be coincidental rather than reflecting truly fair learned representations."
        elif max_fsi > 0.2:
            return "Moderate threshold sensitivity. Fairness varies with threshold choice, suggesting some underlying distributional disparities in model confidence."
        else:
            return "Low threshold sensitivity. Fairness remains stable across thresholds, indicating more consistent confidence patterns across groups."

    def generate_comprehensive_summary(self, fairness_score):
        """Generate a truly comprehensive fairness overview examining all dimensions"""

        # Get all the metrics we need
        df = self.audit_table()
        gaps, norms = self.disparity_metrics()
        fairness_metrics = self.compute_fairness_metrics()
        ks_results = self.score_distribution_disparity()
        threshold_analysis = self.comprehensive_threshold_analysis()
        reference_group = fairness_metrics["reference_group"]

        summary_parts = []

        def group_extremes(metric_name, higher_is_worse=False):
            metric_series = df[metric_name].astype(float)
            max_group = str(metric_series.idxmax())
            min_group = str(metric_series.idxmin())
            return max_group, min_group, float(metric_series.max() - metric_series.min())

        def worst_pairwise(metric_name):
            best_key = None
            best_value = -1.0
            for pair_name, metric_dict in fairness_metrics["pairwise_comparisons"].items():
                value = abs(metric_dict.get(metric_name, np.nan))
                if not np.isnan(value) and value > best_value:
                    best_value = value
                    best_key = pair_name
            return best_key, float(best_value if best_value >= 0 else np.nan)

        tpr_high, tpr_low, tpr_gap = group_extremes('recall_tpr')
        fpr_high, fpr_low, fpr_gap = group_extremes('fpr')
        acc_high, acc_low, acc_gap = group_extremes('accuracy')
        err_high, err_low, err_gap = group_extremes('error_rate')
        brier_high, brier_low, brier_gap = group_extremes('brier')
        asym_high, asym_low, asym_gap = group_extremes('error_asymmetry')

        worst_eod_pair, worst_eod = worst_pairwise('EOD (Equal Opportunity Difference)')
        worst_err_pair, worst_err = worst_pairwise('Error Rate Difference')
        worst_asym_pair, worst_asym = worst_pairwise('Error Asymmetry Difference')
        worst_aaod_pair, worst_aaod = worst_pairwise('AAOD (Average Absolute Odds Difference)')

        summary_parts.append(
            f"Fairness score is {fairness_score:.4f} where lower is better and 0 is ideal."
        )

        summary_parts.append(
            f"The strongest group-level disparities are in false positives ({fpr_gap:.3f}, highest in {fpr_high}, lowest in {fpr_low}), "
            f"accuracy ({acc_gap:.3f}, highest in {acc_high}, lowest in {acc_low}), "
            f"and total error rate ({err_gap:.3f}, highest in {err_high}, lowest in {err_low})."
        )

        if tpr_gap >= 0.08:
            summary_parts.append(
                f"Recall disparity is also present: TPR gap is {tpr_gap:.3f}, with {tpr_high} showing the highest detection rate and {tpr_low} the lowest."
            )

        if brier_gap >= 0.03:
            summary_parts.append(
                f"Calibration differs by group as well: Brier gap is {brier_gap:.3f}, worst in {brier_high} and best in {brier_low}."
            )

        if asym_gap >= 0.05:
            summary_parts.append(
                f"Error types are not distributed evenly: error asymmetry gap is {asym_gap:.3f}, meaning some groups are more miss-heavy while others are more false-alarm-heavy."
            )

        pairwise_parts = []
        if not np.isnan(worst_eod):
            pairwise_parts.append(f"largest recall-side pairwise disparity is {worst_eod:.3f} in {worst_eod_pair}")
        if not np.isnan(worst_err):
            pairwise_parts.append(f"largest total-error pairwise disparity is {worst_err:.3f} in {worst_err_pair}")
        if not np.isnan(worst_asym):
            pairwise_parts.append(f"largest error-pattern disparity is {worst_asym:.3f} in {worst_asym_pair}")
        if not np.isnan(worst_aaod):
            pairwise_parts.append(f"largest combined odds disparity is {worst_aaod:.3f} in {worst_aaod_pair}")
        if pairwise_parts:
            summary_parts.append("At the pairwise level, " + "; ".join(pairwise_parts) + ".")

        # PROBABILITY DISTRIBUTION FAIRNESS
        ks_summary = ks_results['conditional_ks']['summary']
        max_ks_pos = ks_summary['max_ks_positive_class']
        max_ks_neg = ks_summary['max_ks_negative_class']

        if max_ks_pos > 0.2 or max_ks_neg > 0.2:
            summary_parts.append(
                f"The model assigns systematically different confidence levels to groups even for correct predictions (KS statistics: {max_ks_pos:.3f} for diseased, {max_ks_neg:.3f} for healthy cases), revealing distributional bias in learned representations.")
        elif max_ks_pos > 0.1 or max_ks_neg > 0.1:
            summary_parts.append(
                f"Moderate confidence distribution differences observed (KS: {max_ks_pos:.3f} positive, {max_ks_neg:.3f} negative), suggesting some systematic patterns in how the model assigns probabilities to different groups.")

        # THRESHOLD CHARACTERISTICS
        fsi = threshold_analysis['fairness_stability_index']
        avg_fairness = threshold_analysis['threshold_averaged_fairness']
        fsi_tpr = fsi['fsi_tpr']
        avg_tpr_gap = avg_fairness['avg_tpr_gap']

        if fsi_tpr > 0.5:
            summary_parts.append(
                f"Fairness is highly unstable across thresholds (FSI: {fsi_tpr:.3f}), suggesting threshold choice alone cannot adequately address fairness issues.")
        elif avg_tpr_gap > 0.12:
            summary_parts.append(
                f"Average fairness gaps of {avg_tpr_gap:.3f} across thresholds indicate persistent disparities that are not threshold-dependent.")
        elif threshold_analysis['best_thresholds']['min_tpr_gap'] < 0.05:
            summary_parts.append(
                f"Some thresholds achieve better fairness (min TPR gap: {threshold_analysis['best_thresholds']['min_tpr_gap']:.3f}), suggesting potential for threshold optimization.")

        # Combine into cohesive explanation
        explanation = " ".join(summary_parts)

        # Overall assessment based on fairness score (lower is better)
        if fairness_score > 0.25:
            assessment = "High fairness risk with clear group disparities"
        elif fairness_score > 0.15:
            assessment = "Moderate fairness risk with several meaningful gaps"
        else:
            assessment = "Lower fairness risk with smaller remaining disparities"

        return {
            "assessment": assessment,
            "explanation": explanation
        }

    def generate_visualizations(self, reference_group, threshold_analysis):
        visualizations = {}
        df = self.audit_table()

        reference_label = None
        for group in df.index:
            if str(group) == str(reference_group):
                reference_label = group
                break
        if reference_label is None:
            reference_label = df.index[0]

        def metric_gap_summary(metric):
            values = df[metric].astype(float)
            if metric in {"accuracy", "recall_tpr", "auc"}:
                anchor_value = float(values.max())
            else:
                anchor_value = float(values.min())

            non_anchor_values = values[~np.isclose(values, anchor_value)]

            return {
                "max_gap": float(values.max() - values.min()),
                "mean_gap": float(np.mean(np.abs(non_anchor_values - anchor_value))) if len(non_anchor_values) > 0 else 0.0,
            }

        performance_gap_badges = {
            'accuracy': metric_gap_summary("accuracy"),
            'recall_tpr': metric_gap_summary("recall_tpr"),
            'fpr': metric_gap_summary("fpr"),
            'fnr': metric_gap_summary("fnr"),
            'auc': metric_gap_summary("auc"),
            'brier': metric_gap_summary("brier"),
        }

        def add_gap_badge(ax, max_value, mean_value):
            ax.text(
                0.98,
                0.96,
                f"Max gap: {max_value:.4f}\nMean gap: {mean_value:.4f}",
                transform=ax.transAxes,
                ha='right',
                va='top',
                fontsize=9.5,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#1f2937', alpha=0.92),
            )

        # ── 5 INDIVIDUAL performance bar charts ──
        metrics = ['accuracy', 'recall_tpr', 'fpr', 'fnr', 'auc']
        titles = ['Accuracy by Group', 'True Positive Rate (Sensitivity)',
                  'False Positive Rate', 'False Negative Rate', 'AUROC by Group']
        ideal_values = [1.0, 1.0, 0.0, 0.0, 1.0]

        for idx, (metric, title, ideal) in enumerate(zip(metrics, titles, ideal_values)):
            fig, ax = plt.subplots(figsize=(10, 5.5))
            plt.style.use('seaborn-v0_8-darkgrid')

            colors = []
            for group in df.index:
                if str(group) == reference_group:
                    colors.append('#FFD700')
                elif metric in ['fpr', 'fnr']:
                    colors.append('#2ecc71' if df.loc[group, metric] < df.loc[reference_group, metric] else '#e74c3c')
                else:
                    colors.append('#2ecc71' if df.loc[group, metric] > df.loc[reference_group, metric] else '#e74c3c')

            ax.bar(range(len(df)), df[metric], color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)
            ax.axhline(y=ideal, color='green', linestyle='--', linewidth=2, alpha=0.5, label=f'Ideal = {ideal}')

            ref_idx = list(df.index).index(reference_group)
            ax.annotate('REF', xy=(ref_idx, df.loc[reference_group, metric]),
                        xytext=(ref_idx, df.loc[reference_group, metric] + 0.08),
                        ha='center', fontweight='bold', fontsize=11,
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='gold', alpha=0.7))

            ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
            ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=11)
            ax.set_xlabel('Group', fontsize=11)
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels(df.index, rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            ax.legend(loc='best', fontsize=9)
            ax.set_ylim([0, 1.15])
            gap_summary = performance_gap_badges[metric]
            add_gap_badge(ax, gap_summary["max_gap"], gap_summary["mean_gap"])
            plt.tight_layout()
            visualizations[f'perf_chart_{idx}'] = self._fig_to_base64(fig)
            plt.close()

        # ── Calibration chart with Brier scores (6th in carousel) ──
        fig, ax = plt.subplots(figsize=(10, 6))
        groups_list = list(df.index)
        x_pos = np.arange(len(groups_list))
        predicted = [df.loc[g, 'mean_score'] for g in groups_list]
        actual = [df.loc[g, 'prevalence'] for g in groups_list]
        brier = [df.loc[g, 'brier'] for g in groups_list]

        # Find reference group Brier score
        ref_brier = df.loc[reference_group, 'brier']

        width = 0.35
        bars1 = ax.bar(x_pos - width / 2, predicted, width, label='Mean Predicted Probability',
                       color='#e38605', alpha=0.8, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x_pos + width / 2, actual, width, label='Actual Prevalence',
                       color='#3498db', alpha=0.8, edgecolor='black', linewidth=1.5)

        # Add Brier scores as text annotations - color coded vs reference
        for i, (g, b) in enumerate(zip(groups_list, brier)):
            if str(g) == reference_group:
                color = '#FFD700'  # Gold for reference
            elif b < ref_brier:
                color = '#2ecc71'  # Green - better than reference
            else:
                color = '#e74c3c'  # Red - worse than reference

            ax.text(i, max(predicted[i], actual[i]) + 0.05, f'Brier: {b:.3f}',
                    ha='center', fontweight='bold', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.4', facecolor=color, alpha=0.7, edgecolor='black'))

        ax.set_xlabel('Group', fontsize=12, fontweight='bold')
        ax.set_ylabel('Probability', fontsize=12, fontweight='bold')
        ax.set_title('Calibration: Predicted Probabilities vs Actual Prevalence',
                     fontsize=14, fontweight='bold', pad=15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(groups_list, rotation=45, ha='right')
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_ylim([0, max(max(predicted), max(actual)) * 1.3])
        gap_summary = performance_gap_badges['brier']
        add_gap_badge(ax, gap_summary["max_gap"], gap_summary["mean_gap"])
        plt.tight_layout()
        visualizations['perf_chart_5'] = self._fig_to_base64(fig)
        plt.close()

        # ── 4 INDIVIDUAL threshold sensitivity charts ──
        if threshold_analysis and 'threshold_sweep' in threshold_analysis:
            threshold_df = pd.DataFrame(threshold_analysis['threshold_sweep'])
            metrics_to_plot = [
                ('TPR_gap', 'TPR Gap (Equal Opportunity)', '#e74c3c'),
                ('FPR_gap', 'FPR Gap (Equal Odds Component)', '#3498db'),
                ('Accuracy_gap', 'Accuracy Gap', '#9b59b6')
            ]

            for idx, (metric, title, color) in enumerate(metrics_to_plot):
                fig, ax = plt.subplots(figsize=(10, 5.5))

                ax.plot(threshold_df['threshold'], threshold_df[metric],
                        color=color, linewidth=2.5, marker='o', markersize=4)

                min_idx = threshold_df[metric].idxmin()
                min_val = threshold_df.loc[min_idx, metric]
                min_thresh = threshold_df.loc[min_idx, 'threshold']
                ax.scatter([min_thresh], [min_val], color='green', s=200,
                           marker='*', edgecolors='black', linewidths=2, zorder=5,
                           label=f'Best: {min_val:.4f} @ t={min_thresh:.2f}')

                current_idx = np.argmin(np.abs(threshold_df['threshold'].values - 0.5))
                current_val = threshold_df.loc[current_idx, metric]
                ax.scatter([0.5], [current_val], color='red', s=150,
                           marker='D', edgecolors='black', linewidths=2, zorder=5,
                           label=f'Current (0.5): {current_val:.4f}')

                ax.axhline(y=0.05, color='gray', linestyle='--', linewidth=1.5,
                           alpha=0.7, label='Fairness threshold (0.05)')

                ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
                ax.set_xlabel('Decision Threshold', fontsize=11, fontweight='bold')
                ax.set_ylabel('Gap Value', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.legend(loc='best', fontsize=9)
                ax.set_xlim([threshold_df['threshold'].min() - 0.05, threshold_df['threshold'].max() + 0.05])
                plt.tight_layout()
                visualizations[f'threshold_chart_{idx}'] = self._fig_to_base64(fig)
                plt.close()

        # ── Pairwise confidence distributions ──
        visualizations['confidence_dist_negative'] = self._create_pairwise_confidence_charts(reference_group, outcome=0)
        visualizations['confidence_dist_positive'] = self._create_pairwise_confidence_charts(reference_group, outcome=1)

        return visualizations

    def _create_pairwise_confidence_charts(self, reference_group, outcome):
        """Create pairwise confidence distribution comparison charts
        - outcome=0: True Negatives only (prob < 0.5), x-axis 0.0-0.5
        - outcome=1: True Positives only (prob >= 0.5), x-axis 0.5-1.0
        """
        charts = {}
        ref_group_converted = None
        for g in self.groups:
            if str(g) == str(reference_group):
                ref_group_converted = g
                break
        if ref_group_converted is None:
            return charts

        for g in self.groups:
            if g == ref_group_converted:
                continue
            g_str = str(g)

            if outcome == 0:
                # TRUE NEGATIVES: y=0 AND prob < 0.5
                s_ref = self.y_prob[(self.protected == ref_group_converted) & (self.y_true == 0) & (self.y_prob < 0.5)]
                s_g = self.y_prob[(self.protected == g) & (self.y_true == 0) & (self.y_prob < 0.5)]
                x_min, x_max = 0.0, 0.5
                outcome_label = "True Negatives (correct, healthy predictions)"
                confidence_note = "Lower probability = more confident it's negative"
            else:
                # TRUE POSITIVES: y=1 AND prob >= 0.5
                s_ref = self.y_prob[(self.protected == ref_group_converted) & (self.y_true == 1) & (self.y_prob >= 0.5)]
                s_g = self.y_prob[(self.protected == g) & (self.y_true == 1) & (self.y_prob >= 0.5)]
                x_min, x_max = 0.5, 1.0
                outcome_label = "True Positives (correct, diseased predictions)"
                confidence_note = "Higher probability = more confident it's positive"

            if len(s_ref) == 0 or len(s_g) == 0:
                continue

            fig, ax = plt.subplots(figsize=(10, 5.5))
            bins = np.linspace(x_min, x_max, 25)
            ax.hist(s_ref, bins=bins, alpha=0.5, label=f'{reference_group} (mean={np.mean(s_ref):.3f})',
                    color='#3498db', edgecolor='black', linewidth=1.2)
            ax.hist(s_g, bins=bins, alpha=0.5, label=f'{g_str} (mean={np.mean(s_g):.3f})',
                    color='#e74c3c', edgecolor='black', linewidth=1.2)
            ax.axvline(np.mean(s_ref), color='#3498db', linestyle='--', linewidth=2, label=f'{reference_group} mean')
            ax.axvline(np.mean(s_g), color='#e74c3c', linestyle='--', linewidth=2, label=f'{g_str} mean')

            ax.set_xlabel('Predicted Probability', fontsize=12, fontweight='bold')
            ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
            ax.set_title(f'{outcome_label}\n{g_str} vs {reference_group}',
                         fontsize=14, fontweight='bold', pad=15)
            ax.text(0.02, 0.98, confidence_note, transform=ax.transAxes,
                    fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xlim(x_min, x_max)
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
        return {
            "General Performance Metrics": {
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
                "Accuracy": {
                    "formula": "(TP + TN) ÷ Total",
                    "layman": "Overall, what percentage of predictions are correct?",
                    "ideal": "100% (1.0) - perfect predictions",
                    "example": "Accuracy = 0.90 means 90% of all predictions are correct"
                }
            },
            "Fairness Metrics": {
                "Fairness Score": {
                    "formula": "Mean of normalized unfairness components, clipped to [0,1]",
                    "layman": "One combined fairness score where 0 is best and larger values mean more overall unfairness.",
                    "ideal": "0.0 - minimal unfairness across the included metrics",
                    "fairness_meaning": "Summarizes multiple fairness gaps into one bounded score for quick comparison.",
                    "example": "Fairness Score = 0.18 means the model has moderate overall unfairness across the included disparity metrics."
                },
                "EOD (Equal Opportunity Difference)": {
                    "formula": "TPR(Group A) - TPR(Group B)",
                    "layman": "Among patients who actually have the disease, do both groups get detected equally?",
                    "ideal": "0.0 - equal detection rates",
                    "fairness_meaning": "Everyone who deserves a benefit gets it equally",
                    "example": "EOD = 0.10 means Group A patients get detected 10% more often than Group B"
                },
                "Error Rate Difference": {
                    "formula": "ErrorRate(Group A) - ErrorRate(Group B)",
                    "layman": "Do some groups receive more wrong predictions overall than the reference group?",
                    "ideal": "0.0 - same total error burden",
                    "fairness_meaning": "Groups should not systematically experience more mistakes overall",
                    "example": "Error Rate Difference = 0.08 means Group A gets 8 percentage points more total errors than Group B"
                },
                "Error Asymmetry Difference": {
                    "formula": "[(FN - FP)/N]_A - [(FN - FP)/N]_B",
                    "layman": "Do groups experience different types of mistakes, like more misses versus more false alarms?",
                    "ideal": "0.0 - similar mix of harms",
                    "fairness_meaning": "Groups should not face different error profiles even if total error is similar",
                    "example": "Error Asymmetry Difference = 0.06 means one group experiences a more miss-heavy error pattern than the reference"
                },
                "AAOD (Average Absolute Odds Difference)": {
                    "formula": "(|FPR_A - FPR_B| + |TPR_A - TPR_B|) ÷ 2",
                    "layman": "Average difference in error rates between groups",
                    "ideal": "0.0 - same error profile",
                    "example": "AAOD = 0.12 means groups differ by average of 12% across error types"
                }
            },
            "Probability Distribution Metrics": {
                "Brier Score": {
                    "formula": "Average of (predicted probability - actual outcome)²",
                    "layman": "How well do the model's probability estimates match reality?",
                    "ideal": "0.0 - perfect calibration",
                    "example": "Brier = 0.15 means moderate calibration error; predictions systematically off"
                },
                "Mean Predicted Probability": {
                    "formula": "Average of all predicted probabilities for a group",
                    "layman": "What is the average confidence level the model assigns to a group?",
                    "ideal": "Should match actual prevalence for perfect calibration",
                    "example": "Mean = 0.70 for a group with 0.50 prevalence means the model is overconfident"
                },
                "KS Statistic (Kolmogorov-Smirnov)": {
                    "formula": "Max vertical distance between cumulative distribution functions",
                    "layman": "How different are the model's confidence levels between groups for cases with the same outcome?",
                    "interpretation": "KS < 0.1 = similar | KS 0.1-0.2 = moderate disparity | KS > 0.2 = large systematic difference",
                    "what_it_means": "High KS means the model is systematically more or less confident about certain groups, revealing bias in learned representations.",
                    "example": "KS = 0.35 for diseased patients means very different probability scores across groups"
                }
            },
            "Threshold Analysis Metrics": {
                "Threshold-Averaged Fairness": {
                    "formula": "∫[gap(t)]dt over all thresholds",
                    "layman": "What's the average fairness gap across all possible decision thresholds (not just 0.5)?",
                    "interpretation": "Measures whether unfairness is fundamental to the model's probability distributions or just an artifact of threshold choice",
                    "what_it_means": "If high, the model's confidence patterns are fundamentally unfair regardless of threshold",
                    "example": "Avg TPR gap = 0.12 means on average groups differ by 12% in detection rates across all thresholds"
                },
                "Fairness Stability Index (FSI)": {
                    "formula": "max |d(gap)/dt| - maximum slope of fairness curve",
                    "layman": "How much does fairness change when you adjust the decision threshold slightly?",
                    "interpretation": "FSI > 0.5 = highly unstable | FSI < 0.2 = stable fairness",
                    "what_it_means": "High FSI means small threshold changes cause large fairness swings - confidence distributions differ fundamentally across groups.",
                    "example": "FSI = 0.8 means a 0.01 threshold change can cause a 0.8% fairness swing"
                }
            }
        }

    def identify_reference_group(self):
        df = self.audit_table()
        return str(df['error_rate'].idxmin())

    def generate_json_report(self):
        df = self.audit_table()
        overall = self.overall_metrics()
        reference_group = self.identify_reference_group()
        gaps, norms = self.disparity_metrics()
        fairness_metrics = self.compute_fairness_metrics()
        ks = self.score_distribution_disparity()
        threshold_analysis = self.comprehensive_threshold_analysis()
        fairness_score = self.compute_fairness_score(gaps, norms, fairness_metrics, ks, threshold_analysis)
        visualizations = self.generate_visualizations(reference_group, threshold_analysis)

        if fairness_score > 0.25:
            risk_level, risk_color = "HIGH", "danger"
        elif fairness_score > 0.15:
            risk_level, risk_color = "MODERATE", "warning"
        else:
            risk_level, risk_color = "LOW", "success"

        # Generate comprehensive summary
        comprehensive_summary = self.generate_comprehensive_summary(fairness_score)

        return {
            "group_metrics": df.round(4).to_dict(),
            "overall_metrics": pd.Series(overall).round(4).to_dict(),
            "reference_group": reference_group,
            "fairness_score": float(fairness_score),
            "disparity_gaps": {k: float(v) for k, v in gaps.items()},
            "disparity_norms": {k: float(v) for k, v in norms.items()},
            "fairness_metrics": fairness_metrics,
            "score_distribution": ks,
            "threshold_analysis": threshold_analysis,
            "comprehensive_summary": comprehensive_summary,
            "visualizations": visualizations,
            "metric_glossary": self._get_metric_glossary(),
            "risk_assessment": {"level": risk_level, "color": risk_color, "score": float(fairness_score)}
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
            candidate_cols = [col for col in df.columns if col not in required_cols]
            if len(candidate_cols) == 1:
                protected_col = candidate_cols[0]
            else:
                return jsonify({
                    "error": f"Protected attribute column '{protected_col}' not found",
                    "available_columns": list(df.columns),
                    "candidate_protected_attributes": candidate_cols
                }), 400

        auditor = EnhancedFairnessAuditor(
            y_true=df['y_true'], y_pred=df['y_pred'],
            y_prob=df['y_prob'], protected_attribute=df[protected_col]
        )
        report = auditor.generate_json_report()

        return jsonify({
            "success": True, "report": report,
            "dataset_info": {
                "total_samples": len(df),
                "groups": [str(g) for g in df[protected_col].unique()],
                "protected_attribute": protected_col
            }
        })
    except Exception as e:
        import traceback
        print("Failure")
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


if __name__ == '__main__':
    app.run(debug=True, port=int(os.environ.get("FAIRNESS_AUDIT_PORT", "5000")))
