"""Flask backend for the Medical AI Fairness Auditor dashboard."""

import os
from math import comb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import ks_2samp
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import io
import base64

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("FAIRNESS_AUDIT_MAX_UPLOAD_MB", "25")) * 1024 * 1024


if hasattr(np, "trapezoid"):
    TRAPEZOID = np.trapezoid
else:
    TRAPEZOID = np.trapz


REQUIRED_AUDIT_COLUMNS = ["y_true", "y_pred", "y_prob"]
GENERAL_CATEGORY = "General Metrics"
FAIRNESS_CATEGORY = "Fairness Metrics"
COMPARISON_SUMMARY_CATEGORY = "Comparison Summary"
CORE_DISPARITIES_DISPLAY_NAME = "Core Disparities"

COMPARISON_METRIC_DEFINITIONS = {
    "overall_accuracy": ("Overall Accuracy", GENERAL_CATEGORY, "higher", "Proportion of correct predictions across all samples"),
    "overall_precision": ("Overall Precision", GENERAL_CATEGORY, "higher", "Among positive predictions, proportion that are correct"),
    "overall_tpr": ("Overall TPR (Sensitivity)", GENERAL_CATEGORY, "higher", "Among actual positives, proportion correctly identified (Sensitivity/Recall)"),
    "overall_fpr": ("Overall FPR", GENERAL_CATEGORY, "lower", "Among actual negatives, proportion incorrectly flagged as positive"),
    "overall_fnr": ("Overall FNR", GENERAL_CATEGORY, "lower", "Among actual positives, proportion incorrectly predicted negative"),
    "overall_tnr": ("Overall TNR (Specificity)", GENERAL_CATEGORY, "higher", "Among actual negatives, proportion correctly identified as negative"),
    "overall_auc": ("Overall AUROC", GENERAL_CATEGORY, "higher", "Area Under ROC Curve - overall discrimination ability"),
    "overall_brier": ("Overall Brier Score", GENERAL_CATEGORY, "lower", "Mean squared difference between predicted probabilities and outcomes (lower = better calibration)"),
    "overall_error_rate": ("Overall Error Rate", GENERAL_CATEGORY, "lower", "Overall proportion of incorrect predictions"),
    "fairness_score": ("Fairness Score", FAIRNESS_CATEGORY, "lower", "Normalized fairness score in [0,1], where 0 is best and larger values indicate more unfairness across bounded comparison metrics"),
    "overall_disparity_l2": (CORE_DISPARITIES_DISPLAY_NAME, FAIRNESS_CATEGORY, "lower", "Combined burden across the core fairness gaps"),
    "tpr_gap": ("TPR Gap (Equal Opportunity)", FAIRNESS_CATEGORY, "lower", "Maximum difference in detection rates between groups"),
    "fpr_gap": ("FPR Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in false alarm rates between groups"),
    "fnr_gap": ("FNR Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in miss rates between groups"),
    "accuracy_gap": ("Accuracy Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in accuracy between groups"),
    "calibration_gap_brier": ("Calibration Gap (Brier)", FAIRNESS_CATEGORY, "lower", "Maximum difference in Brier score between groups"),
    "precision_gap": ("Precision Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in precision between groups"),
    "tnr_gap": ("TNR Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in specificity between groups"),
    "auc_gap": ("AUROC Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in AUROC between groups"),
    "error_rate_gap": ("Error Rate Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in total error rate between groups"),
    "error_asymmetry_gap": ("Error Asymmetry Gap", FAIRNESS_CATEGORY, "lower", "Maximum difference in false-negative vs false-positive imbalance between groups"),
    "worst_case_disparity_linf": ("Worst-case disparity (L∞)", FAIRNESS_CATEGORY, "lower", "Largest disparity among the core group gaps"),
    "max_eod": ("Max EOD (Equal Opportunity Difference)", FAIRNESS_CATEGORY, "lower", "Largest equal opportunity difference versus the reference group"),
    "max_error_rate_diff": ("Max Error Rate Difference", FAIRNESS_CATEGORY, "lower", "Largest total error-rate difference versus the reference group"),
    "max_error_asymmetry_diff": ("Max Error Asymmetry Difference", FAIRNESS_CATEGORY, "lower", "Largest miss-vs-false-alarm imbalance difference versus the reference group"),
    "max_aaod": ("Max AAOD (Average Absolute Odds Difference)", FAIRNESS_CATEGORY, "lower", "Largest average absolute odds difference versus the reference group"),
    "max_aeord": ("Max AEORD (Average Equalized Odds Ratio Difference)", FAIRNESS_CATEGORY, "lower", "Largest average equalized odds ratio difference versus the reference group"),
    "max_ks_positive": ("Max KS Statistic (Positive Class)", FAIRNESS_CATEGORY, "lower", "Largest KS statistic among true-positive score distributions"),
    "max_ks_negative": ("Max KS Statistic (Negative Class)", FAIRNESS_CATEGORY, "lower", "Largest KS statistic among true-negative score distributions"),
    "avg_tpr_gap": ("Threshold-Averaged TPR Gap", FAIRNESS_CATEGORY, "lower", "Average TPR gap across the threshold sweep"),
    "avg_fpr_gap": ("Threshold-Averaged FPR Gap", FAIRNESS_CATEGORY, "lower", "Average FPR gap across the threshold sweep"),
    "fsi_tpr": ("Fairness Stability Index (TPR)", FAIRNESS_CATEGORY, "lower", "Maximum slope of the TPR fairness curve"),
    "fsi_fpr": ("Fairness Stability Index (FPR)", FAIRNESS_CATEGORY, "lower", "Maximum slope of the FPR fairness curve"),
}

COMPARISON_METRIC_ORDER = {metric_id: index for index, metric_id in enumerate(COMPARISON_METRIC_DEFINITIONS.keys())}
COMPARISON_METRIC_ORDER["fairness_score"] = -2
COMPARISON_METRIC_ORDER["overall_disparity_l2"] = -1

COMPARISON_CORE_GAP_IDS = [
    "tpr_gap",
    "fpr_gap",
    "fnr_gap",
    "accuracy_gap",
    "calibration_gap_brier",
    "precision_gap",
    "tnr_gap",
    "auc_gap",
    "error_rate_gap",
    "error_asymmetry_gap",
]

COMPARISON_CORE_GAP_NORMALIZER_L2 = float(np.sqrt(13.0))

COMPARISON_FAIRNESS_SCORE_NORMALIZERS = {
    "tpr_gap": 1.0,
    "fpr_gap": 1.0,
    "fnr_gap": 1.0,
    "accuracy_gap": 1.0,
    "calibration_gap_brier": 1.0,
    "precision_gap": 1.0,
    "tnr_gap": 1.0,
    "auc_gap": 1.0,
    "error_rate_gap": 1.0,
    "error_asymmetry_gap": 2.0,
    "worst_case_disparity_linf": 2.0,
    "overall_disparity_l2": COMPARISON_CORE_GAP_NORMALIZER_L2,
    "max_eod": 1.0,
    "max_error_rate_diff": 1.0,
    "max_error_asymmetry_diff": 2.0,
    "max_aaod": 1.0,
    "max_ks_positive": 1.0,
    "max_ks_negative": 1.0,
    "avg_tpr_gap": 1.0,
    "avg_fpr_gap": 1.0,
}

COMPARISON_GENERAL_METRIC_IDS = [
    "overall_accuracy",
    "overall_precision",
    "overall_tpr",
    "overall_fpr",
    "overall_fnr",
    "overall_tnr",
    "overall_auc",
    "overall_brier",
    "overall_error_rate",
]

COMPARISON_FAIRNESS_CORE_IDS = [
    "fairness_score",
    "overall_disparity_l2",
    "worst_case_disparity_linf",
    "tpr_gap",
    "fpr_gap",
    "fnr_gap",
    "accuracy_gap",
    "calibration_gap_brier",
    "precision_gap",
    "tnr_gap",
    "auc_gap",
    "error_rate_gap",
    "error_asymmetry_gap",
]

COMPARISON_FAIRNESS_PAIRWISE_IDS = [
    "max_eod",
    "max_error_rate_diff",
    "max_error_asymmetry_diff",
    "max_aaod",
    "max_aeord",
    "max_ks_positive",
    "max_ks_negative",
]

COMPARISON_FAIRNESS_THRESHOLD_IDS = [
    "avg_tpr_gap",
    "avg_fpr_gap",
    "fsi_tpr",
    "fsi_fpr",
]


class EnhancedFairnessAuditor:
    """Compute single-model fairness audit metrics and visualizations."""

    CORE_GAP_NAMES = [
        "TPR Gap (Equal Opportunity)",
        "FPR Gap",
        "FNR Gap",
        "Accuracy Gap",
        "Calibration Gap (Brier)",
        "Precision Gap",
        "TNR Gap",
        "AUROC Gap",
        "Error Rate Gap",
        "Error Asymmetry Gap",
    ]
    CORE_GAP_L2_NORMALIZER = float(np.sqrt(13.0))

    FAIRNESS_SCORE_NORMALIZERS = {
        "TPR Gap (Equal Opportunity)": 1.0,
        "FPR Gap": 1.0,
        "FNR Gap": 1.0,
        "Accuracy Gap": 1.0,
        "Calibration Gap (Brier)": 1.0,
        "Precision Gap": 1.0,
        "TNR Gap": 1.0,
        "AUROC Gap": 1.0,
        "Error Rate Gap": 1.0,
        "Error Asymmetry Gap": 2.0,
        "Worst-case disparity (L∞)": 2.0,
        "Overall disparity (L2)": CORE_GAP_L2_NORMALIZER,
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
            "FNR Gap": df["fnr"].max() - df["fnr"].min(),
            "Accuracy Gap": df["accuracy"].max() - df["accuracy"].min(),
            "Calibration Gap (Brier)": df["brier"].max() - df["brier"].min(),
            "Precision Gap": df["precision"].max() - df["precision"].min(),
            "TNR Gap": df["tnr"].max() - df["tnr"].min(),
            "AUROC Gap": df["auc"].max() - df["auc"].min(),
            "Error Rate Gap": df["error_rate"].max() - df["error_rate"].min(),
            "Error Asymmetry Gap": df["error_asymmetry"].max() - df["error_asymmetry"].min(),
        }
        gaps_array = np.array([gaps[name] for name in self.CORE_GAP_NAMES], dtype=float)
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
            "FNR Gap": gaps.get("FNR Gap", np.nan),
            "Accuracy Gap": gaps.get("Accuracy Gap", np.nan),
            "Calibration Gap (Brier)": gaps.get("Calibration Gap (Brier)", np.nan),
            "Precision Gap": gaps.get("Precision Gap", np.nan),
            "TNR Gap": gaps.get("TNR Gap", np.nan),
            "AUROC Gap": gaps.get("AUROC Gap", np.nan),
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
            f"{CORE_DISPARITIES_DISPLAY_NAME} is {norms['Overall disparity (L2)']:.4f}, combining the full core gap set across TPR, FPR, FNR, accuracy, calibration, precision, specificity, AUROC, total error rate, and error asymmetry."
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
        visualizations['calibration_curve_overall'] = self._create_calibration_chart(
            self.y_true,
            self.y_prob,
            title='Overall Calibration Curve',
            accent_color='#2563eb',
        )
        visualizations['calibration_curve_by_group'] = self._create_group_calibration_charts()

        return visualizations

    def _compute_calibration_bins(self, y_true, y_prob, max_bins=10):
        y_true = np.asarray(y_true, dtype=float)
        y_prob = np.asarray(y_prob, dtype=float)

        if len(y_true) == 0:
            return pd.DataFrame(columns=["mean_pred", "frac_pos", "count"])

        n_bins = min(max_bins, max(4, len(y_true) // 20)) if len(y_true) >= 20 else min(4, len(y_true))
        n_bins = max(2, n_bins)

        try:
            quantiles = np.linspace(0.0, 1.0, n_bins + 1)
            bin_edges = np.unique(np.quantile(y_prob, quantiles))
        except Exception:
            bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

        if len(bin_edges) < 3:
            bin_edges = np.linspace(0.0, 1.0, min(5, max(3, len(y_true) + 1)))

        rows = []
        for idx in range(len(bin_edges) - 1):
            left = bin_edges[idx]
            right = bin_edges[idx + 1]
            if idx == len(bin_edges) - 2:
                mask = (y_prob >= left) & (y_prob <= right)
            else:
                mask = (y_prob >= left) & (y_prob < right)

            if not np.any(mask):
                continue

            rows.append({
                "mean_pred": float(np.mean(y_prob[mask])),
                "frac_pos": float(np.mean(y_true[mask])),
                "count": int(np.sum(mask)),
            })

        return pd.DataFrame(rows)

    def _create_calibration_chart(self, y_true, y_prob, title, accent_color="#2563eb"):
        calibration_df = self._compute_calibration_bins(y_true, y_prob)
        if calibration_df.empty:
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.text(0.5, 0.5, "Not enough data for calibration curve", ha="center", va="center", fontsize=13)
            ax.axis("off")
            chart = self._fig_to_base64(fig)
            plt.close(fig)
            return chart

        brier = brier_score_loss(y_true, y_prob) if len(y_true) > 0 else np.nan
        fig = plt.figure(figsize=(9.5, 7.0))
        gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.0], hspace=0.12)
        ax_curve = fig.add_subplot(gs[0])
        ax_hist = fig.add_subplot(gs[1], sharex=ax_curve)

        ax_curve.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=2, label="Perfect calibration")
        ax_curve.plot(
            calibration_df["mean_pred"],
            calibration_df["frac_pos"],
            marker="o",
            markersize=7,
            linewidth=2.5,
            color=accent_color,
            label="Observed calibration",
        )
        ax_curve.fill_between(
            calibration_df["mean_pred"],
            calibration_df["mean_pred"],
            calibration_df["frac_pos"],
            color=accent_color,
            alpha=0.12,
        )
        ax_curve.set_xlim(0, 1)
        ax_curve.set_ylim(0, 1)
        ax_curve.set_ylabel("Observed Positive Rate", fontsize=11, fontweight="bold")
        ax_curve.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax_curve.grid(alpha=0.25, linestyle="--")
        ax_curve.legend(loc="lower right", fontsize=9)
        ax_curve.text(
            0.02,
            0.97,
            f"Brier: {brier:.4f}\nBins: {len(calibration_df)}",
            transform=ax_curve.transAxes,
            ha="left",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#1f2937", alpha=0.92),
        )

        hist_bins = np.linspace(0, 1, 11)
        ax_hist.hist(y_prob, bins=hist_bins, color=accent_color, alpha=0.75, edgecolor="white")
        ax_hist.set_ylabel("Count", fontsize=10, fontweight="bold")
        ax_hist.set_xlabel("Predicted Probability", fontsize=11, fontweight="bold")
        ax_hist.grid(alpha=0.2, linestyle="--", axis="y")

        plt.tight_layout()
        chart = self._fig_to_base64(fig)
        plt.close(fig)
        return chart

    def _create_group_calibration_charts(self):
        charts = {}
        for group in self.groups:
            mask = self.protected == group
            if np.sum(mask) < 8:
                continue
            charts[str(group)] = self._create_calibration_chart(
                self.y_true[mask],
                self.y_prob[mask],
                title=f'Calibration Curve: {group}',
                accent_color='#d97706',
            )
        return charts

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
                CORE_DISPARITIES_DISPLAY_NAME: {
                    "formula": "sqrt(sum(core_gap_i²)) across TPR, FPR, FNR, Accuracy, Brier, Precision, TNR, AUROC, Error Rate, and Error Asymmetry gaps",
                    "layman": "A single number that captures the combined size of all the main group-gap metrics at once.",
                    "ideal": "0.0 - no core group-gap disparities",
                    "fairness_meaning": "Unlike the top-line fairness score, this focuses only on the core group gaps and penalizes cases where several of them are elevated together.",
                    "example": "Core Disparities = 0.40 means the model carries a meaningful combined burden across the core fairness gaps even if no single gap is extreme."
                },
                "Worst-case disparity (L∞)": {
                    "formula": "max(core_gap_i) across the same core gap set",
                    "layman": "The single worst core fairness gap the model has.",
                    "ideal": "0.0 - no core group-gap disparities",
                    "fairness_meaning": "Useful when you want to know the most severe individual fairness problem, even if the rest of the profile looks better.",
                    "example": "Worst-case disparity (L∞) = 0.18 means at least one core fairness gap is 18 percentage points."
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
            "risk_assessment": {
                "level": risk_level,
                "color": risk_color,
                "score": float(fairness_score),
                "overall_disparity_l2": float(norms["Overall disparity (L2)"]),
            }
        }


class DashboardDebiasedComparison:
    """Compare baseline and debiased audit CSVs with paired rows."""

    COMPARE_ROW_TYPE = "metric"
    FAIRNESS_TIE_THRESHOLD = 0.001
    SIGNIFICANCE_BOOTSTRAP_RESAMPLES = 2000
    SIGNIFICANCE_BOOTSTRAP_SEED = 42
    GENERAL_CHART_METRIC_IDS = [
        "overall_accuracy",
        "overall_precision",
        "overall_tpr",
        "overall_fpr",
        "overall_auc",
        "overall_brier",
    ]
    FAIRNESS_CHART_METRIC_IDS = [
        "fairness_score",
        "overall_disparity_l2",
        "tpr_gap",
        "fpr_gap",
        "accuracy_gap",
        "error_rate_gap",
        "max_aaod",
    ]
    SNAPSHOT_METRIC_IDS = [
        "fairness_score",
        "overall_disparity_l2",
        "overall_accuracy",
        "overall_auc",
        "accuracy_gap",
        "tpr_gap",
        "fpr_gap",
        "error_rate_gap",
    ]
    NARRATIVE_CONCENTRATION_IDS = [
        "tpr_gap",
        "fpr_gap",
        "accuracy_gap",
        "calibration_gap_brier",
        "error_rate_gap",
        "error_asymmetry_gap",
        "max_eod",
        "max_error_rate_diff",
        "max_error_asymmetry_diff",
        "max_aaod",
        "max_ks_positive",
        "max_ks_negative",
        "avg_tpr_gap",
        "avg_fpr_gap",
    ]

    def __init__(self, baseline_df, debiased_df, protected_col="race"):
        self.baseline_df = baseline_df.copy()
        self.debiased_df = debiased_df.copy()
        self.requested_protected_col = protected_col
        self.protected_col = self._resolve_protected_column(protected_col)
        self.baseline_df[self.protected_col] = self._normalize_protected_values(self.baseline_df[self.protected_col])
        self.debiased_df[self.protected_col] = self._normalize_protected_values(self.debiased_df[self.protected_col])

    def _resolve_protected_column(self, protected_col):
        if protected_col in self.baseline_df.columns and protected_col in self.debiased_df.columns:
            return protected_col

        candidates = [protected_col, "skin_type", "skin_tone", "Skin Color", "skin_tone_code", "race", "gender"]
        for candidate in candidates:
            if candidate in self.baseline_df.columns and candidate in self.debiased_df.columns:
                return candidate

        raise KeyError(
            "Could not find a shared protected column. "
            f"Baseline columns: {list(self.baseline_df.columns)} | "
            f"Debiased columns: {list(self.debiased_df.columns)}"
        )

    def _normalize_protected_values(self, series):
        normalized = series.astype(str).str.strip()
        normalized = normalized.str.replace(r"^\s*FST\s*", "", regex=True)
        return normalized

    def validate_alignment(self):
        validation = {
            "protected_attribute": self.protected_col,
            "baseline_rows": int(len(self.baseline_df)),
            "debiased_rows": int(len(self.debiased_df)),
            "row_count_match": False,
            "y_true_match": False,
            "protected_values_match": False,
            "status": "failed",
        }

        if len(self.baseline_df) != len(self.debiased_df):
            raise ValueError(
                f"Row count mismatch: baseline has {len(self.baseline_df)} rows and debiased has {len(self.debiased_df)} rows."
            )
        validation["row_count_match"] = True

        baseline_y_true = self.baseline_df["y_true"].to_numpy()
        debiased_y_true = self.debiased_df["y_true"].to_numpy()
        if not np.array_equal(baseline_y_true, debiased_y_true):
            mismatch_index = int(np.where(baseline_y_true != debiased_y_true)[0][0])
            raise ValueError(
                "The uploaded files do not have identical rowwise y_true values. "
                f"First mismatch at row {mismatch_index + 1}."
            )
        validation["y_true_match"] = True

        baseline_protected = self.baseline_df[self.protected_col].to_numpy()
        debiased_protected = self.debiased_df[self.protected_col].to_numpy()
        if not np.array_equal(baseline_protected, debiased_protected):
            mismatch_index = int(np.where(baseline_protected != debiased_protected)[0][0])
            raise ValueError(
                "The uploaded files do not have identical protected-attribute values after normalization. "
                f"First mismatch at row {mismatch_index + 1}."
            )
        validation["protected_values_match"] = True
        validation["status"] = "passed"
        return validation

    def _compute_group_metrics(self, df, mask):
        y_t = df.loc[mask, "y_true"].to_numpy()
        y_p = df.loc[mask, "y_pred"].to_numpy()
        y_s = df.loc[mask, "y_prob"].to_numpy()

        if len(y_t) == 0:
            return None

        tp = int(np.sum((y_p == 1) & (y_t == 1)))
        tn = int(np.sum((y_p == 0) & (y_t == 0)))
        fp = int(np.sum((y_p == 1) & (y_t == 0)))
        fn = int(np.sum((y_p == 0) & (y_t == 1)))
        total = len(y_t)

        return {
            "n": int(total),
            "prevalence": float(np.mean(y_t)),
            "positive_rate": float(np.mean(y_p)),
            "accuracy": float((tp + tn) / total),
            "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
            "recall_tpr": float(tp / (tp + fn)) if (tp + fn) else np.nan,
            "fpr": float(fp / (fp + tn)) if (fp + tn) else np.nan,
            "fnr": float(fn / (fn + tp)) if (fn + tp) else np.nan,
            "tnr": float(tn / (tn + fp)) if (tn + fp) else np.nan,
            "error_rate": float((fp + fn) / total),
            "auc": float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) > 1 else np.nan,
            "brier": float(brier_score_loss(y_t, y_s)),
            "mean_score": float(np.mean(y_s)),
            "error_asymmetry": float((fn - fp) / total),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
        }

    def _audit_table(self, df):
        rows = {}
        for group in np.unique(df[self.protected_col]):
            rows[str(group)] = self._compute_group_metrics(df, df[self.protected_col] == group)
        return pd.DataFrame(rows).T

    def _identify_reference_group(self, audit_table):
        return str(audit_table["error_rate"].idxmin())

    def _compute_overall_metrics(self, df):
        y_t = df["y_true"].to_numpy()
        y_p = df["y_pred"].to_numpy()
        y_s = df["y_prob"].to_numpy()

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
            "overall_fnr": float(fn / (fn + tp)) if (fn + tp) else np.nan,
            "overall_tnr": float(tn / (tn + fp)) if (tn + fp) else np.nan,
            "overall_auc": float(roc_auc_score(y_t, y_s)) if len(np.unique(y_t)) > 1 else np.nan,
            "overall_brier": float(brier_score_loss(y_t, y_s)),
            "overall_error_rate": float((fp + fn) / total),
        }

    def _compute_disparity_metrics(self, audit_table):
        gaps = {
            "tpr_gap": float(audit_table["recall_tpr"].max() - audit_table["recall_tpr"].min()),
            "fpr_gap": float(audit_table["fpr"].max() - audit_table["fpr"].min()),
            "fnr_gap": float(audit_table["fnr"].max() - audit_table["fnr"].min()),
            "accuracy_gap": float(audit_table["accuracy"].max() - audit_table["accuracy"].min()),
            "calibration_gap_brier": float(audit_table["brier"].max() - audit_table["brier"].min()),
            "precision_gap": float(audit_table["precision"].max() - audit_table["precision"].min()),
            "tnr_gap": float(audit_table["tnr"].max() - audit_table["tnr"].min()),
            "auc_gap": float(audit_table["auc"].max() - audit_table["auc"].min()),
            "error_rate_gap": float(audit_table["error_rate"].max() - audit_table["error_rate"].min()),
            "error_asymmetry_gap": float(audit_table["error_asymmetry"].max() - audit_table["error_asymmetry"].min()),
        }

        gap_array = np.array([gaps[metric_id] for metric_id in COMPARISON_CORE_GAP_IDS], dtype=float)
        norms = {
            "worst_case_disparity_linf": float(np.nanmax(gap_array)),
            "overall_disparity_l2": float(np.sqrt(np.nansum(gap_array ** 2))),
        }
        return gaps, norms

    def _compute_fairness_metrics(self, audit_table, reference_group):
        pairwise = {}
        absolute_tracker = {}

        for group in audit_table.index:
            group_str = str(group)
            if group_str == reference_group:
                continue

            ref_tpr = audit_table.loc[reference_group, "recall_tpr"]
            group_tpr = audit_table.loc[group, "recall_tpr"]
            ref_fpr = audit_table.loc[reference_group, "fpr"]
            group_fpr = audit_table.loc[group, "fpr"]
            ref_error_rate = audit_table.loc[reference_group, "error_rate"]
            group_error_rate = audit_table.loc[group, "error_rate"]
            ref_error_asymmetry = audit_table.loc[reference_group, "error_asymmetry"]
            group_error_asymmetry = audit_table.loc[group, "error_asymmetry"]

            eod = group_tpr - ref_tpr
            aaod = (abs(group_fpr - ref_fpr) + abs(group_tpr - ref_tpr)) / 2
            aeord = (
                (group_fpr / ref_fpr if ref_fpr > 0 else 1.0) +
                (group_tpr / ref_tpr if ref_tpr > 0 else 1.0)
            ) / 2 - 1
            error_rate_diff = group_error_rate - ref_error_rate
            error_asymmetry_diff = group_error_asymmetry - ref_error_asymmetry

            values = {
                "EOD (Equal Opportunity Difference)": float(eod),
                "Error Rate Difference": float(error_rate_diff),
                "Error Asymmetry Difference": float(error_asymmetry_diff),
                "AAOD (Average Absolute Odds Difference)": float(aaod),
                "AEORD (Average Equalized Odds Ratio Difference)": float(aeord),
            }
            pairwise[f"{group_str}_vs_{reference_group}"] = values

            for metric_name, metric_value in values.items():
                absolute_tracker.setdefault(metric_name, [])
                if not np.isnan(metric_value):
                    absolute_tracker[metric_name].append(abs(metric_value))

        summary = {
            "max_disparity": {
                metric_name: float(np.max(values)) if values else np.nan
                for metric_name, values in absolute_tracker.items()
            },
        }
        flattened = {
            "max_eod": summary["max_disparity"].get("EOD (Equal Opportunity Difference)", np.nan),
            "max_error_rate_diff": summary["max_disparity"].get("Error Rate Difference", np.nan),
            "max_error_asymmetry_diff": summary["max_disparity"].get("Error Asymmetry Difference", np.nan),
            "max_aaod": summary["max_disparity"].get("AAOD (Average Absolute Odds Difference)", np.nan),
            "max_aeord": summary["max_disparity"].get("AEORD (Average Equalized Odds Ratio Difference)", np.nan),
        }
        return pairwise, flattened

    def _compute_conditional_ks(self, df, reference_group):
        ks_positive = []
        ks_negative = []

        for group in np.unique(df[self.protected_col]):
            group_str = str(group)
            if group_str == reference_group:
                continue

            s_ref_pos = df.loc[
                (df[self.protected_col] == reference_group) & (df["y_true"] == 1) & (df["y_prob"] >= 0.5),
                "y_prob",
            ].to_numpy()
            s_group_pos = df.loc[
                (df[self.protected_col] == group) & (df["y_true"] == 1) & (df["y_prob"] >= 0.5),
                "y_prob",
            ].to_numpy()

            s_ref_neg = df.loc[
                (df[self.protected_col] == reference_group) & (df["y_true"] == 0) & (df["y_prob"] < 0.5),
                "y_prob",
            ].to_numpy()
            s_group_neg = df.loc[
                (df[self.protected_col] == group) & (df["y_true"] == 0) & (df["y_prob"] < 0.5),
                "y_prob",
            ].to_numpy()

            if len(s_ref_pos) > 0 and len(s_group_pos) > 0:
                ks_pos, _ = ks_2samp(s_ref_pos, s_group_pos)
                ks_positive.append(ks_pos)
            if len(s_ref_neg) > 0 and len(s_group_neg) > 0:
                ks_neg, _ = ks_2samp(s_ref_neg, s_group_neg)
                ks_negative.append(ks_neg)

        return {
            "max_ks_positive": float(np.max(ks_positive)) if ks_positive else np.nan,
            "max_ks_negative": float(np.max(ks_negative)) if ks_negative else np.nan,
        }

    def _compute_threshold_metrics(self, df, thresholds=np.linspace(0.1, 0.9, 17)):
        working = df.copy()
        sweep_rows = []

        for threshold in thresholds:
            working["y_pred"] = (working["y_prob"] >= threshold).astype(int)
            audit_table = self._audit_table(working)
            gaps, _ = self._compute_disparity_metrics(audit_table)
            sweep_rows.append(
                {
                    "threshold": float(threshold),
                    "TPR_gap": float(gaps["tpr_gap"]),
                    "FPR_gap": float(gaps["fpr_gap"]),
                    "Accuracy_gap": float(gaps["accuracy_gap"]),
                }
            )

        sweep_df = pd.DataFrame(sweep_rows)
        threshold_range = thresholds[-1] - thresholds[0]
        avg_tpr_gap = float(TRAPEZOID(sweep_df["TPR_gap"], sweep_df["threshold"]) / threshold_range)
        avg_fpr_gap = float(TRAPEZOID(sweep_df["FPR_gap"], sweep_df["threshold"]) / threshold_range)
        tpr_slopes = np.abs(np.diff(sweep_df["TPR_gap"]) / np.diff(sweep_df["threshold"]))
        fpr_slopes = np.abs(np.diff(sweep_df["FPR_gap"]) / np.diff(sweep_df["threshold"]))

        return {
            "avg_tpr_gap": avg_tpr_gap,
            "avg_fpr_gap": avg_fpr_gap,
            "fsi_tpr": float(np.max(tpr_slopes)) if len(tpr_slopes) > 0 else np.nan,
            "fsi_fpr": float(np.max(fpr_slopes)) if len(fpr_slopes) > 0 else np.nan,
        }

    def _compute_fairness_score(self, metric_bundle):
        normalized_components = []

        for metric_id, normalizer in COMPARISON_FAIRNESS_SCORE_NORMALIZERS.items():
            value = metric_bundle.get(metric_id, np.nan)
            if np.isnan(value):
                continue
            normalized_components.append(float(np.clip(value / normalizer, 0.0, 1.0)))

        if not normalized_components:
            return np.nan

        return float(np.clip(np.mean(normalized_components), 0.0, 1.0))

    def _evaluate_model(self, df):
        audit_table = self._audit_table(df)
        reference_group = self._identify_reference_group(audit_table)
        overall = self._compute_overall_metrics(df)
        gaps, norms = self._compute_disparity_metrics(audit_table)
        pairwise, fairness_summary = self._compute_fairness_metrics(audit_table, reference_group)
        ks_stats = self._compute_conditional_ks(df, reference_group)
        threshold_metrics = self._compute_threshold_metrics(df)
        metric_bundle = {
            **overall,
            **gaps,
            **norms,
            **fairness_summary,
            **ks_stats,
            **threshold_metrics,
        }
        metric_bundle["fairness_score"] = self._compute_fairness_score(metric_bundle)
        return {
            "metric_bundle": metric_bundle,
            "audit_table": audit_table,
            "reference_group": reference_group,
            "pairwise": pairwise,
        }

    def _format_value(self, value):
        if value is None or np.isnan(value):
            return "N/A"
        return f"{value:.4f}"

    def _format_percent_change(self, metric_id, baseline_val, debiased_val, direction):
        if np.isnan(baseline_val) or np.isnan(debiased_val):
            return "N/A"

        if direction == "closer_to_one":
            baseline_dist = abs(baseline_val - 1.0)
            debiased_dist = abs(debiased_val - 1.0)
            if baseline_dist == 0:
                return "N/A"
            return f"{((debiased_dist - baseline_dist) / baseline_dist * 100):.2f}%"

        if baseline_val == 0:
            return "N/A"
        return f"{((debiased_val - baseline_val) / baseline_val * 100):.2f}%"

    def _determine_change(self, metric_id, baseline_val, debiased_val):
        if np.isnan(baseline_val) or np.isnan(debiased_val):
            return "N/A"

        _, _, direction, _ = COMPARISON_METRIC_DEFINITIONS[metric_id]
        threshold = 0.001

        if direction == "closer_to_one":
            baseline_distance = abs(baseline_val - 1.0)
            debiased_distance = abs(debiased_val - 1.0)
            if abs(debiased_distance - baseline_distance) < threshold:
                return "⚪ No Change"
            return "✅ Improved" if debiased_distance < baseline_distance else "❌ Degraded"

        diff = debiased_val - baseline_val
        if abs(diff) < threshold:
            return "⚪ No Change"

        if direction == "lower":
            return "✅ Improved" if diff < 0 else "❌ Degraded"
        if direction == "higher":
            return "✅ Improved" if diff > 0 else "❌ Degraded"
        return "⚪ No Change"

    def _build_metric_rows(self, baseline_metrics, debiased_metrics):
        rows = []
        for metric_id, (display_name, category, direction, definition) in COMPARISON_METRIC_DEFINITIONS.items():
            baseline_val = baseline_metrics.get(metric_id, np.nan)
            debiased_val = debiased_metrics.get(metric_id, np.nan)
            change = self._determine_change(metric_id, baseline_val, debiased_val)
            rows.append(
                {
                    "row_type": self.COMPARE_ROW_TYPE,
                    "metric_id": metric_id,
                    "category": category,
                    "metric": display_name,
                    "baseline_value": None if np.isnan(baseline_val) else float(baseline_val),
                    "debiased_value": None if np.isnan(debiased_val) else float(debiased_val),
                    "baseline": self._format_value(baseline_val),
                    "debiased": self._format_value(debiased_val),
                    "change": change,
                    "absolute_difference_value": None if (np.isnan(baseline_val) or np.isnan(debiased_val)) else float(abs(debiased_val - baseline_val)),
                    "absolute_difference": self._format_value(abs(debiased_val - baseline_val)) if not (np.isnan(baseline_val) or np.isnan(debiased_val)) else "N/A",
                    "percent_change": self._format_percent_change(metric_id, baseline_val, debiased_val, direction),
                    "definition": definition,
                    "direction": direction,
                }
            )
        return rows

    def _count_changes(self, rows):
        counts = {"improved": 0, "degraded": 0, "no_change": 0}
        for row in rows:
            if row["change"] == "✅ Improved":
                counts["improved"] += 1
            elif row["change"] == "❌ Degraded":
                counts["degraded"] += 1
            elif row["change"] == "⚪ No Change":
                counts["no_change"] += 1
        return counts

    def _build_metric_lookup(self, rows):
        return {row["metric_id"]: row for row in rows}

    def _select_biggest_metric_change(self, rows, desired_change):
        excluded = {"fairness_score", "fsi_tpr", "fsi_fpr", "max_aeord"}
        candidates = [row for row in rows if row["change"] == desired_change and row["metric_id"] not in excluded]
        if not candidates:
            candidates = [row for row in rows if row["change"] == desired_change]
        if not candidates:
            return None
        return max(candidates, key=lambda row: row["absolute_difference_value"] or -1.0)

    def _build_snapshot(self, label, metric_bundle):
        snapshot = {"label": label}
        for metric_id in self.SNAPSHOT_METRIC_IDS:
            display_name = COMPARISON_METRIC_DEFINITIONS[metric_id][0]
            value = metric_bundle.get(metric_id, np.nan)
            snapshot[metric_id] = {
                "label": display_name,
                "value": None if np.isnan(value) else float(value),
                "display": self._format_value(value),
            }
        return snapshot

    def _describe_remaining_bias(self, debiased_metrics):
        ranked = []
        for metric_id in self.NARRATIVE_CONCENTRATION_IDS:
            value = debiased_metrics.get(metric_id, np.nan)
            normalizer = COMPARISON_FAIRNESS_SCORE_NORMALIZERS.get(metric_id, 1.0)
            if np.isnan(value):
                continue
            ranked.append(
                (
                    float(np.clip(value / normalizer, 0.0, 10.0)),
                    COMPARISON_METRIC_DEFINITIONS[metric_id][0],
                    float(value),
                )
            )

        ranked.sort(key=lambda item: item[0], reverse=True)
        if not ranked:
            return "No bounded fairness disparities were available for comparison."

        top_items = ranked[:3]
        return ", ".join([f"{name} ({value:.4f})" for _, name, value in top_items])

    def _determine_utility_verdict(self, row_lookup):
        utility_ids = ["overall_accuracy", "overall_auc", "overall_brier"]
        improved = 0
        degraded = 0
        for metric_id in utility_ids:
            change = row_lookup[metric_id]["change"]
            if change == "✅ Improved":
                improved += 1
            elif change == "❌ Degraded":
                degraded += 1

        if improved >= 2 and degraded == 0:
            return "Improved"
        if improved == 0 and degraded == 0:
            return "Unchanged"
        if degraded >= 2 and improved == 0:
            return "Worsened"
        return "Mixed"

    def _mcnemar_exact_p_value(self, y_true, baseline_pred, debiased_pred):
        baseline_correct = baseline_pred == y_true
        debiased_correct = debiased_pred == y_true

        baseline_only_correct = int(np.sum(baseline_correct & ~debiased_correct))
        debiased_only_correct = int(np.sum(~baseline_correct & debiased_correct))
        discordant = baseline_only_correct + debiased_only_correct

        if discordant == 0:
            return {
                "baseline_only_correct": baseline_only_correct,
                "debiased_only_correct": debiased_only_correct,
                "p_value": 1.0,
            }

        smaller_tail = min(baseline_only_correct, debiased_only_correct)
        tail_prob = sum(comb(discordant, idx) for idx in range(smaller_tail + 1)) / (2 ** discordant)
        return {
            "baseline_only_correct": baseline_only_correct,
            "debiased_only_correct": debiased_only_correct,
            "p_value": float(min(1.0, 2.0 * tail_prob)),
        }

    def _paired_bootstrap_differences(self, metric_id, y_true, baseline_scores, debiased_scores):
        if len(y_true) == 0:
            return np.array([], dtype=float)

        rng = np.random.default_rng(self.SIGNIFICANCE_BOOTSTRAP_SEED)
        n = len(y_true)
        diffs = []

        for _ in range(self.SIGNIFICANCE_BOOTSTRAP_RESAMPLES):
            sample_idx = rng.integers(0, n, size=n)
            y_sample = y_true[sample_idx]

            if metric_id == "overall_auc":
                if len(np.unique(y_sample)) < 2:
                    continue
                baseline_value = roc_auc_score(y_sample, baseline_scores[sample_idx])
                debiased_value = roc_auc_score(y_sample, debiased_scores[sample_idx])
            elif metric_id == "overall_brier":
                baseline_value = brier_score_loss(y_sample, baseline_scores[sample_idx])
                debiased_value = brier_score_loss(y_sample, debiased_scores[sample_idx])
            else:
                raise KeyError(f"Unsupported bootstrap metric: {metric_id}")

            diffs.append(float(debiased_value - baseline_value))

        return np.asarray(diffs, dtype=float)

    def _bootstrap_p_value(self, diffs):
        if diffs.size == 0:
            return None

        lower_tail = (np.sum(diffs <= 0.0) + 1.0) / (diffs.size + 1.0)
        upper_tail = (np.sum(diffs >= 0.0) + 1.0) / (diffs.size + 1.0)
        return float(min(1.0, 2.0 * min(lower_tail, upper_tail)))

    def _performance_metric_direction(self, metric_id, baseline_value, debiased_value):
        if baseline_value is None or debiased_value is None or np.isnan(baseline_value) or np.isnan(debiased_value):
            return "unavailable"

        if metric_id in {"overall_accuracy", "overall_auc"}:
            if debiased_value < baseline_value:
                return "worsened"
            if debiased_value > baseline_value:
                return "improved"
            return "unchanged"

        if metric_id == "overall_brier":
            if debiased_value > baseline_value:
                return "worsened"
            if debiased_value < baseline_value:
                return "improved"
            return "unchanged"

        return "unchanged"

    def _performance_metric_status(self, direction, p_value):
        if direction != "worsened" or p_value is None:
            return "Not significant"
        if p_value < 0.05:
            return "Significant"
        if p_value < 0.10:
            return "Marginal"
        return "Not significant"

    def _build_performance_significance(self, row_lookup):
        y_true = self.baseline_df["y_true"].to_numpy(dtype=int)
        baseline_pred = self.baseline_df["y_pred"].to_numpy(dtype=int)
        debiased_pred = self.debiased_df["y_pred"].to_numpy(dtype=int)
        baseline_prob = self.baseline_df["y_prob"].to_numpy(dtype=float)
        debiased_prob = self.debiased_df["y_prob"].to_numpy(dtype=float)

        accuracy_test = self._mcnemar_exact_p_value(y_true, baseline_pred, debiased_pred)
        auc_diffs = self._paired_bootstrap_differences("overall_auc", y_true, baseline_prob, debiased_prob)
        brier_diffs = self._paired_bootstrap_differences("overall_brier", y_true, baseline_prob, debiased_prob)

        p_values = {
            "overall_accuracy": accuracy_test["p_value"],
            "overall_auc": self._bootstrap_p_value(auc_diffs),
            "overall_brier": self._bootstrap_p_value(brier_diffs),
        }

        metrics = []
        for metric_id in ["overall_accuracy", "overall_auc", "overall_brier"]:
            label = COMPARISON_METRIC_DEFINITIONS[metric_id][0]
            baseline_value = row_lookup[metric_id]["baseline_value"]
            debiased_value = row_lookup[metric_id]["debiased_value"]
            delta = None if baseline_value is None or debiased_value is None else float(debiased_value - baseline_value)
            direction = self._performance_metric_direction(metric_id, baseline_value, debiased_value)
            p_value = p_values[metric_id]
            metrics.append(
                {
                    "metric_id": metric_id,
                    "label": label,
                    "baseline_value": baseline_value,
                    "debiased_value": debiased_value,
                    "delta": delta,
                    "p_value": p_value,
                    "direction": direction,
                    "status": self._performance_metric_status(direction, p_value),
                }
            )

        improved_count = sum(1 for metric in metrics if metric["direction"] == "improved")
        worsened_count = sum(1 for metric in metrics if metric["direction"] == "worsened")

        accuracy_drop = max(0.0, (row_lookup["overall_accuracy"]["baseline_value"] or 0.0) - (row_lookup["overall_accuracy"]["debiased_value"] or 0.0))
        auc_drop = max(0.0, (row_lookup["overall_auc"]["baseline_value"] or 0.0) - (row_lookup["overall_auc"]["debiased_value"] or 0.0))
        brier_increase = max(0.0, (row_lookup["overall_brier"]["debiased_value"] or 0.0) - (row_lookup["overall_brier"]["baseline_value"] or 0.0))
        utility_drop_score = float(np.mean([accuracy_drop, auc_drop, brier_increase]))
        max_drop = float(max(accuracy_drop, auc_drop, brier_increase))

        worsened_significant = sum(
            1
            for metric in metrics
            if metric["direction"] == "worsened" and metric["p_value"] is not None and metric["p_value"] < 0.05
        )
        worsened_marginal = any(
            metric["direction"] == "worsened" and metric["p_value"] is not None and metric["p_value"] < 0.10
            for metric in metrics
        )
        severe_effect_size = (max_drop >= 0.05) or (utility_drop_score >= 0.04)
        marginal_effect_size = (max_drop >= 0.02) or (utility_drop_score >= 0.015)
        severe = worsened_significant >= 2 and severe_effect_size

        if improved_count >= 2 and worsened_count == 0:
            category = "Improved"
            headline = "Overall performance increases as well."
        elif severe:
            category = "Severe"
            headline = "Overall performance drop is severe."
        elif worsened_marginal and marginal_effect_size:
            category = "Marginal"
            headline = "Overall performance shows a marginal tradeoff."
        else:
            category = "Insignificant"
            headline = "Overall performance drop is statistically insignificant."

        if category == "Improved":
            improved_labels = [metric["label"] for metric in metrics if metric["direction"] == "improved"]
            details = f"The core utility metrics trend upward overall across {', '.join(improved_labels)}."
        else:
            worsened_labels = [
                metric["label"]
                for metric in metrics
                if metric["direction"] == "worsened" and metric["status"] in {"Significant", "Marginal"}
            ]
            if worsened_labels:
                detail_prefix = ", ".join(worsened_labels)
                details = f"Based on paired tests for Accuracy, AUROC, and Brier with effect-size gating. Worsening is supported for {detail_prefix}."
            else:
                details = "Based on paired tests for Accuracy, AUROC, and Brier with effect-size gating. None of the core overall performance drops is statistically convincing."

        return {
            "category": category,
            "headline": headline,
            "details": details,
            "metrics": metrics,
            "utility_drop_score": utility_drop_score,
            "max_drop": max_drop,
            "override_fairness": False,
            "accuracy_drop": accuracy_drop,
            "auc_drop": auc_drop,
            "brier_increase": brier_increase,
            "mcnemar": accuracy_test,
        }

    def _build_summary(self, general_rows, fairness_rows, baseline_eval, debiased_eval):
        row_lookup = self._build_metric_lookup(general_rows + fairness_rows)
        baseline_fairness = row_lookup["fairness_score"]["baseline_value"]
        debiased_fairness = row_lookup["fairness_score"]["debiased_value"]
        fairness_delta = None if baseline_fairness is None or debiased_fairness is None else float(debiased_fairness - baseline_fairness)
        baseline_l2 = row_lookup["overall_disparity_l2"]["baseline_value"]
        debiased_l2 = row_lookup["overall_disparity_l2"]["debiased_value"]
        l2_delta = None if baseline_l2 is None or debiased_l2 is None else float(debiased_l2 - baseline_l2)

        if l2_delta is None or abs(l2_delta) < self.FAIRNESS_TIE_THRESHOLD:
            l2_change = "⚪ No Change"
        elif l2_delta < 0:
            l2_change = "✅ Improved"
        else:
            l2_change = "❌ Degraded"

        performance_significance = self._build_performance_significance(row_lookup)
        utility_verdict = self._determine_utility_verdict(row_lookup)
        general_counts = self._count_changes(general_rows)
        fairness_counts = self._count_changes(fairness_rows)
        biggest_improvement = self._select_biggest_metric_change(fairness_rows, "✅ Improved")
        biggest_regression = self._select_biggest_metric_change(fairness_rows, "❌ Degraded")

        improvement_text = (
            f"{biggest_improvement['metric']} improved by {biggest_improvement['absolute_difference']}"
            if biggest_improvement else "No fairness metrics improved."
        )
        regression_text = (
            f"{biggest_regression['metric']} worsened by {biggest_regression['absolute_difference']}"
            if biggest_regression else "No fairness regressions were detected."
        )

        fairness_score_trend = "tied"
        if fairness_delta is not None and abs(fairness_delta) >= self.FAIRNESS_TIE_THRESHOLD:
            fairness_score_trend = "improved" if fairness_delta < 0 else "worsened"

        l2_trend = "tied"
        if l2_delta is not None and abs(l2_delta) >= self.FAIRNESS_TIE_THRESHOLD:
            l2_trend = "improved" if l2_delta < 0 else "worsened"

        total_changed = fairness_counts["improved"] + fairness_counts["degraded"]
        fairness_consensus_block = (
            total_changed >= 3
            and total_changed > 0
            and (fairness_counts["degraded"] / total_changed) >= 0.70
        )

        if fairness_score_trend == "worsened" or l2_trend == "worsened":
            fairness_status = "Worsened"
        elif fairness_score_trend == "improved" and l2_trend == "improved" and not fairness_consensus_block:
            fairness_status = "Improved"
        elif fairness_score_trend == "tied" and l2_trend == "tied":
            fairness_status = "Tied"
        else:
            fairness_status = "Mixed"

        if fairness_status == "Improved":
            fairness_winner = "Debiased"
        elif fairness_status == "Worsened":
            fairness_winner = "Baseline"
        else:
            fairness_winner = "Tie"

        fairness_gain_raw = max(0.0, (baseline_fairness or 0.0) - (debiased_fairness or 0.0))
        if baseline_l2 is None or debiased_l2 is None or np.isnan(baseline_l2) or np.isnan(debiased_l2):
            l2_gain_norm = 0.0
        else:
            l2_gain_norm = max(0.0, baseline_l2 - debiased_l2) / COMPARISON_CORE_GAP_NORMALIZER_L2
        fairness_gain_score = float(np.mean([fairness_gain_raw, l2_gain_norm]))

        performance_drop_score = performance_significance["utility_drop_score"]
        override_fairness = (
            performance_significance["category"] == "Severe"
            and performance_drop_score >= max(0.03, 2.0 * fairness_gain_score)
        )
        performance_significance["override_fairness"] = bool(override_fairness)
        performance_significance["fairness_gain_score"] = fairness_gain_score
        performance_significance["performance_drop_score"] = performance_drop_score

        if fairness_status == "Worsened":
            fairness_verdict = "Worsened overall"
            verdict_context = "Fairness worsened, so the overall verdict stays negative regardless of overall performance gains."
        elif fairness_status == "Improved":
            if performance_significance["category"] == "Severe" and performance_significance["override_fairness"]:
                fairness_verdict = "Worsened overall"
                verdict_context = "Fairness improved, but the overall performance drop is extreme enough to outweigh that gain."
            elif performance_significance["category"] == "Marginal":
                fairness_verdict = "Fairer overall with a marginal performance tradeoff"
                verdict_context = "Fairness improved, and the measured performance harm looks real but not severe."
            else:
                fairness_verdict = "Fairer overall"
                verdict_context = "Fairness improved, and no severe overall performance drop was detected."
        elif fairness_status == "Mixed":
            if performance_significance["category"] == "Severe" and utility_verdict == "Worsened":
                fairness_verdict = "Worsened overall"
                verdict_context = "Fairness signals are mixed, and the overall performance drop is severe."
            elif utility_verdict == "Improved":
                fairness_verdict = "Mixed fairness signals, overall performance improved"
                verdict_context = "Fairness signals are mixed, but overall performance improved."
            elif utility_verdict == "Worsened":
                fairness_verdict = "Mixed fairness signals, overall performance worsened"
                verdict_context = "Fairness signals are mixed, and overall performance declined."
            else:
                fairness_verdict = "Mixed fairness signals"
                verdict_context = "Fairness signals are mixed and overall performance changes are not decisive."
        else:
            if performance_significance["category"] == "Severe" and utility_verdict == "Worsened":
                fairness_verdict = "Fairness unchanged, but overall performance worsened"
                verdict_context = "Fairness is effectively tied, so the severe overall performance decline decides the outcome."
            elif utility_verdict == "Improved":
                fairness_verdict = "Fairness unchanged, overall performance improved"
                verdict_context = "Fairness is tied and the overall performance direction is favorable."
            else:
                fairness_verdict = "Effectively unchanged"
                verdict_context = "Neither fairness nor overall performance moved enough to change the overall judgment."

        if l2_change == "✅ Improved":
            l2_verdict = f"{CORE_DISPARITIES_DISPLAY_NAME} also improved."
        elif l2_change == "❌ Degraded":
            l2_verdict = f"{CORE_DISPARITIES_DISPLAY_NAME} worsened despite the score trend."
        else:
            l2_verdict = f"{CORE_DISPARITIES_DISPLAY_NAME} is effectively unchanged."

        concentrated_bias = self._describe_remaining_bias(debiased_eval["metric_bundle"])
        narrative = (
            f"{fairness_verdict}. Fairness Score moves from {self._format_value(baseline_fairness)} to "
            f"{self._format_value(debiased_fairness)}. {CORE_DISPARITIES_DISPLAY_NAME} moves from "
            f"{self._format_value(baseline_l2)} to {self._format_value(debiased_l2)}. {l2_verdict} "
            f"Biggest fairness improvement: {improvement_text} "
            f"Biggest fairness regression: {regression_text} Remaining disparities in the debiased model are "
            f"most concentrated in {concentrated_bias}. {performance_significance['headline']} "
            f"{performance_significance['details']} Severity also accounts for effect size (≥5% max drop or ≥4% average). "
            f"Final verdict: {fairness_verdict}. {verdict_context}"
        )

        return {
            "baseline_fairness_score": baseline_fairness,
            "debiased_fairness_score": debiased_fairness,
            "fairness_score_delta": fairness_delta,
            "baseline_overall_disparity_l2": baseline_l2,
            "debiased_overall_disparity_l2": debiased_l2,
            "overall_disparity_l2_delta": l2_delta,
            "overall_disparity_l2_change": l2_change,
            "fairness_winner": fairness_winner,
            "fairness_status": fairness_status,
            "fairness_consensus_block": fairness_consensus_block,
            "fairness_verdict": fairness_verdict,
            "verdict_context": verdict_context,
            "utility_verdict": utility_verdict,
            "performance_significance": performance_significance,
            "general_counts": general_counts,
            "fairness_counts": fairness_counts,
            "biggest_fairness_improvement": biggest_improvement,
            "biggest_fairness_regression": biggest_regression,
            "narrative": narrative,
        }

    def _metric_glossary(self):
        glossary = {GENERAL_CATEGORY: {}, FAIRNESS_CATEGORY: {}, COMPARISON_SUMMARY_CATEGORY: {}}
        for metric_id, (display_name, category, direction, definition) in COMPARISON_METRIC_DEFINITIONS.items():
            if direction == "higher":
                ideal = "Higher is better"
            elif direction == "lower":
                ideal = "Lower is better"
            else:
                ideal = "Closer to 1 is better"

            glossary[category][display_name] = {
                "layman": definition,
                "ideal": ideal,
                "formula": metric_id,
            }

        glossary[COMPARISON_SUMMARY_CATEGORY]["Performance Significance"] = {
            "formula": "Exact McNemar test for Accuracy, paired bootstrap for AUROC and Brier",
            "layman": "Shows whether the overall performance drop is statistically reliable on the three core utility metrics only: Accuracy, AUROC, and Brier, with effect-size gating.",
            "ideal": "Insignificant or Marginal rather than Severe, unless fairness gains clearly justify the tradeoff",
            "fairness_meaning": "Insignificant means the drop is not convincingly supported. Marginal means at least one core metric shows a weaker but real warning and meets a small practical threshold. Severe is reserved for broad, statistically reliable harm across the core utility metrics with a meaningful effect size. If those core metrics improve overall, the card switches to a simple improvement message instead.",
            "example": "A Severe label means multiple core utility metrics worsened with strong paired evidence and at least a ~5% max drop (or ~4% average). Fairness gains are overridden only when the performance drop is at least 2x the fairness gain and at least 3%."
        }
        glossary[COMPARISON_SUMMARY_CATEGORY]["Verdict"] = {
            "formula": "Fairness-first decision rule",
            "layman": "The final comparison judgment always prioritizes fairness first. If fairness worsens, the overall verdict stays negative even if overall performance improves.",
            "ideal": "Fairness improves without triggering a severe overall performance override",
            "fairness_meaning": "Performance only overrides a fairness gain when the drop is both statistically reliable and extreme relative to the fairness improvement.",
            "example": "If fairness improves and performance significance is only Marginal, the verdict remains positive with an explicit tradeoff note."
        }
        return glossary

    def _fig_to_base64(self, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        buf.close()
        return img_base64

    def _create_grouped_bar_chart(self, metric_ids, baseline_metrics, debiased_metrics, title):
        labels = [COMPARISON_METRIC_DEFINITIONS[metric_id][0] for metric_id in metric_ids]
        baseline_values = [baseline_metrics.get(metric_id, np.nan) for metric_id in metric_ids]
        debiased_values = [debiased_metrics.get(metric_id, np.nan) for metric_id in metric_ids]

        x = np.arange(len(labels))
        width = 0.36
        fig, ax = plt.subplots(figsize=(12, 5.8))
        ax.bar(x - width / 2, baseline_values, width, label="Baseline", color="#1d4ed8", alpha=0.88)
        ax.bar(x + width / 2, debiased_values, width, label="Debiased", color="#14b8a6", alpha=0.88)
        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right")
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(loc="best")
        plt.tight_layout()
        chart = self._fig_to_base64(fig)
        plt.close(fig)
        return chart

    def generate_report(self):
        baseline_eval = self._evaluate_model(self.baseline_df)
        debiased_eval = self._evaluate_model(self.debiased_df)

        baseline_metrics = baseline_eval["metric_bundle"]
        debiased_metrics = debiased_eval["metric_bundle"]
        all_rows = self._build_metric_rows(baseline_metrics, debiased_metrics)
        all_rows = sorted(
            all_rows,
            key=lambda row: (
                0 if row["category"] == GENERAL_CATEGORY else 1,
                COMPARISON_METRIC_ORDER[row["metric_id"]],
            ),
        )

        general_rows = [row for row in all_rows if row["category"] == GENERAL_CATEGORY]
        fairness_rows = [row for row in all_rows if row["category"] == FAIRNESS_CATEGORY]
        row_lookup = self._build_metric_lookup(all_rows)
        summary = self._build_summary(general_rows, fairness_rows, baseline_eval, debiased_eval)

        visualizations = {
            "general_chart": self._create_grouped_bar_chart(
                self.GENERAL_CHART_METRIC_IDS,
                baseline_metrics,
                debiased_metrics,
                "Baseline vs Debiased General Metrics",
            ),
            "fairness_chart": self._create_grouped_bar_chart(
                self.FAIRNESS_CHART_METRIC_IDS,
                baseline_metrics,
                debiased_metrics,
                "Baseline vs Debiased Fairness Metrics",
            ),
        }

        fairness_top_cards = {
            "fairness_score": row_lookup["fairness_score"],
            "overall_disparity": row_lookup["overall_disparity_l2"],
            "worst_case_disparity": row_lookup["worst_case_disparity_linf"],
            "biggest_improvement": summary["biggest_fairness_improvement"],
            "biggest_regression": summary["biggest_fairness_regression"],
        }

        return {
            "success": True,
            "summary": summary,
            "general_metrics": {
                "rows": general_rows,
            },
            "fairness_metrics": {
                "top_cards": fairness_top_cards,
                "core_rows": [row for row in fairness_rows if row["metric_id"] in COMPARISON_FAIRNESS_CORE_IDS],
                "pairwise_rows": [row for row in fairness_rows if row["metric_id"] in COMPARISON_FAIRNESS_PAIRWISE_IDS],
                "threshold_rows": [row for row in fairness_rows if row["metric_id"] in COMPARISON_FAIRNESS_THRESHOLD_IDS],
            },
            "model_snapshots": {
                "baseline": self._build_snapshot("Baseline", baseline_metrics),
                "debiased": self._build_snapshot("Debiased", debiased_metrics),
            },
            "visualizations": visualizations,
            "metric_glossary": self._metric_glossary(),
            "all_metric_rows": all_rows,
            "reference_groups": {
                "baseline": baseline_eval["reference_group"],
                "debiased": debiased_eval["reference_group"],
            },
        }


def _validate_required_columns(df, required_cols, file_label):
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"{file_label} is missing required column: {col}")


def _resolve_protected_column(df, protected_col, required_cols):
    """Use the requested protected column, or infer it when exactly one candidate exists."""

    protected_col = (protected_col or "race").strip() or "race"
    if protected_col in df.columns:
        return protected_col

    candidate_cols = [col for col in df.columns if col not in required_cols]
    if len(candidate_cols) == 1:
        return candidate_cols[0]

    raise KeyError(
        f"Protected attribute column '{protected_col}' not found. "
        f"Available columns: {list(df.columns)}. "
        f"Candidate protected attributes: {candidate_cols}"
    )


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
        _validate_required_columns(df, REQUIRED_AUDIT_COLUMNS, "Audit CSV")
        protected_col = _resolve_protected_column(df, protected_col, REQUIRED_AUDIT_COLUMNS)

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
    except (ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        import traceback
        app.logger.exception("Audit request failed")
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


@app.route('/compare', methods=['POST'])
def compare():
    try:
        if 'baseline_file' not in request.files:
            return jsonify({"error": "Missing required file: baseline_file"}), 400
        if 'debiased_file' not in request.files and 'comparison_file' not in request.files:
            return jsonify({"error": "Missing required file: debiased_file"}), 400

        baseline_file = request.files['baseline_file']
        debiased_file = request.files.get('debiased_file') or request.files.get('comparison_file')
        protected_col = request.form.get('protected_attribute', 'race').strip() or 'race'

        baseline_df = pd.read_csv(baseline_file)
        debiased_df = pd.read_csv(debiased_file)
        _validate_required_columns(baseline_df, REQUIRED_AUDIT_COLUMNS, "Baseline CSV")
        _validate_required_columns(debiased_df, REQUIRED_AUDIT_COLUMNS, "Debiased CSV")

        comparator = DashboardDebiasedComparison(
            baseline_df=baseline_df,
            debiased_df=debiased_df,
            protected_col=protected_col,
        )
        validation = comparator.validate_alignment()
        report = comparator.generate_report()

        return jsonify({
            **report,
            "dataset_info": {
                "total_samples": len(baseline_df),
                "groups": [str(group) for group in comparator.baseline_df[comparator.protected_col].unique()],
                "protected_attribute": comparator.protected_col,
            },
            "validation": validation,
        })
    except (ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500


if __name__ == '__main__':
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug, port=int(os.environ.get("FAIRNESS_AUDIT_PORT", "5000")))
