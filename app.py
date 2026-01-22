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
    Enhanced fairness auditor with contextualized metric analysis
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

        return {
            "n": len(y_t),
            "prevalence": np.mean(y_t),
            "positive_rate": np.mean(y_p),
            "accuracy": (tp + tn) / len(y_t),
            "precision": tp / (tp + fp) if (tp + fp) else np.nan,
            "recall_tpr": tp / (tp + fn) if (tp + fn) else np.nan,
            "fpr": fp / (fp + tn) if (fp + tn) else np.nan,
            "fnr": fn / (fn + tp) if (fn + tp) else np.nan,
            "error_rate": (fp + fn) / len(y_t),
            "auc": roc_auc_score(y_t, y_s) if len(np.unique(y_t)) > 1 else np.nan,
            "brier": brier_score_loss(y_t, y_s),
            "mean_score": np.mean(y_s),
            "error_asymmetry": (fn - fp) / len(y_t),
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

    def disparity_metrics(self):
        df = self.audit_table()
        gaps = {
            "Demographic Parity Gap": df["positive_rate"].max() - df["positive_rate"].min(),
            "TPR Gap": df["recall_tpr"].max() - df["recall_tpr"].min(),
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

    def pareto_front(self, objectives):
        df = self.audit_table()
        obj_df = pd.DataFrame(index=df.index)
        for metric, direction in objectives.items():
            obj_df[metric] = df[metric] if direction == "max" else -df[metric]
        obj_df = obj_df.fillna(-np.inf)
        dominated = set()
        for i in obj_df.index:
            for j in obj_df.index:
                if i != j:
                    if (obj_df.loc[j] >= obj_df.loc[i]).all() and (obj_df.loc[j] > obj_df.loc[i]).any():
                        dominated.add(i)
        return {
            "pareto_optimal": [str(g) for g in obj_df.index if g not in dominated],
            "dominated": [str(g) for g in sorted(dominated)],
        }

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
                        'p_value': float(p_val)
                    })
        return {
            "max_ks_distance": float(np.max(ks_stats)) if ks_stats else np.nan,
            "mean_ks_distance": float(np.mean(ks_stats)) if ks_stats else np.nan,
            "pairwise_comparisons": group_pairs
        }

    def threshold_volatility(self, thresholds=np.linspace(0.1, 0.9, 9)):
        rows = []
        original_pred = self.y_pred.copy()
        for t in thresholds:
            self.y_pred = (self.y_prob >= t).astype(int)
            gaps, _ = self.disparity_metrics()
            rows.append({
                "threshold": float(t),
                "TPR Gap": float(gaps["TPR Gap"]),
                "FPR Gap": float(gaps["FPR Gap"]),
                "DP Gap": float(gaps["Demographic Parity Gap"]),
                "Accuracy Gap": float(gaps["Accuracy Gap"])
            })
        self.y_pred = original_pred
        return pd.DataFrame(rows)

    def worst_off_groups(self):
        df = self.audit_table()
        return {
            "highest_error_rate": str(df["error_rate"].idxmax()),
            "highest_fn_rate": str(df["fnr"].idxmax()),
            "worst_calibration": str(df["brier"].idxmax()),
        }

    def analyze_error_patterns(self):
        """Analyze the specific error patterns for each group"""
        df = self.audit_table()
        analyses = {}

        for group in df.index:
            row = df.loc[group]
            analysis = {
                "group": str(group),
                "total_errors": row['fp'] + row['fn'],
                "false_negatives": int(row['fn']),
                "false_positives": int(row['fp']),
                "fn_rate": float(row['fnr']),
                "fp_rate": float(row['fpr']),
                "error_bias": "FN-biased" if row['fn'] > row['fp'] else "FP-biased" if row['fp'] > row[
                    'fn'] else "balanced"
            }

            # Clinical interpretation
            if row['fnr'] > 0.15:
                analysis[
                    'fn_concern'] = f"High false negative rate ({row['fnr']:.1%}) means the model is missing {row['fnr']:.1%} of actual positive cases in this group"
            if row['fpr'] > 0.15:
                analysis[
                    'fp_concern'] = f"High false positive rate ({row['fpr']:.1%}) means {row['fpr']:.1%} of negative cases are incorrectly flagged as positive"

            analyses[str(group)] = analysis

        return analyses

    def analyze_calibration(self):
        """Detailed calibration analysis"""
        df = self.audit_table()
        cal_analysis = {}

        brier_min = df['brier'].min()
        brier_max = df['brier'].max()
        brier_gap = brier_max - brier_min

        for group in df.index:
            brier = df.loc[group, 'brier']
            mean_score = df.loc[group, 'mean_score']
            prevalence = df.loc[group, 'prevalence']

            cal_analysis[str(group)] = {
                "brier_score": float(brier),
                "mean_predicted_prob": float(mean_score),
                "actual_prevalence": float(prevalence),
                "calibration_difference": float(mean_score - prevalence),
                "interpretation": self._interpret_calibration(mean_score, prevalence, brier)
            }

        cal_analysis['overall'] = {
            "brier_range": f"{brier_min:.4f} to {brier_max:.4f}",
            "calibration_gap": float(brier_gap),
            "interpretation": f"Groups differ by {brier_gap:.4f} in calibration quality" +
                              (
                                  " - significant calibration disparity" if brier_gap > 0.05 else " - relatively consistent calibration")
        }

        return cal_analysis

    def _interpret_calibration(self, mean_score, prevalence, brier):
        diff = mean_score - prevalence
        if abs(diff) < 0.05:
            return f"Well calibrated: predicted probability ({mean_score:.3f}) matches actual rate ({prevalence:.3f})"
        elif diff > 0:
            return f"Over-predicting: model outputs {mean_score:.3f} but actual rate is {prevalence:.3f} ({abs(diff):.3f} too high)"
        else:
            return f"Under-predicting: model outputs {mean_score:.3f} but actual rate is {prevalence:.3f} ({abs(diff):.3f} too low)"

    def analyze_threshold_sensitivity(self):
        """Analyze what the threshold volatility means"""
        volatility = self.threshold_volatility()

        tpr_std = volatility["TPR Gap"].std()
        fpr_std = volatility["FPR Gap"].std()
        dp_std = volatility["DP Gap"].std()

        # Find threshold with minimum disparity
        min_tpr_idx = volatility["TPR Gap"].idxmin()
        min_fpr_idx = volatility["FPR Gap"].idxmin()

        analysis = {
            "tpr_volatility": float(tpr_std),
            "fpr_volatility": float(fpr_std),
            "dp_volatility": float(dp_std),
            "most_stable_metric": "TPR" if tpr_std < fpr_std else "FPR",
            "optimal_threshold_tpr": float(volatility.loc[min_tpr_idx, "threshold"]),
            "optimal_threshold_fpr": float(volatility.loc[min_fpr_idx, "threshold"]),
            "interpretation": self._interpret_threshold_volatility(tpr_std, fpr_std, volatility)
        }

        return analysis

    def _interpret_threshold_volatility(self, tpr_std, fpr_std, vol_df):
        insights = []

        if tpr_std > 0.05:
            insights.append(
                f"TPR disparity varies substantially (std={tpr_std:.3f}) across thresholds. Current threshold choice significantly impacts fairness.")
        else:
            insights.append(f"TPR disparity is relatively stable (std={tpr_std:.3f}) across thresholds.")

        if fpr_std > 0.05:
            insights.append(
                f"FPR disparity is threshold-sensitive (std={fpr_std:.3f}). Different thresholds could reduce false positive rate gaps.")

        # Check if there's a threshold that improves fairness
        current_tpr_gap = vol_df.loc[vol_df['threshold'] == 0.5, 'TPR Gap'].values
        min_tpr_gap = vol_df['TPR Gap'].min()
        if len(current_tpr_gap) > 0 and min_tpr_gap < current_tpr_gap[0] * 0.8:
            best_thresh = vol_df.loc[vol_df['TPR Gap'].idxmin(), 'threshold']
            insights.append(
                f"Using threshold {best_thresh:.2f} could reduce TPR disparity by {((current_tpr_gap[0] - min_tpr_gap) / current_tpr_gap[0] * 100):.1f}%")

        return " ".join(insights)

    def generate_visualizations(self, reference_group):
        """Generate visualization with clear reference group marking"""
        visualizations = {}

        df = self.audit_table()
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        metrics = ['accuracy', 'recall_tpr', 'fpr', 'fnr']
        titles = ['Accuracy by Group', 'True Positive Rate (Recall)',
                  'False Positive Rate', 'False Negative Rate']
        ideal_values = [1.0, 1.0, 0.0, 0.0]  # Ideal values for each metric

        for idx, (metric, title, ideal) in enumerate(zip(metrics, titles, ideal_values)):
            ax = axes[idx // 2, idx % 2]

            # Color code: reference group in gold, others in blue/red based on comparison
            colors = []
            for group in df.index:
                if str(group) == reference_group:
                    colors.append('#FFD700')  # Gold for reference
                elif df.loc[group, metric] < df.loc[reference_group, metric] and metric in ['fpr', 'fnr']:
                    colors.append('#2ecc71')  # Green - better (lower is better)
                elif df.loc[group, metric] > df.loc[reference_group, metric] and metric in ['accuracy', 'recall_tpr']:
                    colors.append('#2ecc71')  # Green - better (higher is better)
                else:
                    colors.append('#e74c3c')  # Red - worse

            bars = ax.bar(range(len(df)), df[metric], color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)

            # Add ideal value line
            ax.axhline(y=ideal, color='green', linestyle='--', linewidth=2, alpha=0.5, label=f'Ideal ({ideal})')

            # Add reference group indicator
            ref_idx = list(df.index).index(reference_group)
            ax.annotate('Reference', xy=(ref_idx, df.loc[reference_group, metric]),
                        xytext=(ref_idx, df.loc[reference_group, metric] + 0.05),
                        ha='center', fontweight='bold', fontsize=9)

            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_ylabel(metric.replace('_', ' ').title())
            ax.set_xlabel('Group')
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels(df.index, rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
            ax.legend(loc='best', fontsize=8)

        plt.tight_layout()
        visualizations['group_performance'] = self._fig_to_base64(fig)
        plt.close()

        return visualizations

    def _fig_to_base64(self, fig):
        """Convert matplotlib figure to base64 string"""
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        buf.close()
        return img_base64

    def _get_metric_definitions(self):
        """Provide clear metric definitions following G4"""
        return {
            "TPR (Recall)": {
                "formula": "TP / (TP + FN)",
                "meaning": "Of all actual positive cases, what proportion did the model correctly identify?",
                "ideal": "1.0 (higher is better)",
                "medical_context": "In medical diagnosis: catching all patients who actually have the condition"
            },
            "FPR": {
                "formula": "FP / (FP + TN)",
                "meaning": "Of all actual negative cases, what proportion did the model incorrectly flag as positive?",
                "ideal": "0.0 (lower is better)",
                "medical_context": "In medical diagnosis: incorrectly diagnosing healthy patients as sick"
            },
            "FNR": {
                "formula": "FN / (FN + TP)",
                "meaning": "Of all actual positive cases, what proportion did the model miss?",
                "ideal": "0.0 (lower is better)",
                "medical_context": "In medical diagnosis: missing patients who actually have the condition (most dangerous error)"
            },
            "Accuracy": {
                "formula": "(TP + TN) / Total",
                "meaning": "Overall proportion of correct predictions",
                "ideal": "1.0 (higher is better)",
                "medical_context": "Overall diagnostic correctness, but can be misleading with imbalanced data"
            },
            "Precision (PPV)": {
                "formula": "TP / (TP + FP)",
                "meaning": "Of all positive predictions, what proportion were actually correct?",
                "ideal": "1.0 (higher is better)",
                "medical_context": "When model says 'disease present', how often is it right?"
            },
            "Brier Score": {
                "formula": "Mean of (predicted_prob - actual)²",
                "meaning": "Measures calibration quality - how well predicted probabilities match reality",
                "ideal": "0.0 (lower is better)",
                "medical_context": "If model predicts 70% disease probability, does disease occur 70% of the time?"
            },
            "Demographic Parity": {
                "formula": "P(Ŷ=1|Group A) - P(Ŷ=1|Group B)",
                "meaning": "Difference in positive prediction rates between groups",
                "ideal": "0.0 (no difference)",
                "fairness_note": "Groups receive positive outcomes at similar rates"
            },
            "Equality of Opportunity": {
                "formula": "TPR(Group A) - TPR(Group B)",
                "meaning": "Difference in true positive rates between groups",
                "ideal": "0.0 (no difference)",
                "fairness_note": "Among those who should get positive outcomes, groups are treated equally"
            },
            "Equalized Odds": {
                "formula": "Both TPR and FPR equal across groups",
                "meaning": "Both error types (FP and FN) occur at same rates across groups",
                "ideal": "0.0 difference in both TPR and FPR",
                "fairness_note": "Groups experience both benefits and harms equally"
            }
        }

    def identify_reference_group(self):
        """Identify reference group (lowest error rate as default)"""
        df = self.audit_table()
        return str(df['error_rate'].idxmin())

    def generate_json_report(self):
        """Generate comprehensive JSON report with contextualized analysis"""
        df = self.audit_table()
        reference_group = self.identify_reference_group()
        gaps, norms = self.disparity_metrics()
        pareto = self.pareto_front({
            "accuracy": "max",
            "recall_tpr": "max",
            "fpr": "min",
            "brier": "min",
        })
        ks = self.score_distribution_disparity()
        worst = self.worst_off_groups()
        volatility = self.threshold_volatility()
        error_patterns = self.analyze_error_patterns()
        calibration = self.analyze_calibration()
        threshold_analysis = self.analyze_threshold_sensitivity()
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
            "pareto_analysis": pareto,
            "score_distribution": ks,
            "worst_off_groups": worst,
            "threshold_volatility": volatility.to_dict('records'),
            "error_pattern_analysis": error_patterns,
            "calibration_analysis": calibration,
            "threshold_sensitivity_analysis": threshold_analysis,
            "visualizations": visualizations,
            "metric_definitions": self._get_metric_definitions(),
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
        protected_col = request.form.get('protected_attribute', 'protected')

        # Read CSV
        df = pd.read_csv(file)

        # Validate required columns
        required_cols = ['y_true', 'y_pred', 'y_prob']
        for col in required_cols:
            if col not in df.columns:
                return jsonify({"error": f"Missing required column: {col}"}), 400

        if protected_col not in df.columns:
            return jsonify({"error": f"Protected attribute column '{protected_col}' not found"}), 400

        # Create auditor
        auditor = EnhancedFairnessAuditor(
            y_true=df['y_true'],
            y_pred=df['y_pred'],
            y_prob=df['y_prob'],
            protected_attribute=df[protected_col]
        )

        # Generate report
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
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)

