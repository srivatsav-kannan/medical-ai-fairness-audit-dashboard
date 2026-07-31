# Medical AI Fairness Audit System

Medical AI Fairness Auditor is a Flask dashboard for auditing subgroup fairness in binary medical AI model predictions. It supports both single-model audits and baseline-vs-debiased comparisons from CSV files.

The app was built for the research project **A Framework for Fairness Auditing
and Feature-Based Adversarial Debiasing in Medical AI**. The canonical
[research code, results, and reproducibility record](https://github.com/srivatsav-kannan/medical-ai-fairness-audit-debiasing)
live in a separate repository; this repository is only the interactive web
dashboard.

## Features

- Upload a model-output CSV and audit subgroup performance by a protected attribute.
- Compare a baseline model against a debiased model with paired rows.
- Compute aggregate performance metrics, subgroup gaps, calibration diagnostics, conditional score-distribution comparisons, threshold sweeps, and top-line fairness summaries.
- Export comparison results as CSV from the browser.

## Input CSV Format

Single-model audit CSVs must include:

| Column | Description |
|---|---|
| `y_true` | Ground-truth binary label, where `1` is the positive class |
| `y_pred` | Thresholded binary prediction |
| `y_prob` | Positive-class probability |
| protected attribute | A subgroup column such as `skin_type`, `age_bin`, `Sex`, or `race` |

Comparison mode expects two CSVs with the same row order, matching `y_true`, and matching protected-attribute values after normalization.

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

The app runs on:

```text
http://localhost:5000
```

Hosted dashboard:
[medical-ai-fairness-audit-dashboard.onrender.com](https://medical-ai-fairness-audit-dashboard.onrender.com/)

To use a different port:

```bash
FAIRNESS_AUDIT_PORT=8000 python app.py
```

To enable Flask debug mode locally:

```bash
FLASK_DEBUG=1 python app.py
```

## Notes

- Uploaded CSVs are processed in memory and are not written to disk by the app.
- This is a research and evaluation tool, not a clinical device.
- The dashboard assumes binary classification outputs.

## License

MIT License.
