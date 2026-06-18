# Medical AI Fairness Auditor

Medical AI Fairness Auditor is a Flask dashboard for auditing subgroup fairness in binary medical AI model predictions. It supports both single-model audits and baseline-vs-debiased comparisons from CSV files.

The app was built for the research project **A Framework for Fairness Auditing and Feature-Based Adversarial Debiasing in Medical AI**. The research code and experiment artifacts live in a separate repository; this repository is the interactive web dashboard.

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

To use a different port:

```bash
FAIRNESS_AUDIT_PORT=8000 python app.py
```

To enable Flask debug mode locally:

```bash
FLASK_DEBUG=1 python app.py
```

## Deployment

This app is not a static site. It uses a Python/Flask backend for CSV parsing, metric computation, statistical tests, and chart generation. Because of that, it cannot be hosted on GitHub Pages as-is.

Recommended hosting options:

- Render or Railway for the simplest public Flask deployment.
- Fly.io or Google Cloud Run for more control.
- Netlify only if the Flask backend is converted into serverless functions or deployed separately as an API.

The included `Procfile` runs the app with Gunicorn:

```bash
web: gunicorn wsgi:app
```

## Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `FAIRNESS_AUDIT_PORT` | `5000` | Local Flask port |
| `FAIRNESS_AUDIT_MAX_UPLOAD_MB` | `25` | Maximum CSV upload size |
| `FLASK_DEBUG` | `0` | Set to `1` for local debug mode |

## Notes

- Uploaded CSVs are processed in memory and are not written to disk by the app.
- This is a research and evaluation tool, not a clinical device.
- The dashboard assumes binary classification outputs.

## License

MIT License.
