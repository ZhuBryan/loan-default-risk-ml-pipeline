# Submission Checklist

This is a final pass against the take-home guide so nothing obvious gets missed.

## Required Deliverables

- `Code repository`: covered
- `README with how to run, approach, and what I'd do with more time`: covered in `README.md`
- `Loom video under 10 minutes`: use `LOOM_TALK_TRACK.md`
- `Generated CSV committed in repo`: `loan_applications.csv`
- `requirements.txt` or `pyproject.toml`: `requirements.txt`

## Required Analysis Items

- `Predictive model with justification`: covered in `README.md` and `outputs/final_report.md`
- `Explainability for a specific applicant`: `outputs/example_explanation.md` and `outputs/figures/local_explanation.png`
- `Precision, recall, F1 for defaulted class`: `outputs/test_metrics.csv`
- `AUC-ROC`: `outputs/test_metrics.csv`
- `Confusion matrix for baseline and model`: `outputs/figures/confusion_matrices.png`
- `False positive rate and false negative rate`: `outputs/test_metrics.csv`
- `Fairness analysis across employment_status`: `outputs/fairness_summary.csv` and `outputs/figures/fairness_analysis.png`
- `Recommendation if bias is found`: `README.md` and `outputs/final_report.md`

## Best Points To Emphasize In The Loom

- The final model beats the baseline on held-out precision, recall, F1, and AUC.
- It catches `10` more defaults while producing `6` fewer false positives.
- Approval rate stays close to baseline.
- The self-employed approval gap narrows from `-23.4 pts` to `-7.7 pts`.

## Honest Shortcomings To Say Out Loud

- The dataset is synthetic.
- `ongoing` applications were excluded from supervised metrics, which is reasonable but not bias-free.
- The final model is nonlinear, so explainability is added through an interpretability layer rather than being inherent.
- The unemployed segment still needs monitoring because approved-book default is high there.

## Last Things To Check Before Sending

- Record the Loom under `10:00`.
- In the evaluation section, explicitly answer: "If we deployed this tomorrow, what changes?"
- In the fairness section, explicitly say what improved and what still worries you.
- In the production section, explicitly answer: "What is the first thing that would go wrong?"
- Make sure the submitted repo includes `loan_applications.csv` and the latest `outputs/` artifacts.
