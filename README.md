# Loan Default Risk Take-Home

This repo contains my submission for Bree's machine learning take-home. It includes the generated dataset, the training/evaluation pipeline, fairness and explainability outputs, and a saved scoring artifact that can be used to score new applications.

## What I Built

I treated this as a decision-system problem, not just a leaderboard problem.

The repo includes:
- a generated historical dataset at `loan_applications.csv`
- an end-to-end training pipeline with EDA outputs, feature engineering, model training, threshold selection, evaluation, and fairness analysis
- two candidate models: logistic regression and a small MLP
- a saved model artifact plus a scoring script for new application files
- reviewer-facing artifacts: plots, a written report, and an applicant-level explanation example

## Final Model Choice

I trained two candidates on resolved applications only (`repaid` vs `defaulted`):

| Model | Validation Precision | Validation Recall | Validation F1 | Validation AUC | Validation Approval Rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| MLP challenger | 0.423 | 0.835 | 0.562 | 0.735 | 41.4% |
| Logistic regression | 0.440 | 0.771 | 0.560 | 0.762 | 48.0% |

I kept logistic regression as a benchmark because it is much easier to audit, and if the performance had been basically tied I would have preferred the simpler model. I chose the MLP as the final model because it had the best validation F1 and recall, and it also produced the strongest held-out test results.

Because the final model is nonlinear, I added an interpretability layer rather than pretending it is naturally transparent:
- validation-set permutation importance for global behavior
- gradient x input local attributions for individual applicant explanations

## Held-Out Test Results

Here is the final comparison against the rule-based baseline on the test split:

| Policy | Precision | Recall | F1 | AUC-ROC | False Positive Rate | False Negative Rate | Approval Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rule-based baseline | 0.405 | 0.706 | 0.515 | 0.693 | 43.8% | 29.4% | 48.2% |
| Final model | 0.448 | 0.798 | 0.574 | 0.732 | 41.5% | 20.2% | 47.1% |

Operationally, the final model:
- catches **10 more defaults** on the held-out test set (`87` vs `77`)
- produces **6 fewer false positives** (`107` vs `113`)
- keeps approval volume very close to the baseline (`47.1%` vs `48.2%`)

That is the main reason I think the model is worth considering: it improves default capture and does not do it by simply crushing approvals.

## Data Handling Decisions

The guide explicitly calls out nulls, class imbalance, and ongoing applications, so I made those decisions directly and wrote them into the pipeline:

- I excluded `ongoing` applications from supervised training and test metrics because they are censored labels, but I still scored them after training so the repo includes a realistic current-portfolio output.
- I treated missing documented income as signal, not just noise. The model gets both a missingness flag and a filled numeric value.
- I engineered explicit affordability, verification, cash-flow, and interaction features instead of relying on raw columns alone.
- I handled class imbalance with a positive-class loss weight.
- I intentionally did **not** use `rule_based_score` or `rule_based_decision` as model features, because that would mostly teach the model to imitate the legacy policy.

## Fairness Takeaway

The clearest fairness story is around `employment_status`.

Approval rates by group:
- Baseline: employed `59.0%`, self-employed `35.6%`, unemployed `1.5%`
- Final model: employed `49.0%`, self-employed `41.3%`, unemployed `9.1%`

This means the self-employed approval gap versus employed applicants shrinks from **-23.4 points** in the baseline to **-7.7 points** in the model.

The honest downside is the unemployed segment. The model approves more unemployed applicants than the baseline, and the approved-book default rate for that group is high (`23.5%`). Because of that, I would ship this as a challenger behind manual review rather than as a silent replacement.

## Shortcomings

A few things I would be upfront about in the Loom and in a real review:
- The dataset is synthetic, so the absolute performance numbers matter less than the reasoning and tradeoff analysis.
- Excluding `ongoing` rows is reasonable for supervised training, but it still introduces selection bias because unresolved loans may not be random.
- The MLP wins on predictive performance, but it needs a post-hoc explanation layer. A regulator or reviewer may still prefer a simpler model even if it performs slightly worse.
- The unemployed segment still needs guardrails and monitoring.

## How To Run

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Generate the dataset if needed:

```bash
python scripts/generate_dataset.py
```

3. Run the full pipeline:

```bash
python scripts/run_pipeline.py
```

4. Score an application CSV with the saved artifact:

```bash
python scripts/score_saved_model.py --input-csv loan_applications.csv --artifact outputs/artifacts/chosen_model.pt
```

## Main Outputs

The main files to review are:
- `outputs/final_report.md`
- `outputs/test_metrics.csv`
- `outputs/model_selection.csv`
- `outputs/fairness_summary.csv`
- `outputs/feature_importance.csv`
- `outputs/example_explanation.md`
- `outputs/ongoing_applications_scored.csv`
- `outputs/artifacts/chosen_model.pt`
- `outputs/artifacts/model_metadata.json`

## Deliverables Covered

The take-home asks for:
- a code repository with a README covering how to run, approach, and what I would do with more time
- a Loom video under 10 minutes
- the generated CSV committed in the repo

This repo includes all three. I also added `LOOM_TALK_TRACK.md` as a recording outline so the walkthrough stays inside the requested structure.

## What I Would Do With More Time

If I had another iteration, I would spend it on:
- calibration diagnostics and threshold backtesting under different business cost assumptions
- a more principled treatment of `ongoing` applications, likely with delayed-label or survival-style framing
- a deeper fairness mitigation pass, especially on the unemployed segment
- production monitoring for drift, calibration, approval rates, and group-wise outcomes
