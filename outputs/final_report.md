# Loan Default Risk Report

## Executive Summary
- Chosen deployment model: **MLP challenger**.
- Chose MLP challenger because it had the strongest validation F1 and default recall under the business-aware threshold policy. I kept interpretability by pairing it with global permutation importance and applicant-level local attributions.
- On the held-out test set, the model changed default capture by **+10 applicants** and false positives by **-6 applicants** relative to the baseline, while keeping approval volume close.
- I excluded `rule_based_score` and `rule_based_decision` from training features on purpose, so the model learns from raw applicant behavior rather than inheriting the legacy policy.

## Data Handling Choices
- The dataset contains **2,000 applications**, including **164 ongoing / unlabeled cases**.
- I trained and evaluated only on resolved outcomes (`repaid` vs `defaulted`) because `ongoing` rows are censored labels. I still scored the ongoing rows after training so the repo includes a realistic current-portfolio output.
- Missing documented income was treated as a signal, not just a nuisance: the model gets both an explicit missingness flag and a filled numeric value so it can separate "no docs" from "low income".
- Class imbalance is handled with a positive-class loss weight instead of naive oversampling, which keeps the learned coefficients more stable while still prioritizing default recall.

![EDA overview](figures/eda_overview.png)

## Model Selection
I trained two candidates:

| Model | Val Precision | Val Recall | Val F1 | Val AUC | Val Approval Rate |
| --- | --- | --- | --- | --- | --- |
| MLP challenger | 0.423 | 0.835 | 0.562 | 0.735 | 41.4% |
| Logistic regression | 0.440 | 0.771 | 0.560 | 0.762 | 48.0% |

Why MLP challenger won:
- Chose MLP challenger because it had the strongest validation F1 and default recall under the business-aware threshold policy. I kept interpretability by pairing it with global permutation importance and applicant-level local attributions.
- I kept logistic regression as an audit-friendly benchmark, but the final choice goes to the model with the strongest validation default-capture metrics.
- The saved policy artifact includes the trained weights, feature order, standardizer, and thresholds, so offline analysis and deployment scoring use the same contract.

## Held-Out Test Comparison
| Policy | Precision | Recall | F1 | AUC-ROC | False Positive Rate | False Negative Rate | Approval Rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 0.405 | 0.706 | 0.515 | 0.693 | 43.8% | 29.4% | 48.2% |
| Chosen model | 0.448 | 0.798 | 0.574 | 0.732 | 41.5% | 20.2% | 47.1% |

Business interpretation:
- The baseline is conservative but blunt: it blocks risk with rough thresholds and explicitly penalizes self-employed applicants.
- The model uses a business-aware threshold chosen on validation data to preserve a similar approval rate while increasing separation between safe and risky applicants.
- That makes the deployment question less about abstract accuracy and more about whether the policy catches more real defaults for comparable customer friction.

![Confusion matrices](figures/confusion_matrices.png)

![Risk distributions](figures/risk_distributions.png)

## Explainability
- Final policy thresholds were chosen on the validation split to maximize default-class F1 while keeping approval volume within five points of the baseline:
  - Approve if `p(default) < 0.391`
  - Deny if `p(default) >= 0.715`
  - Otherwise flag for manual review
- Because the final model is nonlinear, I added an interpretability layer: validation-set permutation importance for global behavior and gradient x input local attributions for applicant-level explanations.
- The importance chart below shows the global drivers of risk using validation-set permutation importance.
- Example applicant explanation: APP-1332 was assigned a 69.5% default probability. The main risk drivers were documented income is missing; loan request is above the 30% affordability comfort line; no documents were submitted. It stayed in manual review instead of auto-deny because the applicant is employed; stated monthly income is $879.

![Feature importance](figures/feature_importance.png)

![Local explanation](figures/local_explanation.png)

## Fairness Across Employment Status
| Employment group | Baseline approval | Model approval | Baseline approved-book default | Model approved-book default |
| --- | --- | --- | --- | --- |
| employed | 59.0% | 49.0% | 17.7% | 10.8% |
| self_employed | 35.6% | 41.3% | 12.9% | 13.0% |
| unemployed | 1.5% | 9.1% | 0.0% | 23.5% |

Key takeaway:
- The baseline approval gap between self-employed and employed applicants is **-23.4%**.
- The model approval gap between self-employed and employed applicants is **-7.7%**.
- That matters because the prompt says self-employed applicants default at about the same rate as employed applicants. A model that keeps widening that gap would be hard to defend.

![Fairness analysis](figures/fairness_analysis.png)

## Recommendation
- I would ship the selected model as a **challenger behind manual review**, not as a silent replacement on day one.
- The first thing likely to go wrong in production is **label delay and distribution shift**: this dataset resolves quickly, but in the real world defaults can take longer to surface and recession conditions can move the base rate fast.
- The right first-week production work is threshold monitoring, calibration drift checks, and a dashboard that breaks outcomes down by employment group and documentation status.

## What I Would Do With More Time
- Add a survival-analysis or delayed-label framework for the `ongoing` population instead of simply excluding it from supervised metrics.
- Backtest multiple business cost curves instead of matching baseline approval volume with a single operating point.
- Run a formal fairness mitigation experiment, for example comparing the current model to a version that drops `employment_status` entirely.
