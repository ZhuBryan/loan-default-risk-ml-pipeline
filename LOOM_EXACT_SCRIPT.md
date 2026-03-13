# Loom Exact Script

Read this almost word for word. The pacing is designed for roughly 9 to 9.5 minutes.

## Setup Before Recording

Open these tabs before you hit record, in this order:

1. `README.md`
2. `outputs/figures/eda_overview.png`
3. `src/loan_risk/data.py` at `engineer_features`
4. `outputs/model_selection.csv`
5. `src/loan_risk/models.py` at `class MLPRiskModel`
6. `src/loan_risk/pipeline.py` at `_choose_candidate`
7. `outputs/figures/feature_importance.png`
8. `outputs/test_metrics.csv`
9. `outputs/figures/confusion_matrices.png`
10. `outputs/figures/risk_distributions.png`
11. `outputs/fairness_summary.csv`
12. `outputs/figures/fairness_analysis.png`
13. `outputs/example_explanation.md`
14. `src/loan_risk/inference.py` at `class LoanDecisionPolicy`
15. `scripts/score_saved_model.py`

If your editor supports line jump, use these:
- `src/loan_risk/data.py:363`
- `src/loan_risk/models.py:24`
- `src/loan_risk/pipeline.py:208`
- `src/loan_risk/inference.py:19`
- `scripts/score_saved_model.py:17`

## Scroll Guide

- `README.md`: no scroll needed
- `eda_overview.png`: no scroll needed
- `data.py`: no scroll if you open at line `363`; otherwise one quick search for `engineer_features`
- `model_selection.csv`: no scroll needed
- `models.py`: no scroll if you open at line `24`
- `pipeline.py`: no scroll if you open at line `208`
- `feature_importance.png`: no scroll needed
- `test_metrics.csv`: no scroll needed
- `confusion_matrices.png`: no scroll needed
- `risk_distributions.png`: no scroll needed
- `fairness_summary.csv`: no scroll needed
- `fairness_analysis.png`: no scroll needed
- `example_explanation.md`: no scroll needed
- `inference.py`: no scroll if you open at line `19`
- `score_saved_model.py`: no scroll if you open at line `17`

The easiest way to record this is to switch tabs, not scroll.

## 0:00 to 0:30 - Intro

Screen: `README.md`

Say this:

"I treated this take-home as a decision-system problem, not just a model-fitting exercise. My goal was to improve default detection over the rule-based baseline, keep the result explainable enough for a reviewer, and explicitly analyze the fairness tradeoff around employment status because the prompt calls that out." 

"I built an end-to-end pipeline with dataset generation, feature engineering, training, evaluation against the baseline, fairness analysis, explainability outputs, and a saved scoring artifact for new applications." 

## 0:30 to 2:00 - EDA And Data Issues

Screen: `outputs/figures/eda_overview.png`
Then switch to `src/loan_risk/data.py` at `engineer_features`

Say this while the plot is open:

"The dataset has 2,000 applications. In the generated data, 1,291 are repaid, 545 defaulted, and 164 are ongoing with no resolved outcome yet." 

"The main data issues were missing documented income, class imbalance, and the ongoing applications. About 15 percent of documented income values are missing, and about 5 percent of rows have a very large mismatch between stated and documented income, which is a likely misrepresentation signal." 

"In the EDA, the clearest risk signals were documentation quality, affordability stress, and account instability, especially overdrafts and weak cash flow." 

Now switch to `data.py`.

Say this:

"In the code, this is where I turn the raw dataset into model features. I create explicit features for missing documentation, income mismatch, loan-to-income pressure, affordability flags, overdrafts, burn rate, and a few interaction terms. So instead of giving the model only raw columns, I’m giving it features that line up with the underlying risk logic." 

"For the ongoing applications, I excluded them from supervised training and test metrics because they are censored labels, but I still score them after training so the repository includes a realistic current-portfolio output." 

"I also intentionally did not use the rule-based score or rule-based decision as model features, because that would mostly teach the model to imitate the legacy policy instead of learning from the raw applicant behavior." 

## 2:00 to 4:00 - Model Choice

Screen: `outputs/model_selection.csv`
Then `src/loan_risk/models.py` at `class MLPRiskModel`
Then `src/loan_risk/pipeline.py` at `_choose_candidate`
Then `outputs/figures/feature_importance.png`

Say this on the model selection table:

"I trained two candidate models on resolved applications only: a logistic regression benchmark and a small MLP challenger. Logistic regression was my simple, audit-friendly baseline. The MLP was my higher-capacity model to see whether a nonlinear approach could capture additional interactions." 

"On the validation split, the MLP slightly won on the metrics I cared most about for default detection. Its precision was 0.423, recall was 0.835, and F1 was 0.562. Logistic regression had precision 0.440, recall 0.771, and F1 0.560." 

Now switch to `models.py`.

Say this:

"This file defines the two model classes. The logistic model is the simple linear benchmark, and the MLP is still intentionally small. I did not use a giant black-box model here because the point of the exercise is judgment, not just squeezing out one extra point of score." 

Now switch to `pipeline.py`.

Say this:

"This is the part of the pipeline where I compare the candidate models and pick the final one. If performance had been basically tied, I would have chosen logistic regression because it is easier to audit. But in this run, the MLP had the strongest validation F1 and recall, so I selected it as the final model." 

Now switch to `feature_importance.png`.

Say this:

"Because the final model is nonlinear, I added an interpretability layer. I use permutation importance for the global picture and local attributions for specific applicants. The biggest drivers of risk are documentation quality, affordability pressure, overdrafts, and cash-flow stress, which is also consistent with the data generation logic." 

## 4:00 to 7:00 - Evaluation Against The Baseline

Screen: `outputs/test_metrics.csv`
Then `outputs/figures/confusion_matrices.png`
Then `outputs/figures/risk_distributions.png`
Then `outputs/example_explanation.md`

Say this on `test_metrics.csv`:

"On the held-out test split, the rule-based baseline has precision 0.405, recall 0.706, F1 0.515, and AUC 0.693. The final model improves that to precision 0.448, recall 0.798, F1 0.574, and AUC 0.732." 

"So the model beats the baseline on all four of the main evaluation numbers the prompt asked for." 

Now switch to `confusion_matrices.png`.

Say this:

"The more important way to read this is operationally. The baseline catches 77 defaults with 113 false positives. The model catches 87 defaults with 107 false positives." 

"So if we deployed this tomorrow, the concrete change is that we would catch 10 more defaults while wrongly blocking 6 fewer good applicants. That is a much stronger business story than just saying the AUC went up." 

Now switch to `risk_distributions.png`.

Say this:

"The probability distributions also show better separation between safer and riskier applicants. That helps explain why the thresholded policy improves both default capture and false positives at the same time." 

"The approval rate also stays very close to the baseline, at 47.1 percent for the model versus 48.2 percent for the baseline, so this is not just a harsher policy that wins by denying a lot more people." 

Now switch to `example_explanation.md`.

Say this:

"This is an example of the applicant-level explanation layer. For this applicant, the main risk drivers were missing documented income, affordability stress, and the fact that no documents were submitted. The explanation also points to protective signals, in this case employment and stated income, which is why the case stayed in manual review instead of moving to automatic denial." 

"That matters because the prompt explicitly says a reviewer should be able to understand why a specific applicant was flagged." 

## 7:00 to 9:00 - Fairness Analysis

Screen: `outputs/fairness_summary.csv`
Then `outputs/figures/fairness_analysis.png`

Say this on `fairness_summary.csv`:

"The prompt specifically asks about employment status, because the rule-based model penalizes self-employed applicants even though the data says self-employed and employed applicants default at roughly similar rates." 

"In the baseline, approval rates are 59.0 percent for employed applicants, 35.6 percent for self-employed applicants, and 1.5 percent for unemployed applicants." 

"In the model, those move to 49.0 percent for employed, 41.3 percent for self-employed, and 9.1 percent for unemployed." 

Now switch to `fairness_analysis.png`.

Say this:

"So the strongest fairness improvement is that the self-employed approval gap versus employed applicants shrinks from negative 23.4 percentage points to negative 7.7 points. That is a meaningful reduction in the bias built into the legacy policy." 

"The honest downside is the unemployed segment. The model is more permissive there, and the approved-book default rate for that group is high, at 23.5 percent. So I would not oversell this as perfectly fair. I would say it improves one obvious issue in the baseline, but it still needs guardrails and monitoring." 

"My recommendation would be to keep this model as a challenger behind manual review, especially while monitoring the unemployed segment and overall group-level outcomes." 

## 9:00 to 9:45 - Production Question And Close

Screen: `src/loan_risk/inference.py`
Then `scripts/score_saved_model.py`

Say this on `inference.py`:

"This file is the deployment-facing part of the project. It packages the trained model, feature ordering, standardization, and thresholds into a single scoring policy object, so training and serving stay consistent." 

Now switch to `score_saved_model.py`.

Say this:

"This script shows how the saved artifact would be used to score new application files. So the project does not stop at training a notebook model; it includes a reproducible scoring path for new data." 

Now close with this exactly:

"If this went live tomorrow, the first thing I would worry about is label delay plus distribution shift. In this exercise, defaults resolve cleanly and quickly. In production, you learn much later which approvals were actually bad, and macro conditions can change the default rate quickly. So my recommendation is to launch this as a challenger behind manual review, with calibration monitoring, threshold monitoring, and group-level fairness tracking. Overall, I think it is a real improvement over the rule-based baseline because it catches more defaults, wrongly blocks fewer good applicants, and reduces the self-employed approval penalty, while still being explainable enough to review." 

## Very Important Notes

- Do not explain Python syntax.
- Do not read tables row by row unless you are quoting one number.
- Keep your voice focused on: what changed, why it matters, and what the tradeoff is.
- If you get nervous, the single most important sentence in the whole video is this: `we would catch 10 more defaults while wrongly blocking 6 fewer good applicants.`
