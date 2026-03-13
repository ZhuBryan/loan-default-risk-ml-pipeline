# Loom Talk Track

Use this as a run-of-show, not a word-for-word script. The goal is to sound clear and thoughtful, not memorized. If you stay close to this, you should land around 8.5 to 9.5 minutes.

## Before You Record

Have these open in advance so you can move quickly:
- `README.md`
- `outputs/figures/eda_overview.png`
- `outputs/model_selection.csv`
- `outputs/figures/feature_importance.png`
- `outputs/test_metrics.csv`
- `outputs/figures/confusion_matrices.png`
- `outputs/figures/risk_distributions.png`
- `outputs/fairness_summary.csv`
- `outputs/figures/fairness_analysis.png`
- `outputs/example_explanation.md`
- `outputs/figures/local_explanation.png`

## Exact Structure To Follow

| Segment | Time | What to show | What to cover |
| --- | ---: | --- | --- |
| EDA & data issues | 2 min | `eda_overview.png` | dataset shape, nulls, ongoing apps, imbalance, 2–3 data takeaways |
| Model choice | 2 min | `model_selection.csv`, `feature_importance.png` | candidate models, why final model won, top risk drivers |
| Evaluation | 3 min | `test_metrics.csv`, `confusion_matrices.png`, `risk_distributions.png` | baseline vs model, exact tradeoff if deployed tomorrow |
| Fairness analysis | 2 min | `fairness_summary.csv`, `fairness_analysis.png` | employment-status bias, what improved, what still worries you |
| Production question | 1 min | no new screen needed | first thing that would go wrong in production |

## Suggested Opening

"I treated this as a replacement-for-a-legacy-policy problem, not just a model-fitting problem. So I optimized for three things at once: predictive lift over the rule-based baseline, explainability for reviewers, and a fairness analysis around employment status because the prompt clearly calls that out."

## 1. EDA & Data Issues

Show `outputs/figures/eda_overview.png`.

Points to hit:
- The dataset has `2,000` applications: `1,291 repaid`, `545 defaulted`, and `164 ongoing`.
- About `15%` of documented income values are missing.
- About `5%` of rows have large stated-vs-documented income mismatches.
- The target is imbalanced, and `ongoing` rows are censored labels.

Good wording:
- "I excluded ongoing applications from supervised training and test metrics because they do not have resolved outcomes yet, but I still scored them after training so the repo includes a realistic current portfolio output."
- "I treated missing documented income as signal rather than just something to impute away."
- "The strongest early signals were documentation quality, affordability stress, and account instability like overdrafts or weak cash flow."

If you want two specific plot takeaways:
- default rates are clearly worse for missing or mismatched documentation
- unemployment is riskier, but the self-employed group does not look obviously worse than the employed group on actual outcomes

## 2. Model Choice

Show `outputs/model_selection.csv` first, then `outputs/figures/feature_importance.png`.

Points to hit:
- You trained two models: logistic regression and a small MLP.
- Logistic regression was your simpler benchmark.
- The MLP won on validation F1 and recall.

Use the exact validation numbers:
- MLP: precision `0.423`, recall `0.835`, F1 `0.562`, AUC `0.735`
- Logistic regression: precision `0.440`, recall `0.771`, F1 `0.560`, AUC `0.762`

Good wording:
- "If performance had been basically tied, I would have picked logistic regression because it is easier to audit. But here the MLP edged it out on the default-capture metrics I cared most about, so I kept it as the final model and added an interpretability layer."
- "For explainability, I used permutation importance for the global story and local gradient-based attributions for individual applicants."

Mention the top features in plain English:
- missing documented income
- affordability stress / loan-to-income pressure
- overdrafts and cash-burn behavior
- income mismatch signals

## 3. Evaluation Against the Baseline

Show `outputs/test_metrics.csv`, then `outputs/figures/confusion_matrices.png`, then `outputs/figures/risk_distributions.png`.

Use the exact numbers:
- Baseline: precision `0.405`, recall `0.706`, F1 `0.515`, AUC `0.693`
- Final model: precision `0.448`, recall `0.798`, F1 `0.574`, AUC `0.732`

Operational interpretation to say out loud:
- baseline confusion matrix: `77 TP`, `113 FP`, `145 TN`, `32 FN`
- model confusion matrix: `87 TP`, `107 FP`, `151 TN`, `22 FN`

That means:
- you catch `10` more defaults
- you produce `6` fewer false positives
- approval rate stays close: `48.2%` baseline vs `47.1%` model

This is the most important sentence in the whole Loom:
- "If we deployed this tomorrow, the concrete change is that we would catch 10 more defaults on the held-out test split while also wrongly blocking 6 fewer good applicants, and we would do that without materially changing approval volume."

A clean follow-up line:
- "That is a much stronger business story than just saying the AUC went up."

## 4. Fairness Analysis

Show `outputs/fairness_summary.csv` and `outputs/figures/fairness_analysis.png`.

Use these exact approval rates:
- Baseline: employed `59.0%`, self-employed `35.6%`, unemployed `1.5%`
- Final model: employed `49.0%`, self-employed `41.3%`, unemployed `9.1%`

Use these exact approved-book default rates:
- Baseline: employed `17.7%`, self-employed `12.9%`, unemployed `0.0%` on only `2` resolved approvals
- Final model: employed `10.8%`, self-employed `13.0%`, unemployed `23.5%`

Key fairness takeaway:
- the self-employed approval gap vs employed shrinks from `-23.4 pts` to `-7.7 pts`

Be honest here:
- "The strongest fairness improvement is that the model removes a lot of the rule-based penalty against self-employed applicants."
- "The part I would not oversell is the unemployed segment. The model is more permissive there, and the approved-book default rate for that group is still high."
- "So my recommendation would be to keep this as a challenger behind manual review rather than ship it as a silent replacement."

## 5. Production Question

You do not need a new screen here.

Suggested answer:
- "The first thing that would go wrong in production is label delay plus distribution shift. In this exercise, defaults resolve cleanly and quickly. In production, you learn much later which approvals were actually bad, and macro conditions can move the default rate fast."
- "That means I would want calibration monitoring, threshold monitoring, and group-wise outcome tracking before trusting this as a fully automated policy."

## Strong Close

End with something like this:

"So overall, I think the MLP is a meaningful improvement over the rule-based baseline: it catches more defaults, produces fewer false positives, and reduces the self-employed approval penalty. But I would still launch it carefully, with a manual-review backstop and specific monitoring on the unemployed segment."

## Recording Tips

- Keep the mouse still when you are making a point.
- Do not read tables line by line. Translate them into business impact.
- Spend the most energy on the evaluation and fairness sections because that is where the rubric is heaviest.
- If you are running long, shorten the model-choice section before you shorten evaluation or fairness.
