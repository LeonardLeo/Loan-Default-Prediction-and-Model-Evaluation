# Loan Default Prediction and Model Evaluation

The loan records in this study are difficult to classify. Gradient boosting achieved an average precision of 9.81% on the held-out batches, where 9.04% of records already carried the positive label. Logistic regression performed similarly. I examined the results across batches, score ranges and classification thresholds to understand how much useful information the models were actually finding.

![Model evaluation report showing the held-out results and paired bootstrap comparison](docs/screenshots/desktop-overview.jpg)

[Threshold analysis](docs/screenshots/desktop-thresholds.jpg) | [Score reliability](docs/screenshots/desktop-reliability.jpg) | [Data checks](docs/screenshots/desktop-quality.jpg)

Mobile: [Model signal](docs/screenshots/mobile-overview.jpg) | [Thresholds](docs/screenshots/mobile-thresholds.jpg) | [Reliability](docs/screenshots/mobile-reliability.jpg) | [Data checks](docs/screenshots/mobile-quality.jpg)

## The data

| File | Records | Positive labels | Enrolment batches |
| --- | ---: | ---: | ---: |
| Labelled | 67,463 | 6,241 (9.25%) | 41 |
| Unlabelled | 28,913 | Unknown | 41 |

The files contain no duplicate record IDs and no record IDs shared between them. The unlabelled file is audited but is not used to calculate performance. A similar dataset has been described publicly as the Deloitte hackathon dataset, but the exact provenance, redistribution terms and outcome definition of these files remain unverified. Throughout the analysis, a positive label means a value of 1 in the supplied Loan Status field.

## What the models learned

I separated the labelled records by enrolment batch, using 33 batches (54,215 records) for development and eight batches (13,248 records) for evaluation. Four grouped validation folds within the development partition were used to select the model. No enrolment batch appears in both partitions.

| Model | Mean validation AP | Held-out AP | ROC AUC | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Prevalence baseline | 0.0930 | 0.0904 | 0.5000 | 0.08220 |
| Logistic regression | 0.0939 | 0.0993 | 0.5247 | 0.08215 |
| Gradient boosting | 0.0976 | 0.0981 | 0.5317 | 0.08226 |

Gradient boosting was selected using validation average precision. Its improvement over the holdout prevalence baseline was only 0.77 percentage points. Logistic regression had slightly higher holdout average precision, while gradient boosting had slightly higher ROC AUC.

I compared the two fitted models using the same 500 batch-bootstrap resamples. Gradient boosting's average precision was 0.12 percentage points below logistic regression's, with a descriptive 95% interval of -0.88 to +0.69 percentage points. The interval crosses zero and offers no clear evidence of an advantage for either model on these batches.

The model signal view also shows how the comparison changes when each of the eight holdout batches is omitted in turn. For the selected model, seven batches had positive AP lift over their own prevalence. A separate 300-resample batch bootstrap produced a descriptive interval of 0.0024 to 0.0146 for that lift. With only eight batches, neither analysis establishes performance on future loans.

## What a threshold does to the results

![Threshold analysis showing flagged records, missed positives, precision and recall](docs/screenshots/desktop-thresholds.jpg)

The report compares ten score percentiles for each of the two fitted classifiers. Each cutoff is calculated from out-of-fold predictions within the development partition, then applied to the holdout. No threshold is chosen to maximise a result on the holdout.

At the 90th percentile of the development scores, the selected model produced the following results:

| Measure | Result |
| --- | ---: |
| Score cutoff | 11.93% |
| Flagged records | 1,111 |
| Flagged positive labels | 118 |
| Flagged negative labels | 993 |
| Missed positive labels | 1,079 |
| Precision | 10.62% |
| Recall | 9.86% |

A random selection of 1,111 holdout records would contain about 100 positive labels on average. The model found 118 and missed most of the positives. This illustrates the limited practical separation provided by its scores. The cutoffs are diagnostic scenarios, not proposed lending rules.

## Score reliability

![Score-group reliability and average precision lift across holdout batches](docs/screenshots/desktop-reliability.jpg)

I grouped the held-out scores into approximately equal-frequency groups, keeping ties together. In gradient boosting's highest-scoring group, the mean score was 13.33%, but only 10.72% of records had a positive label. Each of its ten groups contains about 1,325 records. The report allows the same comparison for logistic regression.

These are descriptive score diagnostics. Neither the score nor the observed label rate can be interpreted as a verified probability of default.

## Data quality and feature selection

The [data checks view](docs/screenshots/desktop-quality.jpg) shows the evaluation split and potential inconsistencies.

| Check in the labelled file | Records |
| --- | ---: |
| Grade does not match the subgrade prefix | 53,437 |
| Funded amount exceeds stated loan amount | 31,166 |
| Missing candidate input values | 0 |
| Duplicate candidate feature rows | 0 |

Without a verified data dictionary, these are potential inconsistencies rather than confirmed errors. I restricted the model to twelve candidate features, including loan amount, term, debt-to-income ratio, credit history and verification status. Collection, recovery, repayment and received-interest fields are excluded, along with grade, subgrade, funded amounts, record IDs and batch identifiers.

Even the remaining features have no independently verified measurement timing. A batch holdout does not guarantee chronological validation or independence between borrowers.

## Running the analysis

Requires Python 3.11 and the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_loan test_verify_results test_risk_lab
python loan_analysis.py
python verify_results.py
python risk_lab.py
```

Open `results/risk_lab.html` in a browser. The report works offline and contains aggregate statistics only. It verifies the source-file fingerprints and checks fresh model metrics against the recorded evaluation before producing the report. It does not export fitted models, record identifiers or individual predictions.

| File | Purpose |
| --- | --- |
| `loan_analysis.py` | Data checks, batch splitting, model selection and holdout evaluation |
| `risk_lab_data.py` | Development-defined cutoffs, paired resampling and batch sensitivity |
| `risk_lab.py` | Interactive diagnostic report |
| `verify_results.py` | Reproduction checks against recorded metrics and reference chart fixtures |
| `results/risk_lab.json` | Aggregate report statistics |

The [recorded evaluation](docs/results/metrics.json) and [automated validation](https://github.com/LeonardLeo/Loan-Default-Prediction-and-Model-Evaluation/actions/runs/47949161575) are available. The screenshots were captured from the original-data report during that run.

## Conclusion

The available inputs do not provide strong evidence of useful prediction. Before pursuing more complex models, I would establish what the label measures, when the input variables become available and whether the observed inconsistencies reflect real loan records. A documented observation period and a genuinely later evaluation sample would be necessary for assessing future performance.

This is an offline evaluation study, not a system for making credit decisions. Source provenance and permission to redistribute the supplied files remain unverified.
