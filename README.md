# Loan Default Prediction and Model Evaluation

I wanted to find out how much the information in this loan dataset actually tells us about default. I compared logistic regression and gradient boosting with a simple baseline, keeping entire enrolment batches out of training so I could see how the models performed on different batches of records.

## Dataset

| Dataset | Records | Positive labels | Enrolment batches |
| --- | ---: | ---: | ---: |
| Labelled | 67,463 | 6,241 (9.25%) | 41 |
| Unlabelled | 28,913 | Unknown | 41 |

The supplied files contain no duplicate record IDs and no IDs shared between files. The unlabelled file is checked but not used to calculate model performance. A similar dataset is publicly described as the Deloitte hackathon dataset; the provenance, redistribution terms and exact outcome definition of these files have not been verified.

## Data quality

Several fields raise questions about how the data was collected or generated. In the labelled file, 53,437 grades do not match the first character of their subgrade, and 31,166 funded amounts exceed the stated loan amount. Without a verified data dictionary, these are potential inconsistencies rather than confirmed errors.

Only twelve candidate inputs are used, including loan amount, term, debt-to-income ratio, credit history and verification status. Fields relating to collections, recoveries, received interest and repayment activity are excluded. Grade, subgrade, funded amounts, record IDs and batch identifiers are also excluded from the model. The timing of the remaining variables has not been independently established.

## Evaluation

Thirty-three enrolment batches (54,215 records) are used for model development. The remaining eight batches (13,248 records) are held out. Four grouped folds within the development partition determine which model to select. No batch is shared between the development and evaluation partitions.

| Model | Mean validation AP | Held-out AP | ROC AUC | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Prevalence baseline | 0.0930 | 0.0904 | 0.5000 | 0.08220 |
| Logistic regression | 0.0939 | 0.0993 | 0.5247 | 0.08215 |
| Gradient boosting | 0.0976 | 0.0981 | 0.5317 | 0.08226 |

![Average precision on held-out enrolment batches](docs/results/model_comparison.jpg)

Gradient boosting was selected using the validation folds. Its held-out average precision was 0.0981 against a baseline of 0.0904. Logistic regression performed slightly better on held-out average precision, but neither method offers much separation between classes.

![Precision and recall on the held-out batches](docs/results/precision_recall.jpg)

## Performance across batches

![Difference in average precision relative to each batch's positive label prevalence](docs/results/batch_lift.jpg)

Seven of the eight held-out batches had positive average precision lift, although the improvement was small. Resampling the eight batches 300 times produced a descriptive 95% interval of 0.0024 to 0.0146 for the selected model's lift over the prevalence baseline. With only eight batches, this does not establish performance on future loans.

## Score reliability

![Observed positive label rates across ten score groups](docs/results/score_reliability.jpg)

The ten score groups contain approximately 1,325 records each. The highest-scoring group has a mean score of 13.33%, but only 10.72% of its records have the positive label. These scores should not be treated as verified default probabilities.

An illustrative threshold was chosen from the training-fold scores, using their 90th percentile. On the held-out batches it flagged 1,111 records, of which only 118 had the positive label. It missed 1,079 of the 1,197 positive records. This is a diagnostic of model performance, not a lending threshold.

## Running the analysis

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_loan
python loan_analysis.py
python verify_results.py
```

The script writes aggregate statistics and four charts to `results/`. The verification command compares the new results with the published metrics and checks that the corresponding charts agree. The [recorded metrics](docs/results/metrics.json) include class counts, data checks, fold results and score diagnostics. No fitted model, individual prediction or record identifier is exported.

## Conclusion

The available inputs provide little evidence of useful predictive performance. Before attempting to improve the models, I would establish the meaning and timing of the outcome, investigate the inconsistent fields and obtain a dataset with a documented observation period. Holding out batches does not establish chronological performance or independence between borrowers.

This is an offline model evaluation study. It is not suitable for use in credit decisions. The original source and permission to redistribute the supplied files remain unverified.

[Automated tests and analysis results](https://github.com/LeonardLeo/Loan-Default-Prediction-and-Model-Evaluation/actions)
