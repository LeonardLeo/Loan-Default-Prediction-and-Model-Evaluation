# Loan Default Prediction

This project examines whether the supplied loan records contain enough information to distinguish the two values of the Loan Status field. It compares a prevalence baseline, logistic regression and gradient boosting using enrolment batches held out from model training.

The data does not include a verified outcome definition, observation horizon or origination dates. This is an offline classification study, not a credit decision system or a validated estimate of default probability. The unlabelled test file is not used to measure model performance. Fields that may reflect repayment or collection activity are excluded, along with identifiers and ambiguous fields.

## Run the analysis

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_loan
python loan_analysis.py
```

Aggregate metrics and charts are written to `results/`. No individual predictions or identifiers are exported.
