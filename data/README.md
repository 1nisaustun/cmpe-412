# Dataset Preparation

## Dataset Source

Customer Support Tickets
https://huggingface.co/datasets/vasu1111/customer-support-tickets

Creator: Softoft
License: CC BY-NC 4.0
https://creativecommons.org/licenses/by-nc/4.0/

The original dataset was filtered, cleaned,
balanced and split for this academic project.

## Data Preparation

- Filtered English emails.
- Selected five department categories.
- Cleaned missing values and duplicate records.
- Combined email subject and body.
- Applied random undersampling.
- Encoded category labels.
- Applied stratified train/validation/test splitting.
- Checked exact normalized body overlap across splits.

## Label Mapping

| Label ID | Category |
|---|---|
| 0 | Technical Support |
| 1 | Billing and Payments |
| 2 | Returns and Exchanges |
| 3 | Service Outages and Maintenance |
| 4 | Sales and Pre-Sales |

## Dataset Distribution

| Split | Samples | Percentage |
|---|---:|---:|
| Train | 2450 | 70% |
| Validation | 525 | 15% |
| Test | 525 | 15% |
| Total | 3500 | 100% |

Each category contains 700 samples.

## CSV Columns

- subject: Email subject
- body: Email body
- text: Combined subject and body
- label: Category name
- label_id: Numerical category ID

## Reproducibility

Random seed: 42

Notebook: notebooks/data_preparation.ipynb

## Model Development Rules

- Use text as the model input.
- Use label_id as the classification target.
- Fit preprocessing and models on training data.
- Use validation data for model selection.
- Use test data only for final evaluation.
- Do not create different dataset splits.

## Limitations

Undersampling changes the original class distribution.
Exact duplicate checks do not guarantee the absence
of near-duplicate email templates.
