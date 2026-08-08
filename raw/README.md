# TrustGuard AI

TrustGuard AI is a hackathon machine learning project for scam detection and digital trust.

## Modules

- SMS Spam Detection
- Phishing Email Detection
- Malicious URL Detection
- Fake Review Detection
- Fake Job Detection

## Current ML Workflow

Dataset -> Cleaning -> Preprocessing -> Feature Engineering -> Data Splitting -> Feature Transformation -> Model Training -> Evaluation -> Model Selection -> Saved Model

The working project currently includes completed pipelines for SMS, email, URL, and review detection. The fake-job module is structurally supported, but the required job dataset and resulting artifacts are not present in this workspace.

## Project Structure

- `scripts/clean_datasets.py` cleans raw datasets into `data/cleaned/`.
- `scripts/create_features.py` creates feature-engineered datasets in `data/features/`.
- `src/data_split.py` creates train/validation/test splits in `data/splits/`.
- `src/train_models.py` trains and saves final pipelines in `models/`.
- `tests/test_models.py` verifies saved model loading and inference.
- `scripts/project_health_check.py` checks project readiness.
- `reports/model_results.md` contains actual model metrics.
- `reports/model_evaluation/` contains confusion-matrix figures.

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Existing ML Pipeline

Run these only when regeneration is needed:

```bash
python scripts/clean_datasets.py
python scripts/create_features.py
python src/data_split.py
python src/train_models.py
```

## Verify Models

```bash
python tests/test_models.py
```

## Health Check

```bash
python scripts/project_health_check.py
```

## Model Results

Actual validation and test metrics are documented in `reports/model_results.md`. Do not use fake or placeholder metrics.

## Known Gap

The fake-job dataset is missing, so `jobs_clean.csv`, `job_features.csv`, job train/validation/test splits, and `job_pipeline.pkl` are not currently available.
