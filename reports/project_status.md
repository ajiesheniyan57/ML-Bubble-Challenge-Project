# TrustGuard AI - ML Project Status

Status values are based on files verified in the workspace during the project audit.

| Stage | SMS | Email | URL | Review | Job |
|---|---|---|---|---|---|
| Dataset | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Cleaning | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Preprocessing | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| EDA | PARTIAL | PARTIAL | PARTIAL | PARTIAL | MISSING |
| Feature Engineering | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Splitting | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Feature Transformation | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Training | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Evaluation | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Model Saving | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Model Loading | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |
| Inference | COMPLETE | COMPLETE | COMPLETE | COMPLETE | MISSING |

## Notes

- Raw datasets are kept in their existing root-level locations to preserve working scripts.
- Cleaned datasets exist for SMS, email, URL, and reviews under `data/cleaned/`.
- Feature datasets exist for SMS, email, URL, and reviews under `data/features/`.
- Train/validation/test splits exist for SMS, email, URL, and reviews under `data/splits/`.
- Saved pipelines exist and load successfully for SMS, email, URL, and reviews under `models/`.
- Fake Job Detection is marked `MISSING` because no usable fake-job dataset or derived artifacts exist in the project.
- EDA is marked `PARTIAL` because one notebook exists, but dedicated EDA reports/outputs for all modules are not present.
