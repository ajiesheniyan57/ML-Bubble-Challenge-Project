from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"


EXPECTED_MODELS = {
    "SMS MODEL": ("sms_pipeline.pkl", pd.DataFrame({"clean_text": ["Limited time prize claim. Reply now."]})),
    "EMAIL MODEL": (
        "email_pipeline.pkl",
        pd.DataFrame({"clean_text": ["Please verify your email account at https://example-login.test"]}),
    ),
    "URL MODEL": (
        "url_pipeline.pkl",
        pd.DataFrame(
            [
                {
                    "url_length": 38,
                    "domain_length": 16,
                    "path_length": 12,
                    "query_length": 6,
                    "dot_count": 2,
                    "hyphen_count": 1,
                    "digit_count": 2,
                    "special_character_count": 5,
                    "subdomain_count": 1,
                    "uses_https": 1,
                    "has_ip_address": 0,
                    "has_query": 1,
                    "has_fragment": 0,
                }
            ]
        ),
    ),
    "REVIEW MODEL": (
        "review_pipeline.pkl",
        pd.DataFrame({"clean_text": ["The item matched the description and worked well."]}),
    ),
    "JOB MODEL": (
        "job_pipeline.pkl",
        pd.DataFrame({"combined_text": ["Software engineer role with salary and requirements."]}),
    ),
}


def main() -> int:
    failures = 0
    for label, (filename, sample) in EXPECTED_MODELS.items():
        path = MODEL_DIR / filename
        if not path.exists():
            print(f"{label:<15} WARNING missing {path}")
            failures += 1
            continue
        try:
            model = joblib.load(path)
            prediction = model.predict(sample)
            print(f"{label:<15} PASS prediction={list(prediction)}")
        except Exception as exc:
            print(f"{label:<15} FAIL {type(exc).__name__}: {exc}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
