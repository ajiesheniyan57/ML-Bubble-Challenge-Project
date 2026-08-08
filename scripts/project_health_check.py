from __future__ import annotations

from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]


REQUIRED_DIRS = [
    "data",
    "data/cleaned",
    "data/features",
    "data/splits",
    "scripts",
    "src",
    "models",
    "reports",
    "reports/eda",
    "reports/model_evaluation",
    "tests",
    "logs",
]

DATASETS = ["sms", "email", "url", "review", "job"]

EXPECTED_FILES = {
    "cleaned": {
        "sms": "data/cleaned/sms_clean.csv",
        "email": "data/cleaned/email_clean.csv",
        "url": "data/cleaned/url_clean.csv",
        "review": "data/cleaned/reviews_clean.csv",
        "job": "data/cleaned/jobs_clean.csv",
    },
    "features": {
        "sms": "data/features/sms_features.csv",
        "email": "data/features/email_features.csv",
        "url": "data/features/url_features.csv",
        "review": "data/features/review_features.csv",
        "job": "data/features/job_features.csv",
    },
    "models": {
        "sms": "models/sms_pipeline.pkl",
        "email": "models/email_pipeline.pkl",
        "url": "models/url_pipeline.pkl",
        "review": "models/review_pipeline.pkl",
        "job": "models/job_pipeline.pkl",
    },
    "scripts": {
        "cleaning": "scripts/clean_datasets.py",
        "features": "scripts/create_features.py",
        "splitting": "src/data_split.py",
        "training": "src/train_models.py",
        "model_tests": "tests/test_models.py",
    },
    "docs": {
        "requirements": "requirements.txt",
        "readme": "README.md",
        "model_results": "reports/model_results.md",
        "project_status": "reports/project_status.md",
    },
}


def exists(relative_path: str) -> bool:
    return (PROJECT_ROOT / relative_path).exists()


def print_status(level: str, name: str, detail: str = "") -> None:
    suffix = f" - {detail}" if detail else ""
    print(f"[{level}] {name}{suffix}")


def check_group(title: str, files: dict[str, str], missing: list[str], warning_for_job: bool = False) -> None:
    present = []
    absent = []
    for key, relative_path in files.items():
        if exists(relative_path):
            present.append(key)
        else:
            absent.append(key)

    if not absent:
        print_status("PASS", title)
        return

    if warning_for_job and absent == ["job"]:
        print_status("WARNING", title, "job artifact missing; no job dataset is currently available")
        missing.append(f"{title}: job artifact missing")
    else:
        print_status("FAIL", title, f"missing {absent}")
        missing.append(f"{title}: missing {absent}")


def check_splits(missing: list[str]) -> None:
    absent = []
    for dataset in DATASETS:
        for split in ["train", "validation", "test"]:
            relative = f"data/splits/{dataset}/{split}.csv"
            if not exists(relative):
                absent.append(relative)
    if not absent:
        print_status("PASS", "Data splits")
    elif all(path.startswith("data/splits/job/") for path in absent):
        print_status("WARNING", "Data splits", "job splits missing; no job dataset is currently available")
        missing.append("Data splits: job splits missing")
    else:
        print_status("FAIL", "Data splits", f"missing {absent}")
        missing.append(f"Data splits: missing {absent}")


def check_model_loads(missing: list[str]) -> None:
    for dataset, relative_path in EXPECTED_FILES["models"].items():
        path = PROJECT_ROOT / relative_path
        if not path.exists():
            level = "WARNING" if dataset == "job" else "FAIL"
            print_status(level, f"{dataset.upper()} model", "missing")
            missing.append(f"{dataset} model missing")
            continue
        try:
            joblib.load(path)
            print_status("PASS", f"{dataset.upper()} model")
        except Exception as exc:
            print_status("FAIL", f"{dataset.upper()} model", f"{type(exc).__name__}: {exc}")
            missing.append(f"{dataset} model failed to load")


def main() -> int:
    missing: list[str] = []

    missing_dirs = [directory for directory in REQUIRED_DIRS if not exists(directory)]
    if missing_dirs:
        print_status("FAIL", "Required directories", f"missing {missing_dirs}")
        missing.append(f"Required directories: missing {missing_dirs}")
    else:
        print_status("PASS", "Required directories")

    check_group("Cleaned datasets", EXPECTED_FILES["cleaned"], missing, warning_for_job=True)
    check_group("Feature datasets", EXPECTED_FILES["features"], missing, warning_for_job=True)
    check_splits(missing)
    check_model_loads(missing)
    check_group("Important scripts", EXPECTED_FILES["scripts"], missing)
    check_group("Project docs", EXPECTED_FILES["docs"], missing)

    print("\nTRUSTGUARD ML SYSTEM STATUS")
    if missing:
        print("NOT READY")
        print("Missing requirements:")
        for item in missing:
            print(f"- {item}")
        return 1

    print("READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
