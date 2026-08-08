from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Callable

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "cleaned"

SMS_FILE = ROOT / "SMSSpamCollection"
REVIEW_FILE = ROOT / "fake reviews dataset.csv"
URL_FILE = ROOT / "malicious_phish.csv"
EMAIL_FILES = [
    ROOT / "CEAS_08.csv",
    ROOT / "Enron.csv",
    ROOT / "Ling.csv",
    ROOT / "Nazario.csv",
    ROOT / "Nigerian_Fraud.csv",
    ROOT / "phishing_email.csv",
    ROOT / "SpamAssasin.csv",
]

JOB_KEY_COLUMNS = {
    "title",
    "description",
    "requirements",
    "benefits",
    "company_profile",
    "fraudulent",
}


def standardize_column_name(name: object) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[^0-9a-zA-Z]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result.columns = [standardize_column_name(col) for col in result.columns]
    return result


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ")
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_object_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in result.select_dtypes(include=["object"]).columns:
        result[col] = result[col].map(normalize_text)
    return result


def drop_completely_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.replace(r"^\s*$", pd.NA, regex=True)
    return df.loc[~normalized.isna().all(axis=1)].copy()


def print_inspection(name: str, df: pd.DataFrame, target_col: str | None) -> None:
    print(f"\n{'=' * 80}")
    print(f"DATASET: {name}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("Data types:")
    print(df.dtypes.to_string())
    print("Missing values:")
    print(df.isna().sum().to_string())
    print(f"Duplicate records: {int(df.duplicated().sum())}")
    if target_col and target_col in df.columns:
        print(f"Target column: {target_col}")
        print("Target values:")
        print(df[target_col].value_counts(dropna=False).to_string())


def final_summary(
    dataset_name: str,
    original_rows: int,
    cleaned_df: pd.DataFrame,
    duplicates_removed: int,
    missing_values_handled: int,
    target_col: str,
    saved_path: Path,
) -> None:
    classes = []
    if target_col in cleaned_df.columns:
        classes = sorted(map(str, cleaned_df[target_col].dropna().unique().tolist()))

    print(f"\nSUMMARY: {dataset_name}")
    print(f"Original Rows: {original_rows}")
    print(f"Cleaned Rows: {len(cleaned_df)}")
    print(f"Duplicates Removed: {duplicates_removed}")
    print(f"Missing Values Handled: {missing_values_handled}")
    print(f"Target Column: {target_col}")
    print(f"Target Classes: {classes}")
    print(f"Saved File Location: {saved_path}")


def standardize_binary_label(value: object, positive_name: str) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    text = normalize_text(value).lower()
    if text in {"1", "1.0", "spam", "phishing email", "phishing", "fraud", "fake", "deceptive", "cg"}:
        return positive_name
    if text in {"0", "0.0", "ham", "safe email", "safe", "legitimate", "real", "truthful", "or"}:
        return "legitimate"
    return text


def standardize_url_label(value: object) -> str | pd.NA:
    if pd.isna(value):
        return pd.NA
    text = normalize_text(value).lower()
    mapping = {
        "benign": "benign",
        "good": "benign",
        "safe": "benign",
        "phishing": "phishing",
        "phish": "phishing",
        "malware": "malware",
        "malicious": "malware",
        "defacement": "defacement",
        "deface": "defacement",
    }
    return mapping.get(text, text)


def clean_sms(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"], encoding="utf-8")
    print_inspection("SMS Spam Detection", df, "label")
    original_rows = len(df)
    original_missing = int(df.isna().sum().sum())
    original_duplicates = int(df.duplicated().sum())

    cleaned = standardize_columns(df)
    cleaned = drop_completely_empty_rows(cleaned)
    cleaned["text"] = cleaned["text"].map(normalize_text)
    cleaned["clean_text"] = cleaned["text"]
    cleaned["label"] = cleaned["label"].map(lambda value: standardize_binary_label(value, "spam"))
    cleaned = cleaned.dropna(subset=["label"])
    cleaned = cleaned[cleaned["clean_text"] != ""]
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    return cleaned, {
        "name": "SMS Spam Detection",
        "original_rows": original_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": original_missing,
        "target_col": "label",
    }


def clean_reviews(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, encoding="utf-8")
    print_inspection("Fake Review Detection", df, "label")
    original_rows = len(df)
    original_missing = int(df.isna().sum().sum())
    original_duplicates = int(df.duplicated().sum())

    cleaned = standardize_columns(df)
    cleaned = drop_completely_empty_rows(cleaned)
    if "text_" in cleaned.columns:
        cleaned = cleaned.rename(columns={"text_": "text"})
    cleaned = normalize_object_columns(cleaned)
    cleaned["clean_text"] = cleaned["text"].map(normalize_text)
    cleaned["label"] = cleaned["label"].map(lambda value: standardize_binary_label(value, "fake"))
    cleaned = cleaned.dropna(subset=["label"])
    cleaned = cleaned[cleaned["clean_text"] != ""]
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    return cleaned, {
        "name": "Fake Review Detection",
        "original_rows": original_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": original_missing,
        "target_col": "label",
    }


def clean_urls(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, encoding="utf-8")
    print_inspection("Malicious URL Detection", df, "type")
    original_rows = len(df)
    original_missing = int(df.isna().sum().sum())
    original_duplicates = int(df.duplicated().sum())

    cleaned = standardize_columns(df)
    cleaned = drop_completely_empty_rows(cleaned)
    cleaned["url"] = cleaned["url"].map(normalize_text)
    cleaned["original_url"] = cleaned["url"]
    cleaned["type"] = cleaned["type"].map(standardize_url_label)
    cleaned = cleaned.dropna(subset=["url", "type"])
    cleaned = cleaned[(cleaned["url"] != "") & (cleaned["type"] != "")]
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["url"]).reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    return cleaned, {
        "name": "Malicious URL Detection",
        "original_rows": original_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": original_missing,
        "target_col": "type",
    }


def read_email_file(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    df = standardize_columns(df)
    df["source_dataset"] = path.name
    return df


def clean_emails(paths: list[Path]) -> tuple[pd.DataFrame, dict]:
    frames = []
    total_original_rows = 0
    total_missing = 0

    for path in paths:
        df = read_email_file(path)
        target_col = "email_type" if "email_type" in df.columns else "label"
        print_inspection(f"Phishing Email Detection - {path.name}", df, target_col)
        total_original_rows += len(df)
        total_missing += int(df.isna().sum().sum())

        if "unnamed_0" in df.columns:
            df = df.drop(columns=["unnamed_0"])

        if "email_text" in df.columns:
            df["text"] = df["email_text"]
            df["label"] = df["email_type"].map(lambda value: standardize_binary_label(value, "phishing"))
        else:
            for optional in ["sender", "receiver", "date", "subject", "body", "urls"]:
                if optional not in df.columns:
                    df[optional] = ""
            df["subject"] = df["subject"].fillna("")
            df["body"] = df["body"].fillna("")
            df["text"] = (df["subject"].astype(str) + " " + df["body"].astype(str)).map(normalize_text)
            df["label"] = df["label"].map(lambda value: standardize_binary_label(value, "phishing"))

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = drop_completely_empty_rows(combined)
    combined = normalize_object_columns(combined)
    combined["clean_text"] = combined["text"].map(normalize_text)
    combined = combined.dropna(subset=["label"])
    combined = combined[combined["clean_text"] != ""]
    before_dedup = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(combined)

    return combined, {
        "name": "Phishing Email Detection",
        "original_rows": total_original_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": total_missing,
        "target_col": "label",
    }


def find_fake_job_dataset() -> Path | None:
    candidates = []
    for path in ROOT.glob("*.csv"):
        if path.name in {p.name for p in EMAIL_FILES} | {REVIEW_FILE.name, URL_FILE.name}:
            continue
        try:
            cols = set(standardize_column_name(col) for col in pd.read_csv(path, nrows=0).columns)
        except Exception:
            continue
        if len(cols & JOB_KEY_COLUMNS) >= 4:
            candidates.append(path)
    return candidates[0] if candidates else None


def clean_jobs(path: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")
    df = standardize_columns(df)
    target_col = "fraudulent" if "fraudulent" in df.columns else "label"
    print_inspection("Fake Job Detection", df, target_col)
    original_rows = len(df)
    original_missing = int(df.isna().sum().sum())
    original_duplicates = int(df.duplicated().sum())

    cleaned = drop_completely_empty_rows(df)
    useful_text_cols = [
        col
        for col in ["title", "description", "requirements", "benefits", "company_profile"]
        if col in cleaned.columns
    ]
    for col in useful_text_cols:
        cleaned[col] = cleaned[col].map(normalize_text)
    cleaned["clean_text"] = cleaned[useful_text_cols].fillna("").agg(" ".join, axis=1).map(normalize_text)
    cleaned[target_col] = cleaned[target_col].map(lambda value: standardize_binary_label(value, "fake"))
    cleaned = cleaned.dropna(subset=[target_col])
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    return cleaned, {
        "name": "Fake Job Detection",
        "original_rows": original_rows,
        "duplicates_removed": duplicates_removed,
        "missing_values_handled": original_missing,
        "target_col": target_col,
    }


def save_dataset(cleaner: Callable, output_name: str, *args) -> None:
    cleaned, summary = cleaner(*args)
    output_path = CLEAN_DIR / output_name
    cleaned.to_csv(output_path, index=False, encoding="utf-8")
    final_summary(
        summary["name"],
        summary["original_rows"],
        cleaned,
        summary["duplicates_removed"],
        summary["missing_values_handled"],
        summary["target_col"],
        output_path,
    )


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    print("Dataset file mapping:")
    print(f"SMS Spam Detection: {SMS_FILE.name}")
    print("Phishing Email Detection: " + ", ".join(path.name for path in EMAIL_FILES))
    print(f"Malicious URL Detection: {URL_FILE.name}")
    print(f"Fake Review Detection: {REVIEW_FILE.name}")
    job_file = find_fake_job_dataset()
    print(f"Fake Job Detection: {job_file.name if job_file else 'not found in project files'}")
    print("Ignored incomplete download: Unconfirmed 864107.crdownload")

    save_dataset(clean_sms, "sms_clean.csv", SMS_FILE)
    save_dataset(clean_emails, "email_clean.csv", EMAIL_FILES)
    save_dataset(clean_urls, "url_clean.csv", URL_FILE)
    save_dataset(clean_reviews, "reviews_clean.csv", REVIEW_FILE)

    if job_file:
        save_dataset(clean_jobs, "jobs_clean.csv", job_file)
    else:
        print("\nSUMMARY: Fake Job Detection")
        print("Original Rows: 0")
        print("Cleaned Rows: 0")
        print("Duplicates Removed: 0")
        print("Missing Values Handled: 0")
        print("Target Column: not available")
        print("Target Classes: []")
        print("Saved File Location: not created because no fake-job dataset was found")

    expected = ["sms_clean.csv", "email_clean.csv", "url_clean.csv", "reviews_clean.csv"]
    if job_file:
        expected.append("jobs_clean.csv")
    missing = [name for name in expected if not (CLEAN_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Cleaned files missing: {missing}")
    print("\nVerified cleaned CSV files:")
    for name in expected:
        print(CLEAN_DIR / name)


if __name__ == "__main__":
    main()
