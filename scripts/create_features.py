from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data" / "cleaned"
FEATURE_DIR = ROOT / "data" / "features"


URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+|[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/\S*)?")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IP_PATTERN = re.compile(
    r"(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)"
)
SPECIAL_PATTERN = re.compile(r"[^A-Za-z0-9\s]")
HTML_PATTERN = re.compile(r"<[^>]+>|&(?:[a-zA-Z]+|#\d+|#x[0-9a-fA-F]+);")
SENTENCE_PATTERN = re.compile(r"[.!?]+")


def safe_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str)


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def lexical_diversity(text: str) -> float:
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def uppercase_ratio(text: str) -> float:
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for char in letters if char.isupper()) / len(letters)


def add_common_text_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    text = safe_text(df[text_col])
    result = df.copy()
    result["text_length"] = text.str.len()
    result["word_count"] = text.map(count_words)
    result["digit_count"] = text.str.count(r"\d")
    result["uppercase_count"] = text.map(lambda value: sum(1 for char in value if char.isupper()))
    result["special_character_count"] = text.str.count(SPECIAL_PATTERN.pattern)
    result["exclamation_count"] = text.str.count("!")
    return result


def summarize(
    dataset: str,
    df: pd.DataFrame,
    original_features: list[str],
    new_features: list[str],
    target_col: str,
    output_path: Path,
) -> None:
    print(f"\nSUMMARY: {dataset}")
    print(f"Number of Records: {len(df)}")
    print(f"Target Column: {target_col}")
    print(f"Original Features: {original_features}")
    print(f"New Features Created: {new_features}")
    print(f"Output File: {output_path}")
    print("Generated feature data types:")
    print(df[new_features].dtypes.to_string())
    null_counts = df[new_features + [target_col]].isna().sum()
    unexpected_nulls = null_counts[null_counts > 0]
    print(f"Unexpected Null Values: {unexpected_nulls.to_dict()}")
    if df.empty:
        raise ValueError(f"{dataset} became empty after feature extraction")
    if target_col not in df.columns:
        raise KeyError(f"{dataset} target column missing: {target_col}")


def save_features(df: pd.DataFrame, output_name: str) -> Path:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FEATURE_DIR / output_name
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def sms_features() -> None:
    path = CLEAN_DIR / "sms_clean.csv"
    df = pd.read_csv(path)
    print(f"\nINSPECT SMS: shape={df.shape}, columns={list(df.columns)}")
    original_features = list(df.columns)

    text_col = "clean_text"
    result = add_common_text_features(df, text_col)
    text = safe_text(result[text_col])
    result["url_count"] = text.str.count(URL_PATTERN.pattern)

    new_features = [
        "text_length",
        "word_count",
        "digit_count",
        "uppercase_count",
        "special_character_count",
        "exclamation_count",
        "url_count",
    ]
    output_path = save_features(result, "sms_features.csv")
    summarize("SMS Spam Dataset", result, original_features, new_features, "label", output_path)


def email_features() -> None:
    path = CLEAN_DIR / "email_clean.csv"
    df = pd.read_csv(path, low_memory=False)
    print(f"\nINSPECT EMAIL: shape={df.shape}, columns={list(df.columns)}")
    original_features = list(df.columns)

    text_col = "clean_text"
    result = add_common_text_features(df, text_col)
    text = safe_text(result[text_col])
    result["url_count"] = text.str.count(URL_PATTERN.pattern)
    result["email_address_count"] = text.str.count(EMAIL_PATTERN.pattern)
    result["html_present"] = text.str.contains(HTML_PATTERN, regex=True).astype(int)

    new_features = [
        "text_length",
        "word_count",
        "url_count",
        "email_address_count",
        "digit_count",
        "uppercase_count",
        "exclamation_count",
        "html_present",
    ]
    output_path = save_features(result, "email_features.csv")
    summarize("Phishing Email Dataset", result, original_features, new_features, "label", output_path)


def review_features() -> None:
    path = CLEAN_DIR / "reviews_clean.csv"
    df = pd.read_csv(path)
    print(f"\nINSPECT REVIEWS: shape={df.shape}, columns={list(df.columns)}")
    original_features = list(df.columns)

    text_col = "clean_text"
    text = safe_text(df[text_col])
    result = df.copy()
    result["review_length"] = text.str.len()
    result["word_count"] = text.map(count_words)
    result["sentence_count"] = text.map(lambda value: max(1, len(SENTENCE_PATTERN.findall(value))) if value else 0)
    result["exclamation_count"] = text.str.count("!")
    result["uppercase_ratio"] = text.map(uppercase_ratio)
    result["lexical_diversity"] = text.map(lexical_diversity)

    new_features = [
        "review_length",
        "word_count",
        "sentence_count",
        "exclamation_count",
        "uppercase_ratio",
        "lexical_diversity",
    ]
    output_path = save_features(result, "review_features.csv")
    summarize("Fake Review Dataset", result, original_features, new_features, "label", output_path)


def parse_url_parts(raw_url: str):
    value = str(raw_url).strip()
    candidate = value if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", value) else f"//{value}"
    try:
        parsed = urlsplit(candidate)
        netloc = parsed.netloc
        path = parsed.path or ""
        query = parsed.query or ""
        fragment = parsed.fragment or ""
        scheme = parsed.scheme.lower()
    except ValueError:
        scheme = ""
        before_fragment = value.split("#", 1)
        fragment = before_fragment[1] if len(before_fragment) > 1 else ""
        before_query = before_fragment[0].split("?", 1)
        query = before_query[1] if len(before_query) > 1 else ""
        host_and_path = before_query[0]
        host = host_and_path.split("/", 1)[0]
        netloc = host
        path = "/" + host_and_path.split("/", 1)[1] if "/" in host_and_path else ""
    host = netloc.split("@")[-1].split(":")[0].strip("[]").lower()
    labels = [part for part in host.split(".") if part]
    subdomain_count = max(0, len(labels) - 2)
    return value, scheme, host, path, query, fragment, subdomain_count


def url_features() -> None:
    path = CLEAN_DIR / "url_clean.csv"
    df = pd.read_csv(path)
    print(f"\nINSPECT URL: shape={df.shape}, columns={list(df.columns)}")
    original_features = list(df.columns)

    result = df.copy()
    parts = safe_text(result["url"]).map(parse_url_parts)
    result["url_length"] = parts.map(lambda item: len(item[0]))
    result["domain_length"] = parts.map(lambda item: len(item[2]))
    result["path_length"] = parts.map(lambda item: len(item[3]))
    result["query_length"] = parts.map(lambda item: len(item[4]))
    result["dot_count"] = safe_text(result["url"]).str.count(r"\.")
    result["hyphen_count"] = safe_text(result["url"]).str.count("-")
    result["digit_count"] = safe_text(result["url"]).str.count(r"\d")
    result["special_character_count"] = safe_text(result["url"]).str.count(SPECIAL_PATTERN.pattern)
    result["subdomain_count"] = parts.map(lambda item: item[6])
    result["uses_https"] = parts.map(lambda item: int(item[1] == "https"))
    result["has_ip_address"] = parts.map(lambda item: int(bool(IP_PATTERN.fullmatch(item[2]))))
    result["has_query"] = parts.map(lambda item: int(bool(item[4])))
    result["has_fragment"] = parts.map(lambda item: int(bool(item[5])))

    new_features = [
        "url_length",
        "domain_length",
        "path_length",
        "query_length",
        "dot_count",
        "hyphen_count",
        "digit_count",
        "special_character_count",
        "subdomain_count",
        "uses_https",
        "has_ip_address",
        "has_query",
        "has_fragment",
    ]
    output_path = save_features(result, "url_features.csv")
    summarize("Malicious URL Dataset", result, original_features, new_features, "type", output_path)
    print("URL Network Requests: 0")


def job_features() -> None:
    path = CLEAN_DIR / "jobs_clean.csv"
    if not path.exists():
        print("\nSUMMARY: Fake Job Dataset")
        print("Number of Records: 0")
        print("Target Column: not available")
        print("Original Features: []")
        print("New Features Created: []")
        print("Output File: not created because data/cleaned/jobs_clean.csv does not exist")
        return

    df = pd.read_csv(path)
    print(f"\nINSPECT JOBS: shape={df.shape}, columns={list(df.columns)}")
    original_features = list(df.columns)
    result = df.copy()

    text_cols = [
        col
        for col in ["title", "company_profile", "description", "requirements", "benefits"]
        if col in result.columns
    ]
    if text_cols:
        result["combined_text"] = result[text_cols].fillna("").astype(str).agg(" ".join, axis=1).str.replace(
            r"\s+", " ", regex=True
        ).str.strip()
    else:
        result["combined_text"] = ""

    combined = safe_text(result["combined_text"])
    result["text_length"] = combined.str.len()
    result["word_count"] = combined.map(count_words)
    for col in ["description", "requirements", "benefits"]:
        result[f"{col}_length"] = safe_text(result[col]).str.len() if col in result.columns else 0

    structured = [
        col
        for col in [
            "telecommuting",
            "has_company_logo",
            "has_questions",
            "employment_type",
            "required_experience",
            "required_education",
        ]
        if col in result.columns
    ]
    target_col = "fraudulent" if "fraudulent" in result.columns else "label"
    new_features = [
        "combined_text",
        "text_length",
        "word_count",
        "description_length",
        "requirements_length",
        "benefits_length",
    ] + structured
    output_path = save_features(result, "job_features.csv")
    summarize("Fake Job Dataset", result, original_features, new_features, target_col, output_path)


def verify_outputs(expected: list[str]) -> None:
    missing = [name for name in expected if not (FEATURE_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing feature files: {missing}")
    print("\nVerified feature CSV files:")
    for name in expected:
        path = FEATURE_DIR / name
        rows = sum(1 for _ in open(path, encoding="utf-8")) - 1
        print(f"{path} rows={rows}")


def main() -> None:
    sms_features()
    email_features()
    url_features()
    review_features()
    job_features()

    expected = ["sms_features.csv", "email_features.csv", "url_features.csv", "review_features.csv"]
    if (CLEAN_DIR / "jobs_clean.csv").exists():
        expected.append("job_features.csv")
    verify_outputs(expected)


if __name__ == "__main__":
    main()
