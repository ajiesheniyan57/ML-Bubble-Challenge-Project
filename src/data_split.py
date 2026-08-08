from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / "data" / "features"
SPLIT_DIR = ROOT / "data" / "splits"
RANDOM_STATE = 42


DATASETS = {
    "sms": {
        "file": "sms_features.csv",
        "target_candidates": ["label"],
        "key_candidates": ["clean_text", "text"],
    },
    "email": {
        "file": "email_features.csv",
        "target_candidates": ["label"],
        "key_candidates": ["clean_text", "text", "body"],
    },
    "url": {
        "file": "url_features.csv",
        "target_candidates": ["type", "label"],
        "key_candidates": ["url", "original_url"],
    },
    "review": {
        "file": "review_features.csv",
        "target_candidates": ["label"],
        "key_candidates": ["clean_text", "text"],
    },
    "job": {
        "file": "job_features.csv",
        "target_candidates": ["fraudulent", "label"],
        "key_candidates": ["combined_text", "description", "title"],
    },
}


def find_column(columns: list[str], candidates: list[str], dataset: str, role: str) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise KeyError(f"{dataset}: could not find {role}; candidates={candidates}, columns={columns}")


def stable_row_hash(df: pd.DataFrame) -> pd.Series:
    values = pd.util.hash_pandas_object(df.astype(str), index=False).astype(str)
    return values.map(lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest())


def can_stratify(labels: pd.Series, dataset: str) -> bool:
    counts = labels.value_counts(dropna=False)
    too_small = counts[counts < 2]
    if not too_small.empty:
        print(f"{dataset}: stratification not possible; classes with too few groups: {too_small.to_dict()}")
        return False
    return True


def grouped_stratified_split(
    df: pd.DataFrame,
    target_col: str,
    key_col: str,
    dataset: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["_split_key"] = work[key_col].fillna("").astype(str)
    empty_keys = work["_split_key"].str.strip() == ""
    if empty_keys.any():
        work.loc[empty_keys, "_split_key"] = stable_row_hash(work.loc[empty_keys].drop(columns=["_split_key"]))

    group_labels = (
        work.groupby("_split_key", sort=False)[target_col]
        .agg(lambda values: values.value_counts(dropna=False).idxmax())
        .reset_index(name=target_col)
    )
    group_ids = group_labels["_split_key"]
    labels = group_labels[target_col]
    stratify_first = labels if can_stratify(labels, dataset) else None

    train_groups, temp_groups, _, temp_labels = train_test_split(
        group_ids,
        labels,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=stratify_first,
    )

    stratify_second = temp_labels if can_stratify(temp_labels, f"{dataset} validation/test") else None
    validation_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=stratify_second,
    )

    train = work[work["_split_key"].isin(set(train_groups))].drop(columns=["_split_key"]).copy()
    validation = work[work["_split_key"].isin(set(validation_groups))].drop(columns=["_split_key"]).copy()
    test = work[work["_split_key"].isin(set(test_groups))].drop(columns=["_split_key"]).copy()
    return train, validation, test


def validate_splits(
    dataset: str,
    original: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    target_col: str,
    key_col: str,
    output_dir: Path,
) -> None:
    for split_name, split_df in splits.items():
        path = output_dir / f"{split_name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{dataset}: missing split file {path}")
        if split_df.empty:
            raise ValueError(f"{dataset}: {split_name} split is empty")
        if target_col not in split_df.columns:
            raise KeyError(f"{dataset}: target column missing from {split_name}: {target_col}")
        if split_df[target_col].isna().any():
            raise ValueError(f"{dataset}: null target values found in {split_name}")

    total_split_rows = sum(len(split_df) for split_df in splits.values())
    if total_split_rows != len(original):
        raise ValueError(
            f"{dataset}: row count mismatch; original={len(original)}, split_total={total_split_rows}"
        )

    key_sets = {
        split_name: set(split_df[key_col].fillna("").astype(str))
        for split_name, split_df in splits.items()
    }
    overlaps = {
        "train_validation": key_sets["train"] & key_sets["validation"],
        "train_test": key_sets["train"] & key_sets["test"],
        "validation_test": key_sets["validation"] & key_sets["test"],
    }
    overlap_counts = {name: len(values) for name, values in overlaps.items() if values}
    if overlap_counts:
        raise ValueError(f"{dataset}: duplicate sample keys across splits: {overlap_counts}")


def print_duplicate_report(df: pd.DataFrame, key_col: str, dataset: str) -> None:
    exact_duplicates = int(df.duplicated().sum())
    key_duplicates = int(df[key_col].fillna("").astype(str).duplicated().sum())
    print(f"{dataset}: exact duplicate records before split = {exact_duplicates}")
    print(f"{dataset}: duplicate {key_col} values before split = {key_duplicates}")


def save_split(split_df: pd.DataFrame, output_dir: Path, split_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_csv(output_dir / f"{split_name}.csv", index=False, encoding="utf-8")


def split_dataset(dataset: str, config: dict) -> dict | None:
    path = FEATURE_DIR / config["file"]
    if not path.exists():
        print(f"{dataset}: skipped because feature file does not exist: {path}")
        return None

    df = pd.read_csv(path, low_memory=False)
    print(f"\nINSPECT {dataset}: shape={df.shape}, columns={list(df.columns)}")
    if df.empty:
        raise ValueError(f"{dataset}: feature dataset is empty")

    target_col = find_column(list(df.columns), config["target_candidates"], dataset, "target column")
    key_col = find_column(list(df.columns), config["key_candidates"], dataset, "sample key column")
    if df[target_col].isna().any():
        raise ValueError(f"{dataset}: target column has null values before split")

    print(f"{dataset}: target column = {target_col}")
    print(f"{dataset}: sample key column for leakage checks = {key_col}")
    print(f"{dataset}: original class distribution = {df[target_col].value_counts().to_dict()}")
    print_duplicate_report(df, key_col, dataset)

    train, validation, test = grouped_stratified_split(df, target_col, key_col, dataset)
    splits = {"train": train, "validation": validation, "test": test}

    output_dir = SPLIT_DIR / dataset
    for split_name, split_df in splits.items():
        save_split(split_df, output_dir, split_name)

    validate_splits(dataset, df, splits, target_col, key_col, output_dir)

    distributions = {
        split_name: split_df[target_col].value_counts().to_dict()
        for split_name, split_df in splits.items()
    }
    return {
        "dataset": dataset,
        "total": len(df),
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "target_col": target_col,
        "distributions": distributions,
    }


def print_final_summary(results: list[dict]) -> None:
    print("\nFINAL SPLIT SUMMARY")
    print("Dataset | Total | Train | Validation | Test")
    for result in results:
        print(
            f"{result['dataset']} | {result['total']} | {result['train']} | "
            f"{result['validation']} | {result['test']}"
        )

    print("\nCLASS DISTRIBUTIONS")
    for result in results:
        print(f"\n{result['dataset'].upper()} ({result['target_col']})")
        for split_name in ["train", "validation", "test"]:
            print(f"{split_name.capitalize()}:")
            for label, count in result["distributions"][split_name].items():
                print(f"{label}: {count}")


def verify_expected_files(results: list[dict]) -> None:
    expected = []
    for result in results:
        for split_name in ["train", "validation", "test"]:
            expected.append(SPLIT_DIR / result["dataset"] / f"{split_name}.csv")

    missing = [path for path in expected if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing split files: {missing}")

    print("\nVerified split files:")
    for path in expected:
        rows = sum(1 for _ in open(path, encoding="utf-8")) - 1
        print(f"{path} rows={rows}")


def main() -> None:
    results = []
    for dataset, config in DATASETS.items():
        result = split_dataset(dataset, config)
        if result is not None:
            results.append(result)

    print_final_summary(results)
    verify_expected_files(results)

    expected_all = len(DATASETS) * 3
    actual = len(results) * 3
    if actual != expected_all:
        print(
            f"\nCreated {actual} split files. Expected {expected_all}, but missing datasets were skipped "
            "because their feature files do not exist."
        )


if __name__ == "__main__":
    main()
