from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
EVAL_DIR = REPORT_DIR / "model_evaluation"
RANDOM_STATE = 42


@dataclass
class ModuleConfig:
    name: str
    split_dir: str
    target: str
    text_col: str | None = None
    numeric_cols: list[str] | None = None
    positive_label: str | None = None
    multiclass: bool = False
    model_file: str = ""


MODULES = [
    ModuleConfig("SMS Spam Detection", "sms", "label", "clean_text", positive_label="spam", model_file="sms_pipeline.pkl"),
    ModuleConfig(
        "Phishing Email Detection",
        "email",
        "label",
        "clean_text",
        positive_label="phishing",
        model_file="email_pipeline.pkl",
    ),
    ModuleConfig(
        "Fake Review Detection",
        "review",
        "label",
        "clean_text",
        positive_label="fake",
        model_file="review_pipeline.pkl",
    ),
    ModuleConfig(
        "Malicious URL Detection",
        "url",
        "type",
        numeric_cols=[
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
        ],
        multiclass=True,
        model_file="url_pipeline.pkl",
    ),
    ModuleConfig("Fake Job Detection", "job", "label", "combined_text", positive_label="fake", model_file="job_pipeline.pkl"),
]


def ensure_dirs() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)


def load_splits(config: ModuleConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    base = SPLIT_DIR / config.split_dir
    paths = {name: base / f"{name}.csv" for name in ["train", "validation", "test"]}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        print(f"{config.name}: skipped; missing split files: {missing}")
        return None

    train = pd.read_csv(paths["train"], low_memory=False)
    validation = pd.read_csv(paths["validation"], low_memory=False)
    test = pd.read_csv(paths["test"], low_memory=False)
    print(f"\n{config.name}: train={train.shape}, validation={validation.shape}, test={test.shape}")
    print(f"{config.name}: columns={list(train.columns)}")
    return train, validation, test


def validate_inputs(config: ModuleConfig, train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame) -> None:
    for split_name, df in [("train", train), ("validation", validation), ("test", test)]:
        if df.empty:
            raise ValueError(f"{config.name}: {split_name} split is empty")
        if config.target not in df.columns:
            raise KeyError(f"{config.name}: target column missing in {split_name}: {config.target}")
        if df[config.target].isna().any():
            raise ValueError(f"{config.name}: null target values in {split_name}")
        if config.text_col and config.text_col not in df.columns:
            raise KeyError(f"{config.name}: text column missing in {split_name}: {config.text_col}")
        if config.numeric_cols:
            missing = [col for col in config.numeric_cols if col not in df.columns]
            if missing:
                raise KeyError(f"{config.name}: numeric columns missing in {split_name}: {missing}")


def text_preprocessor(max_features: int) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
                "clean_text",
            )
        ],
        remainder="drop",
    )


def numeric_preprocessor(numeric_cols: list[str], scale: bool) -> ColumnTransformer:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([("numeric", Pipeline(steps), numeric_cols)], remainder="drop")


def build_text_models(config: ModuleConfig) -> dict[str, Pipeline]:
    max_features = 30000 if config.split_dir in {"sms", "review"} else 50000
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
    svm = LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)
    nb = MultinomialNB()
    return {
        "Logistic Regression": Pipeline([("features", text_preprocessor(max_features)), ("model", lr)]),
        "Linear SVM": Pipeline([("features", text_preprocessor(max_features)), ("model", svm)]),
        "Multinomial Naive Bayes": Pipeline([("features", text_preprocessor(max_features)), ("model", nb)]),
    }


def optional_xgboost_model() -> Any | None:
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    except Exception as exc:
        print(f"XGBoost unavailable, skipping XGBoost: {exc}")
        return None


def build_url_models(config: ModuleConfig) -> dict[str, Pipeline]:
    assert config.numeric_cols is not None
    models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            [
                ("features", numeric_preprocessor(config.numeric_cols, scale=True)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("features", numeric_preprocessor(config.numeric_cols, scale=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=120,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }
    xgb = optional_xgboost_model()
    if xgb is not None:
        models["XGBoost"] = Pipeline([("features", numeric_preprocessor(config.numeric_cols, scale=False)), ("model", xgb)])
    return models


def metrics_for(config: ModuleConfig, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    labels = sorted(pd.Series(y_true).dropna().unique().tolist())
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if config.multiclass:
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "labels": labels,
            "confusion_matrix": cm,
            "report": classification_report(y_true, y_pred, zero_division=0),
        }

    pos_label = config.positive_label
    if pos_label not in labels:
        pos_label = labels[-1]
    false_negative_rate = None
    if pos_label in labels:
        pos_index = labels.index(pos_label)
        fn = cm[pos_index, :].sum() - cm[pos_index, pos_index]
        positives = cm[pos_index, :].sum()
        false_negative_rate = float(fn / positives) if positives else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0),
        "false_negative_rate": false_negative_rate,
        "labels": labels,
        "confusion_matrix": cm,
        "report": classification_report(y_true, y_pred, zero_division=0),
    }


def selection_key(config: ModuleConfig, metrics: dict[str, Any]) -> tuple:
    if config.multiclass:
        return (metrics["f1"], metrics["recall"], metrics["precision"], metrics["accuracy"])
    fnr = metrics.get("false_negative_rate")
    return (metrics["f1"], metrics["recall"], metrics["precision"], -(fnr if fnr is not None else 1.0), metrics["accuracy"])


def save_confusion_matrix(config: ModuleConfig, metrics: dict[str, Any], stage: str) -> Path:
    safe_name = config.split_dir
    output_path = EVAL_DIR / f"{safe_name}_{stage}_confusion_matrix.png"
    disp = ConfusionMatrixDisplay(confusion_matrix=metrics["confusion_matrix"], display_labels=metrics["labels"])
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"{config.name} - {stage.title()} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def train_module(config: ModuleConfig) -> dict[str, Any] | None:
    loaded = load_splits(config)
    if loaded is None:
        return None
    train, validation, test = loaded
    validate_inputs(config, train, validation, test)

    X_train = train.drop(columns=[config.target])
    y_train = train[config.target]
    X_validation = validation.drop(columns=[config.target])
    y_validation = validation[config.target]
    X_test = test.drop(columns=[config.target])
    y_test = test[config.target]

    models = build_url_models(config) if config.multiclass else build_text_models(config)
    validation_results = []
    failed_models = []
    best_name = ""
    best_pipeline: Pipeline | None = None
    best_metrics: dict[str, Any] | None = None

    for model_name, pipeline in models.items():
        print(f"{config.name}: training {model_name}")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipeline.fit(X_train, y_train)
            pred = pipeline.predict(X_validation)
            metrics = metrics_for(config, y_validation, pred)
            validation_results.append({"model": model_name, **metrics})
            print(
                f"{config.name}: {model_name} validation "
                f"acc={metrics['accuracy']:.4f} prec={metrics['precision']:.4f} "
                f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}"
            )
            if best_metrics is None or selection_key(config, metrics) > selection_key(config, best_metrics):
                best_name = model_name
                best_pipeline = pipeline
                best_metrics = metrics
        except Exception as exc:
            failed_models.append({"model": model_name, "error": str(exc)})
            print(f"{config.name}: {model_name} failed: {exc}")

    if best_pipeline is None or best_metrics is None:
        raise RuntimeError(f"{config.name}: no model trained successfully")

    test_pred = best_pipeline.predict(X_test)
    test_metrics = metrics_for(config, y_test, test_pred)
    model_path = MODEL_DIR / config.model_file
    joblib.dump(best_pipeline, model_path)
    loaded_pipeline = joblib.load(model_path)

    inference_input = make_inference_example(config)
    inference_prediction = loaded_pipeline.predict(inference_input).tolist()
    validation_cm_path = save_confusion_matrix(config, best_metrics, "validation")
    test_cm_path = save_confusion_matrix(config, test_metrics, "test")

    print(
        f"{config.name}: selected {best_name}; test "
        f"acc={test_metrics['accuracy']:.4f} prec={test_metrics['precision']:.4f} "
        f"recall={test_metrics['recall']:.4f} f1={test_metrics['f1']:.4f}"
    )
    print(f"{config.name}: saved {model_path}")
    print(f"{config.name}: reload inference prediction={inference_prediction}")

    return {
        "module": config.name,
        "selected_model": best_name,
        "validation_results": validation_results,
        "validation_metrics": best_metrics,
        "test_metrics": test_metrics,
        "model_path": model_path,
        "failed_models": failed_models,
        "inference_input": inference_input.to_dict(orient="records"),
        "inference_prediction": inference_prediction,
        "validation_cm_path": validation_cm_path,
        "test_cm_path": test_cm_path,
    }


def make_inference_example(config: ModuleConfig) -> pd.DataFrame:
    if config.split_dir == "sms":
        return pd.DataFrame({"clean_text": ["Urgent: claim your account reward now by calling the support number!"]})
    if config.split_dir == "email":
        return pd.DataFrame({"clean_text": ["Security alert: verify your mailbox password at https://example-login.test immediately."]})
    if config.split_dir == "review":
        return pd.DataFrame({"clean_text": ["The product arrived quickly and worked as expected after two weeks of use."]})
    if config.split_dir == "url":
        return pd.DataFrame(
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
        )
    return pd.DataFrame({"combined_text": ["Software engineer role with salary, requirements, and company details."]})


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def write_report(results: list[dict[str, Any]], skipped: list[str]) -> Path:
    report_path = REPORT_DIR / "model_results.md"
    lines = [
        "# TrustGuard AI Model Results",
        "",
        "All learned transformations were fitted on training data only. Model selection used validation data only. Final test metrics were computed once for each selected model.",
        "",
        "## Validation Comparison",
        "",
        "| Module | Model | Accuracy | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for result in results:
        for row in result["validation_results"]:
            lines.append(
                f"| {result['module']} | {row['model']} | {format_metric(row['accuracy'])} | "
                f"{format_metric(row['precision'])} | {format_metric(row['recall'])} | {format_metric(row['f1'])} |"
            )

    lines.extend(["", "## Selected Models", ""])
    for result in results:
        tm = result["test_metrics"]
        lines.extend(
            [
                f"### {result['module']}",
                "",
                f"Selected Model: **{result['selected_model']}**",
                "",
                f"Saved Pipeline: `{result['model_path']}`",
                "",
                f"Validation Confusion Matrix: `{result['validation_cm_path']}`",
                "",
                f"Test Confusion Matrix: `{result['test_cm_path']}`",
                "",
                "| Test Accuracy | Test Precision | Test Recall | Test F1 |",
                "|---:|---:|---:|---:|",
                f"| {format_metric(tm['accuracy'])} | {format_metric(tm['precision'])} | {format_metric(tm['recall'])} | {format_metric(tm['f1'])} |",
                "",
                "Test classification report:",
                "",
                "```text",
                tm["report"],
                "```",
                "",
            ]
        )

    if skipped:
        lines.extend(["## Skipped Modules", ""])
        for item in skipped:
            lines.append(f"- {item}")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    ensure_dirs()
    results = []
    skipped = []
    for config in MODULES:
        result = train_module(config)
        if result is None:
            skipped.append(f"{config.name}: missing split data under data/splits/{config.split_dir}")
        else:
            results.append(result)

    report_path = write_report(results, skipped)
    print(f"\nReport saved: {report_path}")

    expected_models = [MODEL_DIR / config.model_file for config in MODULES]
    existing_models = [path for path in expected_models if path.exists()]
    missing_models = [path for path in expected_models if not path.exists()]
    print("\nModel file verification:")
    for path in existing_models:
        joblib.load(path)
        print(f"load OK: {path}")
    for path in missing_models:
        print(f"missing: {path}")

    print("\nInference checks:")
    for result in results:
        print(
            f"{result['module']}: input={json.dumps(result['inference_input'])} "
            f"prediction={result['inference_prediction']}"
        )

    if missing_models:
        print("\nWarnings:")
        print("Not all five production model files exist because one or more required split datasets are missing.")
        for item in skipped:
            print(item)


if __name__ == "__main__":
    main()
