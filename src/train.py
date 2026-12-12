"""Leakage-free model training and evaluation pipeline for TumorInsight.

Compares DummyClassifier, Logistic Regression, Random Forest, and Gradient Boosting
using only non-diagnostic imaging/demographic features: age_years, breast_density,
laterality, mammography_type, and mammography_view. Uses stratified patient-grouped
splitting and training-only preprocessing and class imbalance handling.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_cleaned.csv"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
NUMERIC_FEATURES = ["age_years"]
CATEGORICAL_FEATURES = [
    "breast_density",
    "laterality",
    "mammography_type",
    "mammography_view",
]
ALLOWED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
GROUP_COLUMN = "patient_id"
TARGET_COLUMN = "is_cancer"

LEAKAGE_COLUMNS = frozenset(
    {
        "birads_category",
        "icd11_code",
        "has_icd11_code",
        "ground_truth_report",
        "has_ground_truth_report",
        "cancer_label",
        "sample_id",
        "sample_type_id",
        "patient_id",
        "is_cancer",
    }
)


def load_training_dataset(
    input_path: Path = DEFAULT_INPUT_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load cleaned metadata and return strictly allowlisted features, target, and groups."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {input_path}\n"
            "Setup instructions:\n"
            "  1. Place raw metadata at data/raw/imdb_metadata.csv\n"
            "  2. Run: python src/preprocess.py\n"
            "  3. Re-run: python src/train.py"
        )

    df = pd.read_csv(input_path)
    required = set(ALLOWED_FEATURES) | {GROUP_COLUMN, TARGET_COLUMN}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in cleaned dataset: {missing}")

    X = df[ALLOWED_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    groups = df[GROUP_COLUMN].astype(str).copy()

    # Enforce strict leakage guard
    overlap = set(X.columns) & LEAKAGE_COLUMNS
    if overlap:
        raise RuntimeError(f"Diagnostic/identifier leakage detected in feature matrix: {overlap}")

    return X, y, groups


def make_patient_grouped_split(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a stratified, patient-disjoint train/test split using StratifiedGroupKFold."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    train_patients = set(groups.iloc[train_idx])
    test_patients = set(groups.iloc[test_idx])
    if not train_patients.isdisjoint(test_patients):
        raise RuntimeError("Patient overlap detected between train and test splits.")

    return train_idx, test_idx


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Create a training-only preprocessing transformer for numeric and categorical features."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), NUMERIC_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model_specs(random_state: int = RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Define candidate model pipelines and whether they require balanced sample_weight."""
    return {
        "dummy_classifier": {
            "display_name": "DummyClassifier (Stratified)",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    ("classifier", DummyClassifier(strategy="stratified", random_state=random_state)),
                ]
            ),
            "use_balanced_sample_weight": False,
        },
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    (
                        "classifier",
                        LogisticRegression(
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "use_balanced_sample_weight": False,
        },
        "random_forest": {
            "display_name": "Random Forest",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=8,
                            min_samples_leaf=10,
                            class_weight="balanced_subsample",
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "use_balanced_sample_weight": False,
        },
        "gradient_boosting": {
            "display_name": "Gradient Boosting",
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    (
                        "classifier",
                        GradientBoostingClassifier(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=3,
                            min_samples_leaf=20,
                            subsample=0.8,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            "use_balanced_sample_weight": True,
        },
    }


def _fit_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    use_balanced_sample_weight: bool,
) -> Pipeline:
    """Fit pipeline on training data with optional training-only balanced sample weights."""
    if use_balanced_sample_weight:
        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
        pipeline.fit(X_train, y_train, classifier__sample_weight=sample_weight)
    else:
        pipeline.fit(X_train, y_train)
    return pipeline


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Compute precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_with_patient_cv(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run patient-grouped stratified CV inside training split with training-only imbalance handling."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_metrics: list[dict[str, Any]] = []
    oof_true: list[np.ndarray] = []
    oof_pred: list[np.ndarray] = []
    oof_prob: list[np.ndarray] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train, groups_train)):
        tr_pts = set(groups_train.iloc[tr_idx])
        val_pts = set(groups_train.iloc[val_idx])
        if not tr_pts.isdisjoint(val_pts):
            raise RuntimeError(f"Patient leakage in CV fold {fold_idx}.")

        spec = build_model_specs(random_state=random_state)[model_name]
        pipe = _fit_pipeline(
            spec["pipeline"],
            X_train.iloc[tr_idx],
            y_train.iloc[tr_idx],
            use_balanced_sample_weight=spec["use_balanced_sample_weight"],
        )

        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx].to_numpy()
        y_pred = pipe.predict(X_val)
        y_prob = pipe.predict_proba(X_val)[:, 1]

        metrics = compute_binary_metrics(y_val, y_pred, y_prob)
        metrics["fold"] = fold_idx
        metrics["val_images"] = int(len(y_val))
        metrics["val_patients"] = int(len(val_pts))
        metrics["val_positive_rate"] = round(float(y_val.mean()), 4)
        fold_metrics.append(metrics)

        oof_true.append(y_val)
        oof_pred.append(y_pred)
        oof_prob.append(y_prob)

    summary: dict[str, Any] = {}
    for metric_key in ("precision", "recall", "f1", "roc_auc", "pr_auc"):
        vals = [m[metric_key] for m in fold_metrics]
        summary[f"{metric_key}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"{metric_key}_std"] = round(float(np.std(vals, ddof=1)), 4)

    oof_metrics = compute_binary_metrics(
        np.concatenate(oof_true),
        np.concatenate(oof_pred),
        np.concatenate(oof_prob),
    )
    summary["oof_overall"] = oof_metrics
    summary["folds"] = fold_metrics
    return summary


def run_training_pipeline(
    input_path: Path = DEFAULT_INPUT_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Train, cross-validate, evaluate on held-out patient split, and save artifacts."""
    X, y, groups = load_training_dataset(input_path)
    train_idx, test_idx = make_patient_grouped_split(X, y, groups, n_splits=5, random_state=RANDOM_STATE)

    X_train, y_train, groups_train = X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx]
    X_test, y_test, groups_test = X.iloc[test_idx], y.iloc[test_idx], groups.iloc[test_idx]

    models_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    split_summary = {
        "train_images": int(len(X_train)),
        "train_patients": int(groups_train.nunique()),
        "train_positive_images": int(y_train.sum()),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_images": int(len(X_test)),
        "test_patients": int(groups_test.nunique()),
        "test_positive_images": int(y_test.sum()),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "patient_overlap_count": int(len(set(groups_train) & set(groups_test))),
    }

    specs = build_model_specs(random_state=RANDOM_STATE)
    results: dict[str, Any] = {}
    cv_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    saved_models: dict[str, str] = {}

    for model_name, spec in specs.items():
        cv_summary = evaluate_with_patient_cv(
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            groups_train=groups_train,
            n_splits=5,
            random_state=RANDOM_STATE,
        )

        final_pipe = _fit_pipeline(
            spec["pipeline"],
            X_train,
            y_train,
            use_balanced_sample_weight=spec["use_balanced_sample_weight"],
        )
        y_test_pred = final_pipe.predict(X_test)
        y_test_prob = final_pipe.predict_proba(X_test)[:, 1]
        test_metrics = compute_binary_metrics(y_test.to_numpy(), y_test_pred, y_test_prob)

        model_path = models_dir / f"{model_name}.joblib"
        joblib.dump(final_pipe, model_path)
        saved_models[model_name] = str(model_path)

        results[model_name] = {
            "display_name": spec["display_name"],
            "cv_5fold": cv_summary,
            "held_out_test": test_metrics,
        }

        cv_rows.append(
            {
                "model": spec["display_name"],
                "precision_mean": cv_summary["precision_mean"],
                "precision_std": cv_summary["precision_std"],
                "recall_mean": cv_summary["recall_mean"],
                "recall_std": cv_summary["recall_std"],
                "f1_mean": cv_summary["f1_mean"],
                "f1_std": cv_summary["f1_std"],
                "roc_auc_mean": cv_summary["roc_auc_mean"],
                "roc_auc_std": cv_summary["roc_auc_std"],
                "pr_auc_mean": cv_summary["pr_auc_mean"],
                "pr_auc_std": cv_summary["pr_auc_std"],
                "oof_tn": cv_summary["oof_overall"]["confusion_matrix"]["tn"],
                "oof_fp": cv_summary["oof_overall"]["confusion_matrix"]["fp"],
                "oof_fn": cv_summary["oof_overall"]["confusion_matrix"]["fn"],
                "oof_tp": cv_summary["oof_overall"]["confusion_matrix"]["tp"],
            }
        )
        test_rows.append(
            {
                "model": spec["display_name"],
                "precision": test_metrics["precision"],
                "recall": test_metrics["recall"],
                "f1": test_metrics["f1"],
                "roc_auc": test_metrics["roc_auc"],
                "pr_auc": test_metrics["pr_auc"],
                "tn": test_metrics["confusion_matrix"]["tn"],
                "fp": test_metrics["confusion_matrix"]["fp"],
                "fn": test_metrics["confusion_matrix"]["fn"],
                "tp": test_metrics["confusion_matrix"]["tp"],
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values(by="roc_auc_mean", ascending=False)
    test_df = pd.DataFrame(test_rows).sort_values(by="roc_auc", ascending=False)
    cv_csv_path = tables_dir / "model_comparison_cv.csv"
    test_csv_path = tables_dir / "model_comparison_test.csv"
    cv_df.to_csv(cv_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)

    evaluation_payload = {
        "features_used": ALLOWED_FEATURES,
        "excluded_leakage_columns": sorted(LEAKAGE_COLUMNS),
        "splitting_strategy": "Outer 5-fold StratifiedGroupKFold (80% train / 20% test) + Inner 5-fold StratifiedGroupKFold CV",
        "imbalance_handling": "Training-only balanced class_weight / sample_weight (no validation/test resampling)",
        "split_summary": split_summary,
        "models": results,
        "saved_models": saved_models,
    }

    eval_json_path = output_dir / "model_evaluation_summary.json"
    eval_json_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")

    metadata_path = models_dir / "model_metadata.json"
    metadata_path.write_text(
        json.dumps(
            {
                "features_used": ALLOWED_FEATURES,
                "numeric_features": NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "target": TARGET_COLUMN,
                "group_column": GROUP_COLUMN,
                "split_summary": split_summary,
                "saved_models": saved_models,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "evaluation": evaluation_payload,
        "cv_table": str(cv_csv_path),
        "test_table": str(test_csv_path),
        "eval_json": str(eval_json_path),
        "metadata_json": str(metadata_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate TumorInsight baseline models.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Cleaned CSV path.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Models directory.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Outputs directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        summary = run_training_pipeline(
            input_path=args.input,
            models_dir=args.models_dir,
            output_dir=args.output_dir,
        )
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    print("Saved evaluation summary to:", summary["eval_json"])
    print("\n=== 5-Fold Patient-Grouped CV Summary ===")
    print(pd.read_csv(summary["cv_table"]).to_string(index=False))
    print("\n=== Held-Out Patient-Grouped Test Summary ===")
    print(pd.read_csv(summary["test_table"]).to_string(index=False))
