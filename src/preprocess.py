"""Preprocessing and validation pipeline for Indian breast cancer mammography metadata."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "imdb_metadata.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_cleaned.csv"

MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})

REQUIRED_RAW_COLUMNS = (
    "Sample Type ID",
    "Sample ID",
    "ICD-11 Code (patient health condition)",
    "Age",
    "Breast density category",
    "De-identified Patient ID",
    "Ground truth report",
    "Laterality",
    "Mammography type",
    "Mammography view",
    "BIRADS category",
    "Ground truth label",
)

DENSITY_MAP = {
    "dense": "dense",
    "not_dense": "not_dense",
    "non_dense": "not_dense",
    "not-dense": "not_dense",
    "not dense": "not_dense",
}

CANCER_LABEL_MAP = {
    "cancer": "cancer",
    "not cancer": "not_cancer",
    "not_cancer": "not_cancer",
}

ALLOWED_LATERALITY = frozenset({"L", "R"})
ALLOWED_MAMMO_TYPE = frozenset({"2D-Mammo", "C-view"})
ALLOWED_MAMMO_VIEW = frozenset({"CC", "MLO"})
ALLOWED_BIRADS = frozenset(range(0, 7))
MIN_VALID_AGE = 0
MAX_VALID_AGE = 120

CORE_REQUIRED_COLUMNS = (
    "sample_id",
    "sample_type_id",
    "patient_id",
    "age_years",
    "breast_density",
    "laterality",
    "mammography_type",
    "mammography_view",
    "birads_category",
    "cancer_label",
    "is_cancer",
)


def _normalize_missing(series: pd.Series) -> pd.Series:
    """Strip text values and convert known missing-value tokens to pd.NA."""
    cleaned = series.astype("string").str.strip()
    is_missing = cleaned.isna() | cleaned.str.lower().isin(MISSING_TOKENS)
    return cleaned.mask(is_missing, pd.NA)


def load_raw_metadata(input_path: Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load raw metadata CSV without implicit NA coercion, validating required columns."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Raw metadata file not found: {input_path}\n"
            "Setup instructions:\n"
            "  1. Obtain the de-identified IMDb mammography metadata CSV.\n"
            "  2. Place it at data/raw/imdb_metadata.csv (or pass --input <path>).\n"
            "  3. Re-run: python src/preprocess.py"
        )

    df = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    missing_cols = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in raw CSV: {missing_cols}")
    return df


def parse_age_years(age_series: pd.Series) -> pd.Series:
    """Parse age strings (e.g., '050Y') into nullable integer years."""
    normalized = _normalize_missing(age_series)
    extracted = normalized.str.extract(r"^(\d{1,3})[Yy]?$", expand=False)
    numeric = pd.to_numeric(extracted, errors="coerce")
    valid_range = numeric.between(MIN_VALID_AGE, MAX_VALID_AGE, inclusive="both")
    return numeric.where(valid_range).astype("Int64")


def standardize_density(density_series: pd.Series) -> pd.Series:
    """Standardize breast density categories to {'dense', 'not_dense'}."""
    normalized = _normalize_missing(density_series).str.lower()
    return normalized.map(DENSITY_MAP).astype("string")


def standardize_cancer_label(label_series: pd.Series) -> pd.Series:
    """Standardize diagnostic labels to {'cancer', 'not_cancer'}."""
    normalized = _normalize_missing(label_series).str.lower()
    return normalized.map(CANCER_LABEL_MAP).astype("string")


def validate_cleaned_dataframe(df: pd.DataFrame) -> dict[str, int]:
    """Validate cleaned dataset constraints and return validation check metrics."""
    core_nulls = {col: int(df[col].isna().sum()) for col in CORE_REQUIRED_COLUMNS}
    failing_nulls = {col: cnt for col, cnt in core_nulls.items() if cnt > 0}
    if failing_nulls:
        raise ValueError(f"Null values found in required core columns: {failing_nulls}")

    if df["sample_id"].duplicated().any():
        dup_count = int(df["sample_id"].duplicated().sum())
        raise ValueError(f"Duplicate sample_id values remain after cleaning: {dup_count}")

    invalid_checks = {
        "invalid_laterality": int((~df["laterality"].isin(ALLOWED_LATERALITY)).sum()),
        "invalid_mammography_type": int((~df["mammography_type"].isin(ALLOWED_MAMMO_TYPE)).sum()),
        "invalid_mammography_view": int((~df["mammography_view"].isin(ALLOWED_MAMMO_VIEW)).sum()),
        "invalid_birads": int((~df["birads_category"].isin(ALLOWED_BIRADS)).sum()),
        "invalid_age_range": int((~df["age_years"].between(MIN_VALID_AGE, MAX_VALID_AGE)).sum()),
        "invalid_density": int((~df["breast_density"].isin({"dense", "not_dense"})).sum()),
        "invalid_cancer_label": int((~df["cancer_label"].isin({"cancer", "not_cancer"})).sum()),
    }
    failing = {k: v for k, v in invalid_checks.items() if v > 0}
    if failing:
        raise ValueError(f"Validation failed with invalid values: {failing}")

    return invalid_checks


def clean_metadata(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, standardize, and validate metadata while preserving patient/view conflicts."""
    df_work = df_raw.copy()
    raw_rows = len(df_work)

    exact_duplicates = int(df_work.duplicated().sum())
    if exact_duplicates > 0:
        df_work = df_work.drop_duplicates().reset_index(drop=True)

    raw_label_counts = df_work["Ground truth label"].astype(str).str.strip().value_counts().to_dict()
    raw_density_counts = (
        df_work["Breast density category"].astype(str).str.strip().value_counts().to_dict()
    )

    cleaned = pd.DataFrame(
        {
            "sample_id": _normalize_missing(df_work["Sample ID"]),
            "sample_type_id": _normalize_missing(df_work["Sample Type ID"]),
            "patient_id": _normalize_missing(df_work["De-identified Patient ID"]),
            "age_years": parse_age_years(df_work["Age"]),
            "breast_density": standardize_density(df_work["Breast density category"]),
            "laterality": _normalize_missing(df_work["Laterality"]).str.upper(),
            "mammography_type": _normalize_missing(df_work["Mammography type"]),
            "mammography_view": _normalize_missing(df_work["Mammography view"]).str.upper(),
            "birads_category": pd.to_numeric(
                _normalize_missing(df_work["BIRADS category"]), errors="coerce"
            ).astype("Int64"),
            "cancer_label": standardize_cancer_label(df_work["Ground truth label"]),
            "icd11_code": _normalize_missing(df_work["ICD-11 Code (patient health condition)"]),
            "ground_truth_report": _normalize_missing(df_work["Ground truth report"]),
        }
    )

    cleaned["is_cancer"] = cleaned["cancer_label"].map({"cancer": 1, "not_cancer": 0}).astype("Int64")
    cleaned["has_icd11_code"] = cleaned["icd11_code"].notna()
    cleaned["has_ground_truth_report"] = cleaned["ground_truth_report"].notna()

    # Drop only rows failing core structural validity (never deduplicate conflicting views)
    valid_mask = cleaned[list(CORE_REQUIRED_COLUMNS)].notna().all(axis=1)
    invalid_rows_dropped = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)

    # Convert Int64 core fields to standard int64 after null validation
    cleaned["age_years"] = cleaned["age_years"].astype("int64")
    cleaned["birads_category"] = cleaned["birads_category"].astype("int64")
    cleaned["is_cancer"] = cleaned["is_cancer"].astype("int64")

    validation_checks = validate_cleaned_dataframe(cleaned)

    patient_density_conflicts = int((cleaned.groupby("patient_id")["breast_density"].nunique() > 1).sum())
    patient_label_conflicts = int((cleaned.groupby("patient_id")["cancer_label"].nunique() > 1).sum())

    stats: dict[str, Any] = {
        "raw_rows": raw_rows,
        "raw_columns": len(df_raw.columns),
        "cleaned_rows": len(cleaned),
        "cleaned_columns": len(cleaned.columns),
        "exact_duplicates_removed": exact_duplicates,
        "invalid_rows_dropped": invalid_rows_dropped,
        "unique_patients": int(cleaned["patient_id"].nunique()),
        "unique_samples": int(cleaned["sample_id"].nunique()),
        "raw_label_counts": raw_label_counts,
        "cleaned_label_counts": cleaned["cancer_label"].value_counts().to_dict(),
        "raw_density_counts": raw_density_counts,
        "cleaned_density_counts": cleaned["breast_density"].value_counts().to_dict(),
        "laterality_counts": cleaned["laterality"].value_counts().to_dict(),
        "birads_counts": {
            int(k): int(v) for k, v in cleaned["birads_category"].value_counts().sort_index().items()
        },
        "missing_icd11_code": int(cleaned["icd11_code"].isna().sum()),
        "missing_ground_truth_report": int(cleaned["ground_truth_report"].isna().sum()),
        "age_summary": {
            "min": int(cleaned["age_years"].min()),
            "median": float(cleaned["age_years"].median()),
            "mean": round(float(cleaned["age_years"].mean()), 2),
            "max": int(cleaned["age_years"].max()),
        },
        "patient_density_conflicts_preserved": patient_density_conflicts,
        "patient_label_conflicts_preserved": patient_label_conflicts,
        "validation_checks": validation_checks,
    }
    return cleaned, stats


def save_cleaned_metadata(df: pd.DataFrame, output_path: Path = DEFAULT_OUTPUT_PATH) -> None:
    """Write cleaned metadata dataframe to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def format_cleaning_report(stats: dict[str, Any]) -> str:
    """Format cleaning statistics into a concise human-readable summary."""
    lines = [
        "=== TumorInsight Metadata Cleaning Report ===",
        f"Raw dimensions: {stats['raw_rows']} rows x {stats['raw_columns']} cols",
        f"Cleaned dimensions: {stats['cleaned_rows']} rows x {stats['cleaned_columns']} cols",
        f"Exact duplicates removed: {stats['exact_duplicates_removed']}",
        f"Invalid rows dropped: {stats['invalid_rows_dropped']}",
        f"Unique patients preserved: {stats['unique_patients']} | Unique samples: {stats['unique_samples']}",
        f"Age (years): min={stats['age_summary']['min']}, median={stats['age_summary']['median']}, "
        f"mean={stats['age_summary']['mean']}, max={stats['age_summary']['max']}",
        f"Cancer labels (raw -> cleaned): {stats['raw_label_counts']} -> {stats['cleaned_label_counts']}",
        f"Breast density (raw -> cleaned): {stats['raw_density_counts']} -> {stats['cleaned_density_counts']}",
        f"Laterality preserved: {stats['laterality_counts']}",
        f"BI-RADS categories: {stats['birads_counts']}",
        f"Missing values converted to null: icd11_code={stats['missing_icd11_code']}, "
        f"ground_truth_report={stats['missing_ground_truth_report']}",
        f"Conflicting patient observations preserved: "
        f"density_conflicts={stats['patient_density_conflicts_preserved']} patients, "
        f"label_conflicts={stats['patient_label_conflicts_preserved']} patients",
        f"Validation failures: {stats['validation_checks']}",
    ]
    return "\n".join(lines)


def run_preprocessing(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute end-to-end metadata loading, cleaning, validation, and saving."""
    df_raw = load_raw_metadata(input_path)
    df_cleaned, stats = clean_metadata(df_raw)
    save_cleaned_metadata(df_cleaned, output_path)
    return df_cleaned, stats


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean and validate IMDb mammography metadata.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Raw CSV path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Cleaned CSV path.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        _, cleaning_stats = run_preprocessing(input_path=args.input, output_path=args.output)
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    print(format_cleaning_report(cleaning_stats))
