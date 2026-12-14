"""Lightweight patient-level aggregation shared by the EDA pipeline and the app.

Kept free of plotting imports so the Streamlit application can build the
patient table without paying the cost of importing matplotlib/seaborn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_patient_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate image-level records into a conflict-preserving patient-level table."""
    grouped = df.groupby("patient_id", sort=False)

    age_nunique = grouped["age_years"].nunique()
    if (age_nunique > 1).any():
        raise ValueError("Conflicting ages detected within patient_id; expected unique age per patient.")

    def _classify_density(series: pd.Series) -> str:
        vals = set(series.dropna().unique())
        if vals == {"dense"}:
            return "dense_only"
        if vals == {"not_dense"}:
            return "not_dense_only"
        return "conflicting_mixed"

    def _classify_label(series: pd.Series) -> str:
        vals = set(series.dropna().unique())
        if vals == {"cancer"}:
            return "cancer_only"
        if vals == {"not_cancer"}:
            return "not_cancer_only"
        return "discordant_mixed"

    def _classify_laterality(series: pd.Series) -> str:
        vals = set(series.dropna().unique())
        if vals == {"L", "R"}:
            return "bilateral_L_R"
        if vals == {"L"}:
            return "L_only"
        return "R_only"

    patient_df = pd.DataFrame(
        {
            "age_years": grouped["age_years"].first(),
            "image_count": grouped["sample_id"].count(),
            "is_cancer_any": grouped["is_cancer"].max(),
            "cancer_status_3class": grouped["cancer_label"].agg(_classify_label),
            "density_status_3class": grouped["breast_density"].agg(_classify_density),
            "birads_max": grouped["birads_category"].max(),
            "birads_nunique": grouped["birads_category"].nunique(),
            "laterality_coverage": grouped["laterality"].agg(_classify_laterality),
            "any_icd11_present": grouped["has_icd11_code"].any(),
            "all_icd11_missing": ~grouped["has_icd11_code"].any(),
            "any_report_missing": ~grouped["has_ground_truth_report"].all(),
        }
    ).reset_index()

    patient_df["cancer_label_any"] = np.where(
        patient_df["is_cancer_any"] == 1, "cancer", "not_cancer"
    )
    return patient_df