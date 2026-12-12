"""Exploratory data analysis for TumorInsight cleaned mammography metadata.

Generates research-quality figures, summary CSV tables, JSON statistics, and a
concise Markdown summary under ``outputs/``, clearly separating image-level
(view-level) and patient-level analyses while preserving conflicting records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_cleaned.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

PALETTE = {
    "not_cancer": "#3B7A9E",
    "cancer": "#C44E52",
    "mixed": "#DD8452",
    "dense": "#4C72B0",
    "not_dense": "#8C8C8C",
    "conflicting": "#E17C05",
    "left": "#4C72B0",
    "right": "#55A868",
    "bilateral": "#8172B3",
    "present": "#2A9D8F",
    "missing": "#D95F02",
}

AGGREGATION_RULES = {
    "unit_of_analysis": {
        "image_level": "Each row represents a single mammography view (sample_id).",
        "patient_level": "Records grouped by patient_id; multi-view conflicts are preserved explicitly.",
    },
    "age_years": "Verified unique per patient_id; aggregated via first() without loss.",
    "cancer_label": (
        "Patient-level binary status uses worst-case any_positive (1 if any image has is_cancer == 1, "
        "else 0). A separate 3-class status preserves discordant/unilateral-mixed patients: "
        "not_cancer_only, discordant_mixed, cancer_only."
    ),
    "breast_density": (
        "Patient-level density preserves conflicting observations explicitly as a 3-class field: "
        "not_dense_only, dense_only, conflicting_mixed (when both dense and not_dense appear for a patient)."
    ),
    "birads_category": (
        "Patient-level BI-RADS uses max(birads_category) across all images for a patient, reflecting "
        "the highest-suspicion or known-malignancy assessment (BI-RADS 0 remains 0 only when all views are 0). "
        "Multi-BI-RADS patient discordance is tracked separately."
    ),
    "laterality": (
        "Patient-level imaging coverage is categorized as L_only, R_only, or bilateral_L_R. "
        "Cancer involvement laterality among cancer patients is summarized separately over positive rows."
    ),
    "missingness": (
        "Image-level missingness counts null values per column; patient-level missingness reports "
        "patients with at least one missing value and patients missing all values for sparse fields."
    ),
}


def configure_plot_style() -> None:
    """Configure consistent publication-style Matplotlib and Seaborn styling."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
        }
    )


def load_cleaned_metadata(input_path: Path = DEFAULT_INPUT_PATH) -> pd.DataFrame:
    """Load cleaned mammography metadata CSV with explicit dtypes."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Cleaned metadata not found: {input_path}\n"
            "Setup instructions:\n"
            "  1. Place raw metadata at data/raw/imdb_metadata.csv\n"
            "  2. Run: python src/preprocess.py\n"
            "  3. Re-run: python src/eda.py"
        )
    return pd.read_csv(input_path)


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


def _series_numeric_summary(series: pd.Series) -> dict[str, float]:
    """Compute concise summary statistics for a numeric series."""
    desc = series.describe()
    return {
        "count": int(desc["count"]),
        "mean": round(float(desc["mean"]), 2),
        "std": round(float(desc["std"]), 2),
        "min": float(desc["min"]),
        "q25": float(desc["25%"]),
        "median": float(desc["50%"]),
        "q75": float(desc["75%"]),
        "max": float(desc["max"]),
    }


def compute_summary_statistics(df: pd.DataFrame, patient_df: pd.DataFrame) -> dict[str, Any]:
    """Compute structured image-level and patient-level statistics."""
    cancer_rows = df[df["is_cancer"] == 1]
    cancer_laterality_by_patient = (
        cancer_rows.groupby("patient_id")["laterality"]
        .agg(lambda s: "bilateral_L_R" if set(s) == {"L", "R"} else f"{next(iter(set(s)))}_only")
        .value_counts()
        .to_dict()
    )

    missing_image = {
        col: {
            "missing_count": int(df[col].isna().sum()),
            "missing_pct": round(float(df[col].isna().mean() * 100), 4),
        }
        for col in df.columns
        if df[col].isna().sum() > 0
    }

    icd11_by_label = pd.crosstab(df["cancer_label"], df["has_icd11_code"]).to_dict()

    stats: dict[str, Any] = {
        "aggregation_rules": AGGREGATION_RULES,
        "image_level": {
            "total_images": int(len(df)),
            "age_years": _series_numeric_summary(df["age_years"]),
            "breast_density_counts": df["breast_density"].value_counts().to_dict(),
            "cancer_label_counts": df["cancer_label"].value_counts().to_dict(),
            "cancer_rate_pct": round(float(df["is_cancer"].mean() * 100), 2),
            "birads_counts": {
                int(k): int(v) for k, v in df["birads_category"].value_counts().sort_index().items()
            },
            "birads_cancer_rate_pct": {
                int(k): round(float(v * 100), 2)
                for k, v in df.groupby("birads_category")["is_cancer"].mean().items()
            },
            "laterality_counts": df["laterality"].value_counts().to_dict(),
            "laterality_cancer_rate_pct": {
                k: round(float(v * 100), 2)
                for k, v in df.groupby("laterality")["is_cancer"].mean().items()
            },
            "mammography_type_counts": df["mammography_type"].value_counts().to_dict(),
            "mammography_view_counts": df["mammography_view"].value_counts().to_dict(),
            "density_cancer_rate_pct": {
                k: round(float(v * 100), 2)
                for k, v in df.groupby("breast_density")["is_cancer"].mean().items()
            },
            "missing_columns": missing_image,
            "icd11_present_by_cancer_label": {
                str(outer_k): {str(inner_k): int(val) for inner_k, val in inner.items()}
                for outer_k, inner in icd11_by_label.items()
            },
        },
        "patient_level": {
            "total_patients": int(len(patient_df)),
            "images_per_patient": _series_numeric_summary(patient_df["image_count"]),
            "age_years": _series_numeric_summary(patient_df["age_years"]),
            "age_by_cancer_any": {
                lbl: _series_numeric_summary(sub["age_years"])
                for lbl, sub in patient_df.groupby("cancer_label_any")
            },
            "density_status_3class_counts": patient_df["density_status_3class"].value_counts().to_dict(),
            "density_cancer_rate_pct": {
                k: round(float(v * 100), 2)
                for k, v in patient_df.groupby("density_status_3class")["is_cancer_any"].mean().items()
            },
            "cancer_status_3class_counts": patient_df["cancer_status_3class"].value_counts().to_dict(),
            "cancer_any_counts": patient_df["cancer_label_any"].value_counts().to_dict(),
            "cancer_any_rate_pct": round(float(patient_df["is_cancer_any"].mean() * 100), 2),
            "birads_max_counts": {
                int(k): int(v) for k, v in patient_df["birads_max"].value_counts().sort_index().items()
            },
            "patients_with_multiple_birads": int((patient_df["birads_nunique"] > 1).sum()),
            "laterality_coverage_counts": patient_df["laterality_coverage"].value_counts().to_dict(),
            "cancer_patients_involved_laterality": cancer_laterality_by_patient,
            "missingness": {
                "patients_missing_all_icd11": int(patient_df["all_icd11_missing"].sum()),
                "patients_with_any_icd11": int(patient_df["any_icd11_present"].sum()),
                "patients_with_any_missing_report": int(patient_df["any_report_missing"].sum()),
            },
        },
    }
    return stats


def _annotate_bars(ax: plt.Axes, fmt: str = "{:.0f}", offset_pts: int = 3) -> None:
    """Attach clean value labels above bars in a bar plot."""
    for patch in ax.patches:
        height = patch.get_height()
        if np.isnan(height) or height == 0:
            continue
        ax.annotate(
            fmt.format(height),
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            xytext=(0, offset_pts),
            textcoords="offset points",
            fontsize=8.5,
        )


def plot_age_distribution(df: pd.DataFrame, patient_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot image-level vs patient-level age distributions and cancer stratification."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        df["age_years"], bins=range(20, 95, 5), stat="density", kde=True,
        color="#4C72B0", alpha=0.35, label=f"Image-level (n={len(df):,})", ax=axes[0]
    )
    sns.histplot(
        patient_df["age_years"], bins=range(20, 95, 5), stat="density", kde=True,
        color="#DD8452", alpha=0.35, label=f"Patient-level (n={len(patient_df):,})", ax=axes[0]
    )
    axes[0].axvline(patient_df["age_years"].median(), color="#DD8452", linestyle="--", linewidth=1.2,
                    label=f"Patient median ({patient_df['age_years'].median():.0f}y)")
    axes[0].set_title("Age Distribution: Image-Level vs. Patient-Level")
    axes[0].set_xlabel("Age (years)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True)

    order = ["not_cancer", "cancer"]
    sns.boxplot(
        data=patient_df, x="cancer_label_any", y="age_years", order=order,
        hue="cancer_label_any", palette={"not_cancer": PALETTE["not_cancer"], "cancer": PALETTE["cancer"]},
        width=0.45, legend=False, ax=axes[1]
    )
    medians = patient_df.groupby("cancer_label_any")["age_years"].median()
    counts = patient_df["cancer_label_any"].value_counts()
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(
        [
            f"Not Cancer\n(n={counts.get('not_cancer', 0):,}, med={medians['not_cancer']:.0f}y)",
            f"Cancer (Any View)\n(n={counts.get('cancer', 0):,}, med={medians['cancer']:.0f}y)",
        ]
    )
    axes[1].set_title("Patient-Level Age by Cancer Status")
    axes[1].set_xlabel("Patient Cancer Status (Any-Positive Rule)")
    axes[1].set_ylabel("Age (years)")

    fig.tight_layout()
    out_path = fig_dir / "01_age_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_breast_density(df: pd.DataFrame, patient_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot breast density distribution and cancer rates at image and patient levels."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    img_counts = df["breast_density"].value_counts().reindex(["not_dense", "dense"])
    pt_counts = patient_df["density_status_3class"].value_counts().reindex(
        ["not_dense_only", "dense_only", "conflicting_mixed"]
    )

    labels_left = [
        f"Image: not_dense\n({img_counts['not_dense']/len(df)*100:.1f}%)",
        f"Image: dense\n({img_counts['dense']/len(df)*100:.1f}%)",
        f"Patient: not_dense\n({pt_counts['not_dense_only']/len(patient_df)*100:.1f}%)",
        f"Patient: dense\n({pt_counts['dense_only']/len(patient_df)*100:.1f}%)",
        f"Patient: conflicting\n({pt_counts['conflicting_mixed']/len(patient_df)*100:.2f}%)",
    ]
    values_left = [
        img_counts["not_dense"],
        img_counts["dense"],
        pt_counts["not_dense_only"],
        pt_counts["dense_only"],
        pt_counts["conflicting_mixed"],
    ]
    colors_left = [
        PALETTE["not_dense"],
        PALETTE["dense"],
        PALETTE["not_dense"],
        PALETTE["dense"],
        PALETTE["conflicting"],
    ]

    axes[0].bar(range(len(labels_left)), values_left, color=colors_left, width=0.6)
    axes[0].axvline(1.5, color="#444444", linestyle=":", linewidth=1.1)
    axes[0].set_xticks(range(len(labels_left)))
    axes[0].set_xticklabels(labels_left, fontsize=8.5)
    axes[0].set_ylabel("Record Count (Images or Patients)")
    axes[0].set_title("Breast Density: Image-Level vs. Patient-Level\n(Preserving 10 Conflicting Patients)")
    _annotate_bars(axes[0])

    img_rates = df.groupby("breast_density")["is_cancer"].mean().reindex(["not_dense", "dense"]) * 100
    pt_rates = (
        patient_df.groupby("density_status_3class")["is_cancer_any"]
        .mean()
        .reindex(["not_dense_only", "dense_only", "conflicting_mixed"])
        * 100
    )
    rate_labels = [
        "Image:\nnot_dense",
        "Image:\ndense",
        "Patient:\nnot_dense_only",
        "Patient:\ndense_only",
        "Patient:\nconflicting",
    ]
    rate_vals = [
        img_rates["not_dense"],
        img_rates["dense"],
        pt_rates["not_dense_only"],
        pt_rates["dense_only"],
        pt_rates["conflicting_mixed"],
    ]
    axes[1].bar(range(len(rate_labels)), rate_vals, color=colors_left, width=0.6)
    axes[1].axvline(1.5, color="#444444", linestyle=":", linewidth=1.1)
    axes[1].set_xticks(range(len(rate_labels)))
    axes[1].set_xticklabels(rate_labels, fontsize=8.5)
    axes[1].set_ylabel("Cancer Rate (%)")
    axes[1].set_ylim(0, max(rate_vals) * 1.25)
    axes[1].set_title("Cancer Prevalence by Breast Density Group")
    _annotate_bars(axes[1], fmt="{:.2f}%")

    fig.tight_layout()
    out_path = fig_dir / "02_breast_density_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_cancer_labels_and_conflicts(df: pd.DataFrame, patient_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot cancer label breakdown at image and patient levels, highlighting discordant patients."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    img_lbl = df["cancer_label"].value_counts().reindex(["not_cancer", "cancer"])
    pt_lbl = patient_df["cancer_status_3class"].value_counts().reindex(
        ["not_cancer_only", "discordant_mixed", "cancer_only"]
    )

    x_labels = [
        f"Image:\nnot_cancer\n({img_lbl['not_cancer']/len(df)*100:.1f}%)",
        f"Image:\ncancer\n({img_lbl['cancer']/len(df)*100:.1f}%)",
        f"Patient:\nnot_cancer_only\n({pt_lbl['not_cancer_only']/len(patient_df)*100:.1f}%)",
        f"Patient:\ndiscordant\n({pt_lbl['discordant_mixed']/len(patient_df)*100:.1f}%)",
        f"Patient:\ncancer_only\n({pt_lbl['cancer_only']/len(patient_df)*100:.1f}%)",
    ]
    y_vals = [
        img_lbl["not_cancer"],
        img_lbl["cancer"],
        pt_lbl["not_cancer_only"],
        pt_lbl["discordant_mixed"],
        pt_lbl["cancer_only"],
    ]
    colors = [
        PALETTE["not_cancer"],
        PALETTE["cancer"],
        PALETTE["not_cancer"],
        PALETTE["mixed"],
        PALETTE["cancer"],
    ]

    axes[0].bar(range(len(x_labels)), y_vals, color=colors, width=0.6)
    axes[0].axvline(1.5, color="#444444", linestyle=":", linewidth=1.1)
    axes[0].set_xticks(range(len(x_labels)))
    axes[0].set_xticklabels(x_labels, fontsize=8.2)
    axes[0].set_ylabel("Count (Images or Patients)")
    axes[0].set_title("Cancer Labels: Image-Level vs. Patient-Level\n(Preserving 168 Discordant Patients)")
    _annotate_bars(axes[0])

    view_dist = (
        patient_df.groupby(["image_count", "cancer_status_3class"]).size().unstack(fill_value=0)
    )
    for col in ["not_cancer_only", "discordant_mixed", "cancer_only"]:
        if col not in view_dist.columns:
            view_dist[col] = 0
    view_dist = view_dist[["not_cancer_only", "discordant_mixed", "cancer_only"]]
    view_dist.plot(
        kind="bar",
        stacked=True,
        color=[PALETTE["not_cancer"], PALETTE["mixed"], PALETTE["cancer"]],
        ax=axes[1],
        width=0.7,
    )
    axes[1].set_title("Images per Patient Stratified by Patient Cancer Status")
    axes[1].set_xlabel("Number of Images per Patient")
    axes[1].set_ylabel("Patient Count")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Patient Status", frameon=True)

    fig.tight_layout()
    out_path = fig_dir / "03_cancer_labels_and_conflicts.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_birads_analysis(df: pd.DataFrame, patient_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot BI-RADS category counts (image vs patient max) and malignancy rates."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    categories = list(range(0, 7))
    img_ct = pd.crosstab(df["birads_category"], df["cancer_label"]).reindex(categories, fill_value=0)
    pt_ct = pd.crosstab(patient_df["birads_max"], patient_df["cancer_label_any"]).reindex(
        categories, fill_value=0
    )

    x = np.arange(len(categories))
    width = 0.36
    axes[0].bar(x - width / 2, img_ct.get("not_cancer", 0), width, color=PALETTE["not_cancer"], alpha=0.85, label="Image: not_cancer")
    axes[0].bar(
        x - width / 2, img_ct.get("cancer", 0), width, bottom=img_ct.get("not_cancer", 0),
        color=PALETTE["cancer"], alpha=0.85, label="Image: cancer"
    )
    axes[0].bar(x + width / 2, pt_ct.get("not_cancer", 0), width, color="#7FA8C4", hatch="//", edgecolor="#2C4F6B", label="Patient max: not_cancer")
    axes[0].bar(
        x + width / 2, pt_ct.get("cancer", 0), width, bottom=pt_ct.get("not_cancer", 0),
        color="#DF8E91", hatch="//", edgecolor="#7E2326", label="Patient max: cancer"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"BI-RADS {c}" for c in categories], fontsize=8.5)
    axes[0].set_ylabel("Count (Images vs. Patients)")
    axes[0].set_title("BI-RADS Distribution: Image-Level vs. Patient Max")
    axes[0].legend(fontsize=8, frameon=True)

    img_rate = df.groupby("birads_category")["is_cancer"].mean().reindex(categories) * 100
    pt_rate = patient_df.groupby("birads_max")["is_cancer_any"].mean().reindex(categories) * 100

    axes[1].bar(x - width / 2, img_rate.values, width, color="#4C72B0", label="Image-level")
    axes[1].bar(x + width / 2, pt_rate.values, width, color="#DD8452", label="Patient-level (max BI-RADS)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"BI-RADS {c}" for c in categories], fontsize=8.5)
    axes[1].set_ylabel("Malignancy Rate (%)")
    axes[1].set_ylim(0, 118)
    axes[1].set_title("Malignancy Rate (%) by BI-RADS Category")
    axes[1].legend(frameon=True)
    for patch in axes[1].patches:
        height = patch.get_height()
        if np.isnan(height) or height == 0:
            continue
        label = "100%" if height >= 99.95 else f"{height:.1f}%"
        axes[1].annotate(
            label,
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=7.5,
        )

    fig.tight_layout()
    out_path = fig_dir / "04_birads_distribution_and_malignancy.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_laterality_analysis(df: pd.DataFrame, patient_df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot image-level laterality balance and patient-level laterality coverage."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    lat_ct = pd.crosstab(df["laterality"], df["cancer_label"]).reindex(["L", "R"])
    lat_ct[["not_cancer", "cancer"]].plot(
        kind="bar",
        stacked=True,
        color=[PALETTE["not_cancer"], PALETTE["cancer"]],
        ax=axes[0],
        width=0.5,
    )
    axes[0].set_title("Image-Level Laterality & Cancer Label Balance")
    axes[0].set_xlabel("Laterality")
    axes[0].set_ylabel("Image Count")
    axes[0].tick_params(axis="x", rotation=0)
    for idx, lat in enumerate(["L", "R"]):
        total = int(lat_ct.loc[lat].sum())
        c_cnt = int(lat_ct.loc[lat, "cancer"])
        axes[0].annotate(
            f"n={total:,}\n({c_cnt/total*100:.2f}% cancer)",
            (idx, total),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=8.5,
        )
    axes[0].set_ylim(0, lat_ct.sum(axis=1).max() * 1.18)

    cov_counts = patient_df["laterality_coverage"].value_counts().reindex(
        ["L_only", "R_only", "bilateral_L_R"]
    )
    cancer_lat = (
        df[df["is_cancer"] == 1]
        .groupby("patient_id")["laterality"]
        .agg(lambda s: "bilateral_L_R" if set(s) == {"L", "R"} else f"{next(iter(set(s)))}_only")
        .value_counts()
        .reindex(["L_only", "R_only", "bilateral_L_R"], fill_value=0)
    )

    x = np.arange(3)
    width = 0.36
    axes[1].bar(x - width / 2, cov_counts.values, width, color="#4C72B0", label=f"All patients (n={len(patient_df):,})")
    axes[1].bar(x + width / 2, cancer_lat.values, width, color=PALETTE["cancer"], label=f"Cancer involvement (n={int(cancer_lat.sum())})")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Left Only", "Right Only", "Bilateral (L & R)"])
    axes[1].set_ylabel("Patient Count")
    axes[1].set_title("Patient-Level Laterality Coverage & Cancer Involvement")
    axes[1].legend(frameon=True)
    _annotate_bars(axes[1])

    fig.tight_layout()
    out_path = fig_dir / "05_laterality_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_missingness_analysis(df: pd.DataFrame, fig_dir: Path) -> Path:
    """Plot dataset missingness and non-random ICD-11 missingness by diagnosis."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    miss_pct = (df.isna().mean() * 100).sort_values(ascending=True)
    non_zero = miss_pct[miss_pct > 0]
    colors = [PALETTE["missing"] if v > 1 else "#6C757D" for v in miss_pct.values]
    axes[0].barh(miss_pct.index, miss_pct.values, color=colors)
    axes[0].set_xlabel("Missing Values (%)")
    axes[0].set_title(f"Image-Level Missingness Across Columns (n={len(df):,})")
    for idx, (col, pct) in enumerate(miss_pct.items()):
        if col in non_zero.index:
            cnt = int(df[col].isna().sum())
            axes[0].annotate(
                f"{pct:.2f}% ({cnt:,})",
                (pct, idx),
                va="center",
                ha="left",
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=8.5,
            )
    axes[0].set_xlim(0, 112)

    icd_ct = pd.crosstab(df["birads_category"], df["has_icd11_code"]).reindex(range(0, 7), fill_value=0)
    icd_pct = icd_ct.div(icd_ct.sum(axis=1), axis=0) * 100
    icd_pct = icd_pct.rename(columns={False: "Missing (N/A)", True: "Present (2C6Z)"})
    for col in ["Missing (N/A)", "Present (2C6Z)"]:
        if col not in icd_pct.columns:
            icd_pct[col] = 0.0
    icd_pct[["Present (2C6Z)", "Missing (N/A)"]].plot(
        kind="bar",
        stacked=True,
        color=[PALETTE["present"], PALETTE["missing"]],
        ax=axes[1],
        width=0.65,
    )
    axes[1].set_title("ICD-11 Code Availability by BI-RADS Category")
    axes[1].set_xlabel("BI-RADS Category")
    axes[1].set_ylabel("Share of Images (%)")
    axes[1].set_ylim(0, 118)
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="ICD-11 Code", loc="upper center", ncol=2, frameon=True)

    fig.tight_layout()
    out_path = fig_dir / "06_missingness_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_summary_tables(df: pd.DataFrame, patient_df: pd.DataFrame, tables_dir: Path) -> list[Path]:
    """Export clean summary CSV tables for downstream reference."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    overview = pd.DataFrame(
        [
            {"level": "image_level", "metric": "total_records", "value": len(df)},
            {"level": "image_level", "metric": "cancer_records", "value": int((df["is_cancer"] == 1).sum())},
            {"level": "image_level", "metric": "not_cancer_records", "value": int((df["is_cancer"] == 0).sum())},
            {"level": "image_level", "metric": "dense_records", "value": int((df["breast_density"] == "dense").sum())},
            {"level": "image_level", "metric": "not_dense_records", "value": int((df["breast_density"] == "not_dense").sum())},
            {"level": "patient_level", "metric": "total_patients", "value": len(patient_df)},
            {"level": "patient_level", "metric": "cancer_any_patients", "value": int((patient_df["is_cancer_any"] == 1).sum())},
            {"level": "patient_level", "metric": "cancer_discordant_patients", "value": int((patient_df["cancer_status_3class"] == "discordant_mixed").sum())},
            {"level": "patient_level", "metric": "cancer_only_patients", "value": int((patient_df["cancer_status_3class"] == "cancer_only").sum())},
            {"level": "patient_level", "metric": "not_cancer_only_patients", "value": int((patient_df["cancer_status_3class"] == "not_cancer_only").sum())},
            {"level": "patient_level", "metric": "dense_only_patients", "value": int((patient_df["density_status_3class"] == "dense_only").sum())},
            {"level": "patient_level", "metric": "not_dense_only_patients", "value": int((patient_df["density_status_3class"] == "not_dense_only").sum())},
            {"level": "patient_level", "metric": "density_conflicting_patients", "value": int((patient_df["density_status_3class"] == "conflicting_mixed").sum())},
        ]
    )
    overview_path = tables_dir / "image_vs_patient_overview.csv"
    overview.to_csv(overview_path, index=False)
    saved.append(overview_path)

    img_birads = pd.crosstab(df["birads_category"], df["cancer_label"]).reindex(range(0, 7), fill_value=0)
    pt_birads = pd.crosstab(patient_df["birads_max"], patient_df["cancer_label_any"]).reindex(range(0, 7), fill_value=0)
    birads_tbl = pd.DataFrame(
        {
            "birads_category": range(0, 7),
            "image_not_cancer": img_birads.get("not_cancer", 0).values,
            "image_cancer": img_birads.get("cancer", 0).values,
            "image_total": img_birads.sum(axis=1).values,
            "patient_not_cancer": pt_birads.get("not_cancer", 0).values,
            "patient_cancer": pt_birads.get("cancer", 0).values,
            "patient_total": pt_birads.sum(axis=1).values,
        }
    )
    birads_tbl["image_cancer_pct"] = (birads_tbl["image_cancer"] / birads_tbl["image_total"] * 100).round(2)
    birads_tbl["patient_cancer_pct"] = (birads_tbl["patient_cancer"] / birads_tbl["patient_total"] * 100).round(2)
    birads_path = tables_dir / "birads_vs_cancer_image_and_patient.csv"
    birads_tbl.to_csv(birads_path, index=False)
    saved.append(birads_path)

    age_bins = pd.cut(patient_df["age_years"], bins=[20, 30, 40, 50, 60, 70, 90], right=False)
    age_tbl = pd.crosstab(age_bins, patient_df["cancer_label_any"]).reset_index()
    age_tbl = age_tbl.rename(columns={"age_years": "age_bracket"})
    age_tbl["total_patients"] = age_tbl["not_cancer"] + age_tbl["cancer"]
    age_tbl["cancer_rate_pct"] = (age_tbl["cancer"] / age_tbl["total_patients"] * 100).round(2)
    age_path = tables_dir / "age_brackets_by_cancer_patient_level.csv"
    age_tbl.to_csv(age_path, index=False)
    saved.append(age_path)

    miss_tbl = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": [int(df[c].isna().sum()) for c in df.columns],
            "missing_pct": [round(float(df[c].isna().mean() * 100), 4) for c in df.columns],
        }
    )
    miss_path = tables_dir / "missingness_summary.csv"
    miss_tbl.to_csv(miss_path, index=False)
    saved.append(miss_path)

    return saved


def write_eda_markdown(stats: dict[str, Any], output_dir: Path) -> Path:
    """Write a concise Markdown report documenting aggregation rules and findings."""
    img = stats["image_level"]
    pt = stats["patient_level"]
    lines = [
        "# TumorInsight Exploratory Data Analysis Summary",
        "",
        "## Documented Aggregation Rules (Image-Level to Patient-Level)",
        f"- **Unit of analysis:** {AGGREGATION_RULES['unit_of_analysis']['image_level']} {AGGREGATION_RULES['unit_of_analysis']['patient_level']}",
        f"- **Age:** {AGGREGATION_RULES['age_years']}",
        f"- **Cancer label:** {AGGREGATION_RULES['cancer_label']}",
        f"- **Breast density:** {AGGREGATION_RULES['breast_density']}",
        f"- **BI-RADS:** {AGGREGATION_RULES['birads_category']}",
        f"- **Laterality:** {AGGREGATION_RULES['laterality']}",
        f"- **Missingness:** {AGGREGATION_RULES['missingness']}",
        "",
        "## Key Quantitative Findings",
        f"- **Sample sizes:** `{img['total_images']:,}` images across `{pt['total_patients']:,}` unique patients "
        f"(median `{pt['images_per_patient']['median']:.0f}` images/patient, range `{int(pt['images_per_patient']['min'])}–{int(pt['images_per_patient']['max'])}`).",
        f"- **Age:** Patient-level median `{pt['age_years']['median']:.0f}` years (IQR `{pt['age_years']['q25']:.0f}–{pt['age_years']['q75']:.0f}`, range `{int(pt['age_years']['min'])}–{int(pt['age_years']['max'])}`). "
        f"Cancer patients (`median {pt['age_by_cancer_any']['cancer']['median']:.0f}`y) skew older than non-cancer patients (`median {pt['age_by_cancer_any']['not_cancer']['median']:.0f}`y).",
        f"- **Breast density:** Image-level `{img['breast_density_counts']}` vs. patient-level `{pt['density_status_3class_counts']}` (preserving `10` conflicting patients).",
        f"- **Cancer labels:** Image-level `{img['cancer_label_counts']}` (`{img['cancer_rate_pct']}%` positive) vs. patient-level `{pt['cancer_any_counts']}` (`{pt['cancer_any_rate_pct']}%` positive), "
        f"including `{pt['cancer_status_3class_counts'].get('discordant_mixed', 0)}` discordant/unilateral-mixed patients.",
        f"- **BI-RADS:** Image-level `{img['birads_counts']}` vs. patient-level max `{pt['birads_max_counts']}`; `{pt['patients_with_multiple_birads']}` patients have >1 BI-RADS value across views.",
        f"- **Laterality:** Image-level `{img['laterality_counts']}`; patient-level coverage `{pt['laterality_coverage_counts']}`; cancer involvement laterality `{pt['cancer_patients_involved_laterality']}`.",
        f"- **Missingness:** Only `icd11_code` (`{img['missing_columns']['icd11_code']['missing_count']:,}`, `{img['missing_columns']['icd11_code']['missing_pct']:.2f}%`) "
        f"and `ground_truth_report` (`{img['missing_columns']['ground_truth_report']['missing_count']}`, `{img['missing_columns']['ground_truth_report']['missing_pct']:.2f}%`) contain nulls.",
    ]
    md_path = output_dir / "eda_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def run_eda(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute full EDA pipeline and persist figures, tables, JSON stats, and Markdown summary."""
    configure_plot_style()
    df = load_cleaned_metadata(input_path)
    patient_df = build_patient_table(df)
    stats = compute_summary_statistics(df, patient_df)

    fig_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = [
        plot_age_distribution(df, patient_df, fig_dir),
        plot_breast_density(df, patient_df, fig_dir),
        plot_cancer_labels_and_conflicts(df, patient_df, fig_dir),
        plot_birads_analysis(df, patient_df, fig_dir),
        plot_laterality_analysis(df, patient_df, fig_dir),
        plot_missingness_analysis(df, fig_dir),
    ]
    table_paths = save_summary_tables(df, patient_df, tables_dir)
    md_path = write_eda_markdown(stats, output_dir)

    stats_path = output_dir / "summary_statistics.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    return {
        "stats": stats,
        "figures": [str(p) for p in figure_paths],
        "tables": [str(p) for p in table_paths],
        "summary_json": str(stats_path),
        "summary_markdown": str(md_path),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TumorInsight EDA on cleaned metadata.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Cleaned CSV path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Outputs directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        result = run_eda(input_path=args.input, output_dir=args.output_dir)
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    print(f"Generated {len(result['figures'])} figures, {len(result['tables'])} tables, "
          f"{result['summary_json']}, and {result['summary_markdown']}")
