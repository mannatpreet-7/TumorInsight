"""Model explainability (SHAP) for the saved TumorInsight Random Forest pipeline.

Uses the saved Random Forest pipeline (without retraining) and the original
held-out patient-grouped test split to compute SHAP global feature importance and
summary plots on a small reproducible stratified subsample (n = 300 views).
Aggregates encoded one-hot SHAP values back to original variables, verifies
additivity, saves privacy-safe aggregate outputs, and documents limitations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import (
    ALLOWED_FEATURES,
    DEFAULT_INPUT_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_OUTPUT_DIR,
    RANDOM_STATE,
    load_training_dataset,
    make_patient_grouped_split,
)

DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "random_forest.joblib"
DEFAULT_SAMPLE_SIZE = 300

LIMITATIONS = [
    "Explains the saved Random Forest classifier's learned associations (held-out test ROC-AUC = 0.5665, PR-AUC = 0.1485), not causal biological risk factors.",
    "Because the metadata-only model has modest discriminative signal without mammogram pixels or radiomics, SHAP magnitudes reflect weak tabular patterns rather than diagnostic biomarkers.",
    "Age and breast density are strongly inversely correlated in this cohort (patient-level rank-biserial r = -0.4353); TreeExplainer path-dependent attribution splits shared variance across correlated features depending on tree split order.",
    "Aggregating one-hot encoded dummies back to original categorical variables preserves exact additive sample contributions (phi_orig = sum(phi_dummies)), but opposite category effects can partially cancel in raw means; directionality should be read from category-level means and the beeswarm summary plot.",
    "Computed on a stratified subsample (n = 300) of the held-out patient-grouped test split (n = 1,818) for reproducibility and runtime efficiency; all outputs are strictly aggregate and contain no patient or sample identifiers.",
]


def _map_encoded_to_original(encoded_name: str) -> str:
    """Map ColumnTransformer feature names back to original input variable names."""
    clean = encoded_name.replace("num__", "").replace("cat__", "")
    for orig in sorted(ALLOWED_FEATURES, key=len, reverse=True):
        if clean == orig or clean.startswith(f"{orig}_"):
            return orig
    raise ValueError(f"Unable to map encoded feature '{encoded_name}' to ALLOWED_FEATURES.")


def _extract_class1_shap(
    explainer: shap.TreeExplainer,
    X_encoded: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Extract positive-class (cancer=1) SHAP values and base value across SHAP versions."""
    raw_shap = explainer.shap_values(X_encoded)
    expected = explainer.expected_value

    if isinstance(raw_shap, list):
        shap_pos = np.asarray(raw_shap[1], dtype=float)
        base_val = float(np.asarray(expected).ravel()[1])
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            shap_pos = arr[:, :, 1]
            base_val = float(np.asarray(expected).ravel()[1])
        else:
            shap_pos = arr
            base_val = float(np.asarray(expected).ravel()[0])
    return shap_pos, base_val


def _clean_encoded_display_name(encoded_name: str) -> str:
    """Format encoded feature names cleanly for plots and tables."""
    clean = encoded_name.replace("num__", "").replace("cat__", "")
    for orig in sorted(ALLOWED_FEATURES, key=len, reverse=True):
        if clean == orig:
            return orig
        if clean.startswith(f"{orig}_"):
            cat_val = clean[len(orig) + 1 :]
            return f"{orig} = {cat_val}"
    return clean


def plot_global_importance(
    orig_df: pd.DataFrame,
    enc_df: pd.DataFrame,
    sample_size: int,
    fig_dir: Path,
) -> Path:
    """Plot aggregated original-variable and encoded-feature mean |SHAP| importances."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))

    orig_sorted = orig_df.sort_values("mean_abs_shap", ascending=True)
    axes[0].barh(
        orig_sorted["feature"],
        orig_sorted["mean_abs_shap"],
        color="#B56576",
        height=0.55,
    )
    max_o = float(orig_sorted["mean_abs_shap"].max())
    for idx, (_, row) in enumerate(orig_sorted.iterrows()):
        axes[0].annotate(
            f"{row['mean_abs_shap']:.4f} ({row['importance_share_pct']:.1f}%)",
            (row["mean_abs_shap"], idx),
            va="center",
            ha="left",
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max_o * 1.38)
    axes[0].set_xlabel("Mean |SHAP Value| (Probability Impact)")
    axes[0].set_title(f"Aggregated Original Features (n={sample_size})")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="x", alpha=0.25)

    enc_sorted = enc_df.sort_values("mean_abs_shap", ascending=True)
    axes[1].barh(
        enc_sorted["display_name"],
        enc_sorted["mean_abs_shap"],
        color="#4A6572",
        height=0.62,
    )
    max_e = float(enc_sorted["mean_abs_shap"].max())
    for idx, (_, row) in enumerate(enc_sorted.iterrows()):
        axes[1].annotate(
            f"{row['mean_abs_shap']:.4f}",
            (row["mean_abs_shap"], idx),
            va="center",
            ha="left",
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, max_e * 1.26)
    axes[1].set_xlabel("Mean |SHAP Value| (Probability Impact)")
    axes[1].set_title(f"Encoded One-Hot & Numeric Features (n={sample_size})")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Random Forest Global SHAP Importance (Held-Out Patient-Grouped Test Sample)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_path = fig_dir / "08_shap_global_importance.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_beeswarm_summary(
    shap_pos: np.ndarray,
    X_encoded: np.ndarray,
    display_names: list[str],
    sample_size: int,
    fig_dir: Path,
) -> Path:
    """Generate and save a clean SHAP beeswarm summary plot for cancer prediction."""
    plt.figure(figsize=(10.5, 5.5))
    shap.summary_plot(
        shap_pos,
        features=X_encoded,
        feature_names=display_names,
        plot_type="dot",
        show=False,
        max_display=len(display_names),
    )
    plt.title(
        f"SHAP Summary Plot (Class = Cancer, Held-Out Test Sample n={sample_size})",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel("SHAP Value (Impact on Predicted Cancer Probability)")
    plt.tight_layout()
    out_path = fig_dir / "09_shap_summary_beeswarm.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def run_explainability(
    input_path: Path = DEFAULT_INPUT_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Compute privacy-safe SHAP explanations for the saved Random Forest model."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved Random Forest model not found: {model_path}\n"
            "Setup instructions:\n"
            "  1. Ensure cleaned data exists (python src/preprocess.py)\n"
            "  2. Train baseline models (python src/train.py)\n"
            "  3. Re-run: python src/explainability.py"
        )

    pipe = joblib.load(model_path)
    X, y, groups = load_training_dataset(input_path)
    train_idx, test_idx = make_patient_grouped_split(
        X, y, groups, n_splits=5, random_state=RANDOM_STATE
    )

    X_test = X.iloc[test_idx].reset_index(drop=True)
    y_test = y.iloc[test_idx].reset_index(drop=True)
    groups_test = groups.iloc[test_idx].reset_index(drop=True)

    train_patients = set(groups.iloc[train_idx])
    test_patients = set(groups_test)
    if not train_patients.isdisjoint(test_patients):
        raise RuntimeError("Patient overlap detected between train and test splits.")

    actual_sample_size = min(sample_size, len(X_test))
    if actual_sample_size < len(X_test):
        X_sample, _, y_sample, _, groups_sample, _ = train_test_split(
            X_test,
            y_test,
            groups_test,
            train_size=actual_sample_size,
            stratify=y_test,
            random_state=random_state,
        )
        X_sample = X_sample.reset_index(drop=True)
        y_sample = y_sample.reset_index(drop=True)
        groups_sample = groups_sample.reset_index(drop=True)
    else:
        X_sample, y_sample, groups_sample = X_test, y_test, groups_test

    preprocessor = pipe.named_steps["preprocessor"]
    classifier = pipe.named_steps["classifier"]

    X_encoded = np.asarray(preprocessor.transform(X_sample), dtype=float)
    encoded_names = list(preprocessor.get_feature_names_out())
    display_names = [_clean_encoded_display_name(n) for n in encoded_names]
    orig_mapping = [_map_encoded_to_original(n) for n in encoded_names]

    explainer = shap.TreeExplainer(classifier)
    shap_pos, base_value = _extract_class1_shap(explainer, X_encoded)

    # Verify exact SHAP additivity against model predicted probabilities
    pred_probs = pipe.predict_proba(X_sample)[:, 1]
    reconstructed_probs = base_value + shap_pos.sum(axis=1)
    max_additivity_error = float(np.max(np.abs(pred_probs - reconstructed_probs)))
    if max_additivity_error > 1e-6:
        raise RuntimeError(f"SHAP additivity check failed: max error {max_additivity_error}")

    # Aggregate encoded SHAP values back to original variables per sample
    orig_shap_dict: dict[str, np.ndarray] = {feat: np.zeros(len(X_sample), dtype=float) for feat in ALLOWED_FEATURES}
    for col_idx, orig_feat in enumerate(orig_mapping):
        orig_shap_dict[orig_feat] += shap_pos[:, col_idx]
    orig_shap_df = pd.DataFrame(orig_shap_dict)

    max_agg_error = float(np.max(np.abs(pred_probs - (base_value + orig_shap_df.sum(axis=1).to_numpy()))))
    if max_agg_error > 1e-6:
        raise RuntimeError(f"Original-feature SHAP aggregation check failed: max error {max_agg_error}")

    # Encoded feature importance table
    enc_mean_abs = np.mean(np.abs(shap_pos), axis=0)
    enc_total = float(enc_mean_abs.sum())
    enc_rows = []
    for idx, enc_name in enumerate(encoded_names):
        col_vals = shap_pos[:, idx]
        enc_rows.append(
            {
                "encoded_feature": enc_name,
                "display_name": display_names[idx],
                "original_feature": orig_mapping[idx],
                "mean_abs_shap": round(float(enc_mean_abs[idx]), 6),
                "importance_share_pct": round(float(enc_mean_abs[idx] / enc_total * 100), 2),
                "mean_signed_shap": round(float(np.mean(col_vals)), 6),
                "std_shap": round(float(np.std(col_vals, ddof=1)), 6),
            }
        )
    enc_imp_df = pd.DataFrame(enc_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Aggregated original feature importance table
    orig_mean_abs = {feat: float(np.mean(np.abs(orig_shap_df[feat]))) for feat in ALLOWED_FEATURES}
    orig_total = sum(orig_mean_abs.values())
    orig_rows = []
    for feat in ALLOWED_FEATURES:
        vals = orig_shap_df[feat].to_numpy()
        orig_rows.append(
            {
                "feature": feat,
                "mean_abs_shap": round(orig_mean_abs[feat], 6),
                "importance_share_pct": round(float(orig_mean_abs[feat] / orig_total * 100), 2),
                "mean_signed_shap": round(float(np.mean(vals)), 6),
                "median_signed_shap": round(float(np.median(vals)), 6),
                "std_shap": round(float(np.std(vals, ddof=1)), 6),
                "min_shap": round(float(np.min(vals)), 6),
                "max_shap": round(float(np.max(vals)), 6),
            }
        )
    orig_imp_df = pd.DataFrame(orig_rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # Privacy-safe category-level directional summaries (aggregate only)
    directional_summary: dict[str, Any] = {}
    age_rho, age_p = spearmanr(X_sample["age_years"], orig_shap_df["age_years"])
    directional_summary["age_years"] = {
        "spearman_rho_vs_shap": round(float(age_rho), 4),
        "spearman_p_value": float(age_p),
    }
    for cat_feat in ("breast_density", "laterality", "mammography_type", "mammography_view"):
        cat_dict = {}
        for cat_val, grp_idx in X_sample.groupby(cat_feat).groups.items():
            sub_vals = orig_shap_df.loc[list(grp_idx), cat_feat]
            cat_dict[str(cat_val)] = {
                "sample_count": int(len(sub_vals)),
                "mean_shap": round(float(sub_vals.mean()), 6),
                "median_shap": round(float(sub_vals.median()), 6),
            }
        directional_summary[cat_feat] = cat_dict

    fig_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    fig_global = plot_global_importance(orig_imp_df, enc_imp_df, actual_sample_size, fig_dir)
    fig_beeswarm = plot_beeswarm_summary(shap_pos, X_encoded, display_names, actual_sample_size, fig_dir)

    orig_csv = tables_dir / "shap_original_feature_importance.csv"
    enc_csv = tables_dir / "shap_encoded_feature_importance.csv"
    orig_imp_df.to_csv(orig_csv, index=False)
    enc_imp_df.to_csv(enc_csv, index=False)

    payload: dict[str, Any] = {
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "model_type": "RandomForestClassifier (saved pipeline, not retrained)",
        "shap_version": shap.__version__,
        "explainer_type": "shap.TreeExplainer (class 1 = cancer)",
        "base_value_probability": round(base_value, 6),
        "held_out_test_split": {
            "total_test_images": int(len(X_test)),
            "total_test_patients": int(groups_test.nunique()),
            "test_positive_images": int(y_test.sum()),
            "test_positive_rate": round(float(y_test.mean()), 4),
            "train_test_patient_overlap": 0,
        },
        "reproducible_subsample": {
            "sample_images": int(actual_sample_size),
            "sample_unique_patients": int(groups_sample.nunique()),
            "sample_positive_images": int(y_sample.sum()),
            "sample_positive_rate": round(float(y_sample.mean()), 4),
            "stratified_by": "is_cancer",
            "random_state": random_state,
        },
        "additivity_verification": {
            "max_encoded_reconstruction_error": max_additivity_error,
            "max_original_aggregation_error": max_agg_error,
        },
        "original_feature_importance": orig_imp_df.to_dict(orient="records"),
        "encoded_feature_importance": enc_imp_df.to_dict(orient="records"),
        "directional_category_summary": directional_summary,
        "limitations": LIMITATIONS,
        "artifacts": {
            "global_importance_figure": str(fig_global.relative_to(PROJECT_ROOT)),
            "beeswarm_summary_figure": str(fig_beeswarm.relative_to(PROJECT_ROOT)),
            "original_importance_csv": str(orig_csv.relative_to(PROJECT_ROOT)),
            "encoded_importance_csv": str(enc_csv.relative_to(PROJECT_ROOT)),
        },
    }

    json_path = output_dir / "explainability_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = _write_explainability_markdown(payload, output_dir)
    return {
        "payload": payload,
        "json_path": str(json_path),
        "md_path": str(md_path),
        "orig_csv": str(orig_csv),
        "enc_csv": str(enc_csv),
        "figures": [str(fig_global), str(fig_beeswarm)],
    }


def _write_explainability_markdown(payload: dict[str, Any], output_dir: Path) -> Path:
    """Write concise privacy-safe explainability documentation and limitations."""
    sub = payload["reproducible_subsample"]
    lines = [
        "# TumorInsight Random Forest SHAP Explainability Summary",
        "",
        "## Scope & Reproducibility",
        f"- **Model:** `{payload['model_path']}` (`{payload['model_type']}`, `shap=={payload['shap_version']}`).",
        f"- **Test split:** Original patient-grouped held-out split (`{payload['held_out_test_split']['total_test_images']:,}` views across `{payload['held_out_test_split']['total_test_patients']}` patients, `0` patient overlap with training).",
        f"- **Subsample:** Stratified sample of `n = {sub['sample_images']}` views (`{sub['sample_unique_patients']}` unique patients, `{sub['sample_positive_images']}` cancer views = `{sub['sample_positive_rate']*100:.2f}%`, `random_state={sub['random_state']}`).",
        f"- **Aggregation rule:** For each sample, one-hot encoded SHAP values are summed back to their parent variable ($\\phi_{{orig}} = \\sum \\phi_{{dummy}}$); global importance is $\\text{{mean}}(|\\phi_{{orig}}|)$. Max reconstruction error: `{payload['additivity_verification']['max_original_aggregation_error']:.2e}`.",
        "",
        "## Global Feature Importance (Aggregated Original Variables)",
        "| Rank | Feature | Mean |SHAP| | Share (%) | Mean Signed SHAP | Std SHAP |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(payload["original_feature_importance"], start=1):
        lines.append(
            f"| {rank} | `{row['feature']}` | {row['mean_abs_shap']:.6f} | "
            f"{row['importance_share_pct']:.2f}% | {row['mean_signed_shap']:.6f} | {row['std_shap']:.6f} |"
        )

    lines.append("")
    lines.append("## Limitations")
    for lim in payload["limitations"]:
        lines.append(f"- {lim}")

    md_path = output_dir / "explainability_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate SHAP explanations for saved Random Forest model.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Cleaned metadata CSV.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Saved Random Forest joblib.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Outputs directory.")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE, help="Stratified test sample size.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        result = run_explainability(
            input_path=args.input,
            model_path=args.model,
            output_dir=args.output_dir,
            sample_size=args.sample_size,
        )
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    print("Saved:", result["json_path"])
    print("Saved:", result["md_path"])
    print("Saved figures:", result["figures"])
    print("\n=== Aggregated Original Feature Importance ===")
    print(pd.read_csv(result["orig_csv"]).to_string(index=False))
