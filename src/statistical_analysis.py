"""Patient-level statistical hypothesis testing for TumorInsight.

Performs chi-square tests, Mann-Whitney U tests, odds ratios, effect sizes,
95% confidence intervals, age-stratified Cochran-Mantel-Haenszel adjustment,
and multiple-testing correction (Holm-Bonferroni & Benjamini-Hochberg FDR) on
patient-aggregated metadata while documenting assumptions and mixed-density handling.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eda import build_patient_table, load_cleaned_metadata

DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "imdb_cleaned.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"

BOOTSTRAP_ITERATIONS = 2000
RANDOM_SEED = 42

DOCUMENTATION = {
    "unit_of_analysis": (
        "All inferential tests are conducted strictly at the patient level (n = 2,636 unique patient_id) "
        "rather than the image level (n = 9,097 views) to satisfy observation independence and prevent "
        "within-patient clustering inflation."
    ),
    "aggregation_rules": {
        "age_years": "Verified unique per patient_id (0 intra-patient conflicts); aggregated via first().",
        "cancer_status": (
            "Worst-case any-positive rule: is_cancer_any = 1 if any view for the patient is labeled cancer "
            "(n = 316), else 0 (n = 2,320). Preserves 168 discordant/unilateral-mixed patients as positive at patient level."
        ),
        "breast_density": (
            "3-class status (not_dense_only, dense_only, conflicting_mixed) derived from all views per patient."
        ),
    },
    "mixed_density_handling": {
        "conflicting_patient_count": 10,
        "strategy": (
            "Ten patients exhibit both 'dense' and 'not_dense' labels across views. Primary binary comparisons "
            "exclude these 10 ambiguous patients (consistent-density complete-case cohort, n = 2,626). Three "
            "sensitivity analyses test robustness on the full cohort (n = 2,636): (A) 3-class contingency table, "
            "(B) any-dense conservative reassignment (conflicting -> dense), and (C) not-dense reassignment "
            "(conflicting -> not_dense)."
        ),
    },
    "assumptions": {
        "chi_square": (
            "Requires independent observations (satisfied at patient level) and expected cell counts >= 5 in "
            "at least 80% of cells with no zero cells. Minimum expected count is recorded per test, and Fisher's "
            "exact test is also computed for 2x2 tables as a small-cell cross-check."
        ),
        "mann_whitney_u": (
            "Non-parametric rank-based comparison chosen instead of Student's t-test because age_years exhibits "
            "right skewness and non-normality (verified via D'Agostino-Pearson & Shapiro-Wilk tests)."
        ),
        "confidence_intervals": (
            "2x2 odds ratios and relative risks use Woolf / log-scale asymptotic 95% CIs (with Haldane-Anscombe "
            "0.5 correction only if any cell is 0). Effect sizes (Cramer's V, rank-biserial r, median difference) "
            "use percentile 95% bootstrap CIs (2,000 resamples, seed=42)."
        ),
        "multiple_testing": (
            "Holm-Bonferroni (FWER control) and Benjamini-Hochberg (FDR control) adjustments are applied across "
            "the full family of patient-level hypothesis tests at alpha = 0.05."
        ),
    },
}


def _bootstrap_ci(
    data_fn: Any,
    arrays: tuple[np.ndarray, ...],
    n_boot: int = BOOTSTRAP_ITERATIONS,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    """Compute percentile 95% bootstrap CI for a statistic over paired/grouped 1D arrays."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats_boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sampled = tuple(arr[idx] for arr in arrays)
        stats_boot[i] = data_fn(*sampled)
    low, high = np.nanpercentile(stats_boot, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def _cramers_v_from_table(table: np.ndarray, chi2_stat: float) -> float:
    """Compute bias-uncorrected Cramer's V from a contingency table and chi-square statistic."""
    n = float(table.sum())
    min_dim = min(table.shape) - 1
    if n == 0 or min_dim <= 0:
        return 0.0
    return float(math.sqrt(chi2_stat / (n * min_dim)))


def _odds_ratio_and_ci(a_pos_exp: int, b_neg_exp: int, c_pos_unexp: int, d_neg_unexp: int) -> dict[str, Any]:
    """Compute Odds Ratio, Relative Risk, and Risk Difference with 95% CIs.

    Table layout:
      Exposed (1):   a_pos_exp (outcome=1), b_neg_exp (outcome=0)
      Unexposed (0): c_pos_unexp (outcome=1), d_neg_unexp (outcome=0)
    """
    a, b, c, d = float(a_pos_exp), float(b_neg_exp), float(c_pos_unexp), float(d_neg_unexp)
    haldane = 0.5 if min(a, b, c, d) == 0 else 0.0
    a_c, b_c, c_c, d_c = a + haldane, b + haldane, c + haldane, d + haldane

    or_val = (a_c * d_c) / (b_c * c_c)
    se_log_or = math.sqrt(1.0 / a_c + 1.0 / b_c + 1.0 / c_c + 1.0 / d_c)
    or_ci_low = math.exp(math.log(or_val) - 1.96 * se_log_or)
    or_ci_high = math.exp(math.log(or_val) + 1.96 * se_log_or)

    n1 = a_c + b_c
    n0 = c_c + d_c
    p1 = a / (a + b) if (a + b) > 0 else 0.0
    p0 = c / (c + d) if (c + d) > 0 else 0.0
    rr_val = (a_c / n1) / (c_c / n0)
    se_log_rr = math.sqrt((1.0 / a_c - 1.0 / n1) + (1.0 / c_c - 1.0 / n0))
    rr_ci_low = math.exp(math.log(rr_val) - 1.96 * se_log_rr)
    rr_ci_high = math.exp(math.log(rr_val) + 1.96 * se_log_rr)

    rd_val = p1 - p0
    se_rd = math.sqrt(p1 * (1.0 - p1) / (a + b) + p0 * (1.0 - p0) / (c + d))
    rd_ci_low = rd_val - 1.96 * se_rd
    rd_ci_high = rd_val + 1.96 * se_rd

    return {
        "odds_ratio": round(or_val, 4),
        "or_ci_95": [round(or_ci_low, 4), round(or_ci_high, 4)],
        "relative_risk": round(rr_val, 4),
        "rr_ci_95": [round(rr_ci_low, 4), round(rr_ci_high, 4)],
        "risk_difference_pct": round(rd_val * 100, 2),
        "rd_ci_95_pct": [round(rd_ci_low * 100, 2), round(rd_ci_high * 100, 2)],
    }


def run_chi_square_test(
    test_id: str,
    description: str,
    exposure: pd.Series,
    outcome: pd.Series,
    exposed_label: Any | None = None,
    unexposed_label: Any | None = None,
    outcome_positive: Any = 1,
) -> dict[str, Any]:
    """Run a Pearson chi-square test with Cramer's V, expected-count checks, and 2x2 OR/CI."""
    ct = pd.crosstab(exposure, outcome)
    table = ct.to_numpy(dtype=int)
    chi2_stat, p_val, dof, expected = stats.chi2_contingency(table, correction=False)
    min_expected = float(expected.min())
    cells_lt_5 = int((expected < 5).sum())

    x_arr = exposure.to_numpy()
    y_arr = outcome.to_numpy()

    def _boot_v(xb: np.ndarray, yb: np.ndarray) -> float:
        sub_ct = pd.crosstab(xb, yb).to_numpy(dtype=float)
        if sub_ct.shape[0] < 2 or sub_ct.shape[1] < 2:
            return float("nan")
        c2 = stats.chi2_contingency(sub_ct, correction=False)[0]
        return _cramers_v_from_table(sub_ct, c2)

    cramers_v = _cramers_v_from_table(table, chi2_stat)
    v_ci = _bootstrap_ci(_boot_v, (x_arr, y_arr))

    result: dict[str, Any] = {
        "test_id": test_id,
        "test_type": "Chi-Square",
        "description": description,
        "n_patients": int(table.sum()),
        "statistic_name": "chi2",
        "statistic": round(float(chi2_stat), 4),
        "dof": int(dof),
        "p_value_raw": float(p_val),
        "effect_size_name": "Cramer's V",
        "effect_size": round(cramers_v, 4),
        "effect_size_ci_95": list(v_ci),
        "min_expected_cell_count": round(min_expected, 2),
        "cells_expected_lt_5": cells_lt_5,
        "assumption_met_expected_ge_5": bool(cells_lt_5 == 0),
        "contingency_table": {
            str(row_idx): {str(col_idx): int(ct.loc[row_idx, col_idx]) for col_idx in ct.columns}
            for row_idx in ct.index
        },
    }

    if table.shape == (2, 2) and exposed_label is not None and unexposed_label is not None:
        other_outcome = [c for c in ct.columns if c != outcome_positive][0]
        a = int(ct.loc[exposed_label, outcome_positive])
        b = int(ct.loc[exposed_label, other_outcome])
        c = int(ct.loc[unexposed_label, outcome_positive])
        d = int(ct.loc[unexposed_label, other_outcome])
        fisher_or, fisher_p = stats.fisher_exact([[a, b], [c, d]])
        result["fisher_exact_p"] = float(fisher_p)
        result["fisher_exact_or"] = round(float(fisher_or), 4)
        result.update(_odds_ratio_and_ci(a, b, c, d))

    return result


def run_mann_whitney_test(
    test_id: str,
    description: str,
    values: pd.Series,
    group_indicator: pd.Series,
    group1_label: Any,
    group0_label: Any,
) -> dict[str, Any]:
    """Run a two-sided Mann-Whitney U test with rank-biserial correlation and bootstrap 95% CIs."""
    g1 = values.loc[group_indicator == group1_label].to_numpy(dtype=float)
    g0 = values.loc[group_indicator == group0_label].to_numpy(dtype=float)
    n1, n0 = len(g1), len(g0)

    u_stat, p_val = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    cles = float(u_stat) / (n1 * n0)
    rank_biserial = 2.0 * cles - 1.0
    median_diff = float(np.median(g1) - np.median(g0))
    mean_diff = float(np.mean(g1) - np.mean(g0))

    # Stratified bootstrap resampling within each group for 95% CIs
    rng = np.random.default_rng(RANDOM_SEED)
    rb_boot = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    med_boot = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    for i in range(BOOTSTRAP_ITERATIONS):
        b1 = rng.choice(g1, size=n1, replace=True)
        b0 = rng.choice(g0, size=n0, replace=True)
        u_b = stats.mannwhitneyu(b1, b0, alternative="two-sided")[0]
        rb_boot[i] = 2.0 * (u_b / (n1 * n0)) - 1.0
        med_boot[i] = np.median(b1) - np.median(b0)

    rb_ci = [round(float(np.percentile(rb_boot, 2.5)), 4), round(float(np.percentile(rb_boot, 97.5)), 4)]
    med_ci = [round(float(np.percentile(med_boot, 2.5)), 4), round(float(np.percentile(med_boot, 97.5)), 4)]

    return {
        "test_id": test_id,
        "test_type": "Mann-Whitney U",
        "description": description,
        "n_patients": int(n1 + n0),
        "group1": {
            "label": str(group1_label),
            "n": int(n1),
            "median": round(float(np.median(g1)), 2),
            "q25": round(float(np.percentile(g1, 25)), 2),
            "q75": round(float(np.percentile(g1, 75)), 2),
            "mean": round(float(np.mean(g1)), 2),
            "std": round(float(np.std(g1, ddof=1)), 2),
        },
        "group0": {
            "label": str(group0_label),
            "n": int(n0),
            "median": round(float(np.median(g0)), 2),
            "q25": round(float(np.percentile(g0, 25)), 2),
            "q75": round(float(np.percentile(g0, 75)), 2),
            "mean": round(float(np.mean(g0)), 2),
            "std": round(float(np.std(g0, ddof=1)), 2),
        },
        "statistic_name": "U",
        "statistic": round(float(u_stat), 2),
        "dof": None,
        "p_value_raw": float(p_val),
        "effect_size_name": "Rank-biserial r",
        "effect_size": round(rank_biserial, 4),
        "effect_size_ci_95": rb_ci,
        "cles_p_superiority": round(cles, 4),
        "median_difference": round(median_diff, 2),
        "median_difference_ci_95": med_ci,
        "mean_difference": round(mean_diff, 2),
    }


def apply_multiple_testing_correction(tests: list[dict[str, Any]], alpha: float = 0.05) -> None:
    """Apply Holm-Bonferroni and Benjamini-Hochberg FDR corrections in-place."""
    m = len(tests)
    if m == 0:
        return
    raw_p = np.array([float(t["p_value_raw"]) for t in tests], dtype=float)
    order = np.argsort(raw_p)

    # Holm-Bonferroni step-down adjusted p-values
    holm = np.empty(m, dtype=float)
    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        adj = raw_p[orig_idx] * (m - rank_idx)
        running_max = max(running_max, adj)
        holm[orig_idx] = min(1.0, running_max)

    # Benjamini-Hochberg step-up FDR q-values
    bh = np.empty(m, dtype=float)
    running_min = 1.0
    for rev_pos in range(m - 1, -1, -1):
        orig_idx = order[rev_pos]
        adj = raw_p[orig_idx] * m / (rev_pos + 1)
        running_min = min(running_min, adj)
        bh[orig_idx] = min(1.0, running_min)

    for idx, t in enumerate(tests):
        t["p_value_holm"] = float(holm[idx])
        t["p_value_bh_fdr"] = float(bh[idx])
        t["significant_raw_0_05"] = bool(raw_p[idx] < alpha)
        t["significant_holm_0_05"] = bool(holm[idx] < alpha)
        t["significant_bh_fdr_0_05"] = bool(bh[idx] < alpha)


def compute_cmh_age_adjusted_density_cancer(consistent_df: pd.DataFrame) -> dict[str, Any]:
    """Compute age-stratified (<50 vs >=50) and Cochran-Mantel-Haenszel adjusted OR for density -> cancer."""
    df_work = consistent_df.copy()
    df_work["age_stratum"] = np.where(df_work["age_years"] >= 50, "age_ge_50", "age_lt_50")

    strata_results: dict[str, Any] = {}
    num_mh = 0.0
    den_mh = 0.0
    robins_r = 0.0
    robins_s = 0.0
    robins_p_num = 0.0
    robins_q_num = 0.0
    cmh_num = 0.0
    cmh_var = 0.0

    for stratum in ("age_lt_50", "age_ge_50"):
        sub = df_work[df_work["age_stratum"] == stratum]
        ct = pd.crosstab(sub["density_status_3class"], sub["is_cancer_any"])
        a = int(ct.loc["dense_only", 1])
        b = int(ct.loc["dense_only", 0])
        c = int(ct.loc["not_dense_only", 1])
        d = int(ct.loc["not_dense_only", 0])
        n_k = float(a + b + c + d)

        stratum_metrics = _odds_ratio_and_ci(a, b, c, d)
        stratum_metrics["n_patients"] = int(n_k)
        stratum_metrics["counts"] = {"dense_cancer": a, "dense_not_cancer": b, "not_dense_cancer": c, "not_dense_not_cancer": d}
        strata_results[stratum] = stratum_metrics

        num_mh += (a * d) / n_k
        den_mh += (b * c) / n_k

        r_k = (a * d) / n_k
        s_k = (b * c) / n_k
        p_k = (a + d) / n_k
        q_k = (b + c) / n_k
        robins_r += r_k
        robins_s += s_k
        robins_p_num += p_k * r_k
        robins_q_num += (p_k * s_k + q_k * r_k)

        n1_k = a + b
        n0_k = c + d
        m1_k = a + c
        m0_k = b + d
        e_a = (n1_k * m1_k) / n_k
        v_a = (n1_k * n0_k * m1_k * m0_k) / ((n_k ** 2) * (n_k - 1.0))
        cmh_num += a - e_a
        cmh_var += v_a

    # Mantel-Haenszel pooled OR & Robins-Breslow-Greenland variance
    or_mh = num_mh / den_mh
    var_log_mh = (
        robins_p_num / (2.0 * robins_r ** 2)
        + robins_q_num / (2.0 * robins_r * robins_s)
        + sum(
            ((s["counts"]["not_dense_cancer"] + s["counts"]["dense_not_cancer"]) / s["n_patients"])
            * ((s["counts"]["not_dense_cancer"] * s["counts"]["dense_not_cancer"]) / s["n_patients"])
            for s in strata_results.values()
        )
        / (2.0 * robins_s ** 2)
    )
    se_log_mh = math.sqrt(var_log_mh)
    mh_ci_low = math.exp(math.log(or_mh) - 1.96 * se_log_mh)
    mh_ci_high = math.exp(math.log(or_mh) + 1.96 * se_log_mh)

    cmh_chi2 = (cmh_num ** 2) / cmh_var
    cmh_p = float(stats.chi2.sf(cmh_chi2, df=1))

    return {
        "cohort_n": int(len(df_work)),
        "stratification_variable": "age_ge_50 (<50 vs >=50 years)",
        "strata": strata_results,
        "cmh_adjusted_or": round(or_mh, 4),
        "cmh_or_ci_95": [round(mh_ci_low, 4), round(mh_ci_high, 4)],
        "cmh_chi2": round(float(cmh_chi2), 4),
        "cmh_p_value": cmh_p,
    }


def compute_normality_diagnostics(patient_df: pd.DataFrame) -> dict[str, Any]:
    """Run normality diagnostics on patient-level age to justify non-parametric Mann-Whitney U."""
    diagnostics: dict[str, Any] = {}
    groups = {
        "all_patients": patient_df["age_years"],
        "cancer_patients": patient_df.loc[patient_df["is_cancer_any"] == 1, "age_years"],
        "not_cancer_patients": patient_df.loc[patient_df["is_cancer_any"] == 0, "age_years"],
        "dense_only_patients": patient_df.loc[patient_df["density_status_3class"] == "dense_only", "age_years"],
        "not_dense_only_patients": patient_df.loc[patient_df["density_status_3class"] == "not_dense_only", "age_years"],
    }
    for name, series in groups.items():
        arr = series.to_numpy(dtype=float)
        sw_stat, sw_p = stats.shapiro(arr)
        dp_stat, dp_p = stats.normaltest(arr)
        diagnostics[name] = {
            "n": int(len(arr)),
            "skewness": round(float(stats.skew(arr)), 4),
            "kurtosis_excess": round(float(stats.kurtosis(arr)), 4),
            "shapiro_wilk_stat": round(float(sw_stat), 4),
            "shapiro_wilk_p": float(sw_p),
            "dagostino_pearson_k2": round(float(dp_stat), 4),
            "dagostino_pearson_p": float(dp_p),
        }
    return diagnostics


def run_statistical_analysis(
    input_path: Path = DEFAULT_INPUT_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute patient-level statistical tests, save aggregate JSON/CSV/Markdown outputs."""
    df = load_cleaned_metadata(input_path)
    patient_df = build_patient_table(df)
    consistent_df = patient_df[patient_df["density_status_3class"] != "conflicting_mixed"].copy()

    patient_df["density_any_dense"] = np.where(
        patient_df["density_status_3class"] == "not_dense_only", "not_dense_only", "any_dense"
    )
    patient_df["density_strict_dense"] = np.where(
        patient_df["density_status_3class"] == "dense_only", "dense_only", "not_dense_or_mixed"
    )
    patient_df["age_ge_50"] = np.where(patient_df["age_years"] >= 50, "age_ge_50", "age_lt_50")
    consistent_df["age_ge_50"] = np.where(consistent_df["age_years"] >= 50, "age_ge_50", "age_lt_50")
    patient_df["age_bracket"] = pd.cut(
        patient_df["age_years"], bins=[20, 30, 40, 50, 60, 70, 90], right=False
    ).astype(str)

    tests: list[dict[str, Any]] = [
        run_chi_square_test(
            test_id="density_vs_cancer_consistent",
            description="Primary: Consistent breast density (dense_only vs not_dense_only) vs patient cancer status (n=2,626)",
            exposure=consistent_df["density_status_3class"],
            outcome=consistent_df["is_cancer_any"],
            exposed_label="dense_only",
            unexposed_label="not_dense_only",
            outcome_positive=1,
        ),
        run_chi_square_test(
            test_id="density_3class_vs_cancer",
            description="Sensitivity A: 3-class density (incl. conflicting_mixed) vs patient cancer status (n=2,636)",
            exposure=patient_df["density_status_3class"],
            outcome=patient_df["is_cancer_any"],
        ),
        run_chi_square_test(
            test_id="density_any_dense_vs_cancer",
            description="Sensitivity B: Any-dense (conflicting -> dense) vs not_dense_only vs patient cancer status (n=2,636)",
            exposure=patient_df["density_any_dense"],
            outcome=patient_df["is_cancer_any"],
            exposed_label="any_dense",
            unexposed_label="not_dense_only",
            outcome_positive=1,
        ),
        run_chi_square_test(
            test_id="density_strict_dense_vs_cancer",
            description="Sensitivity C: Strict dense_only vs not_dense_or_mixed vs patient cancer status (n=2,636)",
            exposure=patient_df["density_strict_dense"],
            outcome=patient_df["is_cancer_any"],
            exposed_label="dense_only",
            unexposed_label="not_dense_or_mixed",
            outcome_positive=1,
        ),
        run_mann_whitney_test(
            test_id="age_vs_cancer_mwu",
            description="Primary: Patient age (years) by cancer status (any-positive vs not_cancer_only, n=2,636)",
            values=patient_df["age_years"],
            group_indicator=patient_df["is_cancer_any"],
            group1_label=1,
            group0_label=0,
        ),
        run_chi_square_test(
            test_id="age_bracket_vs_cancer",
            description="Patient age decade brackets ([20,30) to [70,90)) vs patient cancer status (n=2,636)",
            exposure=patient_df["age_bracket"],
            outcome=patient_df["is_cancer_any"],
        ),
        run_chi_square_test(
            test_id="age_ge_50_vs_cancer",
            description="Age threshold (age >= 50 vs < 50) vs patient cancer status (n=2,636)",
            exposure=patient_df["age_ge_50"],
            outcome=patient_df["is_cancer_any"],
            exposed_label="age_ge_50",
            unexposed_label="age_lt_50",
            outcome_positive=1,
        ),
        run_mann_whitney_test(
            test_id="age_vs_density_consistent_mwu",
            description="Primary: Patient age (years) by consistent breast density (dense_only vs not_dense_only, n=2,626)",
            values=consistent_df["age_years"],
            group_indicator=consistent_df["density_status_3class"],
            group1_label="dense_only",
            group0_label="not_dense_only",
        ),
        run_chi_square_test(
            test_id="age_lt_50_vs_density_consistent",
            description="Age < 50 vs >= 50 vs consistent breast density (dense_only, n=2,626)",
            exposure=consistent_df["age_ge_50"],
            outcome=consistent_df["density_status_3class"],
            exposed_label="age_lt_50",
            unexposed_label="age_ge_50",
            outcome_positive="dense_only",
        ),
    ]

    apply_multiple_testing_correction(tests, alpha=0.05)

    cmh_adjusted = compute_cmh_age_adjusted_density_cancer(consistent_df)
    normality = compute_normality_diagnostics(patient_df)

    payload: dict[str, Any] = {
        "documentation": DOCUMENTATION,
        "cohort_summary": {
            "total_patients": int(len(patient_df)),
            "consistent_density_patients": int(len(consistent_df)),
            "conflicting_density_patients": int((patient_df["density_status_3class"] == "conflicting_mixed").sum()),
            "cancer_any_patients": int((patient_df["is_cancer_any"] == 1).sum()),
            "discordant_cancer_patients": int((patient_df["cancer_status_3class"] == "discordant_mixed").sum()),
            "not_cancer_only_patients": int((patient_df["is_cancer_any"] == 0).sum()),
        },
        "normality_diagnostics": normality,
        "hypothesis_tests": tests,
        "age_stratified_density_cancer": cmh_adjusted,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "statistical_analysis.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary_rows = []
    for t in tests:
        summary_rows.append(
            {
                "test_id": t["test_id"],
                "test_type": t["test_type"],
                "n_patients": t["n_patients"],
                "statistic_name": t["statistic_name"],
                "statistic": t["statistic"],
                "dof": t.get("dof"),
                "p_value_raw": round(t["p_value_raw"], 6),
                "p_value_holm": round(t["p_value_holm"], 6),
                "p_value_bh_fdr": round(t["p_value_bh_fdr"], 6),
                "significant_bh_0_05": t["significant_bh_fdr_0_05"],
                "effect_size_name": t["effect_size_name"],
                "effect_size": t["effect_size"],
                "effect_size_ci_low": t["effect_size_ci_95"][0],
                "effect_size_ci_high": t["effect_size_ci_95"][1],
                "odds_ratio": t.get("odds_ratio"),
                "or_ci_low": t["or_ci_95"][0] if "or_ci_95" in t else None,
                "or_ci_high": t["or_ci_95"][1] if "or_ci_95" in t else None,
            }
        )
    csv_path = tables_dir / "statistical_tests_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False)

    md_path = _write_markdown_report(payload, output_dir)
    return {
        "payload": payload,
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "md_path": str(md_path),
    }


def _write_markdown_report(payload: dict[str, Any], output_dir: Path) -> Path:
    """Write a concise Markdown report of patient-level statistical tests and assumptions."""
    cmh = payload["age_stratified_density_cancer"]
    lines = [
        "# TumorInsight Patient-Level Statistical Analysis",
        "",
        "## Aggregation Rules & Mixed-Density Handling",
        f"- **Unit of analysis:** {DOCUMENTATION['unit_of_analysis']}",
        f"- **Cancer status:** {DOCUMENTATION['aggregation_rules']['cancer_status']}",
        f"- **Mixed-density handling:** {DOCUMENTATION['mixed_density_handling']['strategy']}",
        "",
        "## Hypothesis Test Results (Holm & Benjamini-Hochberg Corrected)",
        "| Test ID | Type | n | Statistic | Raw p | Holm p | BH FDR q | Effect Size (95% CI) | OR (95% CI) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for t in payload["hypothesis_tests"]:
        eff = f"{t['effect_size_name']}={t['effect_size']:.4f} [{t['effect_size_ci_95'][0]:.4f}, {t['effect_size_ci_95'][1]:.4f}]"
        or_str = (
            f"{t['odds_ratio']:.4f} [{t['or_ci_95'][0]:.4f}, {t['or_ci_95'][1]:.4f}]"
            if "odds_ratio" in t
            else "—"
        )
        lines.append(
            f"| {t['test_id']} | {t['test_type']} | {t['n_patients']} | "
            f"{t['statistic_name']}={t['statistic']} | {t['p_value_raw']:.3e} | "
            f"{t['p_value_holm']:.3e} | {t['p_value_bh_fdr']:.3e} | {eff} | {or_str} |"
        )

    lines.extend(
        [
            "",
            "## Age-Stratified Density → Cancer Check (Cochran-Mantel-Haenszel)",
            f"- **Age < 50 (`n={cmh['strata']['age_lt_50']['n_patients']}`):** "
            f"OR = {cmh['strata']['age_lt_50']['odds_ratio']:.4f} (95% CI {cmh['strata']['age_lt_50']['or_ci_95']})",
            f"- **Age >= 50 (`n={cmh['strata']['age_ge_50']['n_patients']}`):** "
            f"OR = {cmh['strata']['age_ge_50']['odds_ratio']:.4f} (95% CI {cmh['strata']['age_ge_50']['or_ci_95']})",
            f"- **CMH Age-Adjusted Pooled OR:** {cmh['cmh_adjusted_or']:.4f} "
            f"(95% CI {cmh['cmh_or_ci_95']}, chi2={cmh['cmh_chi2']}, p={cmh['cmh_p_value']:.3e})",
        ]
    )

    md_path = output_dir / "statistical_report.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run patient-level statistical tests on cleaned metadata.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH, help="Cleaned CSV path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Outputs directory.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        res = run_statistical_analysis(input_path=args.input, output_dir=args.output_dir)
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}") from None
    print("Saved:", res["json_path"])
    print("Saved:", res["csv_path"])
    print("Saved:", res["md_path"])
    print("\n=== Summary Table ===")
    print(pd.read_csv(res["csv_path"]).to_string(index=False))
