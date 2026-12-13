# TumorInsight Exploratory Data Analysis Summary

## Documented Aggregation Rules (Image-Level to Patient-Level)
- **Unit of analysis:** Each row represents a single mammography view (sample_id). Records grouped by patient_id; multi-view conflicts are preserved explicitly.
- **Age:** Verified unique per patient_id; aggregated via first() without loss.
- **Cancer label:** Patient-level binary status uses worst-case any_positive (1 if any image has is_cancer == 1, else 0). A separate 3-class status preserves discordant/unilateral-mixed patients: not_cancer_only, discordant_mixed, cancer_only.
- **Breast density:** Patient-level density preserves conflicting observations explicitly as a 3-class field: not_dense_only, dense_only, conflicting_mixed (when both dense and not_dense appear for a patient).
- **BI-RADS:** Patient-level BI-RADS uses max(birads_category) across all images for a patient, reflecting the highest-suspicion or known-malignancy assessment (BI-RADS 0 remains 0 only when all views are 0). Multi-BI-RADS patient discordance is tracked separately.
- **Laterality:** Patient-level imaging coverage is categorized as L_only, R_only, or bilateral_L_R. Cancer involvement laterality among cancer patients is summarized separately over positive rows.
- **Missingness:** Image-level missingness counts null values per column; patient-level missingness reports patients with at least one missing value and patients missing all values for sparse fields.

## Key Quantitative Findings
- **Sample sizes:** `9,097` images across `2,636` unique patients (median `4` images/patient, range `1–9`).
- **Age:** Patient-level median `49` years (IQR `42–56`, range `21–89`). Cancer patients (`median 50`y) skew older than non-cancer patients (`median 49`y).
- **Breast density:** Image-level `{'not_dense': 5601, 'dense': 3496}` vs. patient-level `{'not_dense_only': 1670, 'dense_only': 956, 'conflicting_mixed': 10}` (preserving `10` conflicting patients).
- **Cancer labels:** Image-level `{'not_cancer': 8221, 'cancer': 876}` (`9.63%` positive) vs. patient-level `{'not_cancer': 2320, 'cancer': 316}` (`11.99%` positive), including `168` discordant/unilateral-mixed patients.
- **BI-RADS:** Image-level `{0: 30, 1: 3694, 2: 3864, 3: 542, 4: 227, 5: 322, 6: 418}` vs. patient-level max `{0: 5, 1: 874, 2: 1226, 3: 179, 4: 94, 5: 120, 6: 138}`; `622` patients have >1 BI-RADS value across views.
- **Laterality:** Image-level `{'R': 4566, 'L': 4531}`; patient-level coverage `{'bilateral_L_R': 1855, 'R_only': 401, 'L_only': 380}`; cancer involvement laterality `{'L_only': 113, 'bilateral_L_R': 112, 'R_only': 91}`.
- **Missingness:** Only `icd11_code` (`8,281`, `91.03%`) and `ground_truth_report` (`3`, `0.03%`) contain nulls.