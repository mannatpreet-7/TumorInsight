# TumorInsight Patient-Level Statistical Analysis

## Aggregation Rules & Mixed-Density Handling
- **Unit of analysis:** All inferential tests are conducted strictly at the patient level (n = 2,636 unique patient_id) rather than the image level (n = 9,097 views) to satisfy observation independence and prevent within-patient clustering inflation.
- **Cancer status:** Worst-case any-positive rule: is_cancer_any = 1 if any view for the patient is labeled cancer (n = 316), else 0 (n = 2,320). Preserves 168 discordant/unilateral-mixed patients as positive at patient level.
- **Mixed-density handling:** Ten patients exhibit both 'dense' and 'not_dense' labels across views. Primary binary comparisons exclude these 10 ambiguous patients (consistent-density complete-case cohort, n = 2,626). Three sensitivity analyses test robustness on the full cohort (n = 2,636): (A) 3-class contingency table, (B) any-dense conservative reassignment (conflicting -> dense), and (C) not-dense reassignment (conflicting -> not_dense).

## Hypothesis Test Results (Holm & Benjamini-Hochberg Corrected)
| Test ID | Type | n | Statistic | Raw p | Holm p | BH FDR q | Effect Size (95% CI) | OR (95% CI) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| density_vs_cancer_consistent | Chi-Square | 2626 | chi2=10.7967 | 1.017e-03 | 5.964e-03 | 1.670e-03 | Cramer's V=0.0641 [0.0254, 0.1012] | 1.4875 [1.1725, 1.8870] |
| density_3class_vs_cancer | Chi-Square | 2636 | chi2=10.8402 | 4.427e-03 | 1.328e-02 | 5.691e-03 | Cramer's V=0.0641 [0.0305, 0.1058] | — |
| density_any_dense_vs_cancer | Chi-Square | 2636 | chi2=10.6287 | 1.113e-03 | 5.964e-03 | 1.670e-03 | Cramer's V=0.0635 [0.0237, 0.1032] | 1.4816 [1.1685, 1.8787] |
| density_strict_dense_vs_cancer | Chi-Square | 2636 | chi2=10.8386 | 9.941e-04 | 5.964e-03 | 1.670e-03 | Cramer's V=0.0641 [0.0242, 0.1046] | 1.4879 [1.1732, 1.8869] |
| age_vs_cancer_mwu | Mann-Whitney U | 2636 | U=372949.0 | 6.146e-01 | 6.146e-01 | 6.146e-01 | Rank-biserial r=0.0174 [-0.0636, 0.0940] | — |
| age_bracket_vs_cancer | Chi-Square | 2636 | chi2=50.8639 | 9.222e-10 | 6.456e-09 | 2.767e-09 | Cramer's V=0.1389 [0.1027, 0.1921] | — |
| age_ge_50_vs_cancer | Chi-Square | 2636 | chi2=2.6858 | 1.012e-01 | 2.025e-01 | 1.139e-01 | Cramer's V=0.0319 [0.0019, 0.0686] | 1.2170 [0.9620, 1.5397] |
| age_vs_density_consistent_mwu | Mann-Whitney U | 2626 | U=450766.5 | 3.416e-77 | 3.075e-76 | 3.075e-76 | Rank-biserial r=-0.4353 [-0.4745, -0.3954] | — |
| age_lt_50_vs_density_consistent | Chi-Square | 2626 | chi2=315.359 | 1.485e-70 | 1.188e-69 | 6.684e-70 | Cramer's V=0.3465 [0.3117, 0.3824] | 4.7694 [3.9890, 5.7026] |

## Age-Stratified Density → Cancer Check (Cochran-Mantel-Haenszel)
- **Age < 50 (`n=1411`):** OR = 2.2011 (95% CI [1.5422, 3.1415])
- **Age >= 50 (`n=1215`):** OR = 1.2397 (95% CI [0.8225, 1.8687])
- **CMH Age-Adjusted Pooled OR:** 1.7456 (95% CI [1.3428, 2.2692], chi2=17.0563, p=3.629e-05)