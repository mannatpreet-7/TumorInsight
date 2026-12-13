# TumorInsight Random Forest SHAP Explainability Summary

## Scope & Reproducibility
- **Model:** `models\random_forest.joblib` (`RandomForestClassifier (saved pipeline, not retrained)`, `shap==0.54.1`).
- **Test split:** Original patient-grouped held-out split (`1,818` views across `528` patients, `0` patient overlap with training).
- **Subsample:** Stratified sample of `n = 300` views (`235` unique patients, `29` cancer views = `9.67%`, `random_state=42`).
- **Aggregation rule:** For each sample, one-hot encoded SHAP values are summed back to their parent variable ($\phi_{orig} = \sum \phi_{dummy}$); global importance is $\text{mean}(|\phi_{orig}|)$. Max reconstruction error: `4.07e-15`.

## Global Feature Importance (Aggregated Original Variables)
| Rank | Feature | Mean |SHAP| | Share (%) | Mean Signed SHAP | Std SHAP |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `age_years` | 0.118932 | 43.71% | -0.089843 | 0.104182 |
| 2 | `mammography_type` | 0.080652 | 29.64% | -0.030173 | 0.102363 |
| 3 | `breast_density` | 0.044118 | 16.22% | 0.004921 | 0.056503 |
| 4 | `laterality` | 0.025348 | 9.32% | -0.003374 | 0.032869 |
| 5 | `mammography_view` | 0.003015 | 1.11% | -0.001709 | 0.003578 |

## Limitations
- Explains the saved Random Forest classifier's learned associations (held-out test ROC-AUC = 0.5665, PR-AUC = 0.1485), not causal biological risk factors.
- Because the metadata-only model has modest discriminative signal without mammogram pixels or radiomics, SHAP magnitudes reflect weak tabular patterns rather than diagnostic biomarkers.
- Age and breast density are strongly inversely correlated in this cohort (patient-level rank-biserial r = -0.4353); TreeExplainer path-dependent attribution splits shared variance across correlated features depending on tree split order.
- Aggregating one-hot encoded dummies back to original categorical variables preserves exact additive sample contributions (phi_orig = sum(phi_dummies)), but opposite category effects can partially cancel in raw means; directionality should be read from category-level means and the beeswarm summary plot.
- Computed on a stratified subsample (n = 300) of the held-out patient-grouped test split (n = 1,818) for reproducibility and runtime efficiency; all outputs are strictly aggregate and contain no patient or sample identifiers.