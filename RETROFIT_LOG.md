# Retrofit audit and provenance

## Authority and preservation

Read the complete proposal text from its Word XML before implementing, then inspected all five project-owned Python files, README, requirements, and all six legacy results CSVs. The proposal and contract agree on all experimental parameters. No research-design deviations were introduced.

The source archive and proposal were opened read-only. No .venv, .idea or .git content was extracted. The existing workspace main.py was left unchanged. The new project is independently contained in ECE225A-Statistical-Reliability.

Source SHA-256:
- ECE285-Fairness.zip: C529FE519BE4DFEC464601F8DB56F8055272A7878E0B51831C46AF98573B56BB
- ECE 225 Final Project Proposal.docx: 43AEBAD407087D69130888DD3B5D8FFB9208663BDB25356453A4C78D28CDCA5A
- data/bank-full.csv: D1513EC63B385506F7CFCE9F2C5CAA9FE99E7BA4E8C3FA264B3AAF0F849ED32D

The dataset was absent from the source archive. Retrieved on 2026-11-29 from https://archive.ics.uci.edu/static/public/222/bank+marketing.zip, extracting only bank.zip's bank-full.csv for distribution. Reference and replacement instructions are in README.md.

## Audit and modifications

| Legacy item | Disposition |
|---|---|
| baseline.build_model | Function copied unchanged, including StandardScaler, OneHotEncoder, Pipeline and LogisticRegression settings |
| baseline.prepare_features | Reused feature/label/group separation; removed optional age-exclusion branch; age is always included |
| baseline.evaluate_model | Preserved group masking and confusion_matrix(labels=[0,1]); returns TP/FP/TN/FN and eligible totals; removed fairness gap and unrelated aggregate scores; handles empty groups |
| preprocessing.load_data | Preserved pandas semicolon parsing, target mapping and duration removal; changed age boundaries and added simple source validation |
| preprocessing.explore_data | Preserved group aggregation and subscription rates; returns ordered summary for full/train/test output; printing/saving moved into main |
| preprocessing.split_data | Preserved joint string stratification and seed 42; changed 60/20/20 train/validation/test to one 70/30 train/test split |
| fairness_unawareness.py | Audited; omitted age-removal experiment |
| inprocessing.py | Audited; omitted Fairlearn reductions and mitigation |
| threshold_analysis.py | Audited; omitted threshold sweep and optimization; fixed 0.5 threshold in main |
| Legacy results | Inspected baseline/FTU/inprocessing/comparison/threshold/EDA CSVs; none used as new evidence or copied into new outputs |
| Legacy requirements | Retained NumPy/pandas/scikit-learn/Matplotlib; added SciPy; removed Fairlearn/seaborn; pinned executed versions |

Legacy results concern two different age groups and validation observations, so cannot be repurposed as ECE 225A results. The legacy README's progress checklist also predates some supplied results; executable source was used to identify reusable infrastructure, never to override the proposal.

Entirely new work: confidence_intervals.py, simulation.py, visualization.py, main.py orchestration, statistical acceptance tests, pairwise comparison/result-table functions, README and this log. Package __init__.py only enables ordinary imports.

## Explicit decisions and assumptions

- NumPy default_rng(42); loop order n then p; one draw array per condition shared by all methods. No seed selection.
- Alpha=0.05 throughout. Wilson and Newcombe have no continuity correction. Wald is never clipped. Clopper-Pearson uses safe beta parameters and explicit endpoints.
- Zero-trial results are NaN/blank; contains_zero is blank when undefined. Noninteger/nonfinite counts are rejected along with other invalid counts.
- Keep category values "unknown"; no imputation, additional filtering or feature selection. Dataset checks reject unexpected missing values instead of removing rows.
- Standard sklearn integer rounding gives 31,647/13,564 rows. No separate validation set.
- Baseline settings remain max_iter=1000, random_state=42; other defaults are those of the pinned version because the legacy requirements had no version pins. No hyperparameter search.
- Prediction ties at exactly 0.5 are assigned class 1 explicitly. Acceptance tests confirm predictions agree with pipeline.predict on this dataset.
- Pair order follows the proposal, with signed A-B differences, and no multiple-comparison correction.
- Ordinary model-based binomial inference, conditional on fixed classifier and age/outcome denominators; no finite-population correction. Independence, exchangeability and between-group independence are assumptions, not demonstrated by stratification.
- Report plots are PNG at 300 dpi; simulation x axes use log n for readability. All raw CSV values retain numerical precision.
- Runtime uses only five scientific libraries; statsmodels is a verification-only optional installation. No parallel processing or additional model is introduced.
- Installed dependencies into the existing configured workspace virtual environment; no environment is bundled in the deliverable.

## Verification record

Executed on Windows with Python 3.14, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, and statsmodels 0.15.0 for verification.

Checks cover:
- Six requested interval cases, exact endpoints, untruncated Wald excursions and collapse, scalar/array agreement, invalid inputs and undefined zero-trial/empty groups.
- Wilson and Clopper-Pearson versus scipy.stats.binomtest(...).proportion_ci; untruncated Wald versus scipy.stats.norm.interval (boundary collapse checked separately).
- Newcombe versus statsmodels.stats.proportion.confint_proportions_2indep(method="newcomb",compare="diff"), including boundaries and unequal sample sizes; sign reversal and undefined inputs.
- 25 conditions, 10,000 draws each, same counts across methods, exactly 75 rows, reproducibility, valid coverages and widths.
- Exact binomial-PMF coverage for all 75 rows; Monte Carlo deviations allowed within six standard errors plus 1/10,000. Clopper-Pearson theoretical coverage checked >=0.95 throughout the grid.
- Dataset size, exhaustive correct age groups, disjoint/exhaustive split indices, 70/30 integer sizes, six-stratum allocation within one observation of proportional target and repeatable splits.
- Predictor exclusions, age retention, fitted training-only scaler sample count/means and encoder categories, converged model.
- Confusion counts independently recomputed using Boolean comparisons, correct TPR/FPR eligible populations, 18 intervals and six signed comparisons.
- All five PNGs visually inspected; pairwise tick density reduced after review.

During implementation, a UTF-8 method-label mismatch initially blocked plotting and was corrected. An empty-group test exposed that this scikit-learn version rejects an empty confusion_matrix input; evaluation now assigns zero counts explicitly before producing undefined rates. These failures were not hidden; the final suite was rerun after fixes.

See results/test_results.txt for the final executed test transcript. Research execution generated 75 simulation rows, three group-count rows, 18 intervals, six comparisons, nine dataset-summary rows and five figures. Tests fit one additional model solely to validate the implementation, not to estimate retraining variability.

Independent numerical references:
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html
- https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html

## Academic integrity and remaining limitations

Codex assisted with the audit, adaptation, new code, documentation, dependency setup, execution and verification. Automated execution and comparisons are not independent student verification. No contribution is attributed to either student.

Students must supply accurate individual contribution statements and remain responsible for research design, line-by-line understanding and review, validation, interpretation, the final report, and compliance with course AI/code-reuse policies.

The real-data intervals do not verify population coverage. The simulation grid does not include all real-data probabilities/denominators. No retraining, dependence, measurement-bias, distribution-shift, model-selection or causal uncertainty is modeled. Exploratory intervals are unadjusted, not simultaneously 95%. See README for the stratified sampling interpretation. Portability beyond the recorded environment is not established; library/solver differences can change fitted results. No unresolved execution blocker remains after the recorded final validation.

Final validation outcome: all 10 tests passed, zero skipped. Saved CSV row counts and absence of missing values were checked. Saved simulation results matched a fresh seeded calculation. An AST comparison confirmed build_model is unchanged, and the source archive SHA-256 still matched the initial audit.
