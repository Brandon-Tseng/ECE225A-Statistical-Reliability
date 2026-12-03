# Statistical Reliability of Classification Metrics Across Age Groups

ECE 225A project implementing the supplied proposal. It asks when binomial confidence intervals achieve nominal 95% coverage and how uncertainty affects interpretation of age-group TPR and FPR. The ECE 285 engineering infrastructure is reused; fairness mitigation is not part of this experiment.

## Setup and execution

Tested on Windows with Python 3.14 and the five library versions pinned in requirements.txt. From this directory, with your Python environment activated:

~~~sh
python -m pip install -r requirements.txt
python main.py
python -m unittest -v test_statistics
~~~

For the additional independent Newcombe check, install the verification-only dependency:

~~~sh
python -m pip install statsmodels==0.15.0
python -m unittest -v test_statistics
~~~

Without statsmodels, that one check is explicitly skipped; all other tests use runtime dependencies. Statsmodels is not imported by the research pipeline. The test suite fits a separate verification model; the primary analysis in main.py fits exactly one model.

Simulation alone, including when the dataset is unavailable:

~~~sh
python -m src.simulation
~~~

Paths are resolved relative to the project, not to the user's machine. Main creates output directories, overwrites generated outputs, and saves simulation CSV/figures before checking for missing data. Missing data causes an explanatory message and exit status 1. Previously generated real-data files are not deleted; do not treat them as fresh output after an incomplete run.

## Dataset

Included: data/bank-full.csv, 45,211 rows, obtained from the [official UCI Bank Marketing repository](https://archive.ics.uci.edu/dataset/222/bank+marketing).

Reference: Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. [DOI: 10.24432/C5K306](https://doi.org/10.24432/C5K306). The supplied contract lists a different initial for Cortez; this uses the proposal's P.

To restore the file: download the repository archive, open its bank.zip, and extract bank-full.csv to data/. Do not use bank.csv or bank-additional-full.csv. No network access is needed for ordinary execution. The repository lists the dataset under CC BY 4.0; retain attribution when sharing.

The semicolon-separated outcome is mapped yes=1/no=0. Duration is removed, age is retained, and derived age_group is excluded from predictors. No observations are discarded, no classes rebalanced, and categorical "unknown" values remain categories.

## Design and formulas

Simulation uses n = [10,25,50,100,500], p = [0.05,0.10,0.50,0.70,0.95], 10,000 independent binomial counts per condition, NumPy default_rng(42), and alpha=0.05. Each condition's counts are shared across the three methods: 250,000 draws and 750,000 intervals, summarized into 75 rows. Coverage uses inclusive endpoints; width and coverage are computed before any rounding.

In confidence_intervals.py, k successes out of n trials give p_hat=k/n and z=norm.ppf(1-alpha/2):

- Wald: p_hat +/- z sqrt(p_hat(1-p_hat)/n). Bounds are untruncated; they can leave [0,1] and collapse to zero width at k=0 or n.
- Wilson: center=(p_hat+z^2/(2n))/(1+z^2/n); half-width=z sqrt(p_hat(1-p_hat)/n+z^2/(4n^2))/(1+z^2/n). Bounds are center +/- half-width, with floating-point boundary cleanup.
- Clopper-Pearson: lower=Beta.ppf(alpha/2,k,n-k+1), upper=Beta.ppf(1-alpha/2,k+1,n-k), with lower=0 at k=0 and upper=1 at k=n. "Exact" means coverage at least nominal under the binomial model, not exactly 95%.

Scalar and broadcastable NumPy array counts are supported. Invalid counts or alpha raise ValueError; zero trials yield undefined NaN bounds and estimates (blank CSV fields), not zero probability.

The real-data experiment uses age <30, 30<=age<50, and age>=50, one joint age-group/outcome stratified 70/30 split with seed 42, and one logistic regression pipeline. Integer rounding yields 31,647 training and 13,564 testing rows. StandardScaler and OneHotEncoder(handle_unknown="ignore") are fitted only on training data. Legacy LogisticRegression(max_iter=1000, random_state=42) settings are retained, with remaining defaults governed by the pinned scikit-learn version. Predictions use probability >=0.5; there is no tuning or validation split.

TPR uses k=TP,n=TP+FN; FPR uses k=FP,n=FP+TN, exclusively from test observations. The three interval methods produce 18 rows.

Newcombe intervals compare A-B for Under 30 versus 30-49, Under 30 versus 50+, and 30-49 versus 50+, separately for TPR and FPR. With individual Wilson bounds [L_A,U_A],[L_B,U_B] and d=p_A-p_B:
lower=d-sqrt((p_A-L_A)^2+(U_B-p_B)^2);
upper=d+sqrt((U_A-p_A)^2+(p_B-L_B)^2).
Zero containment is evaluated directly on this signed interval, not inferred from overlap of the individual intervals. All six comparisons are exploratory and unadjusted; they do not have simultaneous 95% confidence.

## Files and outputs

| File | Purpose |
|---|---|
| main.py | Run the full experiment once |
| src/preprocessing.py | Load, validate, summarize and split data |
| src/baseline.py | Prepare predictors, build the inherited pipeline, retain confusion counts |
| src/confidence_intervals.py | Three proportion intervals, Newcombe differences, result tables |
| src/simulation.py | Reproducible vectorized Monte Carlo experiment |
| src/visualization.py | Five Matplotlib report figures |
| test_statistics.py | Statistical and data/model acceptance checks |
| RETROFIT_LOG.md | Audit, provenance, assumptions and verification record |

Generated tables in results/:

- simulation_results.csv: 75 method/n/p rows with repetitions, coverage and average_width.
- dataset_summary.csv: full/train/test age-group sizes, positive/negative counts and subscription rates.
- group_counts.csv: three test-group rows with totals, eligible populations and TP/FP/TN/FN.
- classification_intervals.csv: 18 rows with successes, trials, estimate, method, bounds and width.
- pairwise_comparisons.csv: six signed comparisons with counts, bounds and contains_zero.
- test_results.txt: captured acceptance-test output from the delivered run.

Five 300-dpi PNGs in results/figures/: 01_coverage, 02_width, 03_tpr, 04_fpr and 05_pairwise. Simulation sample sizes use a labeled logarithmic axis. Each age-group figure shows eligible denominators and all three interval methods.

## Reading the results

For n=10,p=0.05, this run gives coverage 0.3956 (Wald), 0.9147 (Wilson), and 0.9876 (Clopper-Pearson). Narrow Wald intervals can be misleading: at rare outcomes, many samples contain no successes and have collapsed Wald bounds. Wilson is much improved here but does not guarantee at-least-nominal coverage at every n,p. Clopper-Pearson is conservative, generally paying for coverage with greater width. Discrete binomial coverage can oscillate with sample size; improvement need not be monotonic. Larger samples generally reduce widths. Common outcomes near one mirror rare outcomes near zero.

Test-set TPR estimates are 53/278, 139/893 and 85/415 in age-group order; FPR estimates are 28/1304, 64/8031 and 59/2643. Under-30 TPR has fewer eligible observations and a wider interval than age 30-49. Width measures precision, not performance quality. Observed differences and zero exclusion must be read with the exploratory multiplicity caveat.

Only simulation has known true probabilities, so only simulation measures coverage directly. The real population TPR/FPR values are unknown. Moreover, real FPRs are below the simulated p grid and some denominators exceed its n grid: simulation provides context, not direct coverage calibration for these estimates.

Binomial inference assumes independent, exchangeable classification outcomes with a common success probability within each age/outcome stratum, conditional on a fixed trained classifier. Joint stratification fixes approximately proportional stratum sizes, so denominators are conditioned on, not treated as an unconstrained random overall sample. The intervals use a superpopulation binomial model, not finite-population design-based intervals or a finite-population correction. Splitting without replacement from this finite dataset does not itself prove independence for a wider population; repeated customer contacts or time structure could invalidate it. No cluster identifiers or time-based redesign are introduced.

These intervals exclude uncertainty from retraining, model selection, distribution shift, systematic measurement bias and observation dependence. Age-group differences do not establish discrimination, unfairness or causation. All source formulas and AI-assisted work require student review; see RETROFIT_LOG.md.
