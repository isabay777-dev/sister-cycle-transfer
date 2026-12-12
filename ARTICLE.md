# Article displays and additional checks

The study examines how imputation can transfer a rank correlation from a training population to incompletely observed sister cells. The author is identified in [CITATION.cff](CITATION.cff). OpenAI Codex contributed to the scripts, numerical tests and documentation. All figures use Matplotlib and are plotted directly from the numerical results. No data service or language model is called.

Start in the extracted software root. Use a trusted environment with the versions in [requirements.txt](requirements.txt) for the core libraries. Add Matplotlib 3.9.4 for display rendering and SciPy 1.13.1 for the cohort checks. The complete benchmark uses [requirements-full.txt](requirements-full.txt) and a C++17 compiler. [USER_GUIDE.md](USER_GUIDE.md) describes the tested platform.

## Quick checks

Run these commands separately. Each creates a new directory under runs and prints its location. An optional `--out NEW_FOLDER` selects a new destination.

```sh
python3 -B article.py displays
python3 -B article.py bootstrap
```

**Displays.** The first command needs only the archived reference files. It produces Figures 1–3 and the graphical abstract in PNG, EPS and PDF. Tables 1–2 and Tables S1–S9 are tab-separated files accompanied by table_notes.md. The original table values (1 and S1–S8) are compared with the [rounded values](reference/article/tables.txt). Numerical inputs include 2,000 [paired simulation estimates](reference/article/joint_simulations.csv), 100 [simulated batch means](reference/article/refit_means.csv), aggregate recording windows, a pooled limit calculation and the recorded training-pair contrast. The option-order distance in S8 comes from [recorded diagnostics](reference/prompt_sensitivity.tsv). Averaging the two answer orders discards the information needed to reconstruct that distance.

**Bootstrap.** The second command regenerates the two training fits and paired independent test movies, keeps the original 12 imputation draws and changes the streams for 199 founder resamples per movie. A separate SeedSequence uses the array [11223344, movie seed, 991]. The Python midrank routine recomputes the intervals. It checks all 4,000 point estimates and compares the new intervals with [a previously computed compiled-rank reference](reference/article/03_rebootstrap.csv) at absolute tolerance 1e−10. The new intervals exclude zero in 144 and 1,990 movies, respectively. The original counts of 149 and 1,986 are retained in the main comparison.

## Rebuild from simulation output

```sh
mkdir -p runs
python3 -B reproduce.py all --out runs/ALL_RUN
python3 -B article.py displays --run runs/ALL_RUN
```

With `--run`, article.py reads the recreated simulation tables, movie estimates, perturbation results, refit means and numerical limit from ALL_RUN. It checks the simulated movie and batch values against their references. The complete simulation run starts the language controls at fixed model probabilities and reuses aggregate empirical windows. Use the following commands to rebuild empirical estimates as well.

## Rebuild from study records

Keep source files outside the Git checkout. Prepare private input files according to the [source guide](docs/DATA.md). Replace SOURCE with the private source root. DERIVED, ALL_RUN and EMPIRICAL denote output directories. Use the ALL_RUN produced above. The commands do not acquire study files.

```sh
python3 -B prepare.py --sources ../SOURCE --out runs/DERIVED
python3 -B reproduce.py empirical --inputs runs/DERIVED --out runs/EMPIRICAL
python3 -B article.py displays --run runs/ALL_RUN --empirical runs/EMPIRICAL
python3 -B article.py cohorts --inputs runs/DERIVED
```

Alternatively, after the three benchmark directories exist, run all article commands together.

```sh
python3 -B article.py all --run runs/ALL_RUN --empirical runs/EMPIRICAL --inputs runs/DERIVED
```

The cohorts command independently checks the four required derived file hashes before reading the TET21N, AU565, MCF10A and U-2 OS tables. It reuses the recorded seeds and published analysis definitions. Numerical and grouping fields are compared with the following references at absolute tolerance 1e−8. All five added checks including the bootstrap are exploratory and were designed after the primary scores were known.

|File|Interpretation|
|---|---|
|[02_matched.tsv](reference/article/02_matched.tsv)|Movie-resampled comparison in Unknown B, including the groups with one or two unfinished cycles. P uses all candidates. V restricts those predictions to subsequently verified pairs. T uses their observed outcomes.|
|[04_exact.tsv](reference/article/04_exact.tsv)|Nine rows behind Tables 2 and S9. The extra_tables.py script formats the two added tables in both display modes from the recorded nine rows. The cohorts command regenerates and checks these rows using the derived inputs. The product comparator uses the exact row and column marginals of the fitted joint table. V_diff is the joint estimate minus the product estimate on verified pairs. abs_err_diff subtracts the corresponding absolute errors in the same order. Both are recomputed on paired resamples. The two coverage90 columns refer to previously hidden individual times. Blank cells indicate unavailable estimates.|
|[05_cohort.tsv](reference/article/05_cohort.tsv)|Nine recordings or recording groups with separate rows for all verified pairs and those with at least one unfinished cycle. The latter rows are labelled new. This sensitivity leaves correlations undefined for subsets below 30 pairs.|
|[06_margins.tsv](reference/article/06_margins.tsv)|Unknown B joint and exact-product comparisons over all verified and newly verified pairs, with movie-resampled uncertainty.|

Output directories may contain private information when working from original study records. Keep them outside any distributed archive. Each recorded estimate concerns its own observation process. Interpret resampling intervals conditionally on the fitted models, completed draws and available clusters.
