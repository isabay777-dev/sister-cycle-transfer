# User guide

## Environment

Use an isolated, trusted Python environment. The core was tested with Python 3.9.6, NumPy 2.0.2 and pandas 2.3.3. The exact pins describe the tested build. The code does not install dependencies. Use [requirements-full.txt](requirements-full.txt) for all modes. Independent reproduction may be sensitive to floating-point libraries, tree implementation and nearest-neighbour tie order.

The full and empirical modes also require a local C++17 compiler called `c++` or named in `CXX`. They build the included [weighted rank routine](v2/src/score.cpp) inside a fresh output directory. The tested platform is arm64 macOS. A Unix shared-library build is provided. Windows portability was not tested. No GPU, remote service, distributed code or paid API is needed.

## Commands

The [article guide](ARTICLE.md) documents the separate article.py entry point for plots, tables and post hoc checks.

Run the following commands from this folder. Leave Python assertions enabled. Each invocation prints the output directory. A failed check stops the command with an error.

|Command after `python3 -B`|What it produces|Dependencies|
|---|---|---|
|`-m unittest discover -s tests -v`|Tests ties, cluster multiplicities, cut masking, sister exchange and reference denominators|Core|
|`reproduce.py demo`|First 12 independent movies, a fixed-value check on movie 1 and summary replay from recorded windows|Core|
|`reproduce.py main`|The complete paired null comparison, visible-pair benchmark and independent-draw comparator on 2,000 movies. Checks the joint-transfer exclusion count with 199 resamples per movie|Core|
|`reproduce.py refits`|100 fresh training batches, 20 new independent movies per batch, 12 completions, preserving within-batch pairing for comparisons|Core|
|`reproduce.py limit`|Regenerates four synthetic probability arrays, computes 20 numerical limit rows and a separate large-population Monte Carlo check|Core + SciPy|
|`reproduce.py all --jobs 2`|Both supplemental checks and a complete simulation run for all 19 rows. Rebuilds empirical summaries using the bundled window-level results|Full|
|`prepare.py --sources ../INPUT --out runs/DERIVED`|Source checks, parsing, linkage and 11 checksums. Requires a separately prepared local source tree|Full|
|`reproduce.py empirical --inputs runs/DERIVED`|Re-evaluates the empirical windows, both resampling schemes and independent later-outcome checks from 11 derived files|Full|

Use the names INPUT and DERIVED above as placeholders for your own local folders. See [data preparation](docs/DATA.md). The software contains no automatic downloads. Runs are isolated beneath `runs/` unless `--out` names a new directory. The scripts refuse to reuse an output directory. Keep analysis outputs outside version control. The empirical mode copies the derived inputs into its private output folder. Never share that folder as the software release.

The full run takes several minutes on the reference machine. `--jobs` accepts 1, 2 or 3 for independent batches. One is the default. The full and empirical modes write fresh local fits and scores under `v2/results/`. Allow a few hundred MB for a run, plus separately acquired study files. The source archives may be much larger than the annotation ranges used here.

## Reading the output

* `v2/results/paired_movies.csv` in main mode contains one null test per row. The change is the joint prediction after dependent training minus the same method after independent training. Each test has 24 founders, a 48-hour cutoff, a 40-hour age cap and 12 completions. False exclusions are intervals that miss the known population value of zero.
* In all mode, `paired_transfer.tsv` preserves matched movie identity. `simulation.tsv` covers five regimes with 2,000 evaluations each. The reused null movies imply 8,000 distinct test movies. `coverage.tsv` keeps the initial 200 and expanded 2,000 interval denominators separate. The run computes the expanded intervals in the same pass as the point estimates. Only the first 200 per regime enter the primary interval rows. A founder effect and informative loss have no assigned population target.
* The exploratory [permutation](docs/protocol/probe.md), [precision extension](docs/protocol/precision.md), 100-batch check and population calculations followed the main results. Four perturbation training sets use 100 movies each and four cuts. The first ten movies of each set overlap the earlier analysis. Trials within a fit share parameters.
* `empirical.tsv` requires a supported estimate on every qualified window in a panel. Absolute error first averages the windows of each series, then the series. `matched_error` restricts the same predictions to the verifiable cohort, retaining each rule's own eligibility. `unsupported.tsv` identifies unavailable estimates. The supporting distributions are the window aggregates in `reference/windows/`.
* All summary checks compare against frozen reference values with absolute tolerance 1e−8 and require aligned nonnumeric fields. Individual run times are omitted. A summary replay does not re-estimate cell durations. The separate empirical route performs that step.

## Language controls

The [probability tables](reference/adapter/) hold only eight conditional probabilities per row. Each row is the mean of the forward and re-indexed reverse choice probabilities after softmax. Five models each contributed 128 original and 128 supplemental choices. `main` tables contain eight consecutive eight-row blocks for rep1, rep2, rep3, all, iid, dependent, founder and informative. `probe` tables alternate paired and shuffled training in four batches. The rare zero-count prompts reflect prior preferences. [Order sensitivity](reference/prompt_sensitivity.tsv) is a recorded diagnostic and cannot be recovered from averaged scores alone.

The replay does not run the language models. The original [prompt construction](v2/src/prompts.py), [permutation prompt construction](v2/src/probe.py) and [choice-scoring source](v2/src/logits.cpp) are included for inspection. The original logits were derived locally with llama.cpp and the [identified weights](docs/weights.tsv). No weights or raw logits are shipped. The controls are tightly constrained adapters, with fixed timing and empirical marginals. They do not measure free-text forecasting.

## Troubleshooting

* A missing input or checksum mismatch identifies a specific source path. Check the version, byte ranges and original ordering. Rebuild into a fresh output folder. Do not change a reference checksum merely to make a test pass.
* If a library build fails, verify the C++17 compiler and Python architecture match. Core, refit and limit runs do not require compilation.
* The reference NumPy build on Apple silicon emitted matrix warnings on some finite products. The scripts preserve the first warning at each location and count repeats. The research audit checked against explicit products, reference ranks and clean reruns. Investigate any divergent numbers or nonfinite values before interpreting output.
* `NA` is deliberately retained for unsupported effects. For example, observations alone need five usable pairs. Blank entries must not be converted to zero.
* Treat the protocols in `docs/protocol/` as historical records. Paths in those records describe the original working tree. The instructions on this page describe this package.
