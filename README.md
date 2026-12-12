# Sister-cycle transfer

[Download 1.0.1](https://github.com/isabay777-dev/sister-cycle-transfer/releases/tag/v1.0.1) · [Zenodo DOI 10.5281/zenodo.25130476](https://doi.org/10.5281/zenodo.25130476) · [User guide](USER_GUIDE.md)

Can imputation make two sister cells look more alike than they are? This Python benchmark measures how training on correlated cell cycles changes the rank correlation estimated from short lineage recordings.

On the same 2,000 simulated movies with independent sister durations, the joint histogram averaged **−0.004** after training on independent sisters and **+0.299** after training on dependent sisters. The conditional 95% intervals excluded zero in 149 and 1,986 movies, respectively. Already visible pairs averaged +0.081. The selection of completed pairs therefore contributes a separate source of bias.

This repository contains an offline benchmark for that contrast. It also examines what happens when both sister cycles must be observed later in the same recording. No biological record or model weight is included.

## What later observations add

In one block of 71 U-2 OS recordings without dose labels, 946 of 1,982 verified sister pairs were already complete at 48 hours. For the other 1,036, the joint model estimated a correlation of 0.733. Later observations gave 0.563. Using the product of the fitted table’s exact margins gave 0.468. Those contrasts are exploratory. They describe a selected set of verifiable pairs. See the [matched results](reference/article/02_matched.tsv) and [product comparison](reference/article/06_margins.tsv).

## Start here

With the dependencies in [requirements.txt](requirements.txt), run the main comparison from the repository root.

```sh
python3 -B reproduce.py main
```

For a twelve-movie check, use `python3 -B reproduce.py demo`. Both commands run on the CPU, create a fresh directory under `runs/` and require no external data or internet connection. The numerical tests use fresh draws from recorded random seeds.

![Simulation estimates and false exclusions under transfer, with an independent positive control](reference/comparison.png)

[Numerical results for this figure](reference/coverage.tsv)

The figure compares 13 statistical procedures, five general-purpose language controls and one frequency-only adapter. The two null columns use the same test movies. The separate positive control has a known association of 0.632. Language controls start from aggregate choice probabilities frozen after averaging forward and reversed answers.

## Article displays and exploratory checks

Use `python3 -B article.py displays` with NumPy, pandas and Matplotlib to render the study figures and tables from archived summaries. The [article guide](ARTICLE.md) distinguishes display replay, new fits, additional founder resampling and the four exploratory recording checks. For the numerical rows behind Table S9 see [exact marginal comparison](reference/article/04_exact.tsv).

## Which result do you want to check?

|Question|Command or evidence|
|---|---|
|Does the main contrast reproduce?|[Two-fit comparison](v2/src/core.py) and `python3 -B reproduce.py main`|
|Does it persist with fresh training populations?|[100-batch check](supplement/sensitivity_plan.md) and `python3 -B reproduce.py refits`|
|Can it be traced to the observation process?|[Population calculation](supplement/mechanism.md) and `python3 -B reproduce.py limit`|
|How do the other methods behave?|[Paired transfer](reference/paired_transfer.tsv), [interval counts](reference/coverage.tsv) and `python3 -B reproduce.py all`|
|Does error change across recording series?|[Errors by panel](reference/errors.tsv), [eligibility](reference/screen.tsv) and [record-level replay guide](docs/DATA.md)|
|What was fixed before scoring?|[Design](docs/protocol/PROTOCOL.md), [sources](docs/protocol/addendum.md), [timing](docs/protocol/later_sources.md) and [clarifications](docs/protocol/notes.md)|

See the [user guide](USER_GUIDE.md) for inputs, outputs, dependencies and limitations. The [rights inventory](docs/RIGHTS.md) separates source terms from original code.

## Interpretation

The original development series had been examined before the benchmark. Repeated cuts share lineages. A reported later association conditions on survival, tracking and two observed divisions within the age cap. Only the simulations identify an independent population by construction. A large empirical difference can also reflect a change in which pairs can be verified. No result here establishes biological inheritance or general superiority.

This analysis was developed with substantial OpenAI Codex assistance in source assessment, programming, checking, interpretation and documentation. The numerical checks are computational reproductions, without independent human peer review.

## Citation and reuse

**[Issabay Yesmagambetov](https://orcid.org/0009-0000-4277-9524)** (2026). *Sister-cycle transfer*, version 1.0.1. Zenodo. [https://doi.org/10.5281/zenodo.25130476](https://doi.org/10.5281/zenodo.25130476)

[Citation metadata](CITATION.cff) · [MIT licence](LICENSE) · [Source rights](docs/RIGHTS.md) · [Validation](docs/VALIDATION.md)

This is a software release. The associated research manuscript is under author review.
