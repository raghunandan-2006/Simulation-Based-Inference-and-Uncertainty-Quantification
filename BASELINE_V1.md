# Scientific Inference Lab

A reproducible, CPU-tested scientific machine-learning workbench for studying parameter recovery and uncertainty under measurement shift.

## Research questions
1. When does a point estimator lose accuracy under missing or corrupted measurements?
2. Does simulation-based domain randomization help?
3. How do interval coverage and width change under noise shift?
4. How do likelihood-free ABC and a numerical known-likelihood grid compare under correctly specified and misspecified conditions?

## Methodology
The forward simulator is y(t) = A exp(-t/tau) + noise. Ground-truth A and tau are sampled from independent uniform priors, [0.7,2.0] and [0.5,3.0]. All inputs are synthetic controlled observations, not astronomical data. The five frozen scenarios are nominal Gaussian noise, doubled Gaussian noise, heavy-tailed Student-t noise with matched variance, 35% missing observations, and combined heavier noise and missingness.

- Separate independent simulation streams for nominal training, domain-randomized training, nominal calibration, mixed calibration, an ABC reference library and each locked test condition.
- Compare ridge regression, random forest, nominal MLP and an MLP trained on a mixture of all five scenarios. Training on that mixture means the corruption families themselves are known; test realizations are still independently sampled.
- Apply missingness indicators to model inputs. Clip predictions and intervals to known prior bounds. Compare nominal and mixture split-conformal intervals; exchangeability is required for the nominal coverage guarantee, and shift can break it.
- In each test scenario, compare likelihood-free nearest-simulation ABC against a uniform-prior grid posterior using nominal Gaussian noise. The grid is a reference only when that observation model is correct; neither approximation is treated as ground truth under misspecification.
- Obtain approximate simulation-based calibration diagnostics from posterior CDF ranks in nominal cases and posterior predictive tail probabilities for the mean of observed values. These are diagnostics, not proof of calibrated joint posterior inference.
- Aggregate results across 3 prespecified seeds, store per-parameter metrics, coverage Wilson intervals per run and descriptive between-seed means/SD. A single coverage sample is not a scientific significance test.

## Quickstart

Python 3.10+; verified with Python 3.12.16 and scikit-learn 1.8.0.

    python -m venv .venv
    # Activate your environment using your operating system's method.
    python -m pip install -e .
    scientific-inference-lab --config configs/benchmark.json --out results
    python -m inference_lab.report --results results --out results/dashboard.html

Open the generated dashboard.html in your browser. It embeds all plots and result tables, with table, scenario, parameter, metric and sort controls; no web backend or account required.

Run tests:

    python -m unittest discover -s tests -v

A smaller smoke configuration is supplied at configs/smoke.json for fast checks.

## Repository architecture
- src/inference_lab/simulator.py: forward model, scenarios, independent synthetic batches, missingness-aware features
- evaluation.py: finite-sample conformal quantile, interval bounding, coverage diagnostics
- posterior.py: ABC, numerical reference posterior and diagnostic summaries
- cli.py: validated configs, benchmark runner, CSV, manifest, plots
- report.py: standalone dashboard generator
- configs/: benchmark and smoke experiment contracts
- tests/: deterministic and end-to-end smoke tests
- benchmark_results/: locally recorded benchmark tables, plots, hash-bearing manifest and interactive dashboard
- examples/: optional PyTorch notebook and script
- .github/workflows/ci.yml and Dockerfile: scaffolding for automated testing and portable batch execution

## Local verification
The full CPU benchmark and 9 unit/integration tests completed successfully. Config hashes, metrics, and local test logs are included in this repository. CI workflow and Docker configuration were authored but not run on hosted GitHub runners or in a Docker daemon. The optional PyTorch diagonal-Gaussian neural posterior example was syntax-checked but not executed locally because PyTorch/GPU were unavailable. Normalizing flows, hosted API, MLflow and large-scale distributed execution are future work, not completed capabilities.

## Findings
The nominal-trained MLP's combined-shift decay-time MAE grows compared with nominal data. Domain randomization reduces that error but does not restore nominal 90% intervals under shift. The Bayesian posterior tests also show that an overly narrow assumed likelihood can lead to undercoverage in corrupted measurements. See RESULTS.md for actual measured results.

## Limitations and next steps
Synthetic two-parameter model, limited priors and scenario design; no real science data or claim of discovery. Unknown noise distributions, nonidentifiable systems and higher-dimensional inference remain open extensions. Select an independent new simulator family or noise family, lock evaluation before measuring it, implement a neural density estimator with calibrated joint diagnostics, and compare a running baseline. Commercial production deployment has not been established.

Use accurate authorship and attribution. This is an AI-assisted starting implementation and verified reference run: a portfolio author should execute it, explain it, extend it, and record their own experiments and contributions. Do not present these results as independently performed user research before personal reproduction.
