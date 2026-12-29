# Verified reference findings

Full benchmark: three seeds, five held-out scenarios, 250 independent cases per seed/scenario. The nominal-calibrated decay-time results below are the seed means. No test conditions were used to select model parameters. The robust model's training mixture includes the known corruption families.

| Condition | Estimator | MAE | 90% nominal coverage | Mean width |
|---|---|---:|---:|---:|
| combined | forest_nominal | 0.409 | 0.456 | 0.471 |
| combined | mlp_domain_randomized | 0.226 | 0.533 | 0.397 |
| combined | mlp_nominal | 0.416 | 0.327 | 0.372 |
| combined | ridge_nominal | 0.423 | 0.508 | 0.699 |
| heavy_tail | forest_nominal | 0.087 | 0.957 | 0.470 |
| heavy_tail | mlp_domain_randomized | 0.090 | 0.909 | 0.400 |
| heavy_tail | mlp_nominal | 0.085 | 0.908 | 0.381 |
| heavy_tail | ridge_nominal | 0.161 | 0.904 | 0.682 |
| high_noise | forest_nominal | 0.204 | 0.676 | 0.479 |
| high_noise | mlp_domain_randomized | 0.175 | 0.687 | 0.395 |
| high_noise | mlp_nominal | 0.179 | 0.644 | 0.378 |
| high_noise | ridge_nominal | 0.208 | 0.847 | 0.678 |
| missing | forest_nominal | 0.371 | 0.521 | 0.467 |
| missing | mlp_domain_randomized | 0.170 | 0.677 | 0.399 |
| missing | mlp_nominal | 0.385 | 0.385 | 0.371 |
| missing | ridge_nominal | 0.399 | 0.549 | 0.699 |
| nominal | forest_nominal | 0.108 | 0.916 | 0.474 |
| nominal | mlp_domain_randomized | 0.093 | 0.909 | 0.404 |
| nominal | mlp_nominal | 0.090 | 0.889 | 0.384 |
| nominal | ridge_nominal | 0.167 | 0.904 | 0.695 |

## Interpretation
- The domain-randomized MLP reduced combined-shift mean decay-time MAE versus nominal MLP (0.226 vs 0.416); it did **not** restore nominal-calibrated interval coverage (53.3% vs the 90% nominal target).
- The nominal-trained MLP performed better in the nominal setting but deteriorated markedly under missing observations. A proper robustness evaluation must expose this failure.
- On the posterior subset, where the likelihood still assumed nominal Gaussian noise, grid posterior coverage of decay time fell to 61.7% in the high-noise scenario. ABC was wider and comparatively conservative in this configuration. This does not establish general ABC superiority.
- Read the between-seed summaries, interval widths and diagnostics; these benchmarks do not prove statistical significance or real-world validity.

## Checks
9 local tests passed, including deterministic simulation, missingness masks, finite-sample conformal order statistics, posterior normalization and a complete smoke run. Full benchmark completed on CPU. Optional PyTorch notebook, Docker and hosted CI remain unexecuted.