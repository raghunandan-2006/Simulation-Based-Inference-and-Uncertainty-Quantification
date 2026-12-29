# V5 research investigation: adaptive uncertainty under measurement shift

**Question.** Can uncertainty-adaptive split conformal intervals allocate interval width better than a fixed residual radius when the observable signal quality changes?

## Protocol
- Independent simulation streams for training, mixed-distribution calibration, and each held-out scenario. Three seeds (421, 537, 659), 18,000 training and 4,000 calibration cases per seed.
- Six test conditions, 2,000 cases per condition and seed (36,000 unique simulated trajectories), including a new contiguous missing block with time-dependent noise. The new block condition is not present in training or calibration.
- A heteroscedastic diagonal Gaussian network learns conditional location and log-scale by minimizing Gaussian negative log-likelihood on standardized simulator parameters. Missingness indicators are part of the input. NumPy CPU and optional CuPy CUDA implementations share the same network mathematics.
- Compare identical point predictions with three uncertainty treatments: raw Gaussian 90% interval, a global split-conformal residual radius, and a learned-scale normalized conformal residual radius. Use calibration only to set the finite-sample order statistics; clip to the known simulator prior bounds.
- Record coverage, MAE, RMSE, width and Wilson coverage intervals per seed and condition. Report means across seeds. This is a descriptive investigation, not a preregistered independent replication.

## Measured results (decay time)
| Condition | Global coverage | Adaptive coverage | Global width | Adaptive width |
|---|---:|---:|---:|---:|
| Nominal | 97.75% | 94.35% | 0.568 | 0.422 |
| High noise | 84.78% | 83.88% | 0.567 | 0.574 |
| Heavy tail | 97.63% | 95.02% | 0.570 | 0.420 |
| Missing | 90.67% | 93.45% | 0.573 | 0.625 |
| Combined | 79.22% | 83.78% | 0.571 | 0.661 |
| Unseen block shift | 76.17% | 84.38% | 0.574 | 0.722 |

Adaptive calibration narrows intervals for easier known conditions while expanding them for harder conditions. Under the unseen block shift, coverage rises by about 8.22 percentage points but width increases and the 90% target is still missed. The hypothesis receives **partial support**, not universal improvement; under high noise coverage actually declines slightly. Neither interval scheme provides conditional-coverage guarantees under arbitrary shifts. Raw Gaussian intervals may be misspecified. The two parameters' intervals are marginal, not joint credible regions.

The network is trained on a synthetic decay simulator, not an astrophysical dataset. Three seeds are not proof of broad generalization. Domain randomization and normalized conformal prediction are established method families; no literature-based claim of novelty is made. A useful next independent test is a second simulator with unknown system dynamics and a prespecified calibration policy.

## Scalability
The separate scale runner processes up to 100,000 simulated observations in 2,048-row batches, repeating each size three times, verifies batched point predictions agree with unbatched ones, and reports CPU computation throughput only (not simulation, I/O, internet or end-to-end service throughput). The HTTP benchmark is a separate small localhost test. See scale_results/throughput.csv and service_results/http_load.json for measured timings.

Run: `python -m inference_lab.scale --model v5_results/inference_model.npz --out scale_repeat`.
