# Scientific Inference Lab — v5 portfolio release

A locally tested scientific research software prototype. Includes the original V1 statistical benchmark and a V2–V5 extension. This is not a public production deployment or a peer-reviewed scientific result.

## Run locally (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt -e .
python -m unittest discover -s tests -v
uvicorn inference_lab.api:app --host 127.0.0.1 --port 8000
```
On macOS/Linux activate with `source .venv/bin/activate`. Open http://127.0.0.1:8000 for the interactive application, /docs for OpenAPI, and /health for readiness. The `/v1/infer` API accepts validated JSON batches. Use the application's Load example button.

## Research pipeline
```bash
scientific-inference-lab --config configs/benchmark.json --out results
python -m inference_lab.report --results results --out results/dashboard.html
python -m inference_lab.research --out research_run
```
The full V5 CPU reference experiment has already run and is provided in `v5_results/`. Use a different output directory for your own runs. The optional `--device cuda` uses CuPy for neural network linear algebra, gradients and Adam updates; install a CuPy build compatible with your CUDA environment. CPU was verified; CUDA was not available here and has not been executed. `--smoke` makes a faster end-to-end check.

## Architecture
- `src/inference_lab/`: original simulator/benchmark modules, NumPy/CuPy dense network, V5 experiment, FastAPI service, packaged web interface
- `benchmark_results/`: verified V1 results and self-contained dashboard
- `v5_results/`: new experiments, training traces, portable safe NPZ weights and SQLite run registry with SHA-256 artifact manifest
- `service_results/`: actual local HTTP load smoke
- `tests/`: core, neural, model round-trip, provenance and API tests
- `deployment/`: Docker/Kubernetes deployment instructions and manifest (templates)
- `.github/workflows/`: test/build and tag-triggered release artifact workflows (not run on GitHub)
- `BASELINE_V1.md`, `RESULTS.md`: original V1 methodology and findings
- `RESEARCH_V5.md`: new research question, results, limitations

Validate a saved research run:
```bash
python -c "from inference_lab.tracking import verify; print(verify('v5_results'))"
```
Repeat local HTTP smoke:
```bash
python scripts/api_benchmark.py --module inference_lab --endpoint /v1/infer --out service_repeat --workers 4
```
The benchmark starts its own local server; stop other servers on the script's port before running.

## Ownership and publication
This is AI-assisted reference implementation work. Do not claim independent authorship, external adoption, GPU execution, production deployment, or novel peer-reviewed findings. Reproduce the experiments, add your own analysis and extension, and keep your actual commit dates. Review and select a license before publishing; no open-source license has been applied on your behalf. See SECURITY.md before exposing an API.
