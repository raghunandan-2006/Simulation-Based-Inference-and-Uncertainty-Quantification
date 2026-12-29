FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml requirements-tested.txt ./
COPY src/ src/
COPY configs/ configs/
COPY v5_results/inference_model.npz v5_results/inference_model.npz
RUN pip install --no-cache-dir -r requirements-tested.txt .
RUN useradd --create-home appuser && mkdir -p /app/results && chown -R appuser:appuser /app
USER appuser
ENV MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["uvicorn", "inference_lab.api:app", "--host", "0.0.0.0", "--port", "8000"]
