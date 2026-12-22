FROM python:3.11-slim

WORKDIR /app

# Install system dependency required by XGBoost (OpenMP)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

# Install lightweight serving dependencies
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Copy serving code, trained artifacts, and dataset manifest
COPY src/serving ./src/serving
COPY artifacts/models ./artifacts/models
COPY data/processed/dataset_manifest.json ./data/processed/dataset_manifest.json

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]