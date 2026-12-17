# ReviewSense — NLP Sentiment Analysis Capstone

A runnable starter project for binary IMDB sentiment classification using TensorFlow Bidirectional LSTM, FastAPI, Streamlit, Prometheus, Docker, and Pytest.

## Quick start (Python 3.10/3.11)

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/train.py --epochs 5 --batch-size 128
```

Start API in terminal 1:

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Start dashboard in terminal 2:

```bash
streamlit run dashboard/app.py
```

Visit `http://localhost:8000/docs`, `/health`, `/metrics`, and the Streamlit URL (usually port 8501).

## Example

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"text":"I loved this movie"}'
```

Batch endpoint accepts 1–100 reviews at `/batch_predict`. Invalid inputs are rejected by Pydantic. API operational metrics are exposed at `/metrics`.

## Docker

Train first (so `artifacts/` contains the model and vocabulary), then run:

```bash
docker compose up --build
```

API: 8000; dashboard: 8501; Prometheus: 9090. Stop with `docker compose down`.

## Tests

```bash
pytest -q
```

## Project structure

- `scripts/train.py`: dataset download, preprocessing, model training and evaluation
- `src/preprocessing/`: text normalization and token-to-index mapping
- `src/inference/`: model loading and prediction
- `src/api/`: FastAPI endpoints
- `src/monitoring/`: Prometheus metrics
- `dashboard/`: Streamlit interface
- `tests/`: preprocessing and API tests
- `deployment/`: Prometheus scrape configuration
- `docs/`: architecture, model card, report template

## Notes

The model is binary because the IMDB dataset has positive/negative labels, not a neutral class. Training metrics must come from your run. IMDB movie reviews are not a substitute for representative customer-review data from another industry. Prediction-share changes are drift signals, not proof; validate with labeled production samples. Add TLS, authentication, rate limiting, durable telemetry, and model versioning before public production deployment.
## Download Model Artifacts

The trained model files are hosted in the [ReviewSense v1.0.0 GitHub Release](https://github.com/Sagarhub28/ReviewSense/releases/tag/v1.0.0).

Before starting Docker, download these two files from the release assets:

- `sentiment_model.keras`
- `best_model.keras`

Place both files in the project's `artifacts/` directory, alongside `vocab.json`.

The required artifact directory structure is:

```text
artifacts/
├── sentiment_model.keras
├── best_model.keras
├── vocab.json
├── metrics.json
└── training_history.json
```

Then start the application from the project root:

```bash
docker compose up --build
```

Application endpoints:

- Streamlit dashboard: http://localhost:8501
- FastAPI documentation: http://localhost:8000/docs
- Prometheus monitoring: http://localhost:9090
