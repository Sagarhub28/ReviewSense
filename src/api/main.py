import logging, time
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from src.inference.predictor import SentimentPredictor
from src.monitoring.metrics import REQUESTS, LATENCY, PREDICTIONS

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s %(message)s')
log = logging.getLogger('reviewsense')
predictor = None

@asynccontextmanager
async def lifespan(app):
    global predictor
    try:
        predictor = SentimentPredictor.load()
        log.info('Model loaded')
    except FileNotFoundError:
        log.warning('Model artifacts missing; train before predicting')
    yield

app = FastAPI(title='ReviewSense Sentiment API', version='1.0.0', lifespan=lifespan)
class ReviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=10000)
class BatchRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': predictor is not None}

@app.post('/predict')
def predict(req: ReviewRequest):
    if predictor is None:
        raise HTTPException(503, 'Model unavailable; train it first')
    start = time.perf_counter()
    try:
        result = predictor.predict([req.text])[0]
        REQUESTS.labels('predict', 'success').inc(); PREDICTIONS.labels(result['sentiment']).inc()
        return result
    except Exception:
        REQUESTS.labels('predict', 'error').inc(); log.exception('Prediction failed')
        raise HTTPException(500, 'Prediction failed')
    finally:
        LATENCY.labels('predict').observe(time.perf_counter()-start)

@app.post('/batch_predict')
def batch_predict(req: BatchRequest):
    if predictor is None:
        raise HTTPException(503, 'Model unavailable; train it first')
    start = time.perf_counter()
    try:
        results = predictor.predict(req.texts)
        REQUESTS.labels('batch_predict', 'success').inc()
        for item in results: PREDICTIONS.labels(item['sentiment']).inc()
        return {'predictions': results, 'count': len(results)}
    except Exception:
        REQUESTS.labels('batch_predict', 'error').inc(); log.exception('Batch prediction failed')
        raise HTTPException(500, 'Batch prediction failed')
    finally:
        LATENCY.labels('batch_predict').observe(time.perf_counter()-start)

@app.get('/metrics')
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
