from prometheus_client import Counter, Histogram
REQUESTS = Counter('reviewsense_requests_total', 'Prediction requests', ['endpoint', 'status'])
LATENCY = Histogram('reviewsense_request_latency_seconds', 'Request latency', ['endpoint'])
PREDICTIONS = Counter('reviewsense_predictions_total', 'Predictions by class', ['sentiment'])
