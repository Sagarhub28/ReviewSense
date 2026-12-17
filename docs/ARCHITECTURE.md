# Architecture

Client → FastAPI/Pydantic validation → normalization and IMDB vocabulary mapping → BiLSTM → positive probability → class/confidence. Prometheus collects request counts, latency, and predicted class totals.

## Model
Embedding learns dense word representations. Bidirectional LSTM layers process context from both directions. Dropout regularizes the network. A sigmoid output estimates the positive class probability.

## Data and leakage
The Keras IMDB dataset has 25,000 training and 25,000 test examples. Validation is carved from training data; the test set is used only for final evaluation. Vocabulary mapping follows the Keras IMDB reserved-token convention.

## Monitoring
A shift in predicted class proportions is a drift warning signal, not proof of model drift. Confirm with representative labeled production samples and compare quality metrics. Add alert rules for 5xx rate, p95 latency, model readiness, and prediction distribution.

## Production hardening
Add TLS, authentication, rate limits, request limits, durable logs/traces, alert routing, artifact versioning, and representative domain-specific evaluation. Each API worker loads a model copy; size memory and replicas accordingly.
