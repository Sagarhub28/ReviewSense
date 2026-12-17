# Model card — ReviewSense BiLSTM

**Intended use:** Educational sentiment classification experiments on English IMDB movie reviews.

**Data:** Keras IMDB benchmark, 25,000 train and 25,000 test examples, positive/negative labels.

**Evaluation:** `scripts/train.py` generates accuracy, precision, recall, F1, and confusion matrix. Record actual run results; do not invent metrics.

**Limitations:** Movie-review domain only; English vocabulary; sarcasm, mixed sentiment, slang, and negation may be difficult. Confidence is not necessarily calibrated. Do not use as the sole basis for consequential decisions. Evaluate domain shift and group performance before real deployment.

**Privacy:** Avoid logging raw review text or sensitive personal information.
