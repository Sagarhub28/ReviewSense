import json, os
from pathlib import Path
import tensorflow as tf
from src.preprocessing.text import encode_many

class SentimentPredictor:
    def __init__(self, model, word_index, max_length=300, num_words=20000):
        self.model, self.word_index = model, word_index
        self.max_length, self.num_words = max_length, num_words

    @classmethod
    def load(cls):
        base = Path(os.getenv('ARTIFACT_DIR', 'artifacts'))
        model_path, vocab_path = base/'sentiment_model.keras', base/'vocab.json'
        if not model_path.exists() or not vocab_path.exists():
            raise FileNotFoundError('Run python scripts/train.py before prediction.')
        vocab = json.loads(vocab_path.read_text(encoding='utf-8'))
        return cls(tf.keras.models.load_model(model_path), vocab['word_index'], vocab['max_length'], vocab['num_words'])

    def predict(self, texts):
        batch = encode_many(texts, self.word_index, self.max_length, self.num_words)
        probs = self.model.predict(batch, verbose=0).reshape(-1)
        out = []
        for p in probs:
            label = 'positive' if float(p) >= .5 else 'negative'
            out.append({'sentiment': label, 'confidence': round(float(p if p >= .5 else 1-p), 4), 'positive_probability': round(float(p), 4)})
        return out
