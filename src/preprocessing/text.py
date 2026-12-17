import re

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    text = text.lower()
    text = re.sub(r'<br\s*/?>', ' ', text)
    text = re.sub(r"[^a-z0-9'!?.,\s]", ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def encode_text(text: str, word_index: dict, max_length: int = 300, num_words: int = 20000):
    if max_length < 1:
        raise ValueError('max_length must be positive')
    tokens = clean_text(text).split()
    seq = [word_index.get(token, 2) if word_index.get(token, 2) < num_words else 2 for token in tokens[:max_length]]
    return seq + [0] * (max_length - len(seq))

def encode_many(texts, word_index, max_length=300, num_words=20000):
    import numpy as np
    return np.asarray([encode_text(t, word_index, max_length, num_words) for t in texts], dtype='int32')
