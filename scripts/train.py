import argparse, json
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

VOCAB_SIZE, MAX_LEN = 20000, 300

def build_model():
    model = Sequential([
        Embedding(VOCAB_SIZE, 128, input_length=MAX_LEN, mask_zero=True),
        Bidirectional(LSTM(64, return_sequences=True)), Dropout(.4),
        Bidirectional(LSTM(32)), Dropout(.3), Dense(32, activation='relu'),
        Dropout(.2), Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    out = Path('artifacts'); out.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(42)
    print('Downloading/loading IMDB reviews...')
    (x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=VOCAB_SIZE)
    x_train = pad_sequences(x_train, maxlen=MAX_LEN, padding='post', truncating='post')
    x_test = pad_sequences(x_test, maxlen=MAX_LEN, padding='post', truncating='post')
    cut = int(.9*len(x_train))
    model = build_model(); model.summary()
    callbacks = [EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
                 ModelCheckpoint(out/'best_model.keras', monitor='val_loss', save_best_only=True)]
    history = model.fit(x_train[:cut], np.asarray(y_train[:cut]), validation_data=(x_train[cut:], np.asarray(y_train[cut:])), epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks)
    probs = model.predict(x_test, batch_size=args.batch_size).reshape(-1)
    pred = (probs >= .5).astype('int32')
    report = classification_report(y_test, pred, target_names=['negative','positive'], output_dict=True)
    matrix = confusion_matrix(y_test, pred).tolist()
    model.save(out/'sentiment_model.keras')
    raw_index = imdb.get_word_index()
    # Keras IMDB sequences shift word indices by +3; preserve that convention for inference.
    vocab = {'word_index': {w: int(i+3) for w,i in raw_index.items()}, 'max_length': MAX_LEN, 'num_words': VOCAB_SIZE}
    (out/'vocab.json').write_text(json.dumps(vocab), encoding='utf-8')
    (out/'metrics.json').write_text(json.dumps({'test_accuracy': float(accuracy_score(y_test,pred)), 'classification_report': report, 'confusion_matrix': matrix, 'threshold': .5}, indent=2), encoding='utf-8')
    (out/'training_history.json').write_text(json.dumps(history.history, indent=2), encoding='utf-8')
    print('Test accuracy:', round(accuracy_score(y_test,pred), 4))
    print('Confusion matrix [true rows, predicted columns]:\n', np.asarray(matrix))
    print(classification_report(y_test, pred, target_names=['negative','positive']))

if __name__ == '__main__': main()
