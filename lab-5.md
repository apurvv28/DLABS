# Assignment 5: Comparison of RNN, LSTM, and GRU Models

## Aim
To implement and compare RNN, LSTM, and GRU models for sequence classification and evaluate their performance using accuracy and loss.

## 1. Import Libraries

```python
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU, Dense
```

## 2. Load Dataset

```python
vocab_size = 10000
max_length = 200

(X_train, y_train), (X_test, y_test) = imdb.load_data(
    num_words=vocab_size
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
```

## 3. Data Preprocessing

```python
X_train = pad_sequences(
    X_train, maxlen=max_length
)

X_test = pad_sequences(
    X_test, maxlen=max_length
)

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)
```

## 4. Create Model Function

```python
def create_model(model_type):

    model = Sequential()

    model.add(Embedding(vocab_size, 32,
                        input_length=max_length))

    if model_type == "RNN":
        model.add(SimpleRNN(32))

    elif model_type == "LSTM":
        model.add(LSTM(32))

    elif model_type == "GRU":
        model.add(GRU(32))

    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    return model
```

## 5. Train RNN Model

```python
rnn_model = create_model("RNN")

rnn_history = rnn_model.fit(
    X_train, y_train,
    epochs=3,
    batch_size=64,
    validation_split=0.2
)

rnn_loss, rnn_acc = rnn_model.evaluate(
    X_test, y_test
)
```

## 6. Train LSTM Model

```python
lstm_model = create_model("LSTM")

lstm_history = lstm_model.fit(
    X_train, y_train,
    epochs=3,
    batch_size=64,
    validation_split=0.2
)

lstm_loss, lstm_acc = lstm_model.evaluate(
    X_test, y_test
)
```

## 7. Train GRU Model

```python
gru_model = create_model("GRU")

gru_history = gru_model.fit(
    X_train, y_train,
    epochs=3,
    batch_size=64,
    validation_split=0.2
)

gru_loss, gru_acc = gru_model.evaluate(
    X_test, y_test
)
```

## 8. Compare Model Accuracy

```python
models = ['RNN', 'LSTM', 'GRU']

accuracy = [
    rnn_acc * 100,
    lstm_acc * 100,
    gru_acc * 100
]

for name, acc in zip(models, accuracy):
    print(name, "Accuracy:", acc)
```

## 9. Plot Accuracy Comparison

```python
plt.bar(models, accuracy)

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("RNN vs LSTM vs GRU")

plt.show()
```

## 10. Confusion Matrix and Classification Report

```python
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

for name, model in zip(
    models, [rnn_model, lstm_model, gru_model]
):

    predictions = (model.predict(X_test) > 0.5).astype(int)

    print("\n", name)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("Classification Report:")
    print(classification_report(y_test, predictions))
```
