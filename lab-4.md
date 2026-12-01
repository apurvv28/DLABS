# Assignment 4: LSTM-Based Time-Series Forecasting

## Aim
To develop an LSTM-based model for time-series forecasting using stock price data.

## 1. Import Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
```

## 2. Generate Sample Stock Price Dataset

```python
np.random.seed(42)

prices = np.cumsum(np.random.randn(500)) + 100

prices = prices.reshape(-1, 1)

plt.plot(prices)
plt.title("Stock Price Data")
plt.xlabel("Days")
plt.ylabel("Price")
plt.show()
```

## 3. Normalize Data

```python
scaler = MinMaxScaler(feature_range=(0, 1))

data = scaler.fit_transform(prices)
```

## 4. Create Time-Series Dataset

```python
X = []
y = []

for i in range(60, len(data)):
    X.append(data[i-60:i, 0])
    y.append(data[i, 0])

X = np.array(X)
y = np.array(y)

X = X.reshape(X.shape[0], X.shape[1], 1)

print("X Shape:", X.shape)
print("Y Shape:", y.shape)
```

## 5. Split Training and Testing Data

```python
split = int(len(X) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
```

## 6. Build LSTM Model

```python
model = Sequential([
    LSTM(50, return_sequences=True,
         input_shape=(60, 1)),
    LSTM(50),
    Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

model.summary()
```

## 7. Train the Model

```python
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    verbose=1
)
```

## 8. Make Predictions

```python
predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)

actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
)
```

## 9. Visualize Predictions

```python
plt.figure(figsize=(10, 5))

plt.plot(actual, label="Actual Stock Price")
plt.plot(predictions, label="Predicted Stock Price")

plt.title("LSTM Stock Price Forecasting")
plt.xlabel("Days")
plt.ylabel("Stock Price")

plt.legend()
plt.show()
```

## 10. Calculate Model Error

```python
from sklearn.metrics import mean_squared_error

mse = mean_squared_error(actual, predictions)

print("Mean Squared Error:", mse)
```
