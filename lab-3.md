# Assignment 3: Forward Propagation and Backpropagation Using TensorFlow/Keras

## Aim
To implement forward propagation and backpropagation using TensorFlow/Keras and analyze the effect of different learning rates and epochs on model performance.

## 1. Import Libraries

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
```

## 2. Create Sample Dataset

```python
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]], dtype=float)

y = np.array([[0],
              [1],
              [1],
              [1]], dtype=float)
```

## 3. Build Neural Network

```python
model = tf.keras.Sequential([
    tf.keras.layers.Dense(4, activation='relu', input_shape=(2,)),
    tf.keras.layers.Dense(1, activation='sigmoid')
])
```

## 4. Forward Propagation

Forward propagation passes input data through the network to generate predictions.

```python
predictions = model(X)

print("Forward Propagation Output:")
print(predictions.numpy())
```

## 5. Backpropagation

Backpropagation calculates the loss and updates weights using an optimizer.

```python
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history = model.fit(X, y, epochs=100, verbose=0)

print("Model Training Completed")
```

## 6. Analyze Different Learning Rates

```python
learning_rates = [0.001, 0.01, 0.1]

for lr in learning_rates:

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(4, activation='relu', input_shape=(2,)),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(X, y, epochs=100, verbose=0)

    print("Learning Rate:", lr)
    print("Final Loss:", history.history['loss'][-1])
    print("Final Accuracy:", history.history['accuracy'][-1])
    print()
```

## 7. Analyze Different Number of Epochs

```python
epochs_list = [10, 50, 100, 200]

for ep in epochs_list:

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(4, activation='relu', input_shape=(2,)),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(X, y, epochs=ep, verbose=0)

    print("Epochs:", ep)
    print("Final Loss:", history.history['loss'][-1])
    print("Final Accuracy:", history.history['accuracy'][-1])
    print()
```

## 8. Plot Training Loss

```python
plt.plot(history.history['loss'])
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()
```
