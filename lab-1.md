# Assignment 1: TensorFlow/Keras Installation and Data Preprocessing

## Aim
To install and configure TensorFlow/Keras in Google Colab and perform data preprocessing, normalization, train-test splitting, and data visualization on a sample dataset.

## 1. Install and Import Libraries

```python
!pip install tensorflow

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

print("TensorFlow Version:", tf.__version__)
```

## 2. Load Sample Dataset

We use the MNIST dataset, which contains handwritten digit images.

```python
from tensorflow.keras.datasets import mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Training Data:", x_train.shape)
print("Testing Data:", x_test.shape)
```

## 3. Data Visualization

Display sample images from the dataset.

```python
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(y_train[i])
    plt.axis('off')

plt.show()
```

## 4. Data Preprocessing

Check the dataset dimensions and data types.

```python
print("Shape:", x_train.shape)
print("Data Type:", x_train.dtype)
print("Minimum Value:", x_train.min())
print("Maximum Value:", x_train.max())
```

## 5. Data Normalization

Normalize pixel values from the range 0–255 to 0–1.

```python
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

print("Normalized Minimum:", x_train.min())
print("Normalized Maximum:", x_train.max())
```

## 6. Train-Test Splitting

MNIST already provides separate training and testing datasets.

```python
print("Training Samples:", len(x_train))
print("Testing Samples:", len(x_test))
```

## 7. Final Visualization

Display a normalized image.

```python
plt.imshow(x_train[0], cmap='gray')
plt.title("Normalized Image")
plt.colorbar()
plt.show()
```
