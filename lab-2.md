# Assignment 2: Multilayer Perceptron (MLP) for Classification

## Aim
To design and implement a Multilayer Perceptron (MLP) for classification of the Iris dataset and evaluate its performance using accuracy and a confusion matrix.

## 1. Import Libraries

```python
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
```

## 2. Load Iris Dataset

```python
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", X.shape)
print("Target:", y.shape)
```

## 3. Split Dataset

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

## 4. Data Normalization

```python
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

## 5. Build MLP Model

```python
model = Sequential([
    Dense(16, activation='relu', input_shape=(4,)),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```

## 6. Train the Model

```python
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=8,
    validation_split=0.2
)
```

## 7. Test the Model

```python
loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy:", accuracy * 100, "%")
```

## 8. Predict Classes

```python
y_pred = model.predict(X_test)

y_pred = np.argmax(y_pred, axis=1)

print("Predicted Classes:", y_pred)
print("Actual Classes:", y_test)
```

## 9. Confusion Matrix

```python
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
```

## 10. Accuracy

```python
acc = accuracy_score(y_test, y_pred)

print("Classification Accuracy:", acc * 100, "%")
```
