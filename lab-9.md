# Assignment 9: Image Classification Using Pre-trained ViT and CNN

## Aim
To perform image classification using a pre-trained Vision Transformer (ViT) model and compare its performance with a CNN model.

## 1. Install Libraries

```python
!pip install transformers
```

## 2. Import Libraries

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

import torch
from transformers import ViTImageProcessor, ViTForImageClassification
```

## 3. Load CIFAR-10 Dataset

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()

X_train = X_train[:5000]
y_train = y_train[:5000]

X_test = X_test[:1000]
y_test = y_test[:1000]

class_names = [
    'Airplane', 'Automobile', 'Bird', 'Cat', 'Deer',
    'Dog', 'Frog', 'Horse', 'Ship', 'Truck'
]

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)
```

## 4. Visualize Images

```python
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(X_train[i])
    plt.title(class_names[y_train[i][0]])
    plt.axis('off')

plt.show()
```

## 5. Build CNN Model

```python
cnn_model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(32, 32, 3)),

    tf.keras.layers.Rescaling(1./255),

    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dense(10, activation='softmax')
])

cnn_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

## 6. Train CNN Model

```python
cnn_model.fit(
    X_train, y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.2
)
```

## 7. Evaluate CNN Model

```python
cnn_loss, cnn_acc = cnn_model.evaluate(
    X_test, y_test
)

print("CNN Accuracy:", cnn_acc * 100, "%")
```

## 8. Load Pre-trained Vision Transformer

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model_name = "google/vit-base-patch16-224"

processor = ViTImageProcessor.from_pretrained(model_name)

vit_model = ViTForImageClassification.from_pretrained(
    model_name
)

vit_model.to(device)
```

## 9. Prepare Images for ViT

```python
from PIL import Image

vit_images = []

for img in X_test:
    image = Image.fromarray(img).resize((224, 224))
    vit_images.append(image)

inputs = processor(
    images=vit_images,
    return_tensors="pt"
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}
```

## 10. Predict Using ViT

```python
with torch.no_grad():

    outputs = vit_model(**inputs)

    predictions = torch.argmax(
        outputs.logits, dim=1
    )

vit_predictions = predictions.cpu().numpy()

print("ViT Predictions:", vit_predictions[:10])
```

## 11. Evaluate ViT Model

```python
from sklearn.metrics import accuracy_score

vit_acc = accuracy_score(
    y_test.flatten(),
    vit_predictions
)

print("ViT Accuracy:", vit_acc * 100, "%")
```

## 12. Compare CNN and ViT

```python
models = ['CNN', 'ViT']

accuracy = [
    cnn_acc * 100,
    vit_acc * 100
]

for name, acc in zip(models, accuracy):
    print(name, "Accuracy:", acc, "%")
```

## 13. Plot Accuracy Comparison

```python
plt.bar(models, accuracy)

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("CNN vs Vision Transformer")

plt.show()
```
