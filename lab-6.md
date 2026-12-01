# Assignment 6: CNN for Tomato Disease Classification

## Aim
To design and implement a Convolutional Neural Network (CNN) for image classification using the Tomato disease dataset.

## 1. Import Libraries

```python
import tensorflow as tf
import matplotlib.pyplot as plt
```

## 2. Load Dataset

Upload and extract the Tomato disease dataset in Google Colab.

```python
import zipfile

zip_path = '/content/tomato.zip'

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('/content/tomato')
```

Dataset folder structure:

```text
tomato/
    Tomato___Early_blight/
    Tomato___Late_blight/
    Tomato___healthy/
    Tomato___Leaf_Mold/
```

## 3. Load Images

```python
data_dir = '/content/tomato'

train_data = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset='training',
    seed=42,
    image_size=(128, 128),
    batch_size=32
)

val_data = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset='validation',
    seed=42,
    image_size=(128, 128),
    batch_size=32
)

class_names = train_data.class_names

print("Classes:", class_names)
```

## 4. Visualize Images

```python
plt.figure(figsize=(10, 5))

for images, labels in train_data.take(1):
    for i in range(6):
        plt.subplot(2, 3, i+1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(class_names[labels[i]])
        plt.axis('off')

plt.show()
```

## 5. Normalize Images

```python
normalization = tf.keras.layers.Rescaling(1./255)

train_data = train_data.map(
    lambda x, y: (normalization(x), y)
)

val_data = val_data.map(
    lambda x, y: (normalization(x), y)
)
```

## 6. Build CNN Model

```python
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dense(
        len(class_names), activation='softmax'
    )
])

model.summary()
```

## 7. Compile Model

```python
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
```

## 8. Train CNN Model

```python
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)
```

## 9. Evaluate Model

```python
loss, accuracy = model.evaluate(val_data)

print("Validation Loss:", loss)
print("Validation Accuracy:", accuracy * 100, "%")
```

## 10. Plot Accuracy and Loss

```python
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.show()
```

## 11. Predict a Disease Class

```python
for images, labels in val_data.take(1):

    prediction = model.predict(images[:1])

    predicted_class = tf.argmax(
        prediction[0]
    ).numpy()

    print("Predicted Disease:", class_names[predicted_class])
    print("Actual Disease:", class_names[labels[0].numpy()])

    plt.imshow(images[0].numpy())
    plt.axis('off')
    plt.show()
```
