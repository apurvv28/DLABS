# Assignment 10: Audio Classification Using Deep Learning with STT and TTS

## Aim
To design and implement an audio classification application using a CNN model with Speech-to-Text (STT) and Text-to-Speech (TTS) and evaluate its performance.

## 1. Install Libraries

```python
!pip install SpeechRecognition gTTS
```

## 2. Import Libraries

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display

from sklearn.metrics import accuracy_score
from gtts import gTTS
from IPython.display import Audio, display
import speech_recognition as sr
```

## 3. Load Audio Dataset

```python
dataset_url = "http://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip"

data_dir = tf.keras.utils.get_file(
    "mini_speech_commands.zip",
    origin=dataset_url,
    extract=True
)

data_dir = data_dir.replace(
    "mini_speech_commands.zip", "mini_speech_commands"
)

print("Dataset Loaded Successfully")
```

## 4. Preprocess Audio Data

```python
train_ds = tf.keras.utils.audio_dataset_from_directory(
    directory=data_dir,
    batch_size=32,
    validation_split=0.2,
    subset="training",
    seed=42,
    output_sequence_length=16000
)

val_ds = tf.keras.utils.audio_dataset_from_directory(
    directory=data_dir,
    batch_size=32,
    validation_split=0.2,
    subset="validation",
    seed=42,
    output_sequence_length=16000
)

labels = train_ds.class_names

print("Classes:", labels)
```

## 5. Convert Audio into Spectrograms

```python
def get_spectrogram(waveform):
    spectrogram = tf.signal.stft(
        waveform,
        frame_length=255,
        frame_step=128
    )

    spectrogram = tf.abs(spectrogram)

    return spectrogram[..., tf.newaxis]
```

```python
def preprocess(audio, label):
    audio = tf.squeeze(audio, axis=-1)
    spec = get_spectrogram(audio)

    return spec, label

train_ds = train_ds.map(preprocess)
val_ds = val_ds.map(preprocess)
```

## 6. Build CNN Model

```python
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(None, 124, 1)),

    tf.keras.layers.Resizing(32, 32),

    tf.keras.layers.Conv2D(
        32, (3,3), activation='relu'
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, (3,3), activation='relu'
    ),

    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation='relu'),

    tf.keras.layers.Dense(
        len(labels), activation='softmax'
    )
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
```

## 7. Train the Model

```python
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5
)
```

## 8. Evaluate Model Performance

```python
loss, accuracy = model.evaluate(val_ds)

print("Test Loss:", loss)
print("Test Accuracy:", accuracy * 100, "%")
```

## 9. Speech-to-Text (STT)

Convert spoken audio into text using Google Speech Recognition.

```python
recognizer = sr.Recognizer()

from google.colab import files

uploaded = files.upload()

audio_file = list(uploaded.keys())[0]

with sr.AudioFile(audio_file) as source:
    audio = recognizer.record(source)

text = recognizer.recognize_google(audio)

print("Recognized Text:", text)
```

## 10. Text-to-Speech (TTS)

Convert recognized text into speech.

```python
tts = gTTS(text=text, lang='en')

tts.save("output.mp3")

display(Audio("output.mp3"))
```

## 11. Plot Training Accuracy

```python
plt.plot(history.history['accuracy'],
         label='Training Accuracy')

plt.plot(history.history['val_accuracy'],
         label='Validation Accuracy')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Audio Classification Accuracy")

plt.legend()
plt.show()
```

