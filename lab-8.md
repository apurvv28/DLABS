# Assignment 8: Sentiment Analysis Using Pre-trained BERT

## Aim
To implement a pre-trained BERT model for sentiment analysis using a sample text dataset.

## 1. Install Required Libraries

```python
!pip install transformers datasets accelerate
```

## 2. Import Libraries

```python
import torch
import numpy as np

from datasets import load_dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
```

## 3. Load IMDB Dataset

```python
dataset = load_dataset("imdb")

# Select a small sample for training
train_data = dataset["train"].shuffle(seed=42).select(range(1000))
test_data = dataset["test"].shuffle(seed=42).select(range(200))

print(train_data)
```

## 4. Load Pre-trained BERT Model

```python
model_name = "bert-base-uncased"

tokenizer = BertTokenizer.from_pretrained(model_name)

model = BertForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)
```

## 5. Tokenization and Preprocessing

```python
def tokenize_data(data):
    return tokenizer(
        data["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_data = train_data.map(tokenize_data, batched=True)
test_data = test_data.map(tokenize_data, batched=True)

train_data.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "label"]
)

test_data.set_format(
    "torch",
    columns=["input_ids", "attention_mask", "label"]
)
```

## 6. Define Evaluation Metrics

```python
from sklearn.metrics import accuracy_score

def compute_metrics(pred):
    predictions = np.argmax(pred.predictions, axis=1)

    accuracy = accuracy_score(
        pred.label_ids,
        predictions
    )

    return {"accuracy": accuracy}
```

## 7. Configure Training

```python
training_args = TrainingArguments(
    output_dir="./bert_results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="no",
    report_to="none"
)
```

## 8. Train BERT Model

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,
    compute_metrics=compute_metrics
)

trainer.train()
```

## 9. Evaluate Model

```python
results = trainer.evaluate()

print("Test Accuracy:", results["eval_accuracy"])
print("Test Loss:", results["eval_loss"])
```

## 10. Test Sentiment Prediction

```python
text = "This movie is amazing and very entertaining!"

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)

prediction = torch.argmax(outputs.logits, dim=1).item()

if prediction == 1:
    print("Sentiment: Positive")
else:
    print("Sentiment: Negative")
```
