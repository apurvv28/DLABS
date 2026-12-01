# Assignment 7: Transfer Learning Using Pre-trained CNN Models

## Aim
To implement transfer learning using pre-trained AlexNet, VGG16, ResNet50, and EfficientNetB0 models for image classification and compare their performance.

## 1. Import Libraries

```python
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

from torchvision import datasets, models
from torch.utils.data import DataLoader, random_split

import matplotlib.pyplot as plt
```

## 2. Check Device

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
```

## 3. Load Dataset

Upload and extract the Tomato disease dataset in Google Colab.

Dataset structure:

```text
tomato/
    Early_Blight/
    Late_Blight/
    Healthy/
    Leaf_Mold/
```

```python
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    "/content/tomato",
    transform=transform
)

num_classes = len(dataset.classes)

print("Classes:", dataset.classes)
print("Total Images:", len(dataset))
```

## 4. Split Dataset

```python
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size

train_data, test_data = random_split(
    dataset, [train_size, test_size]
)

train_loader = DataLoader(
    train_data, batch_size=32, shuffle=True
)

test_loader = DataLoader(
    test_data, batch_size=32, shuffle=False
)
```

## 5. Define Pre-trained Models

```python
def create_model(name):

    if name == "AlexNet":
        model = models.alexnet(
            weights=models.AlexNet_Weights.DEFAULT
        )
        model.classifier[6] = nn.Linear(
            4096, num_classes
        )

    elif name == "VGG16":
        model = models.vgg16(
            weights=models.VGG16_Weights.DEFAULT
        )
        model.classifier[6] = nn.Linear(
            4096, num_classes
        )

    elif name == "ResNet50":
        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )
        model.fc = nn.Linear(
            model.fc.in_features, num_classes
        )

    elif name == "EfficientNetB0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes
        )

    return model.to(device)
```

## 6. Train and Evaluate Model

```python
def train_model(model, epochs=3):

    # Freeze pre-trained layers
    for param in model.parameters():
        param.requires_grad = False

    # Train final classification layer
    if hasattr(model, 'fc'):
        for param in model.fc.parameters():
            param.requires_grad = True
    else:
        for param in model.classifier.parameters():
            param.requires_grad = True

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad,
               model.parameters()),
        lr=0.001
    )

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            "Epoch:", epoch + 1,
            "Loss:", total_loss / len(train_loader)
        )

    # Evaluation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    return accuracy
```

## 7. Compare All Four Models

```python
model_names = [
    "AlexNet",
    "VGG16",
    "ResNet50",
    "EfficientNetB0"
]

results = {}

for name in model_names:

    print("\nTraining", name)

    model = create_model(name)

    accuracy = train_model(model, epochs=3)

    results[name] = accuracy

    print(name, "Accuracy:", accuracy, "%")

    del model
    torch.cuda.empty_cache()
```

## 8. Display Performance Comparison

```python
for name, accuracy in results.items():
    print(name, ":", accuracy, "%")
```

## 9. Plot Accuracy Comparison

```python
plt.figure(figsize=(8, 5))

plt.bar(results.keys(), results.values())

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Transfer Learning Model Comparison")

plt.show()
```
