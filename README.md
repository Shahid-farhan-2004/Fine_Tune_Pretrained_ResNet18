# ResNet18 Fine-Tuning on CIFAR-10 using PyTorch

## 📌 Project Overview

This project demonstrates how to **fine-tune a pretrained ResNet18 model** on the **CIFAR-10** dataset using PyTorch. Instead of training a convolutional neural network from scratch, a ResNet18 model pretrained on the ImageNet dataset is adapted to classify the 10 classes in CIFAR-10.

Transfer learning significantly reduces training time and often achieves better accuracy because the model already contains useful image features learned from millions of images.

---

## Features

- Downloads the CIFAR-10 dataset automatically.
- Applies ImageNet preprocessing.
- Loads a pretrained ResNet18 model.
- Replaces the final classification layer for 10 classes.
- Fine-tunes all layers of the network.
- Trains using the Adam optimizer.
- Evaluates model accuracy on the test dataset.

---

## Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- CIFAR-10

---

## Project Structure

```
project/
│
├── train.py
├── README.md
└── data/
```

---

## Installation

Clone the repository

```bash
git clone <repository-url>
cd project
```

Install the required packages

```bash
pip install torch torchvision
```

---

## Dataset

The project uses the **CIFAR-10** dataset.

It contains:

- 60,000 RGB images
- Image size: **32 × 32**
- 10 object classes
- 50,000 training images
- 10,000 testing images

### CIFAR-10 Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

---

## Data Preprocessing

Before training, every image is transformed using:

```python
transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])
```

### Why Resize?

ResNet18 was originally trained on **224 × 224** ImageNet images.

CIFAR-10 images are only **32 × 32**, so they are resized to **224 × 224** before being passed into the network.

### Why Normalize?

The normalization values are ImageNet statistics.

Since the pretrained model expects normalized ImageNet images, using the same values improves performance.

---

## Data Loading

The dataset is downloaded automatically.

```python
train_data = datasets.CIFAR10(...)
test_data = datasets.CIFAR10(...)
```

DataLoaders create mini-batches.

Training loader

- Batch size = 64
- Shuffle enabled

Testing loader

- Batch size = 1000
- Shuffle disabled

---

## Model Architecture

A pretrained ResNet18 model is loaded.

```python
model = models.resnet18(
    weights=ResNet18_Weights.DEFAULT
)
```

The original fully connected layer outputs **1000 ImageNet classes**.

It is replaced with

```python
model.fc = nn.Linear(
    model.fc.in_features,
    10
)
```

The new layer predicts the 10 CIFAR-10 classes.

---

## Fine-Tuning

All layers are made trainable.

```python
for param in model.parameters():
    param.requires_grad = True
```

This means the entire network is updated during training instead of training only the final layer.

---

## Loss Function

Cross-Entropy Loss is used.

```python
criterion = nn.CrossEntropyLoss()
```

It measures how different the predicted probabilities are from the correct labels.

---

## Optimizer

The Adam optimizer updates the model parameters.

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

Learning rate:

```
0.001
```

---

## Training Process

The model is trained for

```
5 epochs
```

Training steps for each mini-batch:

1. Forward pass
2. Compute loss
3. Clear previous gradients
4. Backpropagation
5. Update model weights

Code:

```python
outputs = model(images)
loss = criterion(outputs, labels)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

After every epoch, the final batch loss is displayed.

---

## Evaluation

The model switches to evaluation mode.

```python
model.eval()
```

Gradient calculation is disabled.

```python
with torch.no_grad():
```

Predicted labels are obtained using

```python
_, predictions = torch.max(outputs, 1)
```

Accuracy is calculated as

```
Accuracy =
(Number of Correct Predictions /
 Total Images)
× 100
```

---

## Workflow

```
CIFAR-10 Dataset
        │
        ▼
Image Resize (224×224)
        │
        ▼
Normalization
        │
        ▼
DataLoader
        │
        ▼
Pretrained ResNet18
        │
        ▼
Replace Final FC Layer
        │
        ▼
Forward Pass
        │
        ▼
CrossEntropy Loss
        │
        ▼
Backpropagation
        │
        ▼
Adam Optimizer
        │
        ▼
Update Weights
        │
        ▼
Repeat for 5 Epochs
        │
        ▼
Model Evaluation
        │
        ▼
Test Accuracy
```

---

## Expected Output

Example training output:

```
loss is 0.85
loss is 0.54
loss is 0.41
loss is 0.32
loss is 0.27

correctness is 91.40
```

*Note:* The exact loss and accuracy will vary depending on random initialization, hardware, and training conditions.

---

## Advantages of Transfer Learning

- Faster training.
- Better performance with fewer training epochs.
- Uses features learned from ImageNet.
- Requires less data compared to training from scratch.
- Easy to adapt for custom image classification tasks.

---

## Limitations

- Resizing 32×32 images to 224×224 increases computational cost.
- Fine-tuning all layers requires more GPU memory and training time.
- Performance depends on similarity between ImageNet and the target dataset.

---

## Applications

- Image classification
- Object recognition
- Medical image analysis
- Wildlife classification
- Industrial defect detection
- Autonomous vehicles
- Surveillance systems

---

## Conclusion

This project demonstrates transfer learning by fine-tuning a pretrained ResNet18 model on the CIFAR-10 dataset. By replacing the final fully connected layer and training the network on the new dataset, the model adapts ImageNet-learned features to classify the 10 CIFAR-10 categories efficiently. This approach achieves good performance with relatively little training compared to building a CNN from scratch.
