# API Documentation

Python API reference for the STL-10 Image Classifier.

## Table of Contents

- [Model Architecture](#model-architecture)
- [Loading the Model](#loading-the-model)
- [Making Predictions](#making-predictions)
- [Batch Processing](#batch-processing)
- [Custom Training](#custom-training)
- [Utility Functions](#utility-functions)

## Model Architecture

### SmartModel Class

The main classification model based on ResNet50.

```python
class SmartModel(nn.Module):
    def __init__(self):
        super(SmartModel, self).__init__()
        self.backbone = models.resnet50(pretrained=True)
        num_ftrs = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, NUM_CLASSES)
        )
    
    def forward(self, x):
        return self.backbone(x)
```

**Parameters:**
- None (uses default ResNet50 architecture)

**Attributes:**
- `backbone`: Modified ResNet50 model
- `fc`: Custom fully-connected classifier head

**Methods:**
- `forward(x)`: Forward pass through the network
  - Input: `x` - Tensor of shape (batch_size, 3, 96, 96)
  - Output: Tensor of shape (batch_size, 10) - logits for 10 classes

## Loading the Model

### Basic Model Loading

```python
import torch
import torch.nn as nn
from torchvision import models

# Initialize model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SmartModel().to(device)

# Load checkpoint
checkpoint = torch.load('best_model_STL10.pt', map_location=device)
model.load_state_dict(checkpoint['model'])
model.eval()

print(f"Model loaded with {checkpoint['test_acc']:.2f}% accuracy")
```

### Checkpoint Contents

The checkpoint file contains:

```python
checkpoint = {
    'epoch': int,              # Training epoch when saved
    'model': OrderedDict,      # Model state dict
    'optimizer': dict,         # Optimizer state dict
    'test_acc': float,         # Test accuracy (0-100)
    'train_acc': float,        # Train accuracy (0-100)
    'history': dict            # Training history
}
```

### Loading on Different Devices

```python
# Load on CPU even if trained on GPU
checkpoint = torch.load('best_model_STL10.pt', map_location='cpu')

# Load on specific GPU
checkpoint = torch.load('best_model_STL10.pt', map_location='cuda:0')
```

## Making Predictions

### Single Image Prediction

```python
from PIL import Image
from torchvision import transforms

# Define transforms
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.4467, 0.4398, 0.4066],
        std=[0.2603, 0.2566, 0.2713]
    )
])

# Load and preprocess image
image = Image.open('path/to/image.jpg').convert('RGB')
image_tensor = transform(image).unsqueeze(0).to(device)

# Make prediction
with torch.no_grad():
    output = model(image_tensor)
    probabilities = torch.nn.functional.softmax(output, dim=1)
    confidence, predicted_class = torch.max(probabilities, 1)

# Get class name
CLASSES = ['Airplane', 'Bird', 'Car', 'Cat', 'Deer', 
           'Dog', 'Horse', 'Monkey', 'Ship', 'Truck']
class_name = CLASSES[predicted_class.item()]
confidence_pct = confidence.item() * 100

print(f"Prediction: {class_name} ({confidence_pct:.2f}%)")
```

### Top-K Predictions

```python
def predict_top_k(image_path, model, k=3):
    """Get top-k predictions for an image"""
    
    # Load and transform image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        top_probs, top_indices = torch.topk(probabilities, k)
    
    # Format results
    results = []
    for prob, idx in zip(top_probs[0], top_indices[0]):
        results.append({
            'class': CLASSES[idx.item()],
            'confidence': prob.item() * 100
        })
    
    return results

# Usage
predictions = predict_top_k('image.jpg', model, k=3)
for i, pred in enumerate(predictions, 1):
    print(f"{i}. {pred['class']}: {pred['confidence']:.2f}%")
```

## Batch Processing

### Process Multiple Images

```python
def predict_batch(image_paths, model, batch_size=32):
    """Process multiple images in batches"""
    
    results = []
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        
        # Load and transform batch
        batch_tensors = []
        for path in batch_paths:
            img = Image.open(path).convert('RGB')
            tensor = transform(img)
            batch_tensors.append(tensor)
        
        batch = torch.stack(batch_tensors).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(batch)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidences, predictions = torch.max(probs, 1)
        
        # Store results
        for path, pred, conf in zip(batch_paths, predictions, confidences):
            results.append({
                'path': path,
                'class': CLASSES[pred.item()],
                'confidence': conf.item() * 100
            })
    
    return results

# Usage
import glob
image_paths = glob.glob('test_images/*.png')
results = predict_batch(image_paths, model)

for result in results:
    print(f"{result['path']}: {result['class']} ({result['confidence']:.1f}%)")
```

### Process Video Frames

```python
import cv2

def predict_video(video_path, model, frame_skip=5):
    """Process video frames"""
    
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    predictions = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip frames for efficiency
        if frame_count % frame_skip != 0:
            frame_count += 1
            continue
        
        # Convert BGR to RGB and create PIL Image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        # Transform and predict
        image_tensor = transform(pil_image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(image_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
        
        predictions.append({
            'frame': frame_count,
            'class': CLASSES[pred.item()],
            'confidence': conf.item() * 100
        })
        
        frame_count += 1
    
    cap.release()
    return predictions
```

## Custom Training

### Training Loop

```python
def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy
```

### Evaluation Loop

```python
def evaluate(model, dataloader, criterion, device):
    """Evaluate model on dataset"""
    
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy
```

## Utility Functions

### Image Preprocessing

```python
def preprocess_image(image_path, size=96):
    """Preprocess image for model input"""
    
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4467, 0.4398, 0.4066],
            std=[0.2603, 0.2566, 0.2713]
        )
    ])
    
    image = Image.open(image_path).convert('RGB')
    return transform(image)
```

### Model Summary

```python
def get_model_info(model, checkpoint_path):
    """Get model information"""
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    info = {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'test_accuracy': checkpoint['test_acc'],
        'train_accuracy': checkpoint['train_acc'],
        'training_epoch': checkpoint['epoch']
    }
    
    return info

# Usage
info = get_model_info(model, 'best_model_STL10.pt')
print(f"Total parameters: {info['total_parameters']:,}")
print(f"Test accuracy: {info['test_accuracy']:.2f}%")
```

### Export to ONNX

```python
def export_to_onnx(model, output_path='model.onnx'):
    """Export model to ONNX format"""
    
    model.eval()
    dummy_input = torch.randn(1, 3, 96, 96).to(device)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"Model exported to {output_path}")
```

### Gradual Unfreezing

```python
def unfreeze_layers(model, num_layers=10):
    """Unfreeze last N layers of ResNet backbone"""
    
    # Freeze all layers first
    for param in model.backbone.parameters():
        param.requires_grad = False
    
    # Unfreeze last num_layers
    layers = list(model.backbone.children())
    for layer in layers[-num_layers:]:
        for param in layer.parameters():
            param.requires_grad = True
    
    # Always keep classifier unfrozen
    for param in model.backbone.fc.parameters():
        param.requires_grad = True
```

## Error Handling

### Robust Prediction

```python
def safe_predict(image_path, model, device):
    """Prediction with error handling"""
    
    try:
        image = Image.open(image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(image_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
        
        return {
            'success': True,
            'class': CLASSES[pred.item()],
            'confidence': conf.item() * 100
        }
        
    except FileNotFoundError:
        return {'success': False, 'error': 'File not found'}
    except Exception as e:
        return {'success': False, 'error': str(e)}
```

## Constants

### Class Information

```python
CLASSES = [
    'Airplane',   # Index 0
    'Bird',       # Index 1
    'Car',        # Index 2
    'Cat',        # Index 3
    'Deer',       # Index 4
    'Dog',        # Index 5
    'Horse',      # Index 6
    'Monkey',     # Index 7
    'Ship',       # Index 8
    'Truck'       # Index 9
]

# Normalization statistics (STL-10 dataset)
MEAN = [0.4467, 0.4398, 0.4066]
STD = [0.2603, 0.2566, 0.2713]

# Model configuration
IMG_SIZE = 96
NUM_CLASSES = 10
```

## Examples

### Complete Prediction Pipeline

```python
import torch
from PIL import Image
from torchvision import transforms

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SmartModel().to(device)
checkpoint = torch.load('best_model_STL10.pt', map_location=device)
model.load_state_dict(checkpoint['model'])
model.eval()

transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4467, 0.4398, 0.4066],
                        std=[0.2603, 0.2566, 0.2713])
])

# Predict
image = Image.open('test.jpg').convert('RGB')
tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(tensor)
    probs = torch.nn.functional.softmax(output, dim=1)
    top3_probs, top3_idx = torch.topk(probs, 3)

# Display results
CLASSES = ['Airplane', 'Bird', 'Car', 'Cat', 'Deer',
           'Dog', 'Horse', 'Monkey', 'Ship', 'Truck']

for i, (prob, idx) in enumerate(zip(top3_probs[0], top3_idx[0]), 1):
    print(f"{i}. {CLASSES[idx.item()]}: {prob.item()*100:.2f}%")
```

---

For more examples, see the scripts in the repository:
- `quick_predict.py` - Simple prediction
- `use_model.py` - Advanced usage
- `gui_classifier.py` - GUI implementation
