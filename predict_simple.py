"""
Simple prediction script for STL-10 classifier
"""
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import sys

class SmartModel(nn.Module):
    def __init__(self):
        super(SmartModel, self).__init__()
        backbone = models.resnet50(pretrained=False)
        num_ftrs = backbone.fc.in_features
        backbone.fc = nn.Sequential(  # type: ignore
            nn.Dropout(0.4), nn.Linear(num_ftrs, 512), nn.ReLU(),
            nn.BatchNorm1d(512), nn.Dropout(0.3), nn.Linear(512, 256),
            nn.ReLU(), nn.BatchNorm1d(256), nn.Dropout(0.2), nn.Linear(256, 10)
        )
        self.backbone = backbone
    
    def forward(self, x):
        return self.backbone(x)

# Configuration
CLASSES = ['airplane', 'bird', 'car', 'cat', 'deer', 'dog', 'horse', 'monkey', 'ship', 'truck']
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = SmartModel().to(device)
checkpoint = torch.load('best_model_STL10.pt', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize([0.4467, 0.4398, 0.4066], [0.2603, 0.2566, 0.2713])
])

# Predict
if len(sys.argv) < 2:
    print("Usage: python predict_simple.py <image_path>")
    sys.exit(1)

img = Image.open(sys.argv[1]).convert('RGB')
tensor = transform(img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(tensor)
    probs = torch.nn.functional.softmax(output, dim=1)
    top3_prob, top3_idx = torch.topk(probs, 3)

print(f"\nPredictions for: {sys.argv[1]}")
print("-" * 40)
for i, (prob, idx) in enumerate(zip(top3_prob[0], top3_idx[0]), 1):
    idx_val = int(idx.item())
    print(f"{i}. {CLASSES[idx_val]:12s} {prob.item()*100:6.2f}%")
