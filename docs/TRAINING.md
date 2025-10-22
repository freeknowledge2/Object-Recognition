# Training Guide

Complete guide for training the STL-10 image classifier from scratch.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Training on Google Colab](#training-on-google-colab)
- [Local Training](#local-training)
- [Training Configuration](#training-configuration)
- [Monitoring Training](#monitoring-training)
- [Troubleshooting](#troubleshooting)

## Prerequisites

### Hardware Requirements

- **GPU**: NVIDIA GPU with at least 8GB VRAM (recommended)
- **RAM**: 16GB or more
- **Storage**: 5GB free space for dataset and checkpoints

### Software Requirements

- Python 3.8+
- PyTorch 1.9+ with CUDA support
- Google Colab account (for cloud training)

## Training on Google Colab

### Step 1: Setup

1. Open Google Colab: https://colab.research.google.com
2. Create a new notebook
3. Enable GPU runtime:
   - Runtime → Change runtime type → Hardware accelerator → GPU

### Step 2: Upload Training Script

Create a new cell and paste the contents of `colab_training.py`:

```python
# Copy the entire content of colab_training.py
```

### Step 3: Install Dependencies

```python
!pip install torch torchvision tqdm matplotlib Pillow
```

### Step 4: Run Training

Simply execute the cell with the training script. The training will:

1. Mount Google Drive (you'll need to authorize)
2. Download STL-10 dataset automatically (~500MB)
3. Train for 100 epochs (~2-3 hours)
4. Save checkpoints to Google Drive every 10 epochs
5. Save the best model automatically

### Step 5: Monitor Progress

The script displays:
- Current epoch number
- Training loss and accuracy
- Test loss and accuracy
- Learning rate
- Best model indicator

Example output:
```
======================================================================
EPOKA 55/100
======================================================================
Train Loss: 0.5416 | Train Acc: 98.84%
Test Loss:  0.7875  | Test Acc:  89.72%
Learning Rate: 0.000127
⭐ NOWY REKORD! 89.72%
💾 Zapisano na Drive: best_model_STL10.pt
```

### Step 6: Download Model

After training completes, download from Google Drive:

```python
from google.colab import files
files.download('/content/drive/MyDrive/AI_Models_STL10/best_model_STL10.pt')
```

## Local Training

### Setup Environment

1. Create virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

2. Install PyTorch with CUDA:
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

3. Install other dependencies:
```bash
pip install -r requirements.txt
```

### Run Training

```bash
python colab_training.py
```

Note: Comment out the Google Drive mounting section if training locally.

## Training Configuration

### Default Hyperparameters

```python
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.0003
NUM_CLASSES = 10
IMG_SIZE = 96
```

### Optimizer Configuration

```python
optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.01
)
```

### Learning Rate Scheduler

```python
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=1e-6
)
```

### Data Augmentation

Training transforms:
- RandomCrop(96, padding=12)
- RandomHorizontalFlip(p=0.5)
- RandomRotation(15 degrees)
- ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
- RandomGrayscale(p=0.1)
- Normalize(mean=[0.4467, 0.4398, 0.4066], std=[0.2603, 0.2566, 0.2713])

Test transforms:
- Resize to 96x96
- Normalize with same statistics

## Monitoring Training

### Key Metrics to Watch

1. **Training Accuracy**: Should reach 95-99%
2. **Test Accuracy**: Target is 85-92%
3. **Loss Convergence**: Should decrease smoothly
4. **Learning Rate**: Should decrease from 0.0003 to ~0.000001

### Expected Results by Epoch

| Epoch Range | Train Acc | Test Acc | Status |
|-------------|-----------|----------|--------|
| 1-10        | 60-90%    | 70-85%   | Rapid learning |
| 11-30       | 90-95%    | 85-89%   | Steady improvement |
| 31-60       | 95-98%    | 87-90%   | Fine-tuning |
| 61-100      | 98-99%    | 89-92%   | Convergence |

### Training Curves

Good training shows:
- Smooth decrease in both train and test loss
- Test accuracy plateaus around 88-92%
- Train-test gap of 7-10% (healthy generalization)
- No sudden spikes or oscillations

Warning signs:
- Test accuracy decreasing (overfitting)
- Large train-test gap (>15%)
- Oscillating metrics
- Stagnant improvement after epoch 50

## Checkpointing

The training script automatically saves:

1. **Best Model**: `best_model_STL10.pt`
   - Saved whenever test accuracy improves
   - Contains: model weights, optimizer state, accuracy, history

2. **Regular Checkpoints**: `checkpoint_epoch_X.pt`
   - Saved every 10 epochs
   - Allows resuming training from specific points

3. **Last Checkpoint**: `last_checkpoint.pt`
   - Updated after every epoch
   - For emergency recovery

### Resuming Training

To continue from a checkpoint:

```python
checkpoint = torch.load('checkpoint_epoch_50.pt')
model.load_state_dict(checkpoint['model'])
optimizer.load_state_dict(checkpoint['optimizer'])
start_epoch = checkpoint['epoch'] + 1

for epoch in range(start_epoch, EPOCHS + 1):
    # ... training loop
```

## Advanced Configuration

### Adjusting for Memory Constraints

If running out of GPU memory:

```python
BATCH_SIZE = 32  # Reduce from 64
NUM_WORKERS = 1  # Reduce from 2
```

### Faster Training

```python
BATCH_SIZE = 128  # Increase if memory allows
NUM_WORKERS = 4   # Increase for faster data loading
```

### Higher Accuracy

```python
EPOCHS = 150              # More training time
LEARNING_RATE = 0.0002    # More conservative
WEIGHT_DECAY = 0.02       # Stronger regularization
```

## Troubleshooting

### CUDA Out of Memory

**Problem**: GPU memory exhausted
**Solution**:
```python
BATCH_SIZE = 32  # or even 16
torch.cuda.empty_cache()  # Clear GPU cache
```

### Slow Training

**Problem**: Training takes too long
**Solutions**:
- Check if GPU is being used: `torch.cuda.is_available()`
- Increase `num_workers` in DataLoader
- Reduce image resolution (not recommended, impacts accuracy)

### Poor Accuracy

**Problem**: Test accuracy below 85%
**Solutions**:
1. Verify learning rate: should be 0.0003
2. Check if using CosineAnnealingLR (not OneCycleLR)
3. Ensure strong data augmentation is enabled
4. Train for full 100 epochs

### Loss Not Decreasing

**Problem**: Loss plateaus early
**Solutions**:
1. Lower learning rate: try 0.0001
2. Increase batch size if memory allows
3. Check if model loaded pretrained weights correctly
4. Verify data normalization statistics

### Overfitting

**Problem**: Train accuracy >> Test accuracy (gap > 15%)
**Solutions**:
1. Increase dropout rates
2. Stronger data augmentation
3. More weight decay
4. Early stopping based on test accuracy

## Validation Strategy

The STL-10 dataset has predefined train/test splits:
- Train: 5,000 images (500 per class)
- Test: 8,000 images (800 per class)

No separate validation set is needed. Use the test set for:
- Model selection (best checkpoint)
- Hyperparameter tuning
- Final evaluation

## Best Practices

1. **Always use GPU** for training (2-3 hours vs. 20+ hours on CPU)
2. **Save to Google Drive** when using Colab (prevents loss on disconnect)
3. **Monitor every 5-10 epochs** - don't wait until the end
4. **Keep checkpoints** - disk space is cheaper than training time
5. **Log hyperparameters** - document what worked and what didn't

## Expected Training Time

| Hardware | Batch Size | Time per Epoch | Total (100 epochs) |
|----------|------------|----------------|-------------------|
| Tesla T4 (Colab) | 64 | ~90 seconds | ~2.5 hours |
| RTX 3080 | 64 | ~60 seconds | ~1.7 hours |
| RTX 4090 | 128 | ~30 seconds | ~50 minutes |
| CPU only | 32 | ~15 minutes | ~25 hours |

## Next Steps

After training completes:
1. Download `best_model_STL10.pt` from Google Drive
2. Evaluate on test set using `use_model.py`
3. Try the GUI application: `python gui_classifier.py`
4. Experiment with your own images

## Support

For training issues:
- Check [GitHub Issues](https://github.com/freeknowledge2/Object-Recognition/issues)
- Review the training checklist in `STL10_CHECKLIST.md`
- Verify your configuration matches the default settings

---

Happy Training!
