# Project Structure

```
Object-Recognition/
│
├── README.md                   # Main project documentation
├── LICENSE                     # MIT License
├── CONTRIBUTING.md            # Contribution guidelines
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
├── .gitattributes            # Git attributes configuration
│
├── gui_classifier.py          # GUI application (main interface)
├── quick_predict.py          # Quick CLI prediction tool
├── use_model.py              # Full-featured CLI tool
├── colab_training.py         # Training script for Google Colab
│
├── best_model_STL10.pt       # Pre-trained model (91.96% accuracy)
├── training_results.png      # Training visualization
├── STL10_CHECKLIST.md        # Training verification checklist
├── INSTRUKCJA_COLAB.md       # Colab instructions (Polish)
│
├── docs/                      # Documentation
│   ├── TRAINING.md           # Detailed training guide
│   ├── API.md                # Python API reference
│   └── BENCHMARKS.md         # Performance benchmarks
│
├── checkpoints/              # Model checkpoints (gitignored)
│   └── *.pt                  # Checkpoint files
│
├── train_images/             # Training dataset (gitignored)
├── test_images/              # Test dataset (gitignored)
├── unlabeled_images/         # Unlabeled data (gitignored)
│
└── .venv/                    # Virtual environment (gitignored)
```

## File Descriptions

### Main Scripts

- **gui_classifier.py**: Graphical user interface for image classification
  - Modern dark theme interface
  - Drag-and-drop image selection
  - Real-time predictions with confidence scores
  - Top-3 results with visual indicators

- **quick_predict.py**: Fast command-line prediction
  - Single image classification
  - Minimal output for scripting
  - Can be used in automation

- **use_model.py**: Interactive CLI tool
  - Menu-driven interface
  - Batch processing capabilities
  - Multiple folder options
  - Detailed prediction information

- **colab_training.py**: Complete training pipeline
  - Google Drive integration
  - Automatic dataset download
  - Progress tracking
  - Checkpoint management

### Model Files

- **best_model_STL10.pt**: Pre-trained model checkpoint
  - Contains model weights
  - Optimizer state
  - Training history
  - Performance metrics

### Documentation

- **docs/TRAINING.md**: Complete training guide
  - Google Colab setup
  - Local training instructions
  - Hyperparameter tuning
  - Troubleshooting

- **docs/API.md**: API reference
  - Model architecture
  - Prediction functions
  - Batch processing
  - Export utilities

- **docs/BENCHMARKS.md**: Performance analysis
  - Accuracy metrics
  - Speed benchmarks
  - Comparison with SOTA
  - Resource usage

### Configuration Files

- **requirements.txt**: Python package dependencies
- **.gitignore**: Files and folders to exclude from Git
- **.gitattributes**: Git line ending and language detection
- **LICENSE**: MIT License text
- **CONTRIBUTING.md**: Contribution guidelines

## Usage Overview

### For End Users

1. Use **gui_classifier.py** for interactive classification
2. Use **quick_predict.py** for command-line predictions
3. Use **use_model.py** for batch processing

### For Developers

1. Read **docs/API.md** for API documentation
2. Check **docs/TRAINING.md** to train custom models
3. See **CONTRIBUTING.md** for contribution guidelines

### For Researchers

1. Review **docs/BENCHMARKS.md** for performance metrics
2. Examine **colab_training.py** for training details
3. Use **best_model_STL10.pt** for comparisons

## Getting Started

### Quick Start
```bash
python gui_classifier.py
```

### Training
```bash
# Upload colab_training.py to Google Colab
# Run all cells
```

### Prediction
```bash
python quick_predict.py path/to/image.jpg
```

## Datasets

The project uses STL-10 dataset:
- 10 classes
- 5,000 training images (500 per class)
- 8,000 test images (800 per class)
- 96x96 pixel resolution

Dataset folders are gitignored to save space.

## Model Checkpoints

Checkpoints saved during training:
- `best_model_STL10.pt` - Highest test accuracy
- `checkpoint_epoch_X.pt` - Every 10 epochs
- `last_checkpoint.pt` - Latest state
- `final_model_STL10_100epochs.pt` - After 100 epochs

Only `best_model_STL10.pt` is committed to repository.
