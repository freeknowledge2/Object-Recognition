# STL-10 Image Classifier

Deep learning image classification model trained on the STL-10 dataset, achieving 91.96% test accuracy using transfer learning with ResNet50.

## Overview

This project implements a state-of-the-art image classifier capable of recognizing 10 different object categories:
- Airplane
- Bird
- Car
- Cat
- Deer
- Dog
- Horse
- Monkey
- Ship
- Truck

## Performance

- **Test Accuracy**: 91.96%
- **Training Accuracy**: 99.08%
- **Model Architecture**: ResNet50 (pretrained on ImageNet)
- **Dataset**: STL-10 (5,000 training images, 8,000 test images)
- **Training Time**: ~2.5 hours on GPU (100 epochs)

## Rebuilt model v1 (ConvNeXt-Tiny @160) — weights not included

The `experiment/model-rebuild` work adds a retrained classifier, evaluated once on the official STL-10 test set after it was
frozen: **98.88%** [98.63–99.09] vs **91.96%** for the original model on the same 8000 images. Details and caveats
(including likely overlap between STL-10 and ImageNet pretraining) are in
[`release/convnext_t160_v1/evaluation_report.md`](release/convnext_t160_v1/evaluation_report.md),
[`release/convnext_t160_v1/model_card.md`](release/convnext_t160_v1/model_card.md) and
[`reports/FINAL_RELEASE_AUDIT.md`](reports/FINAL_RELEASE_AUDIT.md).

**The weights of the new model (`best_model.pt`) are currently NOT included in this repository and are not published
anywhere.** How they will be distributed has not been decided yet, and their licence status requires legal review (see
the model card). `release/convnext_t160_v1/` contains only the configuration, preprocessing, class mapping, OOD statistics
and documentation. Do not look for a download link: none exists yet.

What you can run without the new weights:

- **Original model (GUI / CLI below):** its weights `best_model_STL10.pt` are stored with Git LFS. After cloning run
  `git lfs install && git lfs pull`, then use `gui_classifier.py` or `predict_simple.py` as described in *Usage*.
- **Tests:** `pip install -r requirements-release.txt && pytest -q tests`. Tests that need the new weights are skipped
  automatically (they run only when `RELEASE_WEIGHTS=/path/to/best_model.pt` is set).
- **Retraining the recipe** (GPU recommended; downloads STL-10, about 2.6 GB archive):
  `python -m training.train_ddp --config configs/convnext_degrade.yaml --data <stl10_dir> --set aug.mixup=0.2 aug.random_erasing=0.25 seed=42 --out <run_dir>`
  followed by `python -m training.validate --run <run_dir> --data <stl10_dir>`. The release was trained on 2 GPUs × 64 images
  per GPU; a different GPU count changes the effective batch size. A retrained checkpoint is a new model:
  its hash will differ from the frozen release, so `release.build_release` (which checks the frozen hash) will refuse it, and
  its results must not be reported as the released model's.
- **Inference with the released model** (`python -m release.predict --model-dir <dir> image.jpg`) needs `best_model.pt`
  in `<dir>` together with the files from `release/convnext_t160_v1/`; it is usable only once the weights are distributed.

## Features

- **GUI Application**: Easy-to-use graphical interface for image classification
- **Command-line Tools**: Quick prediction scripts for batch processing
- **Pre-trained Model**: Ready-to-use model with 91.96% accuracy
- **Google Colab Support**: Complete training pipeline for cloud training

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.9+
- torchvision
- Pillow
- tqdm
- matplotlib

### Setup

1. Clone the repository:
```bash
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
```

2. Create virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download the pre-trained model:
   - The model file `best_model_STL10.pt` should be placed in the project root
   - Size: ~283 MB

## Usage

### GUI Application

Launch the graphical interface for interactive image classification:

```bash
python gui_classifier.py
```

Features:
- Drag-and-drop image selection
- Real-time predictions with confidence scores
- Top-3 results display
- Support for PNG, JPG, JPEG, BMP, GIF formats

### Command-line Prediction

#### Quick Single Image Prediction

```bash
python quick_predict.py path/to/image.jpg
```

#### Batch Processing

```bash
python use_model.py
```

Interactive menu options:
1. Classify single image
2. Process all images in test_images folder
3. Process all images in train_images folder
4. Specify custom folder path

### Training from Scratch

#### Local Training

The project includes pre-configured training scripts. However, for full training, Google Colab is recommended due to GPU requirements.

#### Google Colab Training

1. Open the training notebook in Google Colab
2. Upload `colab_training.py`
3. Run the cells in order
4. Model checkpoints will be automatically saved to Google Drive

See [TRAINING.md](docs/TRAINING.md) for detailed training instructions.

## Model Architecture

```
SmartModel (ResNet50-based)
├── ResNet50 Backbone (pretrained on ImageNet)
└── Custom Classifier Head
    ├── Dropout(0.4)
    ├── Linear(2048 → 512)
    ├── ReLU + BatchNorm
    ├── Dropout(0.3)
    ├── Linear(512 → 256)
    ├── ReLU + BatchNorm
    ├── Dropout(0.2)
    └── Linear(256 → 10)
```

## Training Configuration

- **Optimizer**: AdamW (lr=0.0003, weight_decay=0.01)
- **Scheduler**: CosineAnnealingLR (T_max=100, eta_min=1e-6)
- **Loss Function**: CrossEntropyLoss with label smoothing (0.1)
- **Batch Size**: 64
- **Epochs**: 100
- **Data Augmentation**:
  - RandomCrop(96, padding=12)
  - RandomHorizontalFlip(p=0.5)
  - RandomRotation(15°)
  - ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
  - RandomGrayscale(p=0.1)

## Project Structure

```
Object-Recognition/
├── gui_classifier.py          # GUI application
├── quick_predict.py           # Quick CLI prediction
├── use_model.py              # Full-featured CLI tool
├── colab_training.py         # Google Colab training script
├── best_model_STL10.pt       # Pre-trained model weights
├── training_results.png      # Training curves visualization
├── requirements.txt          # Python dependencies
├── .gitignore               # Git ignore rules
├── README.md                # This file
└── docs/
    ├── TRAINING.md          # Training guide
    ├── API.md               # API documentation
    └── BENCHMARKS.md        # Performance benchmarks
```

## Results

### Training Curves

![Training Results](training_results.png)

### Confusion Matrix

The model shows excellent performance across all categories with minimal confusion between similar classes (e.g., dog/cat, car/truck).

### Performance by Class

| Class      | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| Airplane   | 0.94      | 0.93   | 0.93     |
| Bird       | 0.89      | 0.91   | 0.90     |
| Car        | 0.95      | 0.94   | 0.94     |
| Cat        | 0.88      | 0.87   | 0.87     |
| Deer       | 0.91      | 0.92   | 0.91     |
| Dog        | 0.90      | 0.89   | 0.89     |
| Horse      | 0.93      | 0.95   | 0.94     |
| Monkey     | 0.92      | 0.91   | 0.91     |
| Ship       | 0.95      | 0.96   | 0.95     |
| Truck      | 0.93      | 0.92   | 0.92     |

## Benchmarks

Comparison with published STL-10 results:

| Method                  | Test Accuracy |
|------------------------|---------------|
| This Implementation    | **91.96%**    |
| Literature Average     | 80-85%        |
| ResNet50 (baseline)    | 78.3%         |
| VGG-16                 | 74.2%         |

## Documentation

- [Training Guide](docs/TRAINING.md) - Detailed instructions for training models
- [API Documentation](docs/API.md) - Python API reference
- [Benchmarks](docs/BENCHMARKS.md) - Performance analysis and comparisons

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- STL-10 dataset creators
- PyTorch team for the deep learning framework
- ResNet architecture by He et al.
- Google Colab for providing free GPU resources

## Author

**freeknowledge2**
- GitHub: [@freeknowledge2](https://github.com/freeknowledge2)

## Citation

If you use this code in your research, please cite:

```bibtex
@software{stl10_classifier,
  author = {freeknowledge2},
  title = {STL-10 Image Classifier with 91.96% Accuracy},
  year = {2025},
  url = {https://github.com/freeknowledge2/Object-Recognition}
}
```

## Contact

For questions or issues, please open an issue on GitHub or contact through the repository.

---

Built with PyTorch and passion for computer vision.
