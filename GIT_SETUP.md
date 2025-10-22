# Git Setup Commands

## Initial Repository Setup

```bash
# Initialize git repository
git init

# Add all files
git add .

# First commit
git commit -m "Initial commit: STL-10 Image Classifier with 91.96% accuracy"

# Add remote repository
git remote add origin https://github.com/freeknowledge2/Object-Recognition.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Updating Repository

```bash
# Check status
git status

# Add specific files
git add README.md
git add docs/

# Or add all changes
git add .

# Commit with message
git commit -m "Description of changes"

# Push to GitHub
git push
```

## Common Git Commands

### Checking Changes
```bash
git status                  # See changed files
git diff                    # See line changes
git log                     # View commit history
```

### Creating Branches
```bash
git checkout -b feature-name    # Create new branch
git checkout main               # Switch to main
git merge feature-name          # Merge branch
```

### Undoing Changes
```bash
git restore file.py         # Undo changes to file
git reset HEAD~1            # Undo last commit
git revert <commit-hash>    # Revert specific commit
```

## .gitignore Notes

The following are ignored:
- `train_images/` - Training dataset
- `test_images/` - Test dataset  
- `unlabeled_images/` - Unlabeled data
- `.venv/` - Virtual environment
- `__pycache__/` - Python cache
- `*.pyc` - Compiled Python
- All image files (*.png, *.jpg, etc.)

## What to Commit

### Always commit:
- Source code (*.py)
- Documentation (*.md)
- Requirements (requirements.txt)
- Configuration (.gitignore, .gitattributes)
- License (LICENSE)

### Consider committing:
- `best_model_STL10.pt` (large file, 283MB)
- `training_results.png` (visualization)

### Never commit:
- Datasets (train_images/, test_images/)
- Virtual environments (.venv/)
- Cache files (__pycache__/)
- Personal settings

## Large Files (Git LFS)

If committing the model file, consider Git LFS:

```bash
# Install Git LFS
git lfs install

# Track model files
git lfs track "*.pt"
git lfs track "*.pth"

# Add .gitattributes
git add .gitattributes

# Commit normally
git add best_model_STL10.pt
git commit -m "Add trained model"
git push
```

## GitHub Release

To create a release with the model:

1. Go to GitHub repository
2. Click "Releases" → "Create a new release"
3. Tag version: `v1.0.0`
4. Title: "STL-10 Classifier v1.0 - 91.96% Accuracy"
5. Attach `best_model_STL10.pt` as binary
6. Publish release

## Recommended Commit Messages

```bash
# Adding features
git commit -m "Add GUI application for image classification"
git commit -m "Implement batch prediction functionality"

# Bug fixes
git commit -m "Fix memory leak in data loader"
git commit -m "Correct normalization statistics"

# Documentation
git commit -m "Update API documentation"
git commit -m "Add training benchmarks"

# Performance
git commit -m "Optimize inference speed by 20%"
git commit -m "Reduce model size using quantization"
```

## Syncing with GitHub

```bash
# Pull latest changes
git pull origin main

# Push your changes
git push origin main

# View remote info
git remote -v
```

## Troubleshooting

### Large file error
```bash
# Model file too large for GitHub
# Solution: Use Git LFS or upload to releases
```

### Merge conflicts
```bash
# View conflicts
git status

# Edit files to resolve
# Then:
git add conflicted-file.py
git commit -m "Resolve merge conflict"
```

### Accidentally committed large files
```bash
# Remove from history (careful!)
git filter-branch --tree-filter 'rm -f large-file.pt' HEAD
git push --force
```
