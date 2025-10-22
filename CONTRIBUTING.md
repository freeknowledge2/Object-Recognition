# Contributing to STL-10 Image Classifier

Thank you for your interest in contributing to this project!

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version, PyTorch version)
- Error messages or logs

### Suggesting Enhancements

Feature requests are welcome! Please include:
- Clear description of the feature
- Use case / motivation
- Possible implementation approach

### Pull Requests

1. Fork the repository
2. Create a new branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Test your changes thoroughly
5. Commit with clear messages (`git commit -m 'Add amazing feature'`)
6. Push to your fork (`git push origin feature/amazing-feature`)
7. Open a Pull Request

### Code Style

- Follow PEP 8 for Python code
- Use descriptive variable names
- Add docstrings to functions and classes
- Comment complex logic
- Keep functions focused and small

### Testing

Before submitting:
- Test on both CPU and GPU if possible
- Verify model loading and prediction work
- Check that training completes without errors
- Test GUI functionality

### Documentation

- Update README.md if adding features
- Add docstrings to new functions
- Update API.md for new API methods
- Include usage examples

## Development Setup

```bash
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Questions?

Feel free to open an issue for any questions about contributing.

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
