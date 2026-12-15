# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's
[private vulnerability reporting](https://github.com/freeknowledge2/Object-Recognition/security/advisories/new)
for this repository. If it is not available, open an issue asking for a private contact channel, without details.

## Notes for users

- **Model files are code.** `torch.load(..., weights_only=False)` can execute arbitrary code from a malicious file.
  The original-model scripts and the evaluation pipeline use it for checkpoints from this repository only. The v1
  inference code (`release/predict.py`) loads weights with `weights_only=True`. Only load checkpoints you trust, and
  compare SHA-256 hashes with the values recorded in this repository (`model_config.yaml`, `reports/`).
- **Credentials.** `kaggle/job.py` uses the Kaggle CLI token from your home directory. Never commit API tokens,
  `kaggle.json` or `.env` files; rotate any token that was exposed.
