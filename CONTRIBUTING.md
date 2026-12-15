# Contributing

Thank you for your interest in this project. Bug reports, questions and pull requests are welcome.

## Reporting bugs and asking questions

Open a [GitHub issue](https://github.com/freeknowledge2/Object-Recognition/issues) using the templates. For bugs include
the command you ran, the full error, your OS, Python, PyTorch and torchvision versions, and whether you ran
`git lfs pull`. Security problems: see [SECURITY.md](SECURITY.md).

## Development setup

```bash
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
git lfs install && git lfs pull
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-release.txt                 # add requirements-train.txt for training work
pytest -q tests                                         # expected: 15 passed, 3 skipped
```

## Pull requests

1. Branch from `main` (`git checkout -b fix/short-description`).
2. Keep each pull request to one topic. Describe what changed, why, and how you tested it.
3. Run `pytest -q tests` and add tests for new behaviour.
4. Update the documentation that your change affects (`README.md`, `docs/`, `EXPERIMENTS.md`).

## Rules for experiments and results

These rules keep reported numbers trustworthy:

- **Never use the official STL-10 test set for any decision** (model, hyper-parameters, threshold, early stopping).
  Use the frozen validation split. The test set is read only by `evaluation/final_test.py`, once per frozen manifest.
- Record every run in `EXPERIMENTS.md` with config, overrides, seed and commit, and commit its small artefacts
  (`config.yaml`, `history.csv`, `best_summary.json`, `val_report.json`, `data_sha256.json`).
- Report only measured numbers and say on which split they were measured. Differences smaller than the validation
  confidence interval (about ±1–2 pp on 500 images) are ties.
- A retrained checkpoint is a new model with a new hash; do not report it under an existing release name.

## Files that must not be committed

- Datasets, run directories and checkpoints (`*.pt` outside the two tracked LFS files). They are git-ignored.
- The v1 weights `release/convnext_t160_v1/best_model.pt` (distribution not decided).
- Credentials of any kind: API tokens, `kaggle.json`, `~/.kaggle/access_token`, `.env` files.

`*.pt` and `*.pth` files are routed to Git LFS by `.gitattributes`. Adding a new large binary needs the maintainer's
agreement first.

## Code style

PEP 8, descriptive names, short docstrings at module level explaining purpose and usage. Code and documentation are in
English.

## Licence

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE).
