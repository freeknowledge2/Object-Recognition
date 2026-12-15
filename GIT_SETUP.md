# Git and Git LFS notes

## Cloning with the model weights

The original weights (`best_model_STL10.pt` and its copy `checkpoints/baseline_original.pt`, ~297 MB, one shared LFS
object) are stored with [Git LFS](https://git-lfs.com/).

```bash
git lfs install                     # once per machine
git clone https://github.com/freeknowledge2/Object-Recognition.git
cd Object-Recognition
git lfs pull                        # fetch LFS files if the clone did not
git lfs ls-files -l                 # both entries should show the same OID f49f4304…
sha256sum best_model_STL10.pt       # f49f430482d09bf778a3bac05e8bc5106ab8e145213abd860add4b08aa76db21
```

Clone without downloading the weights (for example for documentation work):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/freeknowledge2/Object-Recognition.git
```

## What is tracked by LFS

`.gitattributes` sends `*.pt` and `*.pth` to LFS. `.gitignore` excludes run checkpoints (`experiments/**/*.pt`),
`checkpoints/*.pt` except `checkpoints/baseline_original.pt`, and the v1 weights
`release/convnext_t160_v1/best_model.pt`. Check before committing:

```bash
git status --short
git lfs status
```

## Branches

- `main` — stable branch.
- `experiment/model-rebuild` — rebuilt pipeline and model v1 (pull request #1).

Work on a feature branch and open a pull request into `main`; do not push directly to `main` and do not rewrite
published history.
