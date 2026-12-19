# AI Lab: model test bench

A local web page for trying the STL-10 classifiers. It replaces `gui_classifier.py` (Tkinter, v0 model only).

```bash
pip install -r requirements-release.txt -r webapp/requirements.txt
python -m webapp [--port 8000] [--host 127.0.0.1] [--device cpu|cuda]
```

What it does:

- **Adding images**: the Add images button, drag and drop files or whole folders, choose files, or paste from the clipboard. The true class is guessed from
  the file or folder name (`cat_01.jpg`, `dogs/…`) and can be changed.
- **Models**: click v2, v1 or v0 in the sidebar to run them side by side on the same image. Each shows the class, the calibrated
  probability, the probability of every class, latency, and whether it abstains ("unknown") on images that look
  like none of the ten classes. v0 has no calibration and no unknown detection.
- **Robustness**: pick blur, Gaussian noise, low resolution, JPEG artefacts, darkening or a grey occluding square.
  Every image is scored clean and at severity 1 to 5 in one batch, and the chart shows each model's accuracy per
  severity (above the line) and how often it answers "unknown" (below). Accuracy uses the true class where it is
  set, otherwise the model's own answer on the clean image. Click a severity to see that level everywhere.
- **Images**: every image with its true class and each model's answer at the chosen severity, search with `/`,
  and CSV / JSON export of every level.

Keys: / searches, ↑ / ↓ (or k / j) move between images, Delete removes one.

| Model | Weights | How to install |
|---|---|---|
| v2 | `release/convnext_t160_v2/best_model.pt` | `git lfs pull --include=release/convnext_t160_v2/best_model.pt` |
| v1 | `release/convnext_t160_v1/best_model.pt` | download `best_model.pt` from [Hugging Face](https://huggingface.co/jd73ydjia/stl10-convnext-tiny-160) into that folder |
| v0 | `best_model_STL10.pt` | `git lfs pull --include=best_model_STL10.pt` |

API: `GET /api/models`, `POST /api/predict` (multipart: `file`, `models=v2,v1`, `corruption`, `severity`),
`POST /api/sweep` (multipart: `file`, `models`, `corruption`; returns clean plus severities 1 to 5);
interactive docs at `/api/docs`. The server binds to 127.0.0.1 by default; uploads are capped at 25 MB.
