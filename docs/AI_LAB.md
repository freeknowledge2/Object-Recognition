# AI Lab: testing the models in a browser

AI Lab (`webapp/`) is a local web page for trying the STL-10 classifiers on your own images. It replaces the old
Tkinter GUI (`gui_classifier.py`), runs v2, v1 and the original v0 side by side, and shows where each one starts to
fail as the images get worse.

```bash
pip install -r requirements-release.txt -r webapp/requirements.txt
python -m webapp                     # then open http://127.0.0.1:8000
```

The server listens on 127.0.0.1 only, so images never leave your machine.

**Video:** [ai-lab-demo.mp4](ai-lab/ai-lab-demo.mp4) (45 s, 0.7 MB) shows the page in motion: images being
scored, the curves drawing in and the severity cursor moving.

The screenshots below use 9 sample photos from the STL-10 test set. They show how the page works, not how good
the models are: the measured results are in [`BENCHMARKS.md`](BENCHMARKS.md) and the release evaluation reports.

## 1. Add images

![Scoring in progress](ai-lab/1-scoring.png)

Use **Add images**, drag files or a whole folder onto the page, or paste an image with Ctrl+V. The true class is
guessed from the file or folder name (`cat_01.jpg`, `dogs/…`) and can be changed later. While the models work, a
progress bar runs along the top and the image drops onto the Prediction card.

In the sidebar you switch models on and off. The number next to each model is its accuracy on the official STL-10
test set.

## 2. Read the result

![Result for one image at low resolution, severity 3](ai-lab/2-result.png)

- **Prediction**: the first selected model's answer and its calibrated probability, and whether the other models
  agree. The two prints are the clean image and the same image at the chosen corruption level.
- **Models agree**: on how many images all selected models give the same answer.
- **Latency**: average time per image for the first selected model.

## 3. Robustness

![Robustness tab, blur](ai-lab/3-robustness.png)

Pick a corruption: blur, noise, low resolution, JPEG, dark or occlusion. Every image is scored clean and at
severities 1 to 5 in one batch.

- The coloured lines are each model's accuracy per severity: v2 yellow, v1 blue, v0 pink.
- The grey lines below the axis show how often each model answers "unknown" (v1 and v2 abstain on images that look
  like none of the ten classes; v0 cannot).
- Click a severity under the chart to switch the whole page to that level.

Accuracy uses the true class where one is set, otherwise each model's own answer on the clean image.

## 4. Probabilities and the image list

![Class probabilities and the image table](ai-lab/4-images.png)

On the left, how sure each model is about the top classes for the selected image. On the right, every image with
its true class and each model's answer; wrong answers and "unknown" are red. Click a row to inspect that image,
change the true class from the list, and download all levels as **CSV** or **JSON**.

Keys: `/` searches the list, ↑ and ↓ move between images, Delete removes one. The sidebar highlights the section you
are looking at.

## 5. On a phone

<img src="ai-lab/5-phone.png" alt="AI Lab on a 400 px wide screen" width="280">

On narrow screens everything stacks in reading order.
