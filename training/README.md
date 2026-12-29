# Training

Scripts and annotations used to train the models of DarkPatternDetector. The app does not need this folder to run.

| File | Purpose |
| --- | --- |
| `train_classifier.py` | Trains the image + text classifier (`model.pth`) |
| `train_detector.py` | Trains the Faster R-CNN region detector (`detector.pth`) |
| `region_dataset.py` | Dataset of annotated regions used by the classifier |
| `annotations.json` | 226 images, 491 annotated regions, 15 categories |

## Images

The screenshots are **not included**: they show third-party websites and their redistribution rights are not ours to grant. The set started from a public dataset and was then extended and pruned by the author.

To train, put the images in `training/images/`, with the file names listed in `annotations.json`, or pass `--image_root`.

## Annotation format

A COCO-like JSON with one extra field, `ocr_text`, and one box per dark pattern.

```json
{
  "images": [{"id": 0, "file_name": "screenshot.jpg", "width": 640, "height": 640}],
  "annotations": [
    {"id": 0, "image_id": 0, "category_id": 4, "bbox": [10, 20, 300, 60],
     "ocr_text": "Only 2 left in stock!", "iscrowd": 0}
  ]
}
```

`bbox` is `[x, y, width, height]` in pixels. `category_id` follows `LABELS` in [`config/constants.py`](../config/constants.py):

| Id | Category | Id | Category |
| --- | --- | --- | --- |
| 0 | Intrusive pop-ups | 8 | Confirmshaming |
| 1 | Trick wording | 9 | Forced action |
| 2 | Visual interference | 10 | Forced continuity |
| 3 | Preselection | 11 | Hidden information |
| 4 | Fake urgency | 12 | Hidden costs |
| 5 | Deceptive offer | 13 | Disguised ads |
| 6 | Obstruction | 14 | Comparison prevention |
| 7 | Fake social proof | | |

## Usage

Install the project requirements (`pip install -r requirements.txt`) and run from the project root.

```powershell
# Classifier: saved to runs\multimodal_frcnn_efficientb0_full.pth
python training/train_classifier.py --sampler balance --amp

# Region detector: saved to detector.pth, where the app looks for it
python training/train_detector.py
```

To use a new classifier, copy it to `model.pth` in the project root. Run either script with `--help` for all options. A CUDA GPU is strongly recommended.

## Known limitations

- The dataset is small and there is no separate test set: the validation metrics also select the best model, so they are optimistic.
- The detector is class-agnostic and learns from a few hundred boxes. Check its precision and recall on your own captures before relying on it.
- `--swa` currently has no effect on the saved model.
