# DarkPatternDetector

A Windows desktop application that detects **dark patterns** (manipulative interface design) on whatever is on your screen, draws them on a transparent overlay and exports a PDF report with the evidence.

Because it works on screen captures, it does not depend on the browser or on the page's HTML.

Final Degree Project (TFG), Universitat Politècnica de València, 2025.

## Features

- **Two modes**
  - **Vigilance:** continuous monitoring of the primary screen.
  - **Audit:** on-demand screenshots, processed in a background queue.
- **Overlay** with a box per detection and a tooltip showing category, confidence and description.
- **PDF report** with a category glossary, statistics, an index, annotated captures and the OCR text of each detection.
- **Local processing:** screenshots are analysed on your machine.

## Detected categories

Intrusive pop-ups · Trick wording · Visual interference · Preselection · Fake urgency · Deceptive offer · Obstruction · Fake social proof · Confirmshaming · Forced action · Forced continuity · Hidden information · Hidden costs · Disguised ads · Comparison prevention

## How it works

1. **Capture** the primary screen.
2. **OCR** the full frame with Tesseract (English and Spanish), then group words into lines and text blocks. Each valid block is a candidate region. If a trained region detector is present (`detector.pth`), a Faster R-CNN adds regions the OCR did not propose, such as elements without text.
3. **Visual refinement:** edge snapping and MSER look for the visual container around each block.
4. **Classification:** each region is classified from two crops (text box and container). An EfficientNet-B0 image encoder is combined with a multilingual BERT text encoder, and both predictions are weighted by how reliable the container is.
5. **Filtering:** confidence threshold and non-maximum suppression. Vigilance mode also applies temporal stability across frames.

Without `detector.pth`, text drives the detection, so elements without readable text are not detected.

## Requirements

- Windows 10 or 11
- Python 3.11
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) with the `eng` and `spa` language data
- The trained classifier weights (`model.pth`), **not included in the source tree**
- An internet connection on first run, to download the pretrained backbones (`bert-base-multilingual-cased` and EfficientNet-B0; training the detector also downloads Faster R-CNN)

A CUDA GPU is used when available; otherwise the app runs on CPU.

## Installation

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then:

1. **Tesseract:** install it and copy the installation folder into the project root as `tesseract\`, so that these exist:

   ```text
   tesseract\tesseract.exe
   tesseract\tessdata\eng.traineddata
   tesseract\tessdata\spa.traineddata
   ```

2. **Classifier:** download `model.pth` from the [Releases](../../releases) page and place it in the project root, or set the `DP_MODEL` environment variable to its path. Without it, Audit mode does not start and Vigilance mode runs with an untrained classifier, so its results are meaningless.
3. **Region detector (optional):** place `detector.pth` in the project root, or set `DP_DETECTOR`. You can train it yourself (see [training/](training/README.md)). It adds a noticeable delay on CPU.

## Usage

Run from the project root:

```powershell
python main.py
```

A floating menu appears at the top of the screen.

| Control | Action |
| --- | --- |
| Mode button (eye / scales) | Switch between Vigilance and Audit |
| Play / Pause | Start or pause monitoring (Vigilance) |
| Camera | Take a screenshot (Audit) |
| Broom | Clear the boxes on screen (Vigilance) |
| PDF | Save the report. In Audit, a badge shows the pending captures |
| Arrow | Hide the menu (click the tab to show it again) |
| Cross | Close the application (also available from the tray icon) |

Notes:

- The mode is locked once detection starts or a screenshot is taken. Restart the app to change it.
- A session is limited to 100 detection events or screenshots (`MAX_DETECTIONS`).
- Reports contain your screenshots and the recognised text. Check them for personal data before sharing.

## Configuration

The main settings are in `config/constants.py`.

| Constant | Purpose |
| --- | --- |
| `BASE_SCORE_THR` | Minimum confidence to keep a detection |
| `NMS_IOU` | Overlap threshold for removing duplicate boxes |
| `OCR_MIN_WORD_CONF` | Minimum OCR confidence per word |
| `TESSERACT_LANGS` | OCR languages |
| `DETECTOR_SCORE_THR` | Minimum score of a Faster R-CNN region |
| `STABILITY_MIN_HITS` | Frames a detection must persist in Vigilance mode (very confident ones pass at once) |
| `MAX_DETECTIONS` | Session limit |

## Performance logs

Logging is enabled by default (`PERF_LOG`). Stage timings, region counts, CPU, RAM and GPU memory are written to `build/perf_logs/*.jsonl`.

```powershell
python -m tools.perf_summary
```

## Building an executable

`DarkPatternDetector.spec` is the PyInstaller spec file:

```powershell
pip install pyinstaller
pyinstaller DarkPatternDetector.spec
```

The result is in `dist\DarkPatternDetector\`; distribute the whole folder. `model.pth`, `detector.pth` and `tesseract\` are bundled if they are in the project root when you build. The pretrained backbones are still downloaded on first run.

## Project structure

```text
├─ main.py                  # Entry point
├─ model.py                 # Multimodal classifier and region detector
├─ DarkPatternDetector.spec # PyInstaller spec
├─ training/                # Training scripts and annotations
├─ config/
│  ├─ constants.py          # Settings, labels and UI constants
│  └─ ocr_setup.py          # Tesseract configuration
├─ gui/
│  ├─ overlay_view.py       # Overlay, menu and modes
│  └─ components.py         # Boxes, tooltip, menu and toggle
├─ inference/
│  ├─ vigilance_thread.py   # Vigilance pipeline
│  └─ audit_worker.py       # Audit queue
├─ report/
│  ├─ report_thread.py      # Background PDF generation
│  └─ pdf_report.py         # PDF layout
├─ utils/                   # Resource paths and performance logging
├─ tools/perf_summary.py    # Log summary
└─ assets/                  # Application icons
```

## Limitations

This is an academic prototype. Detections are automatic predictions: it can miss dark patterns and flag legitimate elements. A detection is not evidence that a company is acting unlawfully. Only the primary monitor is analysed.

## Training

The training scripts and the box annotations are in [training/](training/README.md). The screenshots are not included. The data is based on a [CC BY 4.0 dataset](training/README.md#data-source-and-licence).

## Licence

The source code is released under the [MIT License](LICENSE).

Dependencies and pretrained models keep their own licences. In particular, [PyQt6](https://riverbankcomputing.com/commercial/license-faq) is distributed under the GPL v3 or a commercial licence: if you redistribute this application, especially as a packaged executable, you must comply with its terms.

## Author

Mario Rincón Sanz
