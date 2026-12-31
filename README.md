# Cyber-Forensic AI Studio

A full-stack research prototype for explainable deepfake image analysis. It pairs a FastAPI/PyTorch inference service with a React/Vite interface featuring a cursor-reactive CSS 3D neural mesh, image upload, ensemble results, and a Grad-CAM comparison slider.

> **Important: `demo_untrained` is not a detection result.** Until both FaceForensics++-trained checkpoints are available, the app uses randomly initialized classifier heads. Predictions are illustrative only; do not use them as evidence, benchmark results, or a real-world authenticity judgment. The images below are existing project visualizations and a synthetic smoke-test sample; their quality and provenance have not been independently validated.

## What the app does

1. MTCNN detects a face, aligns its eyes, and extracts a face crop with a 1.3× margin.
2. EfficientNet-B4 analyzes a 224×224 input; Xception analyzes a separate 299×299 input.
3. The models' fake probabilities are fused with equal 0.5/0.5 weights.
4. Xception Grad-CAM returns a heatmap overlay to help visualize image regions that influenced that model.

The API supports JPG, PNG, and WEBP uploads up to 10 MB. Uploads are processed in memory and are not saved by the server.

## Prerequisites

- Python 3.11 (64-bit recommended).
- Node.js 20 LTS or newer, which includes npm.
- Git, if cloning the published repository.
- Internet access for the first dependency install, pretrained backbone/MTCNN downloads, and optional dataset download.
- FaceForensics++ access approval and sufficient disk space for full training. The dataset itself is not included.

CPU mode is supported with a small batch size. A CUDA-enabled PyTorch build and compatible NVIDIA drivers are needed to use an NVIDIA GPU. TensorFlow and dlib are legacy notebook dependencies; they are not required by the maintained app or PyTorch training pipeline.

## Get the project

Clone this repository and open its directory:

```powershell
git clone https://github.com/106137/deepfake-detector-efficientnet-xception.git
cd deepfake-detector-efficientnet-xception
```

On Linux/macOS, the same clone command works in a terminal; `cd` into the repository directory afterward.

## Install dependencies

### Windows PowerShell

Run from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `py` is not recognized, install Python 3.11 and enable the Python launcher, or create the venv with your `python` command.

### Linux / macOS

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## Start the web app

Open **two terminals** in the project root and leave both server processes running.

### Terminal 1 — FastAPI backend

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Linux/macOS:

```bash
.venv/bin/python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete.` The inference models take a moment to initialize. Check service status at <http://127.0.0.1:8000/api/health>; interactive endpoint documentation is at <http://127.0.0.1:8000/docs>.

### Terminal 2 — React/Vite frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://127.0.0.1:5173>. Drop or select a clear face image, then choose **Analyze image**. CORS is restricted to the local Vite origins `localhost:5173` and `127.0.0.1:5173`.

## Smoke test (no dataset needed)

The smoke test creates tiny synthetic images, runs both model shapes and both training stages, then writes plots and sample metrics. It does **not** train a useful detector and does **not** produce benchmark results.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe train_pipeline.py --smoke-test --results-dir results
```

Linux/macOS:

```bash
.venv/bin/python train_pipeline.py --smoke-test --results-dir results
```

For an API smoke check with the included face-extraction example (when present): start the backend, then run:

```bash
curl -F "file=@results/face_extraction_sample.png" http://127.0.0.1:8000/api/analyze
```

If that image is not available in your checkout, try another clear face photo you are allowed to use. The API returns HTTP 422 when it cannot detect a face.

## Train on FaceForensics++

Request access to [FaceForensics++](https://github.com/ondyari/FaceForensics) from its maintainers and download the authorized dataset. The Kaggle C23 layout is read directly from `FF_Dataset/FaceForensics++_C23/` with an `original/` directory and the manipulation directories (`Deepfakes/`, `Face2Face/`, `FaceShifter/`, `FaceSwap/`, `NeuralTextures/`, and `DeepFakeDetection/`). Source videos are never moved or copied. Do not commit the dataset or downloaded model files.

With the dataset organized as above, extract frames and train both backbones:

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe train_pipeline.py --dataset-root "FF_Dataset\FaceForensics++_C23" --data-dir results\extracted_faces --results-dir results --extract-videos --videos-per-class 48 --frames-per-video 3 --stage1-epochs 2 --stage2-epochs 1 --training-source faceforensics_dataset
```

Linux/macOS:

```bash
.venv/bin/python train_pipeline.py --dataset-root "FF_Dataset/FaceForensics++_C23" --data-dir results/extracted_faces --results-dir results --extract-videos --videos-per-class 48 --frames-per-video 3 --stage1-epochs 2 --stage2-epochs 1 --training-source faceforensics_dataset
```

The sample command extracts 48 real and 48 fake videos, balanced as eight videos from each of the six fake-manipulation folders, with three frames per clip. MTCNN uses eye landmarks with a 1.3× crop margin; face crops are stored separately under `results/extracted_faces/`. The first run may download MTCNN and ImageNet weights. This small, short-epoch run is for development and is not a representative benchmark. You can adjust the two training stages with `--stage1-epochs` and `--stage2-epochs`.

Training saves:

- `results/checkpoints/efficientnet_b4.pth`
- `results/checkpoints/xception.pth`
- Confusion matrix, training curves, Grad-CAM sample, and metrics under `results/`

The training source flag is a provenance declaration. Use `--training-source faceforensics_dataset` **only** when the model was actually trained on FaceForensics++ data. The API loads the two expected checkpoint paths and marks fine-tuned mode only for checkpoints carrying that provenance metadata. Otherwise it stays in `demo_untrained` mode. Checkpoints are ignored by Git.

## Troubleshooting FAQ

**The UI says “API OFFLINE.”** Start the backend in Terminal 1 and check <http://127.0.0.1:8000/api/health>. Keep both servers running.

**Health reports `demo_untrained`.** This is expected before both FaceForensics++ checkpoints have been trained and saved in `results/checkpoints/`. Demo output is unvalidated and must not be used as evidence.

**`No face detected` / HTTP 422.** Use a clear, front-facing face image with the face large enough in frame; the API currently analyzes a single image containing a detectable face.

**CUDA is unavailable.** The app falls back to CPU. Confirm NVIDIA drivers and install a PyTorch wheel appropriate for the local CUDA environment if GPU acceleration is needed.

**Windows reports a blocked native DLL.** Some managed Windows installations apply Application Control policies to native Python extensions. Ask your administrator to approve the trusted Python/PyTorch binaries; do not disable organization security controls.

**`npm` is not recognized.** Install Node.js 20 LTS or newer, reopen PowerShell, and verify that both `node --version` and `npm --version` work.

**Port 8000 or 5173 is occupied.** Stop the other process using the port, or configure a different port and update the frontend API URL/CORS origins accordingly.

**Training runs out of memory.** Run on CPU, use fewer videos, or lower `--batch-size` (CPU mode defaults to 2). The full backbones need substantially more resources than the smoke test.

## Screenshots and example visualizations

The synthetic smoke-test artifacts are explicitly **non-benchmark samples**. Other images below are previously included project visualizations; they are archived for reference and do not establish independently verified results. Historical metric values are intentionally not claimed here.

### Current synthetic smoke-test outputs — not benchmarks

![Synthetic smoke-test confusion matrix — not a benchmark](results/confusion_matrix.png)

![Synthetic smoke-test Grad-CAM example — not a benchmark](results/gradcam_sample.png)

![Synthetic smoke-test training curves — not a benchmark](results/training_curves.png)

### Archived project visualizations — provenance not independently verified

![Background masking visualization](results/background_masking_sample.png)

![EfficientNet confusion-matrix visualization](results/efficientnet_confusion_matrix.png)

![Ensemble confusion-matrix visualization](results/ensemble_confusion_matrix.png)

![Ensemble sensitivity visualization](results/ensemble_sensitivity.png)

![Face extraction visualization](results/face_extraction_sample.png)

![Celeb-DF Grad-CAM visualization](results/gradcam_celebdf_failed.png)

![Grad-CAM failed-case visualization](results/gradcam_failed_cases.png)

![Grad-CAM heatmap visualization](results/gradcam_heatmaps.png)

![Model comparison visualization](results/model_comparison.png)

![Random forest confusion-matrix visualization](results/rf_confusion_matrix.png)

![SVM confusion-matrix visualization](results/svm_confusion_matrix.png)

![Xception confusion-matrix visualization](results/xception_confusion_matrix.png)

![Archived Xception training curves](results/xception_training_curves.png)

## Team credits

**MBU · Batch 13 · CSE-DS**

## License and data

This repository is a research/educational project. Confirm the licenses and terms for model weights, pretrained detector weights, datasets, and any face images before using or redistributing them. FaceForensics++ and other large or restricted datasets are not included in this repository.
