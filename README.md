# Intelligent Citrus Leaf Disease Classification and Severity Assessment

*Project:* Intelligent Citrus Leaf Disease Classification and Severity Assessment Using ConvNeXt with an Agentic Crop Advisory System

This final-year research project provides a web application for classifying citrus leaf images and estimating the visible affected area. Classification uses a custom ConvNeXt-Tiny-based model. Severity is currently estimated with classical OpenCV image processing; it is a preliminary visual estimate, not a trained segmentation model or a field-validated disease measurement.

The Agentic Crop Advisory System is a *planned future enhancement*. It is not implemented in the current source.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Supported Disease Classes](#supported-disease-classes)
- [Technologies and Libraries](#technologies-and-libraries)
- [System Architecture](#system-architecture)
- [Proposed Methodology](#proposed-methodology)
- [Disease Severity Classification](#disease-severity-classification)
- [Project Folder Structure](#project-folder-structure)
- [Installation and Environment Setup](#installation-and-environment-setup)
- [Dataset Setup and Configuration](#dataset-setup-and-configuration)
- [Running the Application](#running-the-application)
- [Model Training and Prediction](#model-training-and-prediction)
- [Severity Mask Workflow and Evaluation](#severity-mask-workflow-and-evaluation)
- [Results and Evaluation Metrics](#results-and-evaluation-metrics)
- [Screenshots](#screenshots)
- [Future Enhancements](#future-enhancements)
- [Contributors](#contributors)
- [License](#license)

## Project Overview

Citrus leaf diseases can affect crop health and yield. This project explores an image-based workflow to:

1. predict a disease class from a citrus leaf image;
2. provide the classifier's confidence and top class scores; and
3. estimate the fraction of a detected leaf that appears affected, with visual masks and reliability warnings.

The classifier is a six-class ConvNeXt-Tiny-derived implementation. Severity is calculated separately by a conventional computer-vision pipeline. The app presents both results together, but severity output is explicitly preliminary and should be checked by a person.

An agentic system for generating crop-specific recommendations is part of the project title and future direction only. The present application does not produce treatment or crop-management advice.

## Problem Statement

Visual diagnosis of citrus leaf conditions can be time-consuming and depends on an observer's experience. A tool that classifies leaf images and indicates potentially affected regions could support preliminary screening. However, image appearance varies with lighting, background, camera quality, and natural leaf variation. Consequently, an automated estimate must communicate uncertainty and must not be presented as a verified diagnosis.

## Project Objectives

- Develop a six-class citrus leaf image classifier using a ConvNeXt-Tiny-based architecture.
- Incorporate and investigate feature-enhancement modules in the classifier.
- Provide a simple image-upload interface for inference.
- Estimate leaf and suspected lesion regions using OpenCV, then report a pixel-area percentage and severity grade.
- Provide scripts for preparing and annotating severity masks and comparing OpenCV estimates with those masks.
- Keep future advisory capabilities distinct from functionality currently implemented.

## Key Features

- Streamlit interface for JPG, JPEG, and PNG uploads.
- ConvNeXt-based disease prediction, confidence score, and up to three class scores.
- OpenCV leaf-region and suspected-disease candidate masks, plus an overlay for visual review.
- Reliability warnings for uncertain predictions, missing leaf/lesion estimates, and regions touching the image edge.
- Classification training with optional ImageNet initialization, class weighting, mixed precision on CUDA, early stopping, and saved test metrics.
- Utilities for creating severity image splits, generating preliminary masks, manually editing masks, and evaluating against annotated masks.

The app limits uploads to 15 MB, requires image dimensions of at least 32 by 32 pixels, and rejects images with a side longer than 10,000 pixels.

## Supported Disease Classes

Class names are discovered from the classifier checkpoint. The training and severity-dataset scripts use these class-folder names:

| Display name | Folder name used by the dataset scripts |
| --- | --- |
| Anthracnose | `Anthracnose` |
| Black Spot | `Black_Spot` |
| Citrus Canker | `Citrus_Canker` |
| Citrus Greening (Huanglongbing) | `Citrus_Greening_Huanglongbing` |
| Healthy Lemon Leaf | `Healthy Lemon Leaf` |
| Spider Mites | `Spider mites` |

Keep folder names consistent across the `train`, `val`, and `test` splits. Inference uses the class list saved in the checkpoint, rather than a separate hard-coded class ordering.

## Technologies and Libraries

| Technology / library | Use in this project |
| --- | --- |
| Python | Application, model, training, processing, and evaluation scripts |
| PyTorch and TorchVision | Model definition, training, inference, image transforms, and optional ConvNeXt-Tiny ImageNet initialization |
| Streamlit | Web application |
| OpenCV (`opencv-python`) | Leaf/lesion candidate processing, mask utilities, and annotation GUI |
| NumPy | Image and mask calculations |
| Pillow | Image decoding and application/classifier input |
| scikit-learn | Classification metrics and reports |
| pandas, tqdm | Declared in `requirements.txt`; not required by the documented core workflow |

`requirements.txt` does not pin package versions. PyTorch and TorchVision may download pretrained ImageNet weights the first time training is run with the default pretrained setting; an internet connection may be needed unless the weights are already cached.

## System Architecture

```text
                         ┌─────────────────────────┐
 User uploads leaf ────> │ Streamlit interface     │
                         │ app.py                   │
                         └────────────┬────────────┘
                                      │ validated RGB image
                         ┌────────────▼────────────┐
                         │ CitrusLeafAnalyzer      │
                         │ analysis_service.py     │
                         └────────────┬────────────┘
                                      │
                         ┌────────────▼────────────┐
                         │ ConvNeXt classifier     │
                         │ model.py + checkpoint   │
                         └────────────┬────────────┘
                                      │ predicted class and scores
                         ┌────────────▼────────────┐
                         │ OpenCV severity         │
                         │ opencv_severity.py      │
                         │ RGB image + class       │
                         └────────────┬────────────┘
                                      ▼
                          Class, confidence, area estimate,
                          grade, visual masks, and warnings
```

Training and mask preparation/evaluation are separate command-line workflows. The current severity path does **not** use a neural segmentation network.

## Proposed Methodology

### ConvNeXt-based disease classification

`model.py` defines `ImprovedConvNeXt` with ConvNeXt-Tiny stage dimensions and depths, a six-class linear head by default, and 192 × 192 classifier inputs in the training/inference workflows. With pretrained initialization enabled, compatible weights are copied from TorchVision's ConvNeXt-Tiny ImageNet model. The custom classifier head and added modules are not ImageNet-pretrained.

### Feature enhancement modules

The following modules are present in the model implementation:

- **Parallel attention:** combines channel and spatial attention inside the ConvNeXt blocks.
- **Multi-scale feature fusion:** adds depthwise 3 × 3 and dilated 3 × 3 branches at each stage, followed by projection and a residual connection.
- **Stage-4 feature enhancement:** applies a residual depthwise/pointwise convolutional module to the final feature stage.

These are implemented architectural components; this README does not claim that they improve performance without comparative experimental results.

### Severity assessment: OpenCV (implemented)

`opencv_severity.py` estimates a leaf mask using color/background contrast, GrabCut, morphology, and connected-component filtering. It identifies suspected lesion candidates using color and local texture cues, with some rules conditioned on the predicted class. The reported percentage is the suspected-disease pixel count divided by the detected leaf pixel count.

This is a heuristic estimate. Veins, shadows, normal pigmentation, lighting, overlapping leaves, or background similarity can lead to false detections or missed regions. For non-healthy classes, if the leaf or lesion candidates cannot be identified, severity is reported as unavailable rather than assumed to be zero. A prediction of `Healthy Lemon Leaf` triggers the current explicit 0% rule; verify that class prediction.

### DeepLabV3+ segmentation (not implemented)

No DeepLabV3+ architecture, segmentation-model training loop, or learned segmentation inference path was found in the project source. Mask preparation tools create preliminary OpenCV masks or support manual mask annotation; they do not train DeepLabV3+.

## Disease Severity Classification

Severity thresholds in the current utilities and OpenCV configuration are:

| Grade | Affected leaf area |
| --- | ---: |
| Healthy | 0% |
| Mild | Greater than 0% and up to 25% |
| Moderate | Greater than 25% and up to 50% |
| Severe | Greater than 50% |
| Unknown / unavailable | Leaf area or lesion estimate is unavailable |

For whole-number percentages, Mild corresponds to 1–25% and Moderate to 26–50%. An unavailable estimate is not equivalent to 0%.

## Project Folder Structure

The following describes source files and expected data locations. Dataset assets, checkpoints, virtual environments, and generated output directories are intentionally excluded from this repository structure.

```text
Citrus_project/
├── app.py
├── model.py
├── train_classification.py
├── predict_classification.py
├── analysis_service.py
├── opencv_severity.py
├── severity_utils.py
├── create_severity_dataset.py
├── generate_preliminary_masks.py
├── annotate_masks.py
├── evaluate_opencv_severity.py
├── check.py
├── sample.py
├── requirements.txt
├── tests/
│   └── test_severity_utils.py
├── Dataset_Split/                 # Obtain separately; classifier image folders
└── Severity_Dataset/              # Generated/annotated separately
    ├── images/
    ├── masks/
    └── severity_dataset_metadata.csv
```

`check.py` exports mask pixel counts and a disease-to-leaf-label ratio to `Severity_Dataset/severity_area.csv`. Its denominator is pixels labeled `1` only; for the severity definition used elsewhere (disease pixels as part of total leaf area), use `severity_utils.py` or the evaluator instead. `sample.py` is empty and currently has no runnable functionality.

## Installation and Environment Setup

The commands below use Python 3.11 on Windows PowerShell. The repository does not declare a pinned Python version. Run commands from the project root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If Python 3.11 is not installed, replace `-3.11` with the version selector for a locally installed Python version compatible with the installed PyTorch and TorchVision packages. Dataset images and trained checkpoints are not installed by `pip`; obtain or generate them separately as described below.

## Dataset Setup and Configuration

### Classification images

`train_classification.py` uses TorchVision `ImageFolder` and expects this structure:

```text
Dataset_Split/
├── train/
│   ├── Anthracnose/
│   ├── Black_Spot/
│   ├── Citrus_Canker/
│   ├── Citrus_Greening_Huanglongbing/
│   ├── Healthy Lemon Leaf/
│   └── Spider mites/
├── val/
│   └── <same six class folders>/
└── test/
    └── <same six class folders>/
```

The dataset must be acquired separately. The training script's default is `data/classification`; the example command below overrides it with `Dataset_Split`, which is the path used by this project's severity-dataset creation script. To use another location, pass it with `--data`.

### Severity images and masks

From the project root, `create_severity_dataset.py` reads the six configured class folders under `Dataset_Split/{train,val,test}` and writes a separate `Severity_Dataset` with `images/{train,val,test}`, `masks/{train,val,test}`, and a metadata CSV. The script selects 100 images per class using seed 42, splits the selection 70/15/15, and requires at least 100 source images for every configured class. It does not modify `Dataset_Split`.

Masks use grayscale labels `0 = background`, `1 = leaf`, and `2 = diseased region`. Generated preliminary masks are candidates and should be inspected/corrected before being treated as reference annotations. The evaluation script requires image/mask pairs and the generated metadata CSV. These assets are not included here.

## Running the Application

The app expects a trained classifier checkpoint at `runs/classification/best_model.pth`. Start it from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`), upload an image, and choose **Analyze Leaf**. The application uses CUDA when available and otherwise runs on CPU. If the expected checkpoint does not exist, train a classifier or place an appropriately structured checkpoint at the configured path.

## Model Training and Prediction

### Train the classifier

```powershell
.\.venv\Scripts\python.exe train_classification.py --data Dataset_Split
```

Training options include `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--patience`, `--num-workers`, `--out`, `--no-pretrained`, and `--no-class-weights`. The defaults are 40 epochs, batch size 4, learning rate `1e-4`, patience 10, and output directory `runs/classification`. The script selects the best checkpoint by validation accuracy and evaluates that checkpoint on the test split.

The default pretrained mode loads compatible ImageNet ConvNeXt-Tiny weights. Use `--no-pretrained` to disable that initialization.

### Predict one image from the command line

```powershell
.\.venv\Scripts\python.exe predict_classification.py "path\to\leaf.jpg"
```

Optional arguments:

```powershell
.\.venv\Scripts\python.exe predict_classification.py "path\to\leaf.jpg" `
  --checkpoint "runs\classification\best_model.pth" `
  --top-k 3 `
  --label "Anthracnose"
```

`--label` is optional and prints whether the top prediction matches the supplied label; it does not alter the prediction.

## Severity Mask Workflow and Evaluation

Run these scripts from the project root after supplying the classification dataset:

```powershell
# Create severity images and metadata from Dataset_Split
.\.venv\Scripts\python.exe create_severity_dataset.py

# Generate preliminary OpenCV masks and visual previews
.\.venv\Scripts\python.exe generate_preliminary_masks.py

# Optional: review/edit masks interactively in the OpenCV GUI
.\.venv\Scripts\python.exe annotate_masks.py

# Optional: export mask pixel counts
.\.venv\Scripts\python.exe check.py
```

The annotator works through `train`, `val`, and `test` image folders and waits for Enter before each split. Use the displayed controls to label leaf/disease pixels, save, and navigate. Review generated previews and masks rather than treating preliminary masks as ground truth.

To compare the OpenCV estimator with annotated masks, ensure the classifier checkpoint, matching image/mask files, and `severity_dataset_metadata.csv` are available:

```powershell
.\.venv\Scripts\python.exe evaluate_opencv_severity.py `
  --data "Severity_Dataset" `
  --split val
```

The evaluator accepts `val` or `test` and supports `--classifier-checkpoint`. Use the test split as a held-out evaluation only after model/method choices are fixed. The current masks are project annotations, not independently validated field ground truth.

Run the existing unit tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Results and Evaluation Metrics

No verified experimental scores are reported in the tracked project documentation, so this README does not claim an accuracy or severity-performance value. Run training/evaluation on the intended datasets to produce project-specific results.

| Workflow | Metrics or artifacts produced by the implementation |
| --- | --- |
| Classifier training | Training/validation loss and accuracy by epoch; best validation accuracy and epoch; test accuracy; weighted and macro precision, recall, and F1; classification report; confusion matrix |
| Training output | `best_model.pth`, `history.json`, and `test_results.json` under the selected `--out` directory |
| OpenCV severity evaluation | Leaf IoU, disease IoU and Dice, severity mean absolute error in percentage points where estimates are available, and healthy-class false positives; also reports results by reference class |
| Mask utility | Per-mask background, leaf-label, and disease pixel counts in `severity_area.csv` |

Evaluation values depend on the dataset, checkpoint, annotations, and run configuration. The OpenCV severity evaluator reports agreement with the supplied masks; it does not establish clinical, agronomic, or field accuracy.

## Screenshots

- **Application home/upload view:** `[Insert an authentic application screenshot here.]`
- **Analysis results and visual masks:** `[Insert an authentic results screenshot here.]`

No screenshots are included in this repository.

## Future Enhancements

- Implement and evaluate the **Agentic Crop Advisory System**; it is not part of the current application.
- Investigate a learned segmentation model such as DeepLabV3+ if appropriate labeled data and a training/evaluation workflow are developed; it is not currently implemented.
- Validate the severity approach on carefully reviewed annotations and field images, and report reproducible comparative metrics.
- Improve uncertainty handling and test robustness to lighting, backgrounds, leaf overlap, and camera variation.
- Package dataset provenance, model versions, and experiment configurations for reproducible research.

## Contributors

Contributor names and roles were not available in the project files reviewed. Add the verified project members and their contributions here before publication.

| Contributor | Role / contribution |
| --- | --- |
| `[Add contributor name]` | `[Add verified contribution]` |

## License

No `LICENSE` file or license declaration is present in the repository. The project currently has no stated reuse license. Add a license only after the project owners have selected and approved one.
