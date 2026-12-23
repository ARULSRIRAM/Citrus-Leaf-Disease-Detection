# Citrus Leaf Disease Classification & Severity Assessment

The application uses the saved ConvNeXt-Tiny-based classifier and an independent OpenCV severity estimator. The classifier's weights, preprocessing, inference code, six class mappings, and displayed predictions are unchanged. Severity uses traditional image processing only; no neural segmentation model is loaded.

## Run the App

The app requires the classifier checkpoint at `runs/classification/best_model.pth`. In Windows PowerShell, create an environment and install dependencies:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the app from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints the local URL, normally `http://localhost:8501`. Upload a JPG, JPEG, or PNG and select **Analyze Leaf**. Images larger than 15 MB or 10,000 pixels on either side are rejected.

## Severity Estimation

`analysis_service.py` exposes `CitrusLeafAnalyzer.analyze_citrus_leaf(image)`. It first computes the classifier prediction, then passes the unchanged predicted class and RGB image to `opencv_severity.py`. That module estimates a leaf mask using adaptive HSV/Lab background contrast, morphology, connected components, and GrabCut. It identifies suspected brown/dark, chlorotic, or class-conditioned texture regions only within the leaf mask.

The returned report includes the classifier class, binary leaf and suspected-lesion masks, an overlay, pixel areas, percentage, grade, and reliability warnings. The percentage is suspected lesion pixels divided by detected leaf pixels. A Healthy Lemon Leaf prediction returns 0% and Healthy; for other classes, an empty leaf mask or no detected lesion candidates returns unavailable rather than an unsupported 0%.

Severity grades are configurable in `OpenCVSeverityConfig` and `SeverityThresholds`: Healthy = 0%; Mild = greater than 0% through 25%; Moderate = greater than 25% through 50%; Severe = greater than 50%.

These are preliminary color/texture estimates, not ground-truth disease measurements. Veins, shadows, natural pigmentation, lighting, leaf overlap, and background similarity can create false positives or missed lesions. Inspect the visual masks before relying on an estimate.

## Evaluate

Run the existing unit tests:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Evaluate against the available annotation masks on the validation split:

```powershell
.venv\Scripts\python.exe evaluate_opencv_severity.py --data Severity_Dataset --split val
```

After any parameter changes are fixed, evaluate the held-out test split:

```powershell
.venv\Scripts\python.exe evaluate_opencv_severity.py --data Severity_Dataset --split test
```

The evaluator reports leaf IoU, disease Dice/IoU, severity MAE where estimates are available, and healthy-leaf false positives overall and by reference class. The masks are manual project annotations and have not been independently validated, so scores measure agreement with those annotations, not field accuracy. The classifier prediction is used to choose class-conditioned candidate rules and is checked to remain independent of severity.

## Classification

The six labels are loaded from the saved classifier checkpoint: Anthracnose, Black Spot, Citrus Canker, Citrus Greening / Huanglongbing, Healthy Lemon Leaf, and Spider Mites. To run the existing command-line classifier:

```powershell
.venv\Scripts\python.exe predict_classification.py "path\to\leaf.jpg"
```

Classification training and severity estimation are independent. The existing classification training script is `train_classification.py`; the OpenCV severity pipeline does not train or load a segmentation network. Dataset images and severity reference masks remain under `Dataset_Split/` and `Severity_Dataset/` respectively.
