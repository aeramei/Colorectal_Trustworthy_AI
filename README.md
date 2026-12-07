# Developing and Evaluating a Trustworthy and Explainable Deep Learning Framework for Colorectal Cancer Histopathology Image Analysis

## Overview

This research project investigates the development and evaluation of a trustworthy and explainable deep learning framework for colorectal cancer histopathology image analysis.

The study focuses on nine colorectal tissue categories and examines not only classification performance but also model reliability, predictive uncertainty, explainability, calibration, and robustness under image perturbations.

A Streamlit-based prototype was also developed to demonstrate the integration of deterministic classification, Monte Carlo Dropout uncertainty estimation, Grad-CAM visualisation, and a provisional human-review recommendation mechanism.

**Research scope:** Tissue-category classification and model reliability evaluation. The prototype is intended for research and educational purposes, not clinical diagnosis or medical decision-making.

## Research Objectives

- Develop and evaluate CNN-based models for colorectal histopathology tissue classification.
- Investigate transfer learning using ResNet50.
- Evaluate predictive uncertainty using Monte Carlo Dropout.
- Examine model explainability using Grad-CAM.
- Assess calibration and robustness under controlled image perturbations.
- Investigate uncertainty-based selective prediction and human-review recommendations.
- Develop a working prototype integrating the evaluated methods.

## Datasets

Two publicly available datasets were used:

| Dataset | Purpose | Images |
|---|---|---:|
| NCT-CRC-HE-100K | Model development and validation | 100,000 |
| CRC-VAL-HE-7K | Independent final evaluation | 7,180 |

The classification task covers nine tissue categories:

`ADI`, `BACK`, `DEB`, `LYM`, `MUC`, `MUS`, `NORM`, `STR`, and `TUM`.

The independent CRC-VAL-HE-7K dataset was reserved for final evaluation rather than model training or model selection.

Dataset files are not included in this repository. Users should obtain the datasets from their respective official sources and comply with their access and usage conditions.

## Methodology

### 1. Model Development

- CNN baseline model.
- ResNet50 transfer learning with a frozen feature extractor and a trainable classification layer.

### 2. Uncertainty Estimation

Monte Carlo Dropout was used to estimate predictive uncertainty through repeated stochastic forward passes.

The evaluated uncertainty measures include:

- Predictive entropy
- Expected entropy
- Mutual information
- Mean prediction variance

### 3. Explainable AI

Grad-CAM was applied to visualise image regions contributing to model predictions.

The evaluation included activation characteristics, stability under brightness changes, and faithfulness comparisons against random-region baselines.

### 4. Reliability and Robustness

The framework was evaluated using:

- Expected Calibration Error (ECE)
- Brier score
- Negative Log-Likelihood (NLL)
- Risk-coverage analysis
- Error detection performance
- Brightness, contrast, colour, and blur perturbations

### 5. Prototype Development

A Streamlit application integrates:

- Deterministic ResNet50 predictions
- Class probability visualisation
- Monte Carlo Dropout uncertainty estimates
- Grad-CAM heatmaps
- Provisional human-review recommendations

## Key Experimental Results

### Independent Evaluation

The ResNet50 model achieved the following results on CRC-VAL-HE-7K:

| Metric | Result |
|---|---:|
| Accuracy | 90.08% |
| Macro F1-score | 87.88% |
| Weighted F1-score | 89.88% |

Performance varied across tissue categories. In particular, the STR category showed substantially lower classification performance, highlighting the importance of class-wise reliability analysis.

### Uncertainty and Selective Prediction

Using a validation-derived confidence threshold of 0.595599, the independent evaluation produced:

| Metric | Result |
|---|---:|
| Automatic prediction coverage | 87.59% |
| Selective accuracy | 94.15% |
| Human-review rate | 12.41% |

These results demonstrate the potential of uncertainty-based selective prediction while also revealing limitations in error detection, particularly for difficult tissue categories.

### Robustness

Controlled perturbation experiments revealed performance degradation under substantial image blur and certain brightness changes.

Monte Carlo Dropout uncertainty generally increased under stronger blur conditions, although increased uncertainty did not guarantee correct identification of every incorrect prediction.

### Explainability

Grad-CAM provided visual explanations of model predictions. However, faithfulness comparisons showed that its performance was not consistently superior to random-region baselines across all evaluated conditions.

These findings emphasise the importance of evaluating explanations quantitatively rather than relying solely on visual inspection.

## Technology Stack

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- OpenCV
- Pillow
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Project Structure

```text
colorectal-trustworthy-ai/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── components/
│   └── utils/
│       ├── model_utils.py
│       └── gradcam_utils.py
│
├── notebooks/
│   ├── dataset_check.ipynb
│   ├── preprocessing.ipynb
│   ├── cnn_baseline.ipynb
│   └── resnet50_transfer_learning.ipynb
│
├── reports/
│   ├── figures/
│   ├── gradcam/
│   ├── independent_evaluation/
│   ├── validation/
│   └── prototype_audit_tests/
│
├── src/
├── models/
├── .gitignore
└── README.md
```

## Running the Prototype

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/colorectal-trustworthy-ai.git
cd colorectal-trustworthy-ai
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Install the required Python packages used by the application, including PyTorch, Torchvision, Streamlit, NumPy, Pandas, Matplotlib, and Pillow.

### 4. Prepare Model Checkpoints

The trained model checkpoint files are not included in this repository.

Place the required checkpoints in:

```text
models/checkpoints/
```

The application expects:

```text
resnet50_epoch5.pth
resnet50_mc_dropout_epoch1.pth
```

### 5. Launch the Application

From the project root:

```powershell
python -m streamlit run app/main.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Limitations

- The models were evaluated on specific datasets and experimental subsets; results may not generalise to other laboratories, scanners, or patient populations.
- The main dataset split was patch-level rather than patient-independent.
- Performance varied considerably across tissue categories.
- Grad-CAM explanations were not consistently more faithful than random-region baselines.
- Robustness experiments used controlled image perturbations and do not represent every real-world imaging variation.
- The human-review recommendation rule is provisional and has not been clinically validated.
- The prototype is not intended for clinical use.

## Disclaimer

This project is an academic research prototype. It is not a medical device, does not provide clinical diagnoses, and must not be used as a substitute for professional medical assessment.

## Acknowledgements

The research uses the NCT-CRC-HE-100K and CRC-VAL-HE-7K colorectal histopathology image datasets. Credit and references should be given to the original dataset authors and publications.

## Author

Developed as an independent academic research project in Computer Science, focusing on trustworthy artificial intelligence, explainable deep learning, and colorectal histopathology image analysis.
