# Developing and Evaluating a Trustworthy and Explainable Deep Learning Framework for Colorectal Cancer Histopathology Image Analysis

## Overview

This project investigates the development and evaluation of a trustworthy and explainable deep learning framework for colorectal cancer histopathology image analysis.

Rather than focusing solely on classification accuracy, the research examines model reliability through predictive uncertainty estimation, explainability, calibration, robustness, and selective prediction.

The project also includes an interactive Streamlit prototype integrating deterministic classification, Monte Carlo Dropout uncertainty estimation, Grad-CAM visualisation, and provisional human-review recommendations.

**Research scope:** Colorectal tissue-category classification and model reliability evaluation. This is an academic research project, not a clinical diagnostic system.

## Live Demo

**[Launch the Colorectal Trustworthy AI Prototype](https://colorectal-trustworthy-ai.streamlit.app/)**

The interactive prototype is publicly deployed using Streamlit Community Cloud.

## Research Objectives

- Develop and evaluate deep learning models for colorectal histopathology tissue classification.
- Investigate ResNet50 transfer learning and compare it with a CNN baseline.
- Estimate predictive uncertainty using Monte Carlo Dropout.
- Examine model explanations using Grad-CAM.
- Evaluate calibration and robustness under controlled image perturbations.
- Investigate uncertainty-based selective prediction and human-review recommendations.
- Develop an interactive prototype demonstrating the integrated framework.

## Datasets

Two publicly available colorectal histopathology datasets were used.

| Dataset | Purpose | Images |
|---|---|---:|
| NCT-CRC-HE-100K | Model development and validation | 100,000 |
| CRC-VAL-HE-7K | Independent final evaluation | 7,180 |

The classification task covers nine tissue categories:

`ADI`, `BACK`, `DEB`, `LYM`, `MUC`, `MUS`, `NORM`, `STR`, and `TUM`.

The CRC-VAL-HE-7K dataset was reserved for independent final evaluation and was not used for model training or model selection.

Dataset files are not included in this repository. Users should obtain the datasets from their respective official sources and follow the applicable access and usage conditions.

## Methodology

### 1. Model Development

- CNN baseline model.
- ResNet50 transfer learning using a frozen feature extractor and a trainable classification layer.

### 2. Predictive Uncertainty Estimation

Monte Carlo Dropout was used to estimate predictive uncertainty through repeated stochastic forward passes.

Evaluated uncertainty measures include:

- Predictive entropy
- Expected entropy
- Mutual information
- Mean prediction variance

### 3. Explainable Artificial Intelligence

Grad-CAM was applied to visualise image regions contributing to model predictions.

The evaluation examined activation characteristics, explanation stability under brightness changes, and faithfulness comparisons against random-region baselines.

### 4. Model Reliability and Robustness

The framework was evaluated using:

- Expected Calibration Error (ECE)
- Brier score
- Negative Log-Likelihood (NLL)
- Risk-coverage analysis
- Error detection performance
- Brightness, contrast, colour, and blur perturbations

### 5. Selective Prediction

A validation-derived uncertainty threshold was investigated to identify predictions that may require human review.

The review mechanism is provisional and intended for research demonstration only.

## Key Experimental Results

### Independent Evaluation: ResNet50

The ResNet50 model achieved the following results on CRC-VAL-HE-7K:

| Metric | Result |
|---|---:|
| Accuracy | 90.08% |
| Macro F1-score | 87.88% |
| Weighted F1-score | 89.88% |

Performance varied across tissue categories. The STR category showed substantially lower classification performance, demonstrating the importance of class-wise reliability evaluation.

### Uncertainty-Based Selective Prediction

Using a validation-derived confidence threshold of 0.595599, the independent evaluation produced:

| Metric | Result |
|---|---:|
| Automatic prediction coverage | 87.59% |
| Selective accuracy | 94.15% |
| Human-review rate | 12.41% |

These results illustrate the potential of uncertainty-based selective prediction. However, error detection performance varied across tissue categories.

### Robustness Evaluation

Controlled image perturbation experiments revealed performance degradation under substantial blur and certain brightness changes.

Monte Carlo Dropout uncertainty generally increased under stronger blur conditions. However, increased uncertainty did not guarantee the detection of every incorrect prediction.

### Grad-CAM Evaluation

Grad-CAM provided visual explanations of model predictions. Quantitative faithfulness comparisons showed that Grad-CAM was not consistently superior to random-region baselines across all evaluated conditions.

This highlights the importance of evaluating explanation quality quantitatively rather than relying solely on visual inspection.

## Interactive Streamlit Prototype

The project includes an interactive Streamlit application integrating:

- Deterministic ResNet50 classification
- Class probability visualisation
- Monte Carlo Dropout uncertainty estimation
- Grad-CAM heatmap visualisation
- Provisional human-review recommendations
- Support for PNG, JPG, and TIFF image uploads

**Live application:** [https://colorectal-trustworthy-ai.streamlit.app/](https://colorectal-trustworthy-ai.streamlit.app/)

### Run the Application Locally

Clone the repository and install the dependencies in a Python virtual environment.

From the project root, run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Open the local address displayed in the terminal.

### Model Checkpoints

The trained model checkpoint files are hosted separately on Hugging Face:

**[Colorectal Trustworthy AI — Hugging Face Model Repository](https://huggingface.co/aeramei/colorectal-trustworthy-ai)**

The application retrieves the required checkpoints automatically through the Hugging Face Hub when they are not available locally.

## Research Notebooks

The Jupyter notebooks document the dataset inspection, preprocessing, baseline experiments, and model development.

| Notebook | Description |
|---|---|
| `dataset_check.ipynb` | Dataset inspection and verification |
| `preprocessing.ipynb` | Image preprocessing |
| `cnn_baseline.ipynb` | CNN baseline experiments |
| `resnet50_transfer_learning.ipynb` | ResNet50 transfer learning experiments |

**Viewing the ResNet50 Transfer Learning Notebook**

The ResNet50 transfer learning notebook is approximately 13 MB and includes saved execution outputs. GitHub's built-in notebook preview may take a long time to load.

For a rendered version with code and saved outputs, use:

[View ResNet50 Transfer Learning Notebook with Jupyter nbviewer](https://nbviewer.org/github/aeramei/Colorectal_Trustworthy_AI/blob/master/notebooks/resnet50_transfer_learning.ipynb)

The original notebook is also available in the repository:

[Open notebook on GitHub](https://github.com/aeramei/Colorectal_Trustworthy_AI/blob/master/notebooks/resnet50_transfer_learning.ipynb)

## Repository Structure

```text
Colorectal_Trustworthy_AI/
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
├── .gitignore
├── requirements.txt
└── README.md
```

## Technology Stack

- **Programming language:** Python
- **Deep learning:** PyTorch, Torchvision
- **Data processing:** NumPy, Pandas
- **Machine learning evaluation:** Scikit-learn
- **Image processing:** OpenCV, Pillow
- **Visualisation:** Matplotlib
- **Interactive application:** Streamlit
- **Model hosting:** Hugging Face Hub
- **Research environment:** Jupyter Notebook
- **Deployment:** Streamlit Community Cloud
- **Version control:** Git and GitHub

## Limitations

- The main dataset split was patch-level rather than patient-independent.
- Model performance varied considerably across tissue categories.
- Results may not generalise to other laboratories, scanners, or patient populations.
- Robustness experiments used controlled image perturbations and do not represent every real-world imaging variation.
- Grad-CAM explanations were not consistently more faithful than random-region baselines.
- The human-review recommendation rule is provisional and has not been clinically validated.
- The prototype is not intended for clinical use.

## Disclaimer

This project is an academic research prototype for educational and research purposes. It is not a medical device, does not provide clinical diagnoses, and must not be used as a substitute for professional medical assessment.

## Acknowledgements

This research uses the NCT-CRC-HE-100K and CRC-VAL-HE-7K colorectal histopathology image datasets. Appropriate credit should be given to the original dataset authors and publications.

## Author

Developed as an independent academic research project in Computer Science, focusing on trustworthy artificial intelligence, explainable deep learning, and colorectal histopathology image analysis.
