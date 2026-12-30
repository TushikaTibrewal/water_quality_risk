# Water Quality Analysis & Potability Classification

A Python-based machine learning project that analyzes water quality parameters, classifies water samples as potable or non-potable using a Random Forest classifier, and generates a comprehensive 20-panel graphical dashboard for exploratory data analysis and model evaluation.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-2A9D8F)
![Scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Visualization-Matplotlib-11557C)

## Project Overview

Access to safe drinking water is essential for public health. Water quality depends on multiple chemical and physical characteristics, making it a useful application of binary classification and exploratory data analysis.

This project uses a labelled water quality dataset to identify patterns in water characteristics, train a predictive model, evaluate its classification performance, and present the findings in a single visual dashboard.

## Features

- Automated data cleaning and validation of the binary target variable.
- Median imputation for missing numerical values.
- Stratified 80:20 training and testing split.
- Random Forest classification with balanced class weights.
- Evaluation using accuracy, precision, recall, F1-score, ROC-AUC and average precision.
- Permutation feature importance to investigate model behaviour.
- Principal Component Analysis (PCA) for two-dimensional visual exploration.
- A unified 20-panel dashboard exported as a high-resolution PNG and a single-page PDF.

## Dataset

The script expects a CSV file named `water_potability.csv` in the same directory as the Python script. The dashboard is designed for the standard nine-feature water potability dataset.

| Feature | Description |
| --- | --- |
| `ph` | Acidity or alkalinity of water |
| `Hardness` | Dissolved calcium and magnesium content |
| `Solids` | Total dissolved solids |
| `Chloramines` | Chloramine concentration |
| `Sulfate` | Sulfate concentration |
| `Conductivity` | Electrical conductivity |
| `Organic_carbon` | Organic carbon content |
| `Trihalomethanes` | Concentration of trihalomethanes |
| `Turbidity` | Cloudiness of water |
| `Potability` | Binary target label |

Target classes:

- **0 — Non-potable**
- **1 — Potable**

The dataset must contain both target classes and sufficient observations for a stratified split and evaluation. Feature columns should contain numerical values.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Core programming language |
| NumPy | Numerical operations |
| Pandas | Loading, cleaning and processing data |
| Scikit-learn | Preprocessing, classification, evaluation and PCA |
| Matplotlib | Dashboard construction and export |
| Seaborn | Statistical visualizations |

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Water quality dataset] --> B[Data cleaning and validation]
    B --> C[Stratified train-test split]
    C --> D[Training data]
    C --> E[Testing data]
    D --> F[Median imputation and Random Forest training]
    F --> G[Predictions and probabilities]
    E --> G
    G --> H[Model evaluation and feature importance]
    B --> I[Exploratory data analysis]
    C --> J[PCA visualization]
    H --> K[20-panel dashboard]
    I --> K
    J --> K
    K --> L[PNG and PDF export]
```

### Model Configuration

| Parameter | Value |
| --- | --- |
| Algorithm | Random Forest Classifier |
| Number of trees | 300 |
| Maximum tree depth | 12 |
| Minimum samples per leaf | 2 |
| Class weighting | Balanced |
| Training / testing split | 80% / 20% |
| Random state | 42 |
| CPU parallelism | All available cores |

The model uses a scikit-learn pipeline to fit median imputation on training data and apply the learned preprocessing to test data. Feature scaling is used for visualizations, not for Random Forest classification.

For PCA, imputation and scaling are fitted on training data; the two PCA components are then fitted on the combined transformed training and testing observations for exploratory visualization only.

## Dashboard Visualizations

The dashboard contains 20 panels arranged in a five-row, four-column layout:

| Panels | Visualization |
| --- | --- |
| 1 | Potability class distribution |
| 2 | Missing feature values |
| 3 | Correlation heatmap |
| 4–12 | Individual feature distributions by potability class |
| 13 | Standardized feature boxplots |
| 14 | Feature correlations with potability |
| 15 | Confusion matrix |
| 16 | ROC curve |
| 17 | Precision-recall curve |
| 18 | Class-wise precision, recall and F1-score |
| 19 | Permutation feature importance |
| 20 | Two-dimensional PCA scatter plot |

### Dashboard Preview

Running the script generates `water_quality_dashboard.png` (250 DPI) and `water_quality_dashboard.pdf`. The dashboard preview can be added here once the generated files have been committed.

## Installation and Usage

### 1. Set up the project

Clone the repository:

```bash
git clone https://github.com/TushikaTibrewal/water_quality_risk.git
cd water_quality_risk
```

Place the Python script and `water_potability.csv` in the same directory. The following instructions assume the script is named `water_quality_classifier.py`. These files must be present before running the analysis.

### 2. Install dependencies

```bash
python -m pip install numpy pandas matplotlib "seaborn>=0.13" scikit-learn
```

### 3. Run the script

```bash
python water_quality_classifier.py
```

The program will train the model, print evaluation results in the terminal, generate the dashboard, save both output files, and display the figure.

## Expected Project Structure

```text
water_quality_risk/
├── water_quality_classifier.py     # Main analysis and classification script
├── water_potability.csv           # Input dataset
├── water_quality_dashboard.png    # Generated dashboard (250 DPI)
├── water_quality_dashboard.pdf    # Generated single-page dashboard
└── README.md
```

## Model Evaluation

The following metrics are computed using the held-out test set:

- **Accuracy:** Proportion of correctly classified samples.
- **Precision:** Proportion of predicted positive samples that are true positives.
- **Recall:** Proportion of actual positive samples correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ability to distinguish potable and non-potable classes across thresholds.
- **Average precision:** Summary of precision-recall performance.

The script prints measured scores and a classification report at runtime. Actual results depend on the supplied dataset.

## Limitations and Future Enhancements

- Classification quality depends on the representativeness and accuracy of the labelled data.
- Compare additional models and perform cross-validation and hyperparameter tuning.
- Investigate calibration, decision thresholds and false-positive predictions.
- Extend the project into an interactive Streamlit application for sample input and visualization.
- Add model persistence and prediction on new water samples.

**Disclaimer:** This is an educational machine learning project. Predictions do not establish whether real water is safe to drink and should not replace certified laboratory testing or applicable water quality standards.

## Author

**Tushika Tibrewal**

B.Tech — Data Science and Business Systems, SRM Institute of Science and Technology

[GitHub](https://github.com/TushikaTibrewal)
