# Malicious URL Detection & Threat Profiling Pipeline

An end-to-end machine learning system and analytical pipeline designed to detect phishing and malicious web endpoints using a combination of lexical URL structures and pre-extracted webpage DOM telemetry.

Developed as an academic research and engineering project at **Elizabethtown College**.

---

## Overview

Traditional malicious URL detection relies heavily on static domain blacklists or purely lexical string properties, often failing to detect zero-day phishing campaigns or generating excessive false positives on complex domains. This project evaluates supervised machine learning classifiers on the **PhiUSIIL Phishing URL Dataset** (~235,000 records) to establish high-throughput offline detection.

Beyond standard binary classification (`BENIGN` vs. `MALICIOUS`), this pipeline introduces a secondary **Threat Profiler** that audits underlying DOM and structural telemetry to quantify attack vectors into three distinct severity scores:

* **Credential Harvesting Risk** (presence of password inputs, external form actions, hidden fields, submit buttons)
* **Financial Impersonation Risk** (targeting of banking, payment gateway, and cryptocurrency keywords)
* **Script & Frame Abuse Risk** (abnormal DOM manipulation via code obfuscation, popups, and iframes)

---

## Academic Context

* **Institution:** Elizabethtown College (Department of Computer Science & Department of Information Systems)
* **Course:** CS 250: Foundations of AI
* **Authors:**
  * Rommel Sanchez Perez (Dept. of Computer Science)
  * Scott Domboski (Dept. of Information Systems)
* **Instructor / Faculty Reviewer:** Dr. Jingwen (Jessica) Wang

---

## Dataset & Preprocessing

The pipeline trains on the **PhiUSIIL Phishing URL Dataset** (UCI Machine Learning Repository: `https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset`), which captures both lexical URL features and raw HTML/DOM structural properties across a balanced distribution (57.2% legitimate, 42.8% phishing):

* **Deduplication:** Removal of 425 duplicate URLs (`235,795` raw rows $\rightarrow$ `235,370` unique rows) to prevent data leakage between train and test splits.
* **Feature Selection:** Dropping high-cardinality metadata identifiers (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`) and multicollinear redundant columns (`NoOfLettersInURL`, `URLTitleMatchScore` with $r > 0.90$).
* **Label Normalization:** The raw dataset encodes $0 = \text{Phishing}$ and $1 = \text{Legitimate}$; the ingestion harness standardizes this via $1 - \text{label}$ so that malicious instances serve as the positive class ($1 = \text{Malicious}$).
* **Matrix Structure:** Standardized into a clean, 48-feature numerical feature matrix exported to `cleaned_data.csv`, with `train.py` also evaluating a 20-feature pure URL-lexical set and a 22-feature pruned standard hybrid set.

---

## Machine Learning Architecture

The training harness implements stratified 80/20 train/test splitting (`random_state=42`) across a naive baseline and three distinct modeling paradigms:

0. **Dummy Classifier (`most_frequent`):** Establishes a naive majority-class baseline (`57.29%` accuracy, `0.5000` ROC-AUC).
1. **Logistic Regression:** Wrapped in a Scikit-Learn `Pipeline` with `StandardScaler` to ensure standardized feature distribution without data leakage across linear decision boundaries.
2. **Random Forest Classifier:** 100-tree ensemble utilizing bootstrap aggregation (bagging) and randomized feature subsets to capture non-linear DOM relationships.
3. **XGBoost Classifier (`XGBClassifier`):** Optimized gradient boosted decision trees minimizing log-loss across deep interaction splits.

### Dual-Verdict Inference & Threat Profiling

For each tested URL, the inference engine produces a two-tier evaluation:

1. **Primary Confidence Rating:** Probability score ($0.0\% - 100.0\%$) compared against a configurable decision threshold (default: $0.50$) to assign a discrete verdict (`MALICIOUS` or `BENIGN`).
2. **Secondary Threat Nature:** Continuous severity percentages calculated by checking active feature activation across categorized telemetry lists:

$$\text{Severity}_{\text{category}} = \left( \frac{\sum (\text{Features}_{\text{category}} > 0)}{\text{Total Features in Category}} \right) \times 100$$

---

## Performance Benchmark & Results

Evaluated across **47,074 held-out test samples** (`26,970` benign, `20,104` malicious):

### Full 48-Feature Suite (`_bloated`)

| Metric | Dummy Baseline | Logistic Regression (Scaled) | Random Forest | XGBoost |
| --- | --- | --- | --- | --- |
| **Accuracy** | 57.29% | 99.99% | **100.00%** | **100.00%** |
| **ROC-AUC** | 0.5000 | 0.99999 | **1.00000** | **1.00000** |
| **Phishing Precision** | 0.0000 | 1.0000 | **1.0000** | **1.0000** |
| **Phishing Recall** | 0.0000 | 0.9997 | **1.0000** | 0.99995 |
| **Phishing F1-Score** | 0.0000 | 0.9998 | **1.0000** | **1.0000** |
| **Test Misclassifications** | 20,104 FN | 7 False Negatives | **0 Errors** | **1 False Negative** |

### Feature Ablation & Dimensionality Reduction (`_experiment` vs. `_standard`)

* **Pure URL-Lexical Ablation (20 Features):** Dropping all 28 HTML/DOM and derived reference columns yields `99.51%` accuracy for Logistic Regression (`232` errors), `99.65%` for Random Forest (`163` errors), and `99.77%` for XGBoost (`107` errors).
* **Pruned Standard Hybrid (22 Features):** Retaining just `URLSimilarityIndex` and `NoOfExternalRef` alongside the 20 lexical features cuts total dimensionality by **54%** while preserving **`99.98%`–`99.99%`** accuracy (`5` total errors for Random Forest and XGBoost; `9` for Logistic Regression).

### Top Predictor Analysis (Feature Importance)

Tree split analysis reveals that classification is anchored by a mix of lexical similarity and structural DOM depth:

* **`URLSimilarityIndex` (~98.0% gain in XGBoost, 19.7% in RF):** Acts as the decisive lexical discriminator; legitimate sites consistently cluster near 100, while deceptive targets scatter widely.
* **`LineOfCode` & `NoOfExternalRef`:** Legitimate production domains host substantial codebases and link out into broad web ecosystems, whereas disposable phishing pages exhibit near-zero code volume and sparse link graphs.
* **`IsHTTPS`:** Highlights transport-layer encryption usage across deceptive hosts.

---

## Repository Structure

```text
├── CS250_finalnotebook.ipynb    # Jupyter Notebook: Intro, cleaning, 5 EDA plots, & final write-up
├── train.py                     # CLI training harness, ablation benchmarking, and artifact serialization
├── cleaned_data.csv             # Preprocessed 48-feature dataset (generated via notebook)
├── models/                      # Serialized .joblib artifacts containing model weights + feature orders
│   ├── dummy_model_[bloated|experiment|standard].joblib
│   ├── logistical_regression_[bloated|experiment|standard].joblib
│   ├── random_forest_[bloated|experiment|standard].joblib
│   └── xgboost_[bloated|experiment|standard].joblib
├── figures/                     # Exported EDA and evaluation plots
└── README.md                    # Project documentation
```
---

## Getting Started

### 1. Prerequisites

* Python 3.10+
* Recommended: Virtual environment (`venv` or `conda`)

### 2. Installation

Clone the repository and install required dependencies:

```bash
git clone [https://github.com/Nietch2/URL-Prediction-Model.git](https://github.com/Nietch2/URL-Prediction-Model.git)
cd URL-Prediction-Model

python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

pip install numpy pandas scikit-learn xgboost joblib matplotlib seaborn jupyter
```


### 3. Data Preparation & Exploratory Analysis

Download `PhiUSIIL_Phishing_URL_Dataset.csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) and place it in the project root. Launch Jupyter to execute the data cleaning pipeline and view the exploratory analysis figures:

```bash
jupyter notebook CS250_finalnotebook.ipynb

```

Running the notebook will audit the raw dataset, generate the distribution/correlation plots, and export `cleaned_data.csv`.

### 4. Training the Pipeline

Train and benchmark all models across the 48-feature, 20-feature, and 22-feature configurations, run feature importance analysis, and serialize `.joblib` model bundles:

```bash
python train.py --data cleaned_data.csv --out-dir models/ --threshold 0.5

```

---

## Individual Contributions

* **Scott Domboski:** Sourced the PhiUSIIL dataset, performed data inspection, deduplication, and correlation filtering (`cleaned_data.csv`), created the five exploratory data visualizations, and authored the project introduction, dataset description, and EDA interpretations.
* **Rommel Sanchez Perez:** Designed and implemented the modular machine learning pipeline (`train.py`), built the `DummyClassifier` baseline and three candidate classifiers, executed the 48-, 20-, and 22-feature ablation experiments, engineered the heuristic DOM threat profiler and `.joblib` serialization, and authored the modeling, evaluation, improvement, and conclusion sections.

---

## References & AI-Use Disclosure

* **Dataset & Libraries:** Prasad, A., & Chandra, S. (2023). *PhiUSIIL Phishing URL Dataset*. UCI Machine Learning Repository (`https://www.kaggle.com/datasets/ndarvind/phiusiil-phishing-url-dataset`). Built with `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, and `joblib`.
* **AI-Use Disclosure:** Google Gemini was used to verify rubric requirements, review ML pipeline architecture (such as preventing data leakage with `Pipeline` and interpreting feature ablation results), and draft Markdown documentation text. All Python code was written independently, and all AI-assisted explanations and metrics were verified directly against our local script outputs and held-out test splits.

---

## Future Roadmap

* **Streamlit Web Dashboard:** Interactive UI allowing security analysts to inspect arbitrary links, view real-time confidence gauges, and visualize the three threat severity distributions.
* **Transient Headless DOM Crawler:** Integration of containerized browser automation (Playwright/Selenium) to dynamically crawl live URLs, extract the 48-feature vector in an isolated sandbox, and pass live telemetry directly to the serialized `.joblib` model.
