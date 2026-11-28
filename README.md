# Predicting Student Dropout in Higher Education

## Overview
Many students leave higher education before completing their degrees, creating significant academic, financial, and personal challenges for both students and institutions. This project develops a supervised machine learning pipeline to identify students at elevated risk of dropping out so universities can offer timely academic counselling, study guidance, and financial support.

To evaluate the trade-off between **early intervention** and **predictive accuracy**, models are compared across three stages of the student lifecycle:
1. **At Enrolment** (22 features: demographic, socioeconomic, admission, and macroeconomic indicators)
2. **After Semester 1** (29 features: enrolment features + first-semester academic performance)
3. **After Semester 2** (36 features: semester 1 features + second-semester academic performance)

Based on cross-validation performance and the institutional goal of early support, **Logistic Regression using features available after Semester 1 (29 features)** was selected as the final model.

---

## Dataset
* **Source:** *Predict Students' Dropout and Academic Success* (Realinho et al., 2022, *Data* 7(11), 146; DOI: `10.3390/data7110146`), obtained via Kaggle.
* **Scope:** The original dataset contains **4,424** student records across 35 attributes with no missing values. Students classified as `Enrolled` (794 records) are excluded because their final outcome is unknown, resulting in a binary classification dataset of **3,630 students**:
  * **Graduate (`0`):** 2,209 students (60.9%)
  * **Dropout (`1`):** 1,421 students (39.1%)
* **External Data Tested:** Country-of-origin GDP per capita (World Bank API, indicator `NY.GDP.PCAP.CD`) was tested as an engineered feature (`gdp_pc_origin`). Because 97.6% of students in the dataset are Portuguese, the feature showed minimal variation and did not improve cross-validated performance, so it was excluded from the final models.

---

## Project Structure
```text
student_dropout_prediction/
├── app/
│   └── app.py                          # Streamlit web application (CSV & individual prediction)
├── data/
│   ├── raw/
│   │   ├── dataset.csv                 # Original dataset
│   │   └── gdp_per_capita.csv          # Cached World Bank GDP per capita data
│   └── processed/
│       ├── eda_checkpoint.csv          # Cleaned dataset after EDA
│       └── training_checkpoint.pkl     # Train/test split and feature definitions
├── models/
│   ├── trained_searches.pkl            # GridSearchCV objects across all models & stages
│   ├── student_dropout_model.pkl       # Final 29-feature model (After Semester 1)
│   └── single_student_model.pkl        # Simplified 6-feature model for manual app input
├── notebooks/
│   ├── 01_EDA.ipynb                    # Exploratory data analysis & statistical testing
│   ├── 02_Data_Preparation.ipynb     # Train/test split & preprocessing verification
│   ├── 03_Model_Training.ipynb         # Baseline, imputation/GDP experiments, GridSearchCV
│   ├── 04_Model_Evaluation.ipynb       # Threshold selection, test evaluation & ROC/PR curves
│   ├── 05_Model_Interpretation.ipynb   # Coefficients, odds ratios, limitations & conclusions
│   └── preprocessing.py                # Reusable ColumnTransformer & pipeline builders
├── reports/
│   └── roc_pr_curves.png               # Test-set ROC and Precision-Recall curves
├── requirements.txt                    # Python dependencies
└── README.md                           # Project documentation
```

---

## Methodology
1. **Exploratory Data Analysis (`01_EDA.ipynb`):**
   * Investigated relationships using Spearman correlations, Chi-square tests (Cramér's V), and Mann-Whitney U tests with Benjamini-Hochberg FDR correction.
   * Discovered that a recorded grade of `0` corresponds strictly to `0` approved curricular units, leading to engineered binary flags (`no_grade_1st`, `no_grade_2nd`).
2. **Data Preparation (`02_Data_Preparation.ipynb` & `preprocessing.py`):**
   * Performed a stratified 80/20 split (`2,904` training / `726` test students) prior to any transformations to prevent data leakage.
   * Built scikit-learn `Pipeline` and `ColumnTransformer` workflows: `StandardScaler` for numerical features (Logistic Regression), passthrough for binary indicators, and `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)` for categorical codes.
3. **Model Training & Tuning (`03_Model_Training.ipynb`):**
   * Compared **Logistic Regression**, **Decision Tree**, and **Random Forest** using `class_weight="balanced"` and 10-fold stratified cross-validation (`GridSearchCV`, optimized for ROC-AUC).
   * Evaluated zero-grade imputation strategies (keeping zeros vs. median imputation vs. KNN imputation) and external World Bank GDP data.
   * Trained a separate **6-feature Logistic Regression model** (`single_student_model.pkl`) for quick manual predictions in the web app.
4. **Evaluation & Threshold Tuning (`04_Model_Evaluation.ipynb`):**
   * Used 10-fold out-of-fold cross-validation predictions on the training set to select a classification threshold of **`0.4`**, prioritizing high recall for early student support.
   * Evaluated the final model once on the unseen test set.
5. **Interpretation (`05_Model_Interpretation.ipynb`):**
   * Analyzed standardized coefficients and odds ratios to identify key dropout risk factors.

---

## Key Results

### Cross-Validation Comparison (10-Fold Stratified CV on Training Set)

| Stage | Model | ROC-AUC | PR-AUC | Recall | Precision | F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. At Enrolment** (22 features) | Logistic Regression | 0.849 | 0.816 | 0.729 | 0.700 | 0.714 |
| **1. At Enrolment** (22 features) | Decision Tree | 0.817 | 0.750 | 0.707 | 0.671 | 0.687 |
| **1. At Enrolment** (22 features) | Random Forest | 0.851 | 0.816 | 0.719 | 0.710 | 0.714 |
| **2. After Semester 1** (29 features) | **Logistic Regression (Selected)** | **0.934** | **0.927** | **0.847** | **0.853** | **0.850** |
| **2. After Semester 1** (29 features) | Decision Tree | 0.911 | 0.889 | 0.808 | 0.828 | 0.817 |
| **2. After Semester 1** (29 features) | Random Forest | 0.930 | 0.922 | 0.812 | 0.874 | 0.842 |
| **3. After Semester 2** (36 features) | Logistic Regression | 0.949 | 0.945 | 0.857 | 0.887 | 0.871 |
| **3. After Semester 2** (36 features) | Decision Tree | 0.932 | 0.921 | 0.831 | 0.851 | 0.840 |
| **3. After Semester 2** (36 features) | Random Forest | 0.946 | 0.942 | 0.828 | 0.904 | 0.864 |

### Final Unseen Test Set Performance (`threshold = 0.4`)

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1-Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Main Model (29 Features – After Sem 1)** | **0.952** | **0.945** | **0.905** | **0.749** | **0.820** | **0.844** |
| **Simplified App Model (6 Features)** | **0.932** | **0.932** | **0.884** | **0.794** | **0.837** | **0.865** |

* **Confusion Matrix (Main 29-Feature Model on Test Set):** Correctly identified **257 of 284** actual dropouts (`90.5%` recall) and **356 of 442** graduates, with 86 false positives and 27 false negatives.
* **Top Predictors:** First-semester approved curricular units (strongest negative association with dropout), up-to-date tuition fee payments, course selection, debtor status, and first-semester enrolled units.

---

## Running the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Notebooks in Order
Execute the notebooks sequentially inside the `notebooks/` directory so each checkpoint file is generated:
1. `01_EDA.ipynb`
2. `02_Data_Preparation.ipynb`
3. `03_Model_Training.ipynb`
4. `04_Model_Evaluation.ipynb`
5. `05_Model_Interpretation.ipynb`

### 3. Launch the Streamlit Application
Make sure `notebooks/` is on your `PYTHONPATH` so `joblib` can import `preprocessing.py`:
```bash
PYTHONPATH=notebooks streamlit run app/app.py
```
*(On Windows PowerShell: `$env:PYTHONPATH="notebooks"; streamlit run app/app.py`)*

* **Tab 1 (CSV Prediction):** Upload a student CSV file to filter out `Enrolled` records, estimate dropout probabilities with the 29-feature model, view summary metrics, and download predictions.
* **Tab 2 (Individual Prediction):** Enter 6 key student attributes (age, tuition fee status, 1st-semester units enrolled, 1st-semester units approved, 1st-semester grade, and debtor status) for an instant risk estimate.

---

## Limitations & Ethical Considerations
* **Associations vs. Causation:** Model coefficients and odds ratios reflect statistical patterns in historical data and do not prove causal relationships.
* **Dropout Timing:** Because individual dropout dates are not recorded in the dataset, it cannot be guaranteed that every first-semester measurement occurred prior to a student's decision to leave or transfer.
* **Single Institution:** Data originates from one Portuguese higher education institution; recalibration is required before deployment elsewhere.
* **Human-in-the-Loop:** Predictions are intended strictly as decision-support indicators to prioritize outreach and advising, never as automated or punitive decisions against students.
