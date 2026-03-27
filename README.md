# Fuel Consumption Analysis — MY2022

## Overview

Statistical analysis and machine learning project on the **MY2022 Fuel Consumption Ratings** dataset.  
The project explores the relationship between vehicle fuel consumption, CO2 emissions, and related ratings through regression, classification, and statistical evaluation.

---

## Dataset

**MY2022 Fuel Consumption Ratings** — Canadian government dataset containing fuel consumption and CO2 emission ratings for 2022 model year vehicles.

Key variables used:
- `Fuel Consumption (Comb (L/100 km))` — combined fuel consumption
- `CO2 Emissions (g/km)` — CO2 emissions per kilometer
- `CO2 Rating` — official CO2 rating score
- `Smog Rating` — smog-related rating

---

## Project Structure

The project follows 9 steps:

1. **Dataset Loading** — load and inspect the dataset
2. **Pre-processing** — remove irrelevant columns, handle missing values, detect outliers via boxplots
3. **Exploratory Data Analysis (EDA)** — correlation matrix, histograms, scatter plots, pair plots
4. **Train/Validation/Test Split** — 70% training, 15% validation, 15% test
5. **Linear Regression** — two regression models on the most correlated variables
6. **Classification** — binary classification (CO2 above/below mean) with Logistic Regression and SVM
7. **Hyperparameter Tuning** — GridSearchCV on SVM with 5-fold cross-validation
8. **Performance Evaluation** — final evaluation on test set with confusion matrix
9. **Statistical Study** — k=10 repetitions, mean/std accuracy, 95% confidence interval

---

## Models

### Linear Regression
- **Fuel Consumption → CO2 Emissions**
- **CO2 Emissions → CO2 Rating**

Metrics: R², MSE, residual normality analysis

### Classification
- **Logistic Regression**
- **SVM with linear kernel**
- **SVM with RBF kernel**
- **Optimized SVM** (best parameters from GridSearchCV)

Metrics: Accuracy, Precision, Recall, F1-score, Confusion Matrix

---

## Technologies

| Technology | Purpose |
|---|---|
| Python | Language |
| pandas | Data loading and manipulation |
| numpy | Numerical operations |
| matplotlib | Data visualization |
| seaborn | Statistical visualization |
| scikit-learn | Machine learning models |
| scipy | Statistical analysis |

---

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy
```

### 2. Make sure the dataset is in the same folder as the script
```
fuel-consumption-analysis/
├── fuel_consumption_analysis2022.py
└── MY2022 Fuel Consumption Ratings.csv
```

### 3. Run the script
```bash
python fuel_consumption_analysis2022.py
```

---

## Results Summary

The script prints a final summary including:

- Number of samples processed
- R² scores for both regression models
- Features used for classification
- Best SVM parameters found by GridSearchCV
- Mean accuracy ± standard deviation across 10 runs
- 95% confidence interval on accuracy

---

## Author

Mattia Veroni  
University of Bologna — Computer Science for Management
