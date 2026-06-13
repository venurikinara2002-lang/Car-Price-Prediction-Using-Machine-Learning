# 🚗 Car Price Prediction Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-lightblue?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge)

A comprehensive machine learning project focused on predicting car prices in the U.S. market. This project performs deep exploratory data analysis (EDA), implements extensive data cleaning and preprocessing pipelines, handles multicollinearity and extreme price outliers, and compares multiple regression algorithms (including regularized linear models and ensemble methods) to find the most robust predictive model.

---

## 📊 Dataset Overview
The project utilizes the [Car Price Prediction Challenge Dataset](https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge) from Kaggle, consisting of **19,237 vehicles** with **18 attributes** related to pricing and vehicle specifications:

| Feature Name | Description | Type |
| :--- | :--- | :--- |
| `ID` | Unique identifier for each car record | Categorical |
| `Price` | Selling price of the cars (Target variable, in USD) | Quantitative |
| `Levy` | Tax associated with the cars | Quantitative |
| `Manufacturer` | Brand of the car (e.g., Lexus, Toyota, Ford) | Categorical |
| `Model` | Specific model name | Categorical |
| `Prod.year` | Year of manufacture | Quantitative |
| `Category` | Body type (e.g., Jeep, Hatchback, Sedan) | Categorical |
| `Leather interior` | Indicates if the car has leather seats (Yes / No) | Categorical |
| `Fuel type` | Fuel type used (Petrol, Diesel, Hybrid, etc.) | Categorical |
| `Engine volume` | Engine capacity in liters (and indicator for Turbocharger) | Quantitative |
| `Mileage` | Total distance traveled (in kilometers) | Quantitative |
| `Cylinders` | Number of engine cylinders | Quantitative |
| `Gear box type` | Transmission type (Automatic, Manual, Tiptronic, etc.) | Categorical |
| `Drive wheels` | Drive system type (Front-wheel, Rear-wheel, 4x4) | Categorical |
| `Doors` | Number of doors in the car | Categorical |
| `Wheal` | Steering wheel position (Left wheel / Right-hand drive) | Categorical |
| `Color` | Exterior color | Categorical |
| `Airbags` | Number of airbags in the vehicle | Quantitative |

---

## 🧹 Comprehensive Data Cleaning & Preprocessing
A major focus of this project was addressing real-world data issues. The following cleaning and preprocessing steps were performed:

1. **Duplicate Row Removal**: Identified and removed **313 duplicate records** from the initial 19,237 records to eliminate redundancy.
2. **Identifier Dropping**: Removed the `ID` column as it contains no predictive value.
3. **Invalid Price Handling**: Cleaned unrealistic/invalid prices. Cars with prices **less than or equal to $50** were considered data-entry errors and removed to maintain dataset integrity.
4. **Text-to-Numeric Cleaning**:
   - **`Mileage`**: Removed the `"km"` string and converted the variable to a clean numerical format.
   - **`Engine volume`**: Stripped the `"Turbo"` string and converted values to numeric.
5. **Inconsistent Category Consolidation**: Corrected issues in the `Doors` column by mapping inconsistent string entries to standard categories:
   - `"2-Mar"` ➡️ `2-3 doors`
   - `"4-May"` ➡️ `4-5 doors`
   - `">5"` ➡️ `5 doors`
6. **Boolean Standardization**: Standardized the `Leather interior` column by replacing `"yes"`/`"no"` strings with boolean `True`/`False`.
7. **Missing Data Imputation (MICE)**:
   - The `Levy` column contained significant missing values (5,819 missing records originally, reduced to 5,719 after duplicate removal).
   - Imputed these missing values using **MICE (Multiple Imputation by Chained Equations)**.
   - **Data Leakage Prevention**: The MICE imputer was fitted **strictly on the training set** to learn feature relationships and then applied to both training and test sets.
8. **Outlier Capping (Winsorization)**:
   - The dataset contained extreme price outliers (specifically in the high-end luxury vehicle segment).
   - Applied a Winsorization capping approach at the **99th percentile (0.99 quantile)** of the price distribution, replacing extreme values with the 99th percentile value to prevent outlier distortion during training.

---

## ⚙️ Feature Engineering & Dimensionality Reduction
* **Age Feature**: Engineered a new feature `Age` where $\text{Age} = 2026 - \text{Prod.year}$ to represent the vehicle's age in a highly interpretable manner.
* **FAMD (Factor Analysis of Mixed Data)**: Because the dataset contains a combination of numerical and categorical variables, FAMD was applied to reduce dimensionality while preserving mixed-type information.
* **Clustering Analysis**: Evaluated K-Means clustering (on the top FAMD components) and K-Prototypes clustering. Analysis showed an optimal $k=5$ clusters, dividing cars into:
  - **Cluster 0**: Modern petrol automatic cars.
  - **Cluster 1**: Budget-friendly diesel manual vehicles.
  - **Cluster 2**: High-performance petrol cars.
  - **Cluster 3**: Premium diesel automatic cars.
  - **Cluster 4**: Eco-friendly and hybrid vehicles.
  *Note: Clustering was evaluated but excluded from the final prediction pipeline as silhouette scores (<0.5) showed overlapping clusters that could lead to unstable regression predictions.*

---

## 📉 Advanced Modeling & Model Selection
Due to strong right-skewness in the target variable `Price`, a **logarithmic transformation** $\log(\text{Price})$ was applied to stabilize variance and normalize the distribution. High multicollinearity was identified among `Levy`, `Engine volume`, and `Cylinders` (VIF analysis), motivating the use of regularization.

Five algorithms were evaluated under two scenarios (before and after outlier capping):
1. **Ridge Regression**
2. **Lasso Regression**
3. **Elastic Net**
4. **Random Forest Regressor**
5. **XGBoost Regressor**

### Comparative Results (After Outlier Capping & Log Transformation):
* Tree-based models initially overfitted heavily when outliers were left unhandled (test $R^2 \approx 0$).
* After outlier capping and log transformation, models showed high generalization:
  - **XGBoost**: Train $R^2 \approx 0.68$, Test $R^2 \approx 0.56$ (Overfitting Gap: $12\%$)
  - **Random Forest**: Train $R^2 \approx 0.63$, Test $R^2 \approx 0.53$ (Overfitting Gap: $10\%$)

### Final Model Selection:
**Random Forest** was selected as the final model because it achieved a better bias-variance balance and more stable generalization performance across 5-Fold Cross-Validation, despite XGBoost showing a marginally higher raw test score.

### Top Feature Drivers:
1. **Airbags** (0.2067 importance): Strong indicator of safety and higher market value.
2. **Mileage** (0.1469 importance): Reflects usage intensity and depreciation.
3. **Gear box type (Automatic)** (0.1384 importance): Represents higher market demand.
4. **Age** (0.1079 importance): Direct vehicle depreciation indicator.

---

## 📂 Project Resources & Deliverables
* **Reports**:
  * Detailed Exploratory Data Analysis: [ML Group 04_final1.pdf](file:///c:/Users/HP/Downloads/git projects/car/ML%20Group%2004_final1.pdf)
  * Advanced Predictive Modeling: [Group 4 Advance Analysis (1).pdf](file:///c:/Users/HP/Downloads/git projects/car/Group%204%20Advance%20Analysis%20(1).pdf) / [Group 04 - Advance Analysis.pdf](file:///c:/Users/HP/Downloads/git projects/car/Group%2004%20-%20Advance%20Analysis.pdf)
* **Code Notebooks**:
  * [Google Colab - Exploratory Analysis](https://colab.research.google.com/drive/1B6thSV--lygUWnyRZ3C0SL16HFgGDe3M?usp=sharing)
  * [Google Colab - Advanced Model Fitting](https://colab.research.google.com/drive/1SVzXdNB8mI6gMhesJg7Wo9U5ebkiixi3?usp=sharing)
  * [Python Project Source Files Drive Folder](https://drive.google.com/drive/folders/1e8LvB8j7eiVwvg1gZUj-fECkRSSiRzgP?usp=sharing)
