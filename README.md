# Bank Marketing Prediction – Linear Regression

A Machine Learning project developed to analyze and predict whether a bank customer will subscribe to a term deposit based on customer information and previous marketing campaign data.

This project was developed as part of an Artificial Intelligence course assignment using the Bank Marketing dataset (`bank-full.csv`).

The project implements data understanding, preprocessing, feature encoding, feature scaling, model training, and evaluation using a Linear Regression algorithm with a classification threshold of 0.5.

## Project Overview

The main objective of this project is to predict customer subscription behavior for a bank's term deposit campaign.

The target variable is `y`, which represents whether a customer subscribed to a term deposit:

- `0`: No subscription.
- `1`: Subscribed.

## Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computation |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Data preprocessing, model training, and evaluation |

## Project Workflow

### 1. Data Understanding

Explored the dataset to understand its structure and characteristics.

The analysis includes:
- Displaying the first five records.
- Identifying the number of rows and columns.
- Checking data types and dataset information.
- Analyzing target variable distribution.
- Checking missing values.
- Identifying duplicate records.

### 2. Data Preprocessing

Prepared the dataset before model training.

The preprocessing steps include:

- **Target Encoding:** Converted the target values from `yes` and `no` into numerical values (1 and 0).
- **Missing Value Handling:** Used the median for numerical features and the mode for categorical features.
- **Duplicate Removal:** Removed duplicate records.
- **Feature Separation:** Separated independent variables (X) and the target variable (y).

### 3. Feature Engineering and Transformation

Implemented a preprocessing pipeline using Scikit-learn's `ColumnTransformer`.

Two transformation techniques were applied:

- **StandardScaler:** Standardized numerical features.
- **OneHotEncoder:** Converted categorical features into numerical representations.

The OneHotEncoder uses `handle_unknown='ignore'` to handle previously unseen categories.

### 4. Data Splitting

Split the dataset into training and testing sets using `train_test_split`.

| Parameter | Value |
|---|---|
| Training Data | 80% |
| Testing Data | 20% |
| Random State | 42 |

### 5. Model Training

Used **Linear Regression** as the prediction algorithm.

The model was implemented using a Scikit-learn Pipeline, combining preprocessing and model training.

Since Linear Regression produces continuous numerical predictions, a threshold of 0.5 was applied to convert predictions into binary classes:

- Prediction ≥ 0.5: Class 1 (Yes).
- Prediction < 0.5: Class 0 (No).

### 6. Model Evaluation

Evaluated the model using the following classification metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

## Results and Evaluation

Based on the confusion matrix, the model produced the following results:

| Actual / Predicted | No (0) | Yes (1) |
|---|---:|---:|
| No (0) | 7,802 | 150 |
| Yes (1) | 781 | 310 |

### Evaluation Metrics

The following metrics are calculated from the confusion matrix:

| Metric | Result |
|---|---:|
| Accuracy | 89.70% |
| Precision | 67.39% |
| Recall | 28.41% |
| F1-Score | 40.00% |

### Target Distribution

The dataset has an imbalanced target distribution:

| Target | Distribution |
|---|---:|
| No (0) | 88.3% |
| Yes (1) | 11.7% |

This indicates that most customers in the dataset did not subscribe to a term deposit.

### Model Analysis

The model achieves approximately 89.70% accuracy. However, its recall is relatively low at 28.41%.

This means the model correctly identifies only a relatively small proportion of customers who actually subscribed to a term deposit.

The model performs better at identifying customers who did not subscribe than those who did.

The imbalanced target distribution may contribute to this performance difference.

## Limitations

- Linear Regression is primarily designed for predicting continuous values rather than classification tasks.
- Applying a threshold of 0.5 converts continuous predictions into binary classes but does not make Linear Regression a dedicated classification algorithm.
- The dataset has an imbalanced target distribution.
- The model has relatively low recall when identifying customers who subscribed to a term deposit.

## Conclusion

This project demonstrates a basic Machine Learning workflow, from data exploration and preprocessing to model training and evaluation.

Although Linear Regression achieves relatively high accuracy, its low recall indicates that it is not sufficiently effective at identifying customers who subscribe to term deposits.

For this binary classification problem, Logistic Regression would be a more appropriate starting point. Other algorithms, such as Decision Tree, Random Forest, and XGBoost, could also be explored to improve classification performance.

## Future Improvements

- Implement Logistic Regression for binary classification.
- Experiment with Decision Tree and Random Forest.
- Apply techniques to address class imbalance.
- Perform hyperparameter tuning.
- Compare model performance using multiple evaluation metrics.

## Project Structure

```text
Bank-Marketing-Prediction/
│
├── bank-full.csv
├── main.py
├── confusion_matrix.png
├── piechart_target.png
└── README.md
```

## How to Run

### Requirements

- Python 3.x
- Jupyter Notebook or Visual Studio Code

### Installation

1. Clone this repository:

   ```bash
   git clone https://github.com/haysaachan/Bank-Marketing-Prediction-Linear-Regression.git
   ```

2. Navigate to the project directory:

   ```bash
   cd Bank-Marketing-Prediction
   ```

3. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

4. Make sure `bank-full.csv` is available in the project directory.

5. Run the Python script:

   ```bash
   python main.py
   ```

## Author

**Ketut Sania Trinovi Ananda Suardana**

IT Student | Machine Learning & Technology Enthusiast

GitHub: [@haysaachan](https://github.com/haysaachan)

---

Developed as an Artificial Intelligence course assignment.
