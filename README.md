

# Customer Churn Prediction and Retention Analysis

## Project Dashboard

![Customer Churn Prediction Dashboard](dashboard.png)

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing customers can reduce revenue and increase the cost of acquiring new customers.

This project uses Machine Learning to predict customer churn in a telecommunications company and identify customers who may be at risk of leaving.

The project also includes customer risk segmentation and a Streamlit web application that allows users to enter customer details and receive churn predictions with recommended retention actions.

## Project Objectives

- Analyze customer behavior and identify churn patterns.
- Perform data cleaning and exploratory data analysis.
- Build and compare Machine Learning classification models.
- Predict customer churn and estimate churn probability.
- Categorize customers into Low, Medium, and High Risk groups.
- Develop a web application for interactive churn prediction.
- Recommend customer retention strategies based on predicted risk.

## Dataset

**Dataset:** IBM Telco Customer Churn

The dataset contains customer demographics, account information, subscribed services, billing details, and churn status.

- Total customers: 7,043
- Features before preprocessing: 19 input features
- Target variable: Churn
- Classes: Yes (Churned), No (Retained)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Project Workflow

1. Data Loading
2. Data Cleaning and Missing Value Handling
3. Exploratory Data Analysis (EDA)
4. Feature Selection and Target Separation
5. Train-Test Split
6. Numerical Feature Scaling
7. Categorical Feature Encoding
8. Machine Learning Model Training
9. Model Evaluation and Comparison
10. Feature Importance Analysis
11. Customer Churn Risk Segmentation
12. Model Serialization
13. Interactive Streamlit Application

## Machine Learning Models

### Logistic Regression

Used as a baseline classification model to predict customer churn.

### Random Forest Classifier

An ensemble learning model used to improve churn prediction and identify important customer features.

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

The project also explored adjusting the classification threshold to improve churn detection.

### Final Model Evaluation

**Selected Model:** Random Forest Classifier  
**Decision Threshold:** 0.40  
**Evaluation Dataset:** Held-out Test Set

| Metric | Score |
|---|---:|
| Accuracy | 78% |
| Churn Precision | 57% |
| Churn Recall | 65% |
| Churn F1-score | 61% |

The model identifies approximately 65% of actual churners, helping businesses prioritize customers for retention campaigns.

The decision threshold was selected using validation data, and final performance was measured on the held-out test set.

### Exploratory Model Results

| Model | Threshold | Accuracy | Churn Precision | Churn Recall | Churn F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.50 | 81% | 66% | 56% | 60% |
| Logistic Regression | 0.35 | 76% | 54% | 71% | 61% |
| Random Forest | 0.50 | 80% | 66% | 51% | 57% |
| Random Forest | 0.35 | 77% | 55% | 72% | 62% |

*These are exploratory test-set results. Threshold selection and final evaluation should be completed using separate validation and holdout data before reporting definitive model performance.*



## Feature Importance

The Random Forest model identified several important features associated with churn prediction:

- Tenure
- Total Charges
- Month-to-Month Contract
- Monthly Charges
- Online Security
- Internet Service
- Tech Support
- Payment Method

These features provide useful insights into customer behavior and potential churn risk.

## Customer Risk Segmentation

Customers were categorized based on predicted churn probability.

| Risk Level | Probability | Customers | Actual Churn Rate |
|---|---|---:|---:|
| High Risk | 60% or above | 179 | 73.74% |
| Medium Risk | 35% to below 60% | 305 | 44.59% |
| Low Risk | Below 35% | 925 | 11.46% |

The analysis showed that customers in the High Risk category had a substantially higher actual churn rate than customers in the Low Risk category.

## Business Recommendations

Based on the analysis, the following retention strategies can be considered:

- Provide personalized retention offers to high-risk customers.
- Improve onboarding and engagement for new customers.
- Encourage longer-term contracts through appropriate incentives.
- Promote online security and technical support services.
- Monitor medium-risk customers through proactive engagement.
- Maintain regular engagement and loyalty programs for low-risk customers.

These recommendations should be tested through business experiments to determine their actual effectiveness.

## Streamlit Application

The project includes an interactive web application that allows users to enter customer details and receive:

- Predicted churn status
- Churn probability
- Customer risk category
- Suggested retention action

The application loads the saved Random Forest model and preprocessing pipeline to generate predictions.

## Project Structure

```text
Customer_Churn_Project/
│
├── data/
│   └── cleaned_customer_churn.csv
│
├── notebooks/
│   └── customer_churn_analysis.ipynb
│
├── models/
│   ├── random_forest_churn_model.pkl
│   └── churn_preprocessor.pkl
│
├── app.py
├── README.md
└── requirements.txt
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/your-username/customer-churn-prediction.git
```

### 2. Navigate to the project folder

```bash
cd customer-churn-prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```


### Model Limitations

- The model is trained on historical telecom customer data, so its performance may vary across different businesses or customer populations.
- Churn predictions represent probabilities, not guaranteed customer behavior.
- The model identifies patterns associated with churn but does not establish causal relationships.
- False positives may lead to unnecessary retention offers, while false negatives may result in missed opportunities to retain customers.
- Model performance should be monitored and periodically evaluated as customer behavior changes.



## Future Improvements

- Perform final model evaluation using an untouched holdout dataset.
- Explore hyperparameter optimization.
- Improve churn detection through additional classification techniques.
- Add customer-level retention dashboards.
- Deploy the application online.
- Explore explainable Machine Learning techniques.
- Evaluate retention strategies using business impact analysis.

## Conclusion

This project demonstrates how Machine Learning can be applied to customer churn prediction and retention analysis.

By combining predictive modeling, customer risk segmentation, and an interactive application, the project provides a practical approach to identifying potentially at-risk customers and supporting data-driven retention decisions.

