Customer Churn Prediction:
A machine learning project to predict whether a telecommunications customer is likely to churn or stay. The
project includes data cleaning, exploratory data analysis, feature engineering, model selection and
evaluation and interactive streamlit application.


Project objective:
- Detect customer features associated with churn.
- Compare classification models and use validation results to select a suitable model.
- Create a reusable pipeline for pre-processing and prediction.
- Provide estimated churn risk and actionable customer retention recommendations via a web app.


Dataset:
The project is based on the Telco Customer Churn dataset with 7,043 customer records and 21 original
columns. The target variable is churn encoded as 0 (retained) and 1 (churned). Possible predictors are
customer demographics, subscription information, contract type, payment method, tenure and charges.

Original target distribution 73.46 % of customers retained 26.54 % of customers churned This imbalance is
taken into account when evaluating and tuning the model.


Tools and technologies:
- Python
- Numpy and Pandas
- Matplotlib and seaborn
- scikit learn
- Streamlit
- json(modal configuration)


Project Structure:
Customer-Churn-Prediction/
├── main.ipynb                   # Analysis, training and evaluation
├── model.py                     # Reusable model training and prediction code
├── app.py                       # Streamlit interface
├── cleaned_customer_churn.csv   # Cleaned dataset
├── training_data.csv            # Selected training features and target
├── model_config.json            # Selected algorithm and hyperparameters
├── final_evaluation_results.csv # Model evaluation metrics
├── final_test_results.csv       # Recorded test evaluation
└── README.md                    # Project documentation


Methodology:
1. Data understanding and cleaning: Review data types, missing values, blank strings, duplicates, numerical
ranges, and conflicting service subscriptions. Make total charges numeric and fill missing values based on
tenure. Standardize column names and encode churn target.

2. Exploratory Data Analysis: Study customer distributions, churn rates, numerical features, and
correlations within demographic, service, contract, and billing groupings.

3. Feature engineering and selection: Remove customer identifiers from the model input. Play with tenure
groups and service counts. Use correlation, Random Forest feature importance and validation comparison to
guide final feature set.

4. Preprocessing: Use ColumnTransformer to perform StandardScaler on numerical data and OneHotEncoder on
categorical data. Use scikit-learn Pipeline for combination of preprocessing and classification steps.

5. Model Training: Stratified Splitting for Training Testing Ratio of 80% 20%, and stratified five-fold
cross validation on the training data set. Comparing Models with Baseline.

6. Tuning hyperparameters: Apply GridSearchCV on potentially successful models and explore balanced class
weights. Choose the best setting mainly based on validation F1-score.

7. Final evaluation: Evaluate the selected model based on the accuracy, precision, recall, F1-score,
ROC-AUC, and confusion matrix metrics. Document the results in CSV files.

8. Application: Reproduce the chosen pipeline using the training data and configuration of the model, cache
it to Streamlit, and produce predictions on customer data.