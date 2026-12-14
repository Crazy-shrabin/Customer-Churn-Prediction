python 3.14.10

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




Macgine Learning Models
model and purposes:
Dummy Classifier        -->     Baseline for comparison
Logistic Regression     -->     Linear classifier
Decision Tree           -->     Rule based classificatin
Rendom Forest           -->     Ensemble of decision trees
K nearest neighbors     -->     Similarity-based classification
support vector machine  -->     Classification using decsion boundaries




Model Evaluation
The F1 score is used for the selection criteria due to class imbalance. The recall criterion is based on the
number of actual churn customers that have been identified, and the precision is about how accurate the
predictions of churn customers are.

Name of the final model and test evaluation metrics are recorded
in final_test_results.csv (available in final_evaluation_results.csv as well if the notebook runs it).
Winning algorithm configuration is saved in model_config.json file. Do not make assumptions about any
particular winning algorithm or accuracy score – check the above-mentioned files for exact results.





Installation and usage
Open a terminal in the project directory and install the required libraries:

python -m pip install numpy pandas matplotlib seaborn scikit-learn streamlit jupyter




Run the notebook:
Open the main.ipynb file using VS Code or Jupyter Notebook. Execute each cell in order using the original
Telco dataset. Ensure that the path to the dataset in the notebook is correctly pointing to the right file.
Train the model and save the files training_data.csv and model_config.json.

Launch the web application:
Make sure app.py, model.py, training_data.csv, and model_config.json are in the same project
directory. From that directory, run:

python -m streamlit run app.py

Open http://localhost:8501 in your browser (or the local URL displayed in the terminal).

Make a prediction:
1. Enter customer demographic information.
2. Select subscription and service details.
3. Enter contract, payment, and billing information.
4. Click Predict Churn.
5. Review the predicted churn status, estimated probability (if supported by the classifier), and retention recommendations.

Application features:
- Three-column customer input interface
- Conditional service inputs and billing consistency checks
- Automatic tenure grouping and service-count calculation
- Alignment with selected model input features
- Cached model training with st.cache_resource
- Churn status and estimated probability, where supported
- Rule-based customer retention recommendations




The app trains the model again using the exported training dataset if the cache is loaded for the
first time. The app will not need a serialized model file or joblib. If there are any changes in
the exported data or settings, clear the cache or restart the app.



Limitations:
- The model was developed using one historical telecommunications dataset and may not generalize to other companies or future customers.
- Class imbalance can make accuracy alone misleading.
- Initial model training also displayed test-set accuracy. The final test results should therefore not be described as a completely untouched independent evaluation, especially if earlier test scores influenced decisions.
- Feature selection and tuning use validation data; the resulting validation scores may be optimistic.
- Estimated churn probabilities may not be calibrated, especially when class weights are used. Some classifiers do not support probability estimates in their current configuration.
- Retention recommendations are predefined business rules, not proven causal effects or guaranteed ways to prevent churn.
- Tenure input is restricted to the dataset's observed range of 0–72 months.
- The application is intended as an educational demonstration, not an automated production decision system.



Future improvements:
- Evaluate on a fresh independent dataset.
- Improve probability calibration and decision-threshold selection.
- Add feature-level prediction explanations.
- Add batch prediction through CSV uploads.
- Add automated tests for input validation and feature engineering.
- Monitor model performance and fairness over time.


Author: 
Bibek Parajuli
    project planning & architecture
    logical thinking and problem solving
    executing and implementation
    data processing and analyzing
    model experimenting and decision making
    testing and project development

Chatgpt: syntax writer.