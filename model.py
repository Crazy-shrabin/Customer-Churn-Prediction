from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


def train_model(X_train, y_train, model):
    numerical_cols = X_train.select_dtypes(include='number').columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object', 'string', 'category', 'bool']).columns.tolist()

    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ])

    pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('model', clone(model))
    ])

    pipeline.fit(X_train, y_train)
    return pipeline

def predict_churn(pipeline, customer_data):
    predictions = pipeline.predict(customer_data)
    return predictions