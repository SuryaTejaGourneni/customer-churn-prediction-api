import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


DATA_PATH = "data/churn.csv"
TARGET = "Churn"
ARTIFACTS_DIR = "artifacts"

def run_training():
    print(" Starting ML Training Pipeline...")
    df = pd.read_csv(DATA_PATH)
    
    
    if 'customerID' in df.columns: df = df.drop(columns=['customerID'])
    df = df.dropna()

    X = df.drop(columns=[TARGET])
    y = df[TARGET].apply(lambda x: 1 if str(x).lower() in ['yes', '1', 'true'] else 0)

    
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    
    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)
    ])

    
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🏋️  Training Model...")
    model_pipeline.fit(X_train, y_train)

    
    preds = model_pipeline.predict(X_test)
    probs = model_pipeline.predict_proba(X_test)[:, 1]
    print(f"\n Model Trained. ROC-AUC Score: {roc_auc_score(y_test, probs):.2f}")
    print("\nClassification Report:\n", classification_report(y_test, preds))

    
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    joblib.dump(model_pipeline, f"{ARTIFACTS_DIR}/churn_model.joblib")
    joblib.dump(X.columns.tolist(), f"{ARTIFACTS_DIR}/feature_names.joblib")
    print(f"💾 Model saved to {ARTIFACTS_DIR}/")

if __name__ == "__main__":
    run_training()
