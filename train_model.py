import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

def main():
    print("Loading dataset...")
    df = pd.read_csv('Digital_Payment_Fraud_Detection_Dataset.csv')

    print("Preprocessing data...")
    # Drop irrelevant columns
    df = df.drop(['transaction_id', 'user_id'], axis=1)

    # Separate features and target
    X = df.drop('fraud_label', axis=1)
    y = df['fraud_label']

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    # Convert categorical columns using LabelEncoder
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Handling imbalance using SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_resampled)

    print("Training RandomForest model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_scaled, y_train_resampled)

    # Validate model quickly
    X_test_scaled = scaler.transform(X_test)
    acc = rf_model.score(X_test_scaled, y_test)
    print(f"Model validation accuracy: {acc:.4f}")

    print("Saving model and preprocessors...")
    model_data = {
        'model': rf_model,
        'scaler': scaler,
        'encoders': encoders,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
        'feature_names': X.columns.tolist()
    }
    
    joblib.dump(model_data, 'fraud_detection_model.pkl')
    print("Model saved successfully as fraud_detection_model.pkl")

if __name__ == "__main__":
    main()
