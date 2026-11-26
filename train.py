import argparse
import os
import joblib
import pandas as pd
import numpy as np
import mlflow
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

def train_pipeline():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default='rf')
    parser.add_argument('--n_estimators', type=int, default=100)
    parser.add_argument('--max_depth', type=int, default=6)
    args = parser.parse_args()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Calorie_Burning_Regression")

    with mlflow.start_run():
        df = pd.read_csv("data/Fitness.csv")
        df = df[df['Duration'] <= 150] # Remove 999 outliers
        df['Heart_Rate'] = df['Heart_Rate'].fillna(df['Heart_Rate'].median())
        df['Age'] = df['Age'].fillna(df['Age'].median())

        # Discretize Age
        df['Age_Group'] = pd.cut(df['Age'], bins=[0, 25, 45, 65, 120], labels=[1, 2, 3, 4]).astype(int)
        df = df.drop(columns=['Age', 'User_ID'])
        df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

        X = df[['Gender', 'Height', 'Weight', 'Duration', 'Heart_Rate', 'Age_Group']]
        y = df['Calories']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        model = RandomForestRegressor(n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42)
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)

        mlflow.log_params({"algorithm": "RandomForestRegressor", "n_estimators": args.n_estimators, "max_depth": args.max_depth})
        mlflow.log_metrics({"RMSE": rmse, "MAE": mae})

        os.makedirs("model", exist_ok=True)
        joblib.dump({"scaler": scaler, "model_type": "rf", "model": model}, "model/model.joblib")
        print(f"✅ Model trained successfully! RMSE: {rmse:.2f}")

if __name__ == "__main__":
    train_pipeline()
