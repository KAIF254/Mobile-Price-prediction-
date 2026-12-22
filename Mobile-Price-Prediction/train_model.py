import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


def main():
    df = pd.read_csv("mobile_data.csv").drop_duplicates()
    X = df.drop(columns=["price_inr"])
    y = df["price_inr"]

    num_cols = [
        "ram_gb",
        "storage_gb",
        "battery_mah",
        "screen_size_in",
        "rear_camera_mp",
        "front_camera_mp",
        "refresh_rate_hz",
    ]
    cat_cols = ["brand", "processor", "support_5g", "os"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = {}
    best_name = None
    best_rmse = float("inf")
    best_pipeline = None

    for name, reg in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        mse = mean_squared_error(y_test, preds)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_test, preds)

        results[name] = {
            "mae": round(float(mae), 2),
            "mse": round(float(mse), 2),
            "rmse": round(rmse, 2),
            "r2": round(float(r2), 4),
        }
        print(f"{name}: MAE=₹{mae:,.2f} | RMSE=₹{rmse:,.2f} | R2={r2:.4f}")

        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipeline = pipe

    artifact = {
        "pipeline": best_pipeline,
        "best_model_name": best_name,
        "metrics": results,
        "feature_options": {
            "brand": sorted(df["brand"].unique().tolist()),
            "processor": sorted(df["processor"].unique().tolist()),
            "support_5g": ["Yes", "No"],
            "os": sorted(df["os"].unique().tolist()),
            "ram_gb": sorted(df["ram_gb"].unique().tolist()),
            "storage_gb": sorted(df["storage_gb"].unique().tolist()),
            "battery_mah": sorted(df["battery_mah"].unique().tolist()),
            "refresh_rate_hz": sorted(df["refresh_rate_hz"].unique().tolist()),
        },
    }

    joblib.dump(artifact, "mobile_price_model.pkl")
    print(f"Saved best model ({best_name}) to mobile_price_model.pkl")


if __name__ == "__main__":
    main()
