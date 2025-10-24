import pandas as pd
import math
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def get_models():
    """Returns a dictionary of models to be trained."""
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1),
        "LightGBM": LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
    }

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Trains multiple models and returns their performance metrics."""
    models = get_models()
    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = math.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        trained_models[name] = model
        print(f"✅ {name} trained. R2 Score: {r2:.4f}")
        
    results_df = pd.DataFrame(results).sort_values(by="R2", ascending=False).reset_index(drop=True)
    return results_df, trained_models