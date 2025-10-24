import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.data_handler import load_data, preprocess_data, split_and_scale_data
from src.model_trainer import train_and_evaluate_models, get_models
from src.visuals import plot_model_comparison, plot_actual_vs_predicted, plot_feature_importance

# --- CONFIGURATION ---
RAW_DATA_PATH = 'data/raw/ml_summary_all_years.csv'
PROCESSED_DATA_DIR = 'data/processed'
RESULTS_DIR = 'results'

def main():
    """Main function to run the entire ML pipeline."""
    
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # --- Stage 1: Evaluation to Find the Best Model ---
    print("--- Stage 1: Evaluating models to find the best one ---")
    
    df = load_data(RAW_DATA_PATH)
    X, y = preprocess_data(df)
    
    X_train_scaled, X_test_scaled, y_train, y_test = split_and_scale_data(X, y)

    results_df, trained_models = train_and_evaluate_models(
        X_train_scaled, X_test_scaled, y_train, y_test
    )
    
    print("\n--- Model Performance Summary (Scores on Unseen Test Data) ---")
    print(results_df)
    results_df.to_csv(f'{RESULTS_DIR}/model_performance.csv', index=False)
    print(f"\nModel performance scores saved to {RESULTS_DIR}/model_performance.csv")

    best_model_name = results_df.loc[0, 'Model']
    best_model = trained_models[best_model_name]
    
    plot_model_comparison(results_df)
    
    best_model_predictions = best_model.predict(X_test_scaled)
    plot_actual_vs_predicted(y_test, best_model_predictions, best_model_name)
    
    # Plot feature importance for the best model
    plot_feature_importance(best_model, X_train_scaled.columns, best_model_name)

    # --- Stage 2: Retrain the Best Model on the Full Dataset ---
    print("\n--- Stage 2: Retraining the best model on the ENTIRE dataset ---")
    
    final_model = get_models()[best_model_name]
    
    full_data_scaler = StandardScaler()
    # Use the original feature DataFrame X to fit the scaler
    X_scaled_full = pd.DataFrame(full_data_scaler.fit_transform(X), columns=X.columns)
    
    print(f"Retraining {best_model_name} on all {len(X)} data points...")
    final_model.fit(X_scaled_full, y)
    print("✅ Final model trained successfully.")

    final_model_path = f'{PROCESSED_DATA_DIR}/final_model.pkl'
    joblib.dump(final_model, final_model_path)
    
    final_scaler_path = f'{PROCESSED_DATA_DIR}/final_scaler.pkl'
    joblib.dump(full_data_scaler, final_scaler_path)
    
    print(f"\n🏆 Final production-ready model saved to: {final_model_path}")
    print(f"   Scaler for this model saved to: {final_scaler_path}")


if __name__ == '__main__':
    main()