import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def load_data(file_path):
    """Loads the dataset from a CSV file."""
    print(f"Loading data from {file_path}...")
    return pd.read_csv(file_path)

def preprocess_data(df):
    """
    Cleans data, engineers new features, and defines the final feature set and target.
    """
    print("Preprocessing data with feature engineering...")
    
    # --- Basic Cleaning ---
    # Drop rows where the target 'TyreLife' or the crucial 'Compound' feature is missing
    df.dropna(subset=['TyreLife', 'Compound'], inplace=True)
    
    # --- Outlier Filtering ---
    # Remove stints less than 3 laps, as they are likely not due to natural wear
    df = df[df['TyreLife'] >= 3].copy()
    print(f"Data shape after cleaning and outlier filtering: {df.shape}")

    # --- Feature Engineering ---
    # 1. One-Hot Encode the 'Compound' categorical feature
    compound_dummies = pd.get_dummies(df['Compound'], prefix='Compound', drop_first=True)
    
    # 2. Define the final set of numeric features to use
    numeric_features = df[['TrackTemp', 'AirTemp', 'Humidity', 'WindSpeed', 'Rainfall', 'LapNumber']]
    
    # 3. Combine numeric features with the new encoded compound features
    X = pd.concat([numeric_features, compound_dummies], axis=1)
    
    # Fill any remaining missing values in features with the median
    X.fillna(X.median(), inplace=True)
    
    y = df['TyreLife']
    
    print(f"Final features being used: {X.columns.tolist()}")
    
    return X, y

def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """Splits data and scales the features."""
    print("Splitting and scaling data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    scaler = StandardScaler()
    # Create scaled DataFrames to preserve column names for feature importance plots
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)
    
    # Save the scaler for future use
    joblib.dump(scaler, 'data/processed/scaler.pkl')
    print("Scaler saved to data/processed/scaler.pkl")
    
    return X_train_scaled, X_test_scaled, y_train, y_test