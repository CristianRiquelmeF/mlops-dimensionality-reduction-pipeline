import os
import joblib
import pandas as pd
from typing import Tuple
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def extract_data(raw_path: str = "data/raw/california_housing.csv") -> str:
    """Extrae los datos y los guarda en su formato crudo (Raw)."""
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    
    data = fetch_california_housing(as_frame=True)
    df = data.frame.copy()
    
    df.to_csv(raw_path, index=False)
    print(f"[ETL] Datos crudos extraídos y guardados en: {raw_path}")
    return raw_path

def transform_data(raw_path: str = "data/raw/california_housing.csv", 
                train_path: str = "data/processed/train_scaled.csv",
                test_path: str = "data/processed/test_scaled.csv",
                scaler_path: str = "models/scaler.pkl") -> Tuple[str, str]:
    """
    Separa en Train/Test para evitar Data Leakage, aplica estandarización 
    y guarda los datasets procesados y el modelo Scaler.
    """
    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    
    df = pd.read_csv(raw_path)
    
    # Separación explícita de features y target
    X = df.drop(columns=['MedHouseVal'])
    y = df['MedHouseVal']
    
    # Train-Test Split (Data Leakage prevention)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Escalamiento ajustando SOLO en Train
    scaler = StandardScaler()
    X_train_scaled_array = scaler.fit_transform(X_train)
    X_test_scaled_array = scaler.transform(X_test)
    
    X_train_scaled = pd.DataFrame(X_train_scaled_array, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled_array, columns=X.columns)
    
    # Reconstrucción para persistencia
    df_train = X_train_scaled.copy()
    df_train['MedHouseVal'] = y_train.values
    
    df_test = X_test_scaled.copy()
    df_test['MedHouseVal'] = y_test.values
    
    # Guardar datos y el scaler (MLOps practice)
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    joblib.dump(scaler, scaler_path)
    
    print(f"[ETL] Transformación finalizada. Scaler guardado en: {scaler_path}")
    return train_path, test_path

def load_data_for_modeling(train_path: str = "data/processed/train_scaled.csv") -> Tuple[pd.DataFrame, pd.Series]:
    """Carga los datos de entrenamiento procesados para el modelo PCA."""
    df = pd.read_csv(train_path)
    
    X_train_scaled = df.drop(columns=['MedHouseVal'])
    y_train = df['MedHouseVal']
    
    return X_train_scaled, y_train
