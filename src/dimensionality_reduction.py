import os
import joblib
import pandas as pd
import numpy as np
from typing import Tuple
from sklearn.decomposition import PCA

def apply_pca(X_scaled: pd.DataFrame, 
            n_components: int | float | None = None,
            model_path: str | None = None) -> Tuple[PCA, np.ndarray]:
    """
    Ajusta un modelo PCA de forma reproducible. 
    Guarda el modelo si se especifica un path.
    """
    if n_components is not None and isinstance(n_components, float) and n_components < 1:
        pca = PCA(n_components=n_components, svd_solver='full', random_state=42)
    else:
        pca = PCA(n_components=n_components, random_state=42)
        
    X_pca = pca.fit_transform(X_scaled)
    
    if model_path:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(pca, model_path)
        print(f"[Modelado] PCA guardado exitosamente en: {model_path}")
    
    return pca, X_pca

def get_pca_loadings(pca_model: PCA, feature_names: pd.Index) -> pd.DataFrame:
    """Extrae los loadings del modelo PCA."""
    n_components = pca_model.components_.shape[0]
    columns = [f'PC{i+1}' for i in range(n_components)]
    
    loadings = pd.DataFrame(
        pca_model.components_.T, 
        index=feature_names, 
        columns=columns
    )
    return loadings

def get_explained_variance(pca_model: PCA) -> Tuple[np.ndarray, np.ndarray]:
    """Retorna la varianza individual y acumulada."""
    explained = pca_model.explained_variance_ratio_
    cum_explained = np.cumsum(explained)
    return explained, cum_explained