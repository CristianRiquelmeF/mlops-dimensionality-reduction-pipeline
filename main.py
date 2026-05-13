import logging
import os
import sys
from src.etl import extract_data, transform_data, load_data_for_modeling
from src.dimensionality_reduction import apply_pca, get_pca_loadings, get_explained_variance
from src.visualization import plot_explained_variance, plot_pca_projection

# --- Configuración de Logging ---
# Configura el logger para que escriba tanto en consola como en un archivo
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout), # Salida a terminal
        logging.FileHandler("pipeline_execution.log", mode='a') # Registro histórico en archivo
    ]
)

logger = logging.getLogger(__name__)

def main():
    logger.info("Iniciando Pipeline de Machine Learning (PCA)...")
    
    try:
        # 1. Pipeline de Datos (ETL)
        logger.info("EJECUTANDO FASE: ETL (Extracción, Transformación y Carga)")
        raw_path = extract_data()
        
        # El proceso de transformación ahora previene el Data Leakage
        train_path, test_path = transform_data(raw_path)
        X_train_scaled, y_train = load_data_for_modeling(train_path)
        logger.info(f"Datos cargados exitosamente desde {train_path}")

        # 2. Modelo de Producción (Optimización de Varianza)
        # El objetivo es el 85%, lo que suele resultar en 5 componentes para capturar el 90.2%
        logger.info("EJECUTANDO FASE: Modelado PCA de Producción (Varianza Objetivo: 85%)")
        pca_prod, X_pca_prod = apply_pca(
            X_train_scaled, 
            n_components=0.85, 
            model_path="models/pca_produccion.pkl"
        )
        
        _, cum_prod = get_explained_variance(pca_prod)
        logger.info(f"Modelo de producción ajustado con {pca_prod.n_components_} componentes.")
        logger.info(f"Varianza total explicada: {cum_prod[-1]*100:.2f}%")
        
        
        # 2.1 Análisis de Loadings (Interpretabilidad del Modelo)
        logger.info("EJECUTANDO FASE: Análisis de Loadings del PCA de Producción")

        loadings = get_pca_loadings(pca_prod, X_train_scaled.columns)

        # Mostrar solo las primeras 3 componentes para interpretación
        top_3_loadings = loadings.iloc[:, :3].round(3)

        logger.info("Loadings (Primeras 3 Componentes Principales):\n%s", top_3_loadings)

        # Variables más influyentes en PC1 (por magnitud)
        top_pc1 = (
            loadings["PC1"]
            .abs()
            .sort_values(ascending=False)
            .head(3)
        )

        logger.info("Top 3 variables más influyentes en PC1:\n%s", top_pc1)

        # Persistir loadings como artefacto analítico
        os.makedirs("outputs", exist_ok=True)
        loadings.to_csv("outputs/loadings_pca_produccion.csv")

        logger.info("Loadings exportados a outputs/loadings_pca_produccion.csv")

        # 3. Modelo de Visualización (2D)
        # Forzamos 2 componentes para el análisis visual. Captura ~48.9% de varianza
        logger.info("EJECUTANDO FASE: Modelado PCA Analítico (2 componentes)")
        pca_viz, X_pca_viz = apply_pca(
            X_train_scaled, 
            n_components=2,
            model_path="models/pca_visualizacion.pkl"
        )

        # 4. Generación de Artefactos Visuales
        logger.info("EJECUTANDO FASE: Generación de visualizaciones")
        
        # Gráfico de varianza acumulada
        plot_explained_variance(
            pca_prod.explained_variance_ratio_, 
            cum_prod, 
            save_path="outputs/figures/varianza_acumulada.png"
        )
        
        # Matriz multidimensional para el modelo de producción
        plot_pca_projection(
            X_pca_prod, 
            y_train, 
            save_path="outputs/figures/matriz_proyeccion_5d.png"
        )
        
        # Proyección clásica 2D
        plot_pca_projection(
            X_pca_viz, 
            y_train, 
            save_path="outputs/figures/proyeccion_2d.png"
        )

        logger.info("Pipeline completado con éxito. Todos los artefactos han sido persistidos.")

    except Exception as e:
        # El uso de logger.error permite capturar el stack trace completo si algo falla
        logger.error(f"Error crítico en el pipeline: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()