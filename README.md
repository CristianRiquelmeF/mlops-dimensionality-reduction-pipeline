# Pipeline de MLOps: Análisis Multidimensional y PCA (California Housing)

Este proyecto implementa una arquitectura profesional para la reducción de dimensionalidad mediante el **Análisis de Componentes Principales (PCA)**, utilizando el dataset de *California Housing*. 

A diferencia de los enfoques tradicionales basados en un único script exploratorio, este repositorio adopta prácticas de **Data Engineer y MLOps**, asegurando robustez técnica, prevención de fuga de datos (*data leakage*), trazabilidad de ejecución y extracción automatizada de *insights* analíticos.

## Características Arquitectónicas
* **Modularización de Responsabilidades:** Separación estricta en capas de Extracción/Transformación (ETL), Modelado Matemático y Visualización.
* **Prevención de Data Leakage:** Implementación de particionamiento (`train_test_split`) previo a la estandarización para garantizar que el transformador no aprenda de datos futuros.
* **PCA Dinámico y Dual:** 
  * Un modelo de visualización (2 componentes) para interpretabilidad gráfica.
  * Un modelo de producción que determina dinámicamente el número de componentes (5 PCs) para superar un umbral de retención de varianza del 85%.
* **Trazabilidad y Auditoría:** Sistema de `logging` integral que registra cada fase del pipeline en la consola y en un archivo histórico (`.log`).
* **Automatización de Insights:** Extracción programática de las variables más influyentes por componente y persistencia de la matriz de *loadings* en formato CSV.

## Estructura del Proyecto

```text
analisis-pca/
├── data/
│   ├── raw/                 # Datos originales inmutables
│   └── processed/           # Datasets estandarizados (Train/Test Split)
├── models/                  # Artefactos serializados (scaler.pkl, pca_produccion.pkl)
├── notebooks/
│   └── eda.ipynb            # Análisis Exploratorio de Datos (Documentación)
├── outputs/
│   ├── figures/             # Artefactos visuales (Matrices 5D, Varianza)
│   └── loadings_pca...csv   # Matriz de pesos matemáticos exportada para auditoría
├── src/                     # Código fuente modular
│   ├── __init__.py
│   ├── etl.py               # Lógica de extracción y preprocesamiento
│   ├── dimensionality_reduction.py # Algoritmos de Machine Learning
│   └── visualization.py     # Capa de generación de gráficos estáticos
├── requirements.txt         # Dependencias
├── pipeline_execution.log   # Historial automático de ejecución del sistema
├── main.py                  # Orquestador principal
└── README.md                # Documentación técnica
```


## Análisis de Resultados y Tipología de Datos
1. **Naturaleza de los Datos y Preprocesamiento**

El dataset presenta un desafío analítico al combinar métricas espaciales (grados geográficos), demográficas (conteos masivos) y socioeconómicas (escalas reducidas). La aplicación estricta de StandardScaler sobre el set de entrenamiento fue vital; sin ella, el algoritmo habría asignado erróneamente la varianza a la variable Population por su magnitud, en lugar de identificar las correlaciones subyacentes reales.

2. **Optimización de la Dimensionalidad**

El pipeline automatizado determinó que 5 Componentes Principales son óptimas para capturar el 90.2% de la información original. Descartar las últimas 3 dimensiones elimina el "ruido" marginal, optimizando la geometría del dataset para algoritmos predictivos más eficientes computacionalmente.

![alt text](outputs/figures/varianza_acumulada.png)


3. **Descomposición de las Estructuras Latentes (Loadings)**

La extracción automatizada de loadings permite traducir los vectores matemáticos en dinámicas socioespaciales:

**PC1** (Dimensión Geo-Estructural): El log del sistema identificó automáticamente a Latitude (0.567), Longitude (-0.533) y AveRooms (0.446) como las variables de mayor impacto. Este vector condensa la franja costera frente al interior de California, demostrando que la geografía dictamina la tipología de construcción.

**PC2** (Estratificación y Confort): Liderada por AveRooms (0.540) y AveBedrms (0.494) junto a MedInc. Es un indicador puro de estatus socioeconómico y amplitud habitacional, independiente de la latitud.

**PC3** (Dinámica de Urbanización): Contrasta positivamente la población (Population: 0.654) y penaliza la antigüedad (HouseAge: -0.619), separando nítidamente los nuevos desarrollos urbanos masivos de los barrios históricos.


4. **Interpretación Geométrica (Matriz 5D)**

La visualización matricial (PairPlot) revela que el mercado inmobiliario obedece a interacciones complejas:

El Gradiente de Valor: Los cuartiles del precio de la vivienda (MedHouseVal) no forman clústeres herméticos, sino un espectro fluido. Las propiedades evolucionan orgánicamente en el espacio dimensional, confirmando que el PCA preserva la jerarquía económica original.

Heterocedasticidad (Estructuras en "V"): Las proyecciones cruzadas muestran formas de abanico. A medida que aumenta el estatus socioeconómico, la dispersión geométrica se expande. Esta no linealidad sugiere que algoritmos basados en árboles (ej. Random Forest) tendrán un rendimiento superior a una regresión lineal clásica en futuras fases de predicción.


## Instalación y Reproducción

**Clonar el repositorio:**

```bash
git clone [https://github.com/tu-usuario/california-housing-pca.git](https://github.com/tu-usuario/california-housing-pca.git)
cd california-housing-pca
```

**Configurar el entorno e instalar dependencias:**

```bash
python -m venv venv
source venv/bin/activate  # En Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

**Ejecutar el Orquestador:**

```bash
python main.py
```

El sistema documentará la ejecución en consola y generará los artefactos en las carpetas models/ y outputs/.

---


