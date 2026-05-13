import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

def plot_explained_variance(explained: np.ndarray, cum_explained: np.ndarray, save_path: str | None = None) -> None:
    """Genera y guarda el gráfico de varianza explicada."""
    plt.figure(figsize=(8, 5))
    components = np.arange(1, len(explained) + 1)
    
    plt.bar(components, explained, alpha=0.6, label='Varianza individual')
    plt.plot(components, cum_explained, marker='o', color='C1', label='Varianza acumulada')
    
    plt.xticks(components)
    plt.xlabel('Componente Principal')
    plt.ylabel('Proporción de Varianza')
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    plt.title('Varianza Explicada por Componente')
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()

def plot_pca_projection(X_pca: np.ndarray, target: pd.Series, save_path: str | None = None) -> None:
    """Genera proyección 2D o PairPlot dependiendo del número de componentes."""
    # Uso de duplicates='drop' para robustez frente a colisiones en bordes
    quartiles = pd.qcut(target, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'], duplicates='drop')
    
    columns = [f'PC{i+1}' for i in range(X_pca.shape[1])]
    proj_df = pd.DataFrame(X_pca, columns=columns)
    proj_df['Cuartil'] = quartiles.values

    if X_pca.shape[1] == 2:
        plt.figure(figsize=(8, 6))
        sns.scatterplot(data=proj_df, x='PC1', y='PC2', hue='Cuartil', palette='viridis', alpha=0.7)
        plt.title('Proyección PCA (2 componentes)')
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight')
        else:
            plt.show()
        plt.close()
    else:
        grid = sns.pairplot(proj_df, hue='Cuartil', palette='viridis', diag_kind='kde', plot_kws={'alpha': 0.6})
        grid.fig.suptitle(f'Matriz de Proyección PCA ({X_pca.shape[1]} componentes)', y=1.02)
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            # Solución al bug silencioso de Seaborn
            grid.fig.savefig(save_path, bbox_inches='tight')
        else:
            plt.show()
        plt.close(grid.fig)