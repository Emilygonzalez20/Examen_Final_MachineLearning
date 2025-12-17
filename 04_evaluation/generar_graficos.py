import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuración
DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(DIRECTORIO_ACTUAL, "..", "data", "train_final.parquet")

def hacer_graficos_bonitos():
    print("---  GENERANDO GRAFICOS PARA LA PPT ---")
    
    if not os.path.exists(INPUT_FILE):
        print("Error: No encuentro train_final.parquet")
        return
    df = pd.read_parquet(INPUT_FILE)

    plt.figure(figsize=(8, 5))
    ax = sns.countplot(x='TARGET', data=df, palette='viridis')
    plt.title('Desafío Principal: Desbalance de Clases', fontsize=14)
    plt.xlabel('Estado (0: Paga, 1: No Paga)', fontsize=12)
    plt.ylabel('Cantidad de Clientes', fontsize=12)
    
    
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', (p.get_x() + 0.3, p.get_height() + 1000))
    
    plt.savefig('grafico_desbalance.png')
    print(" Guardado: grafico_desbalance.png (Pon este en la Diapo de Preprocesamiento)")
    
    cols_interes = ['TARGET', 'EXT_SOURCE_2', 'DAYS_BIRTH', 'AMT_INCOME_TOTAL']
    cols_existentes = [c for c in cols_interes if c in df.columns]
    
    if len(cols_existentes) > 1:
        plt.figure(figsize=(8, 6))
        sns.heatmap(df[cols_existentes].corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Correlación de Variables Clave', fontsize=14)
        plt.savefig('grafico_correlacion.png')
        print(" Guardado: grafico_correlacion.png (Opcional para Análisis)")

if __name__ == "__main__":
    hacer_graficos_bonitos()