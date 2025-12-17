import pandas as pd
import os
import numpy as np

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(DIRECTORIO_ACTUAL, "..", "data")
OUTPUT_DIR = os.path.join(DIRECTORIO_ACTUAL, "..", "data")

def crear_dataset_final():
    print("--- INICIANDO FUSION DE DATOS ---")
    
    path_app = os.path.join(INPUT_DIR, "application_train.parquet")
    
    if not os.path.exists(path_app):
        print(f" ERROR: No encuentro '{path_app}'.")
        print(" Asegurate de haber renombrado 'application_.parquet' a 'application_train.parquet'")
        return

    print("1. Cargando tabla principal...")
    df = pd.read_parquet(path_app)

    print("2. Cargando tablas agregadas...")
    try:
        bureau_agg = pd.read_parquet(os.path.join(INPUT_DIR, "bureau_agg.parquet"))
        prev_agg = pd.read_parquet(os.path.join(INPUT_DIR, "prev_agg.parquet"))
    except FileNotFoundError:
        print(" Error: Faltan los archivos _agg.parquet. ¿Seguro que features.py terminó bien?")
        return

    print(f"   Filas iniciales: {len(df)}")
    df = df.merge(bureau_agg, on='SK_ID_CURR', how='left')
    df = df.merge(prev_agg, on='SK_ID_CURR', how='left')
    print("   + Tablas unidas correctamente.")

    print("4. Limpiando nulos y nombres de columnas...")
    columnas_numericas = df.select_dtypes(include=[np.number]).columns
    df[columnas_numericas] = df[columnas_numericas].fillna(0)
    
    df = pd.get_dummies(df, drop_first=True)
    
    import re
    df = df.rename(columns = lambda x:re.sub('[^A-Za-z0-9_]+', '', x))

    path_final = os.path.join(OUTPUT_DIR, "train_final.parquet")
    df.to_parquet(path_final)
    print(f"  Dataset listo para entrenar: {path_final}")
    print(f"   Dimensiones finales: {df.shape}")

if __name__ == "__main__":
    crear_dataset_final()