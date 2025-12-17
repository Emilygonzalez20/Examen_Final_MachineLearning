import pandas as pd
import os

import pandas as pd
import os

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR = os.path.join(DIRECTORIO_ACTUAL, "..", "data")
OUTPUT_DIR = os.path.join(DIRECTORIO_ACTUAL, "..", "data")

print(f"Buscando archivos en: {os.path.abspath(INPUT_DIR)}")

def procesar_bureau():
    print("--- Procesando BUREAU (Creditos externos) ---")
    path = os.path.join(INPUT_DIR, "bureau.parquet")
    if not os.path.exists(path):
        print(f"No encontre {path}, saltando...")
        return

    df = pd.read_parquet(path)
    
    
    agg_dict = {
        'DAYS_CREDIT': ['min', 'max', 'mean'],        
        'DAYS_CREDIT_ENDDATE': ['max'],             
        'AMT_CREDIT_SUM': ['max', 'mean', 'sum'],     
        'AMT_CREDIT_SUM_DEBT': ['sum'],               
        'CNT_CREDIT_PROLONG': ['sum'],                
    }
    
    df_agg = df.groupby('SK_ID_CURR').agg(agg_dict)
    
    df_agg.columns = ['_'.join(col).upper() for col in df_agg.columns]
    df_agg.reset_index(inplace=True)
    
    output_path = os.path.join(OUTPUT_DIR, "bureau_agg.parquet")
    df_agg.to_parquet(output_path)
    print(f"Guardado: {output_path} (Filas: {len(df_agg)})")

def procesar_previous_app():
    print("\n--- Procesando PREVIOUS APPLICATION (Solicitudes pasadas) ---")
    path = os.path.join(INPUT_DIR, "previous_application.parquet")
    if not os.path.exists(path):
        print(f"No encontre {path}, saltando...")
        return

    df = pd.read_parquet(path)
    
    df['APP_CREDIT_PERC'] = df['AMT_APPLICATION'] / df['AMT_CREDIT']
    
    agg_dict = {
        'AMT_ANNUITY': ['max', 'mean'],
        'AMT_APPLICATION': ['min', 'mean'],
        'AMT_CREDIT': ['min', 'mean'],
        'APP_CREDIT_PERC': ['min', 'max', 'mean'],
        'cnt_payment': ['mean', 'sum'] # Cantidad de pagos
    }
    
    df.columns = [c.upper() for c in df.columns] 
    
    agg_dict_upper = {k.upper(): v for k, v in agg_dict.items()}

    df_agg = df.groupby('SK_ID_CURR').agg(agg_dict_upper)
    df_agg.columns = ['PREV_' + '_'.join(col).upper() for col in df_agg.columns]
    df_agg.reset_index(inplace=True)
    
    output_path = os.path.join(OUTPUT_DIR, "prev_agg.parquet")
    df_agg.to_parquet(output_path)
    print(f"Guardado: {output_path} (Filas: {len(df_agg)})")

if __name__ == "__main__":
    procesar_bureau()
    procesar_previous_app()