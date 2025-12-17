import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix

DIRECTORIO_ACTUAL = os.path.dirname(os.path.abspath(__file__))
INPUT_FILE = os.path.join(DIRECTORIO_ACTUAL, "..", "data", "train_final.parquet")
ARTIFACTS_DIR = os.path.join(DIRECTORIO_ACTUAL, "..", "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def entrenar_modelo_blindado():
    print("--- INICIANDO ENTRENAMIENTO  ---")
    
    if not os.path.exists(INPUT_FILE):
        print("ERROR: No existe train_final.parquet")
        return
    
    print("1. Cargando datos...")
    df = pd.read_parquet(INPUT_FILE)
    
    X = df.drop(columns=['TARGET', 'SK_ID_CURR'])
    y = df['TARGET']
    
    print("2. Aplicando limpieza profunda...")
    
    X = X.fillna(0)
    
    X_numpy = X.values.astype(np.float32)
    
    print("   - Eliminando infinitos...")
    X_numpy = np.nan_to_num(X_numpy, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"3. Entrenando con {X_numpy.shape[0]} clientes...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_numpy, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("4. Entrenando Random Forest (Espere un momento)...")
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    print("\n--- RESULTADOS FINALES ---")
    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)
    print(f"AUC-ROC: {auc:.4f}")
    
    joblib.dump(model, os.path.join(ARTIFACTS_DIR, "modelo_riesgo.joblib"))
    joblib.dump(X.columns.tolist(), os.path.join(ARTIFACTS_DIR, "columnas.joblib"))
    
    print("EXITO: Modelo guardado en la carpeta artifacts")

if __name__ == "__main__":
    entrenar_modelo_blindado()