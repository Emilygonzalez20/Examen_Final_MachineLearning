from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os
import numpy as np

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "artifacts", "modelo_riesgo.joblib")
COLS_PATH = os.path.join(BASE_DIR, "..", "artifacts", "columnas.joblib")

model = None
model_columns = None

def load_model():
    """Carga el modelo y las columnas al iniciar la app"""
    global model, model_columns
    try:
        model = joblib.load(MODEL_PATH)
        model_columns = joblib.load(COLS_PATH)
        print(" Modelo y columnas cargados correctamente.")
    except Exception as e:
        print(f" Error cargando el modelo: {e}")

@app.route('/')
def home():
    """Página de inicio para verificar que la API vive"""
    return "<h1>API de Riesgo de Crédito Activa </h1><p>Usa /evaluate_risk para predecir.</p>"

@app.route('/evaluate_risk', methods=['POST'])
def predict():
    """Recibe datos del cliente y devuelve la predicción"""
    try:
        if not model:
            return jsonify({'error': 'El modelo no está cargado'}), 500

        json_data = request.get_json()
        
        if isinstance(json_data, dict):
            json_data = [json_data]
            
        df_input = pd.DataFrame(json_data)
        
        df_final = pd.DataFrame(columns=model_columns)
        
        for col in df_input.columns:
            if col in df_final.columns:
                df_final[col] = df_input[col]
        
        df_final = df_final.fillna(0) 
        
        probabilidad = model.predict_proba(df_final)[:, 1][0]
        
        decision = "RECHAZAR" if probabilidad > 0.50 else "APROBAR"
        
        resultado = {
            'probabilidad_impago': float(round(probabilidad, 4)),
            'decision_sugerida': decision,
            'mensaje': f"El cliente tiene un {probabilidad:.1%} de riesgo."
        }
        
        return jsonify(resultado)

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)