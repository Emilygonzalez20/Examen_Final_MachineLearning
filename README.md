# Predicción de Riesgo de Incumplimiento de Crédito 

## Descripción del Proyecto
Este proyecto implementa una solución de Machine Learning para predecir la probabilidad de que un cliente no pague su crédito (Default Risk). Se utiliza una arquitectura de microservicios basada en CRISP-DM.

##  Estructura del Proyecto
El código sigue el estándar CRISP-DM:
- 01_data_understanding: Análisis exploratorio (EDA).
- 02_data_preparation: Scripts de ingeniería de características y unión de tablas (Bureau + Previous App).
- 03_modeling: Entrenamiento del modelo (Random Forest con manejo de desbalance).
- 04_evaluation: Métricas y reportes.
- 05_deployment: API REST desarrollada en Flask.
- artifacts`: Modelos entrenados (.joblib).

##  Instrucciones de Ejecución

### 1. Preparación de Datos
Ejecutar los scripts de limpieza e ingeniería de características:
```bash
python 02_data_preparation/features.py
python 02_data_preparation/merge.py

### 2. Entrenamiento del Modelo
```bash
python 03_modeling/train.py
# El modelo final obtendrá un AUC-ROC superior a 0.70

### 3. Despliegue de la API
cd 05_deployment
python api.py
http://127.0.0.1:5000/

###Tecnologias utilizadas : 
Python 3.10+
Pandas / Numpy
Scikit-Learn (Random Forest)
Flask (API)