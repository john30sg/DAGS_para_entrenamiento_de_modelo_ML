from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import pandas as pd
import joblib
import os

def process_input(**kwargs):
    # Leer y procesar datos de entrada
    base_path = '/home/jasg/machine_learning/mlops-14/Parte 2 Luis Aybar/Modulo 5/Asignación Airflow/inputs'
    X_test = pd.read_csv(os.path.join(base_path, 'xtest.csv'))
    with open(os.path.join(base_path, 'selected_features.csv'), 'r') as f:
        features = [line.strip() for i, line in enumerate(f) if i > 0]
    X_test_selected = X_test[features]
    X_test_selected.to_csv(os.path.join(base_path, 'xtest_processed.csv'), index=False)

def predict_model(**kwargs):
    base_path = '/home/jasg/machine_learning/mlops-14/Parte 2 Luis Aybar/Modulo 5/Asignación Airflow/inputs'
    X_test = pd.read_csv(os.path.join(base_path, 'xtest_processed.csv'))
    model = joblib.load(os.path.join(base_path, 'linear_regression.joblib'))
    predictions = model.predict(X_test)
    pd.DataFrame(predictions, columns=['prediction']).to_csv(os.path.join(base_path, 'predictions.csv'), index=False)

default_args = {
    'owner': 'airflow',
    'start_date': datetime(2024, 1, 1),
    'retries': 1
}

dag = DAG(
    'predict_linear_regression_model',
    default_args=default_args,
    description='Predice usando un modelo de regresión lineal entrenado',
    schedule_interval=None,
    catchup=False
)

process_task = PythonOperator(
    task_id='process_input',
    python_callable=process_input,
    dag=dag
)
predict_task = PythonOperator(
    task_id='predict_model',
    python_callable=predict_model,
    dag=dag
)

process_task >> predict_task
