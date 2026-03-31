from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.email import EmailOperator
from datetime import datetime
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
import os

def train_model(**kwargs):
    # Cargar datos
    base_path = '/home/jasg/machine_learning/mlops-14/Parte 2 Luis Aybar/Modulo 5/Asignación Airflow/inputs'
    X_train = pd.read_csv(os.path.join(base_path, 'xtrain.csv'))
    y_train = pd.read_csv(os.path.join(base_path, 'ytrain.csv'))
    # Entrenar modelo
    model = LinearRegression()
    model.fit(X_train, y_train.values.ravel())
    # Guardar modelo
    joblib.dump(model, os.path.join(base_path, 'linear_regression.joblib'))

def on_failure_callback(context):
    # Callback para fallo
    return EmailOperator(
        task_id='send_failure_email',
        to='john30sandoval@gmail.com',
        subject=f'Entrenamiento fallido - {context["ds"]}',
        html_content=f'El entrenamiento del modelo falló. Fecha de ejecución: {context["ds"]}.',
    ).execute(context=context)

def on_success_callback(context):
    # Callback para éxito
    return EmailOperator(
        task_id='send_success_email',
        to='john30sandoval@gmail.com',
        subject=f'Entrenamiento exitoso - {context["ds"]}',
        html_content=f'El entrenamiento del modelo fue exitoso. Fecha de ejecución: {context["ds"]}.',
    ).execute(context=context)

default_args = {
    'owner': 'airflow',
    'start_date': datetime(2025, 1, 1),
    'retries': 1,
    'on_failure_callback': on_failure_callback,
    'on_success_callback': on_success_callback
}

dag = DAG(
    'train_linear_regression_model',
    default_args=default_args,
    description='Entrena un modelo de regresión lineal y notifica por email',
    schedule_interval=None,
    catchup=False
)

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag
)
