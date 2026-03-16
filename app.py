import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ---------------------------------------------------
# CONFIGURACIÓN GENERAL
# ---------------------------------------------------
st.set_page_config(page_title="Titanic ML Dashboard", layout="wide")

st.title("Dashboard ML - Titanic con Árbol de Decisión")
st.write("Carga, exploración, limpieza, entrenamiento y predicción sobre Titanic.")

# ---------------------------------------------------
# RUTA DEL ARCHIVO
# ---------------------------------------------------
RUTA = "Titanic-Dataset.csv"

# ---------------------------------------------------
# CARGA DE DATOS
# ---------------------------------------------------
@st.cache_data
def cargar_datos(ruta):
    return pd.read_csv(ruta)

try:
    df = cargar_datos(RUTA)
except Exception as e:
    st.error(f"No se pudo cargar el archivo CSV. Error: {e}")
    st.stop()

# ---------------------------------------------------
# EXPLORACIÓN INICIAL
# ---------------------------------------------------
st.header("1. Exploración inicial")

c1, c2, c3 = st.columns(3)
c1.metric("Filas", df.shape[0])
c2.metric("Columnas", df.shape[1])
c3.metric("Valores nulos", int(df.isna().sum().sum()))

with st.expander("Ver primeras filas"):
    st.dataframe(df.head(10), use_container_width=True)

with st.expander("Ver nombres de columnas"):
    st.write(df.columns.tolist())

with st.expander("Ver tipos de datos"):
    tipos_df = pd.DataFrame({
        "columna": df.columns,
        "tipo": df.dtypes.astype(str).values,
        "nulos": df.isna().sum().values
    })
    st.dataframe(tipos_df, use_container_width=True)

# ---------------------------------------------------
# VALIDACIÓN DE COLUMNAS NECESARIAS
# ---------------------------------------------------
st.header("2. Validación de estructura")

columnas_necesarias = ["Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
faltantes = [c for c in columnas_necesarias if c not in df.columns]

if faltantes:
    st.error(f"Faltan columnas necesarias en el CSV: {faltantes}")
    st.stop()
else:
    st.success("El archivo contiene las columnas necesarias para el modelo.")

# ---------------------------------------------------
# LIMPIEZA DE DATOS
# ---------------------------------------------------
st.header("3. Limpieza de datos")

df_model = df[columnas_necesarias].copy()

# Relleno de nulos
df_model["Age"] = df_model["Age"].fillna(df_model["Age"].median())
df_model["Fare"] = df_model["Fare"].fillna(df_model["Fare"].median())
df_model["Embarked"] = df_model["Embarked"].fillna(df_model["Embarked"].mode()[0])

# Codificación de variables categóricas
df_model["Sex"] = df_model["Sex"].map({"male": 0, "female": 1})
df_model["Embarked"] = df_model["Embarked"].map({"S": 0, "C": 1, "Q": 2})

# Eliminar filas raras tras map
df_model = df_model.dropna()

with st.expander("Ver dataset procesado"):
    st.dataframe(df_model.head(20), use_container_width=True)

# ---------------------------------------------------
# VISUALIZACIONES EXPLORATORIAS
# ---------------------------------------------------
st.header("4. Visualización de los datos")

v1, v2 = st.columns(2)

with v1:
    fig_surv = px.histogram(
        df,
        x="Age",
        color="Survived",
        nbins=30,
        title="Distribución de edad por supervivencia"
    )
    st.plotly_chart(fig_surv, use_container_width=True)

with v2:
    fig_sex = px.histogram(
        df,
        x="Sex",
        color="Survived",
        barmode="group",
        title="Supervivencia por sexo"
    )
    st.plotly_chart(fig_sex, use_container_width=True)

v3, v4 = st.columns(2)

with v3:
    fig_pclass = px.histogram(
        df,
        x="Pclass",
        color="Survived",
        barmode="group",
        title="Supervivencia por clase"
    )
    st.plotly_chart(fig_pclass, use_container_width=True)

with v4:
    fig_fare = px.box(
        df,
        x="Survived",
        y="Fare",
        color="Survived",
        title="Tarifa pagada por supervivencia"
    )
    st.plotly_chart(fig_fare, use_container_width=True)

# ---------------------------------------------------
# PREPARACIÓN DEL MODELO
# ---------------------------------------------------
st.header("5. Entrenamiento del modelo")

X = df_model.drop(columns="Survived")
y = df_model["Survived"]

st.write("Variables predictoras:")
st.write(X.columns.tolist())

st.write("Variable objetivo:")
st.write("Survived")

# Sidebar con parámetros
st.sidebar.header("Parámetros del árbol")
max_depth = st.sidebar.slider("Profundidad máxima", 1, 15, 4)
min_samples_split = st.sidebar.slider("Min samples split", 2, 20, 5)
criterion = st.sidebar.selectbox("Criterio", ["gini", "entropy", "log_loss"])
test_size = st.sidebar.slider("Tamaño del test", 0.1, 0.4, 0.2, 0.05)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=test_size,
    random_state=42,
    stratify=y
)

st.write(f"Tamaño train: {X_train.shape[0]} filas")
st.write(f"Tamaño test: {X_test.shape[0]} filas")

# Modelo
modelo = DecisionTreeClassifier(
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    criterion=criterion,
    random_state=42
)
modelo.fit(X_train, y_train)

# Predicción
y_pred = modelo.predict(X_test)

# Métricas
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Accuracy", f"{acc:.3f}")
m2.metric("Precision", f"{prec:.3f}")
m3.metric("Recall", f"{rec:.3f}")
m4.metric("F1 Score", f"{f1:.3f}")

# ---------------------------------------------------
# MATRIZ DE CONFUSIÓN
# ---------------------------------------------------
st.header("6. Evaluación")

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(
    cm,
    index=["Real: No sobrevive", "Real: Sobrevive"],
    columns=["Pred: No sobrevive", "Pred: Sobrevive"]
)
st.subheader("Matriz de confusión")
st.dataframe(cm_df, use_container_width=True)

# ---------------------------------------------------
# IMPORTANCIA DE VARIABLES
# ---------------------------------------------------
st.subheader("Importancia de variables")

importancias = pd.DataFrame({
    "Variable": X.columns,
    "Importancia": modelo.feature_importances_
}).sort_values("Importancia", ascending=False)

fig_imp = px.bar(
    importancias,
    x="Importancia",
    y="Variable",
    orientation="h",
    title="Importancia de variables del árbol"
)
st.plotly_chart(fig_imp, use_container_width=True)

# ---------------------------------------------------
# PREDICCIÓN DE NUEVO PASAJERO
# ---------------------------------------------------
st.header("7. Predicción para un nuevo pasajero")

a1, a2, a3 = st.columns(3)

with a1:
    pclass = st.selectbox("Clase", [1, 2, 3], index=2)
    sex_txt = st.selectbox("Sexo", ["male", "female"])
    age = st.number_input("Edad", min_value=0.0, max_value=100.0, value=30.0)

with a2:
    sibsp = st.number_input("SibSp", min_value=0, max_value=10, value=0)
    parch = st.number_input("Parch", min_value=0, max_value=10, value=0)
    fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.0)

with a3:
    embarked_txt = st.selectbox("Embarked", ["S", "C", "Q"], index=0)

sex = 0 if sex_txt == "male" else 1
embarked = {"S": 0, "C": 1, "Q": 2}[embarked_txt]

nuevo_pasajero = pd.DataFrame([{
    "Pclass": pclass,
    "Sex": sex,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fare,
    "Embarked": embarked
}])

prob = modelo.predict_proba(nuevo_pasajero)[0, 1]
pred = modelo.predict(nuevo_pasajero)[0]

r1, r2 = st.columns(2)
r1.metric("Probabilidad de sobrevivir", f"{prob:.2%}")
r2.metric("Predicción final", "Sobrevive" if pred == 1 else "No sobrevive")