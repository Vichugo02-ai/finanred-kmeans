import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="FinanRed | Perfiles", page_icon="📊", layout="centered")

MODEL_PATH = Path(__file__).parent / "modelo_finanred_kmeans.pkl"
FEATURES = [
    "ingreso_mensual_cop",
    "deuda_actual_cop",
    "porcentaje_endeudamiento",
    "retrasos_pago_12m",
    "utilizacion_credito_pct",
    "antiguedad_crediticia_meses",
]

# Descripciones que el equipo debe completar a partir del análisis en Colab.
# No asignen nombres de riesgo: describan las características observadas.
DESCRIPCIONES = {
    0: "Perfil intermedio: valores cercanos al promedio. En promedio, ingreso de 3,2 millones, endeudamiento de 44 %, utilización del crédito de 60 % y 46 meses de historial.",
    1: "Uso intensivo del crédito e historial corto: en promedio, utilización del crédito de 88 %, endeudamiento de 68 %, 5 retrasos en el año y 30 meses de historial.",
    2: "Bajo endeudamiento e historial largo: en promedio, endeudamiento de 22 %, utilización del crédito de 29 %, menos de 1 retraso en el año y 79 meses de historial.",
}

@st.cache_resource
def cargar_modelo():
    return joblib.load(MODEL_PATH)

st.title("FinanRed")
st.subheader("Explorador de perfiles financieros")
st.write(
    "Esta herramienta agrupa registros según similitudes en sus características "
    "financieras. El número del cluster es una etiqueta técnica, no una calificación de riesgo."
)

if not MODEL_PATH.exists():
    st.error("No se encuentra modelo_finanred_kmeans.pkl. Debe estar en la misma carpeta que app.py.")
    st.stop()

modelo = cargar_modelo()

tab1, tab2, tab3 = st.tabs(["Cliente individual", "Cargar varios clientes", "Acerca del modelo"])

with tab1:
    st.markdown("### Ingresar características del cliente")
    with st.form("form_cliente"):
        col1, col2 = st.columns(2)
        with col1:
            ingreso = st.number_input("Ingreso mensual (COP)", min_value=0, value=3500000, step=100000)
            deuda = st.number_input("Deuda actual (COP)", min_value=0, value=8000000, step=100000)
            endeudamiento = st.number_input("Endeudamiento (%)", min_value=0.0, max_value=100.0, value=35.0)
        with col2:
            retrasos = st.number_input("Retrasos de pago en los últimos 12 meses", min_value=0, max_value=30, value=2)
            utilizacion = st.number_input("Utilización del crédito (%)", min_value=0.0, max_value=100.0, value=60.0)
            antiguedad = st.number_input("Antigüedad crediticia (meses)", min_value=0, max_value=600, value=48)
        enviar = st.form_submit_button("Identificar grupo", type="primary", use_container_width=True)

    if enviar:
        nuevo = pd.DataFrame(
            [[ingreso, deuda, endeudamiento, retrasos, utilizacion, antiguedad]],
            columns=FEATURES
        )
        cluster = int(modelo.predict(nuevo)[0])
        st.success(f"El registro fue asignado al Cluster {cluster}.")
        st.info(DESCRIPCIONES.get(cluster, "El equipo debe completar la descripción de este grupo."))

with tab2:
    st.markdown("### Analizar varios registros")
    st.write("Suban un archivo Excel que contenga las seis variables requeridas. Puede incluir también `cliente_id`.")
    archivo = st.file_uploader("Seleccionar archivo Excel", type=["xlsx"])
    if archivo is not None:
        datos = pd.read_excel(archivo)
        faltantes = [col for col in FEATURES if col not in datos.columns]
        if faltantes:
            st.error("Faltan estas columnas: " + ", ".join(faltantes))
        elif datos[FEATURES].isna().any().any():
            st.error("Hay valores vacíos en las variables requeridas. Revisen el archivo.")
        else:
            if st.button("Asignar clusters", type="primary"):
                resultado = datos.copy()
                resultado["cluster"] = modelo.predict(resultado[FEATURES])
                st.success(f"Se analizaron {len(resultado)} registros.")
                st.dataframe(resultado, use_container_width=True)
                csv = resultado.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Descargar resultados CSV",
                    data=csv,
                    file_name="FinanRed_resultados.csv",
                    mime="text/csv"
                )

with tab3:
    st.markdown("### ¿Qué hace este prototipo?")
    st.write(
        "- Utiliza un pipeline entrenado en Google Colab.\n"
        "- Estandariza las variables y aplica K-Means con tres grupos.\n"
        "- Asigna cada registro al grupo cuyas características son más similares."
    )
    st.warning(
        "Uso educativo. Los datos son sintéticos. Los clusters no representan niveles "
        "verdaderos de riesgo ni predicen incumplimientos. No utilizar para decisiones crediticias reales."
    )
