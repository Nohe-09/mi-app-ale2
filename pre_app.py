import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Configuración visual de la aplicación
st.set_page_config(
    page_title="Viabilidad de Proyectos Inmobiliarios",
    page_icon="🏗️",
    layout="centered"
)

# Estilos para mejorar la apariencia
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

# 2. Función para cargar el modelo y sus componentes
@st.cache_resource
def load_model_assets():
    try:
        # Cargamos el archivo corregido que generaste en Colab
        with open('modelo-class.pkl', 'rb') as f:
            data = joblib.load(f)
        
        # Estructura esperada: [modelo, labelencoder, lista_variables, scaler]
        return {
            "model": data[0],
            "encoder": data[1],
            "variables": data[2],
            "scaler": data[3]
        }
    except Exception as e:
        st.error(f"Error al cargar 'modelo-class.pkl': {e}")
        st.info("Asegúrate de haber subido el archivo corregido a GitHub.")
        return None

assets = load_model_assets()

if assets:
    model = assets["model"]
    variables_modelo = assets["variables"]
    scaler = assets["scaler"]

    st.title("🏗️ Valuador de Viabilidad")
    st.markdown("### Predicción basada en Redes Neuronales (Antioquia)")
    st.write("Complete los datos del proyecto para determinar si es viable para tokenización.")

    # 3. Formulario de entrada de datos
    with st.form("form_prediccion"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💵 Valoración")
            precio = st.number_input("Precio por m² (mil COP)", value=2500.0, step=100.0)
            tipo_val = st.selectbox("Tipo de Valor", [1, 2], format_func=lambda x: "Real" if x==1 else "Estimado")
            estrato = st.selectbox("Estrato", [1, 2, 3, 4, 5, 6], index=2)

        with col2:
            st.subheader("📊 Estructura")
            area = st.number_input("Área Total (m²)", value=150.0, step=10.0)
            avance = st.slider("Grado de Avance (%)", 0, 100, 10)
            pisos = st.number_input("Número de Pisos", value=5, min_value=1)

        boton_evaluar = st.form_submit_button("EVALUAR PROYECTO")

    # 4. Lógica de Predicción
    if boton_evaluar:
        try:
            # PASO CRÍTICO: Creamos un DataFrame con TODAS las columnas que el modelo espera.
            # Esto soluciona el error de "USO_DOS_3" rellenando con ceros.
            input_df = pd.DataFrame(np.zeros((1, len(variables_modelo))), columns=variables_modelo)
            
            # Mapeamos los datos ingresados por el usuario a las columnas técnicas del modelo
            # Asegúrate de que estos nombres coincidan con los de tu Excel original
            mapping = {
                'PRECIOVTAX': precio,
                'TIPOVRDEST': tipo_val,
                'ESTRATO': estrato,
                'AREATOTZC': area,
                'GRADOAVANC': avance,
                'NRO_PISOS': pisos
            }
            
            for col, val in mapping.items():
                if col in input_df.columns:
                    input_df[col] = val

            # Reordenamos las columnas para que coincidan 100% con el orden del entrenamiento
            input_df = input_df[variables_modelo]

            # Escalamiento y Predicción
            input_scaled = scaler.transform(input_df)
            prediccion = model.predict(input_scaled)[0]
            probabilidades = model.predict_proba(input_scaled)[0]

            # 5. Mostrar Resultados
            st.divider()
            if prediccion == 1:
                st.success(f"### ✅ PROYECTO VIABLE")
                st.metric("Confianza de Viabilidad", f"{probabilidades[1]*100:.2f}%")
            else:
                st.error(f"### ❌ PROYECTO NO VIABLE")
                st.metric("Probabilidad de Riesgo", f"{probabilidades[0]*100:.2f}%")

            # Diagnóstico adicional
            with st.expander("Ver detalles técnicos"):
                st.write("Variables procesadas:", len(variables_modelo))
                st.write("Columnas detectadas:", variables_modelo)

        except Exception as e:
            st.error(f"Error en el procesamiento: {e}")
else:
    st.warning("Esperando carga del modelo...")