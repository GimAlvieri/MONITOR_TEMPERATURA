import datetime as dt
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


LIMIT = 25.0
ZONES = ["Recepción", "Almacenamiento", "Despacho"]
DATA_FILE = "lecturas.csv"
MODEL_FILE = "temperatura_model.tflite"
BASE_DIR = Path(__file__).resolve().parent


def classify(temp):
    return "ALERTA" if temp >= LIMIT else "NORMAL"


@st.cache_resource
def build_tflite_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1,), name="temperatura"),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    temperatures = np.arange(-5, 36.1, 0.1, dtype=np.float32).reshape(-1, 1)
    labels = (temperatures[:, 0] >= LIMIT).astype(np.float32)
    model.fit(temperatures, labels, epochs=20, verbose=0)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open(MODEL_FILE, "wb") as file:
        file.write(tflite_model)
    return tflite_model


@st.cache_resource
def load_interpreter():
    tflite_model = build_tflite_model()
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    return interpreter


def predict_with_tflite(temp):
    interpreter = load_interpreter()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    data = np.array([[temp]], dtype=input_details["dtype"])
    interpreter.set_tensor(input_details["index"], data)
    interpreter.invoke()
    probability = float(interpreter.get_tensor(output_details["index"])[0][0])
    predicted = "ALERTA" if probability >= 0.5 else "NORMAL"
    return predicted, probability


def load_readings():
    temperature_column = "Temperatura (\u00b0C)"
    prediction_column = "Predicci\u00f3n TFLite"
    empty_columns = ["Fecha y hora", "Zona", temperature_column, "Estado", prediction_column]
    if not os.path.exists(DATA_FILE):
        return pd.DataFrame(columns=empty_columns)

    data = pd.read_csv(DATA_FILE)
    if not all(column in data.columns for column in ["Fecha y hora", "Zona", "Estado"]):
        return pd.DataFrame(columns=empty_columns)

    old_zone = "Recepci" + chr(195) + chr(179) + "n"
    new_zone = "Recepci" + chr(243) + "n"
    data["Zona"] = data["Zona"].replace(old_zone, new_zone)
    reception_rows = data["Zona"].astype(str).str.startswith("Recepci")
    data.loc[reception_rows, "Zona"] = new_zone

    for canonical, prefix in ((temperature_column, "Temperatura"), (prediction_column, "Predicci")):
        matches = [column for column in data.columns if str(column).startswith(prefix)]
        if canonical not in data.columns:
            if not matches:
                continue
            data = data.rename(columns={matches[0]: canonical})
            matches.remove(matches[0])
        for column in matches:
            if column != canonical and column in data.columns:
                data[canonical] = data[canonical].combine_first(data[column])
                data = data.drop(columns=[column])
    return data.loc[:, ~data.columns.duplicated()]


def save_reading(zone, temp, predicted):
    timestamp = dt.datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    rule_status = classify(temp)
    row = pd.DataFrame([{
        "Fecha y hora": timestamp,
        "Zona": zone,
        "Temperatura (°C)": temp,
        "Estado": rule_status,
        "Predicción TFLite": predicted,
    }])

    if os.path.exists(DATA_FILE):
        existing = load_readings()
        combined = pd.concat([existing, row], ignore_index=True)
    else:
        combined = row
    combined.to_csv(DATA_FILE, index=False)
    return combined


def delete_reading(index):
    data = load_readings()
    if index in data.index:
        data = data.drop(index=index)
        data.to_csv(DATA_FILE, index=False)


def clear_readings():
    columns = load_readings().columns
    pd.DataFrame(columns=columns).to_csv(DATA_FILE, index=False)


def draw_chart(data, zone):
    zone_data = data[data["Zona"] == zone].tail(20)
    canvas = np.full((360, 900, 3), 248, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (899, 359), (248, 248, 248), -1)

    if zone_data.empty:
        cv2.putText(
            canvas,
            "Registra una lectura para ver el grafico",
            (240, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (102, 123, 137),
            2,
            cv2.LINE_AA,
        )
        return canvas

    values = zone_data["Temperatura (°C)"].astype(float).tolist()
    values_with_limits = values + [LIMIT]
    minimum = float(min(values_with_limits) - 1)
    maximum = float(max(values_with_limits) + 1)
    if maximum <= minimum:
        maximum = minimum + 1

    left, right = 70, 860
    top, bottom = 35, 315

    for grid_value in np.linspace(minimum, maximum, 6):
        y = int(bottom - (bottom - top) * (grid_value - minimum) / (maximum - minimum))
        cv2.line(canvas, (left, y), (right, y), (224, 232, 239), 1)
        cv2.putText(
            canvas,
            f"{grid_value:.1f}",
            (8, y + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (102, 123, 137),
            1,
            cv2.LINE_AA,
        )

    threshold_y = int(bottom - (bottom - top) * (LIMIT - minimum) / (maximum - minimum))
    cv2.line(canvas, (left, threshold_y), (right, threshold_y), (47, 58, 182), 2)
    cv2.putText(
        canvas,
        "UMBRAL 25.0 C",
        (690, threshold_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (47, 58, 182),
        2,
        cv2.LINE_AA,
    )

    points = []
    for index, value in enumerate(values):
        x = left if len(values) == 1 else int(left + index * (right - left) / (len(values) - 1))
        y = int(bottom - (bottom - top) * (value - minimum) / (maximum - minimum))
        points.append((x, y))

    for start, end in zip(points, points[1:]):
        cv2.line(canvas, start, end, (170, 105, 23), 3, cv2.LINE_AA)

    for (x, y), value in zip(points, values):
        color = (47, 58, 182) if value >= LIMIT else (85, 114, 8)
        cv2.circle(canvas, (x, y), 7, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 7, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "Orden de registro",
        (700, 345),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (102, 123, 137),
        1,
        cv2.LINE_AA,
    )
    return canvas


st.set_page_config(
    page_title="Monitor de temperatura",
    page_icon="S",
    layout="wide",
)

@st.fragment(run_every="1s")
def render_dashboard():
    st.markdown(
        """
        <style>
        .stApp, [data-testid="stAppViewContainer"] { background: #080c12; color: #e4eaf2; }
        [data-testid="stHeader"] { background: #080c12; }
        h1, h2, h3, label { color: #e4eaf2; }
        [data-testid="stMarkdownContainer"] p { color: #aab6c5; }
        [data-testid="stMetric"] { background: #0d141e; border: 1px solid #273444; border-radius: 8px; padding: 14px; }
        [data-testid="stMetricLabel"] { color: #aab6c5; }
        [data-testid="stMetricValue"] { color: #f2f6fb; }
        div[data-testid="stDataFrame"] { background: #0d141e; border: 1px solid #273444; border-radius: 8px; }
        .zone-card { background: #0d141e; border: 1px solid #273444; border-left: 4px solid #37c96b; border-radius: 7px; padding: 16px 18px; min-height: 150px; margin-bottom: 12px; }
        .zone-card.alert { border-left-color: #ff4d5e; }
        .zone-card.empty { border-left-color: #516174; }
        .zone-name { color: #9eacbd; font-size: 14px; letter-spacing: .08em; }
        .zone-reading { color: #f4f7fb; font-size: 38px; line-height: 1.2; margin-top: 8px; }
        .zone-state { font-weight: 800; color: #37c96b; }
        .zone-card.alert .zone-state { color: #ff4d5e; }
        .zone-meta { color: #758397; font-size: 11px; margin-top: 8px; }
        .stButton > button {
            background: #111b29;
            color: #dce7f3;
            border: 1px solid #34465c;
            border-radius: 5px;
        }
        .stButton > button:hover { color: #ffffff; border-color: #39b9ef; }
        [data-testid="stAlert"] { background: #10231b; border: 1px solid #27613e; color: #8ee3aa; }
        [data-baseweb="select"] > div, [data-testid="stTextInput"] input {
            background: #101a27;
            color: #e4eaf2;
            border-color: #34465c;
        }
        [data-testid="stExpander"] { background: #0d141e; border: 1px solid #273444; }
        hr { border-color: #273444; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    header_title, header_clock = st.columns([4, 1])
    with header_title:
        st.title("MONITOR INTELIGENTE DE TEMPERATURA")
        st.caption("SISTEMA DE CONTROL DE ALMACEN - TENSORFLOW LITE")
    with header_clock:
        now_label = dt.datetime.now()
        st.markdown(
            f"<p style='text-align:right;color:#39b9ef;padding-top:20px'>"
            f"{now_label:%Y-%m-%d}<br>{now_label:%H:%M:%S}</p>",
            unsafe_allow_html=True,
        )
    st.caption("Ejecuta ventana_python.py para iniciar juntas la ventana OpenCV y la pagina web.")

    if "live_active" not in st.session_state:
        st.session_state["live_active"] = False
        st.session_state["live_started"] = time.monotonic()
        st.session_state["live_last_saved"] = 0.0
        st.session_state["live_zone_index"] = 0

    if st.session_state.get("live_active", False):
        now = time.monotonic()
        last_saved = st.session_state.get("live_last_saved", 0.0)
        if now - last_saved >= 0.9:
            started = st.session_state.get("live_started", now)
            zone_index = st.session_state.get("live_zone_index", 0) % len(ZONES)
            zone_for_live = ZONES[zone_index]
            temperature = 24.0 + 3.0 * math.sin((now - started) / 24.0) + float(np.random.normal(0, 0.12))
            temperature = round(max(20.0, min(28.0, temperature)), 1)
            predicted, _ = predict_with_tflite(temperature)
            save_reading(zone_for_live, temperature, predicted)
            st.session_state["live_last_saved"] = now
            st.session_state["live_latest"] = temperature
            st.session_state["live_zone_index"] = (zone_index + 1) % len(ZONES)

    data = load_readings()

    st.markdown("### TEMPERATURA POR ZONA")
    metric_columns = st.columns(3)
    for column, zone in zip(metric_columns, ZONES):
        zone_data = data[data["Zona"] == zone] if not data.empty else pd.DataFrame()
        if not zone_data.empty:
            last = zone_data.iloc[-1]
            value = float(last["Temperatura (\u00b0C)"])
            status = classify(value)
            state_class = "alert" if status == "ALERTA" else ""
            temperature_label = f"{value:.1f} \u00b0C"
            time_label = str(last.iloc[0])
        else:
            status = "SIN LECTURAS"
            state_class = "empty"
            temperature_label = "--"
            time_label = "ESPERANDO LECTURA"
        with column:
            st.markdown(
                f"<div class='zone-card {state_class}'>"
                f"<div class='zone-name'>{zone.upper()}</div>"
                f"<div class='zone-reading'>{temperature_label}</div>"
                f"<div class='zone-state'>{status}</div>"
                f"<div class='zone-meta'>ULTIMA LECTURA | {time_label}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    left, right = st.columns([0.72, 1.28], gap="large")

    with left:
        st.subheader("Registrar lectura")
        zone = st.selectbox("Zona", ZONES, key="zone")
        if st.session_state.get("live_active", False):
            st.success(f"Registro automatico activo: alternando entre las tres zonas.")
            if st.button("Detener registro autom\u00e1tico", type="secondary", width="stretch"):
                st.session_state["live_active"] = False
                st.rerun()
        else:
            if st.button("Iniciar registro autom\u00e1tico", type="primary", width="stretch"):
                st.session_state["live_active"] = True
                st.session_state["live_started"] = time.monotonic()
                st.session_state["live_last_saved"] = 0.0
                st.session_state["live_zone_index"] = 0
                st.rerun()
        temp_text = st.text_input("Temperatura (°C)", value="24,9")

        if st.button("Cargar cinco pruebas", width="stretch"):
            for temp in [23.0, 24.9, 25.0, 25.1, 25.3]:
                predicted, _ = predict_with_tflite(temp)
                data = save_reading(zone, temp, predicted)
            st.success(f"Cinco lecturas cargadas en {zone}.")

        if st.button("Registrar lectura", type="primary", width="stretch"):
            try:
                temp = float(temp_text.strip().replace(",", "."))
            except ValueError:
                st.error("Ingresa una temperatura válida.")
            else:
                if not -50 <= temp <= 100:
                    st.error("La temperatura debe estar entre -50 °C y 100 °C.")
                else:
                    predicted, probability = predict_with_tflite(temp)
                    data = save_reading(zone, temp, predicted)
                    rule_status = classify(temp)
                    st.success(
                        f"{rule_status} por regla · {predicted} por TensorFlow Lite "
                        f"(probabilidad: {probability:.3f})"
                    )

    with right:
        st.subheader("EVOLUón térmica")
        chart_zone = st.selectbox("Zona del gráfico", ZONES)
        st.caption("Últimas 20 lecturas · línea azul = umbral de 25,0 °C")
        st.image(draw_chart(data, chart_zone), channels="BGR", width="stretch")

    st.subheader("HISTORIAL de lecturas")
    only_alerts = st.checkbox("Mostrar solo alertas")

    display_data = load_readings()
    if only_alerts and not display_data.empty:
        display_data = display_data[
            display_data["Estado"].eq("ALERTA")
        ]

    st.dataframe(display_data, width="stretch", hide_index=True)

    if not display_data.empty:
        row_indices = display_data.index.tolist()
        selected_index = st.selectbox(
            "Lectura que deseas borrar",
            row_indices,
            format_func=lambda index: (
                f"{display_data.loc[index].iloc[0]} · "
                f"{display_data.loc[index].iloc[1]} · "
                f"{float(display_data.loc[index].iloc[2]):.1f} °C"
            ),
        )
        delete_col, clear_col = st.columns(2)
        with delete_col:
            if st.button("Borrar lectura seleccionada", width="stretch"):
                delete_reading(selected_index)
                st.rerun()
        with clear_col:
            if st.button("Limpiar todo el historial", width="stretch"):
                st.session_state["confirm_clear_readings"] = True
        if st.session_state.get("confirm_clear_readings", False):
            st.warning("¿Confirmas que deseas borrar todas las lecturas?")
            if st.button("Sí, borrar todo", type="primary"):
                clear_readings()
                st.session_state["confirm_clear_readings"] = False
                st.rerun()

    if not display_data.empty:
        csv = display_data.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Descargar CSV",
            data=csv,
            file_name="Lecturas_del_almacen.csv",
            mime="text/csv",
        )

    st.divider()
    alerts_col, system_col = st.columns([1.15, 1])
    with alerts_col:
        st.subheader("ALERTAS RECIENTES")
        if not data.empty:
            recent_alerts = data[data["Estado"].eq("ALERTA")].tail(5).iloc[::-1]
            if recent_alerts.empty:
                st.caption("No hay alertas registradas.")
            else:
                st.dataframe(recent_alerts, width="stretch", hide_index=True)
        else:
            st.caption("No hay lecturas registradas.")
    with system_col:
        st.subheader("ESTADO DEL SISTEMA")
        status_cols = st.columns(2)
        with status_cols[0]:
            st.metric("MODO", "AUTOMATICO" if st.session_state.get("live_active", False) else "MANUAL")
            st.metric("TOTAL DE LECTURAS", len(data))
        with status_cols[1]:
            st.metric("ESTADO", "ACTIVO" if not data.empty else "EN ESPERA")
            st.metric("ALERTAS", int(data["Estado"].eq("ALERTA").sum()) if not data.empty else 0)
        prediction_column = next(
            (column for column in data.columns if "TFLite" in str(column)),
            None,
        )
        mismatches = 0
        if prediction_column and not data.empty:
            mismatches = int(
                (data["Estado"].astype(str) != data[prediction_column].astype(str)).sum()
            )
        model_status = (
            "TFLITE CARGADO" if os.path.exists(MODEL_FILE)
            else "SE CARGA AL PRIMER REGISTRO"
        )
        st.caption(f"MODELO: {model_status}")
        st.caption(f"DIFERENCIAS ENTRE REGLA Y MODELO: {mismatches}")
        if os.path.exists(MODEL_FILE):
            st.caption(f"MODELO TFLITE CARGADO | {os.path.getsize(MODEL_FILE)} bytes")

    with st.expander("Actividad para los estudiantes"):
        st.markdown(
            """
            1. Predigan el estado de 23,0; 24,9; 25,0; 25,1 y 25,3 °C.
            2. Carguen las cinco pruebas y observen dónde cruza el modelo el umbral.
            3. Compare el estado por regla con la predicción de TensorFlow Lite.
            4. Filtren las alertas y descarguen el CSV como evidencia.
            """
        )


render_dashboard()

