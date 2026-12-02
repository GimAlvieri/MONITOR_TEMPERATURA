"""Ventana de escritorio OpenCV para mostrar las lecturas del monitor."""

import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "lecturas.csv"
ZONES = ["Recepci\u00f3n", "Almacenamiento", "Despacho"]
LIMIT = 25.0
WIDTH, HEIGHT = 1280, 760


def start_web_app():
    """Inicia Streamlit junto con la ventana de escritorio."""
    global WEB_URL
    port = 8510
    while port < 8520:
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                break
        port += 1
    if port >= 8520:
        raise RuntimeError("No hay un puerto libre para iniciar Streamlit.")

    WEB_URL = f"http://127.0.0.1:{port}"
    environment = os.environ.copy()
    command = [
        sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app.py"),
        "--server.address", "127.0.0.1", "--server.port", str(port),
        "--server.headless", "true",
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    server = subprocess.Popen(command, cwd=str(BASE_DIR), env=environment,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=flags)
    health_url = WEB_URL + "/_stcore/health"
    for _ in range(60):
        if server.poll() is not None:
            raise RuntimeError("Streamlit se cerro antes de iniciar. Revisa las librerias instaladas.")
        try:
            with urllib.request.urlopen(health_url, timeout=1) as response:
                if response.status == 200:
                    webbrowser.open(WEB_URL)
                    return server
        except Exception:
            time.sleep(0.5)
    server.terminate()
    raise RuntimeError("Streamlit no respondio a tiempo.")


def load_data():
    if not DATA_FILE.exists():
        return pd.DataFrame()
    try:
        data = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
        old_zone = "Recepci" + chr(195) + chr(179) + "n"
        new_zone = "Recepci" + chr(243) + "n"
        if "Zona" in data.columns:
            data["Zona"] = data["Zona"].replace(old_zone, new_zone)
            reception_rows = data["Zona"].astype(str).str.startswith("Recepci")
            data.loc[reception_rows, "Zona"] = new_zone
        return data
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return pd.DataFrame()


def put_text(image, text, position, scale=0.7, color=(220, 230, 240), thickness=1):
    cv2.putText(image, str(text), position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def draw_dashboard(data):
    image = np.full((HEIGHT, WIDTH, 3), (12, 9, 6), dtype=np.uint8)
    put_text(image, "MONITOR INTELIGENTE DE TEMPERATURA", (42, 58), 1.0, (235, 242, 250), 2)
    put_text(image, "SISTEMA DE CONTROL DE ALMACEN | TENSORFLOW LITE", (44, 88), 0.55, (155, 175, 195))
    put_text(image, time.strftime("%Y-%m-%d   %H:%M:%S"), (960, 58), 0.65, (65, 190, 240), 2)
    cv2.line(image, (42, 110), (1238, 110), (55, 75, 95), 1)

    zone_col = data.columns.get_loc("Zona") if "Zona" in data.columns else None
    temp_columns = [column for column in data.columns if str(column).startswith("Temperatura")]
    date_col = data.columns[0] if len(data.columns) > 0 else None

    for index, zone in enumerate(ZONES):
        x = 42 + index * 400
        y, w, h = 132, 380, 220
        subset = data[data.iloc[:, zone_col].astype(str) == zone] if zone_col is not None and not data.empty else pd.DataFrame()
        if not subset.empty and temp_columns:
            last = subset.iloc[-1]
            try:
                available_temperatures = [last[column] for column in reversed(temp_columns) if pd.notna(last[column])]
                temperature = float(available_temperatures[0])
            except (IndexError, TypeError, ValueError):
                temperature = 0.0
            alert = temperature >= LIMIT
            accent = (70, 75, 245) if alert else (70, 205, 90)
            status = "ALERTA" if alert else "NORMAL"
            temp_text = f"{temperature:.1f} C"
            stamp = str(last[date_col]) if date_col else ""
        else:
            accent = (100, 115, 130)
            status = "SIN LECTURAS"
            temp_text = "--.- C"
            stamp = "Esperando lectura"

        cv2.rectangle(image, (x, y), (x + w, y + h), (28, 21, 15), -1)
        cv2.rectangle(image, (x, y), (x + w, y + h), accent, 2)
        cv2.rectangle(image, (x, y), (x + 5, y + h), accent, -1)
        zone_label = ("RECEPCION", "ALMACENAMIENTO", "DESPACHO")[index]
        put_text(image, zone_label, (x + 22, y + 38), 0.65, (175, 190, 205), 2)
        put_text(image, temp_text, (x + 22, y + 112), 1.55, (240, 245, 250), 2)
        put_text(image, status, (x + 22, y + 158), 0.85, accent, 2)
        put_text(image, stamp[:28], (x + 22, y + 194), 0.42, (125, 145, 165))

    put_text(image, "CONTROLES DEL MONITOR", (44, 402), 0.72, (50, 195, 245), 2)
    put_text(image, "El registro automatico inicia pausado desde la pagina web.", (44, 438), 0.55)
    put_text(image, "Pagina web: " + WEB_URL, (44, 470), 0.55, (65, 190, 240))
    put_text(image, "Presiona Q o ESC para cerrar todo el monitor.", (44, 502), 0.55, (145, 165, 185))

    alerts = data[data["Estado"].astype(str) == "ALERTA"].tail(5).iloc[::-1] if "Estado" in data.columns else pd.DataFrame()
    put_text(image, "ALERTAS RECIENTES", (44, 568), 0.67, (70, 85, 250), 2)
    if alerts.empty:
        put_text(image, "Sin alertas registradas.", (44, 608), 0.55, (155, 175, 195))
    else:
        for row_index, (_, row) in enumerate(alerts.iterrows()):
            parts = [str(value) for value in row.iloc[:3].tolist()]
            parts = [part.replace(chr(243), "o").replace(chr(211), "O") for part in parts]
            put_text(image, " | ".join(parts)[:70], (44, 608 + row_index * 27), 0.48, (185, 198, 210))

    panel_x = 740
    put_text(image, "ESTADO DEL SISTEMA", (panel_x, 568), 0.67, (50, 195, 245), 2)
    model_column = next((col for col in data.columns if "TFLite" in str(col)), None)
    mismatches = 0
    if model_column and not data.empty and "Estado" in data.columns:
        mismatches = int((data["Estado"].astype(str) != data[model_column].astype(str)).sum())
    alert_count = int((data["Estado"].astype(str) == "ALERTA").sum()) if "Estado" in data.columns else 0
    put_text(image, f"MODELO: TENSORFLOW LITE", (panel_x, 608), 0.55)
    put_text(image, f"TOTAL LECTURAS: {len(data)}     ALERTAS: {alert_count}", (panel_x, 638), 0.55)
    put_text(image, f"UMBRAL: 25.0 C     DIFERENCIAS REGLA/MODELO: {mismatches}", (panel_x, 668), 0.55)
    return image


def main():
    server = start_web_app()
    window_name = "Monitor inteligente de temperatura - Python"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, WIDTH, HEIGHT)
    try:
        while True:
            cv2.imshow(window_name, draw_dashboard(load_data()))
            key = cv2.waitKey(500) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cv2.destroyWindow(window_name)
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
