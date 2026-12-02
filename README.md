# Monitor de temperatura

Aplicacion principal del proyecto con una pagina Streamlit y una ventana de escritorio OpenCV. Ambas muestran el historial comun guardado en `lecturas.csv`. Las temperaturas son simuladas y se clasifican con TensorFlow Lite.

## Instalar

```powershell
python -m pip install -r requirements.txt
```

## Iniciar

```powershell
python ventana_python.py
```

El comando abre la ventana de escritorio OpenCV y la pagina Streamlit. El registro automatico inicia pausado; al activarlo desde la pagina, guarda lecturas alternando entre las tres zonas. Al cerrar la ventana OpenCV con `Q` o `Esc`, tambien se detiene el servidor web.

La interfaz web tambien permite registrar temperaturas manuales, cargar cinco pruebas, revisar alertas, borrar lecturas y descargar el historial.
