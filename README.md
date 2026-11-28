# UMA Iguanas | Exploración y manejo basado en datos

Dashboard académico en Streamlit para explorar biometría y actividad de 240 ejemplares sintéticos de iguana verde y negra. Los registros son simulados; no representan animales reales ni sustituyen el criterio veterinario.

## Ejecutar localmente

Requiere Python 3.10 o posterior.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Publicar en Streamlit Community Cloud

1. Sube `app.py`, `requirements.txt` y `README.md` a un repositorio de GitHub.
2. En [Streamlit Community Cloud](https://share.streamlit.io/), crea una app y selecciona el repositorio, la rama y `app.py`.
3. Despliega. No se necesitan secretos ni archivos de datos externos: DuckDB genera los datos sintéticos en memoria al iniciar la app.

## Contenido

La barra lateral permite filtrar temporada, elegir la variable exploratoria y configurar k. Las seis secciones recorren contexto y ética, exploración, limpieza, inferencia, segmentación K-Means y recomendaciones con un simulador de manejo.
