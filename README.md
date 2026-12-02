# UMA Iguanas | Análisis y exploración de datos

Dashboard académico en Streamlit para una UMA ficticia que maneja iguana verde e iguana negra. Sirve para explorar biometría y actividad, comparar temporadas y mostrar cómo un análisis puede apoyar decisiones de manejo. No sustituye datos de campo ni criterio veterinario.

## URL de entrega

[Abrir el dashboard publicado en Streamlit](https://uma-iguanas-dashboard-8rxsqx6dubvyapp9rq9yclv.streamlit.app/)

## Guía para la exposición de U5 y U6

### U5 · Segmentación con K-means

El dashboard estandariza longitud y peso para que sus unidades distintas no dominen las distancias. Compara soluciones de **k=2 a k=6** con el coeficiente de silueta y usa como resultado principal el k con mayor silueta. La visualización ejecutiva muestra promedios por segmento publicable, no puntos individuales. Los segmentos con menos de diez registros se suprimen. Cuando el resultado forma tres grupos, los perfiles se nombran como juveniles, subadultos y adultos reproductores, con una acción de manejo diferente para cada uno. El control lateral permite observar una solución alternativa sin reemplazar la selección principal por silueta.

Para explicarlo: una silueta más alta indica que, en promedio, los registros están más cerca de su propio grupo que de los grupos vecinos. La elección depende de estos datos sintéticos y no demuestra que existan las mismas etapas en una población real. La rúbrica pide una sola técnica de exploración, así que el prototipo presenta K-means como su técnica de U5.

### U6 · Dashboard, narrativa y recomendación

La navegación divide el análisis en seis módulos académicos: situación y ética; exploración; limpieza; inferencia; K-means; y recomendaciones. En la barra lateral se pueden filtrar temporadas, escoger una variable y cambiar k para comparar. El último módulo presenta una secuencia de situación, hallazgos y plan priorizado, seguida de un simulador de presupuesto, costo por ejemplar y supervivencia esperada por segmento. La séptima página es un área profesional protegida, separada de la demo pública.

## Privacidad estadística demostrativa

La interfaz pública evita publicar filas de ejemplares, identificadores y coordenadas precisas. Los histogramas, diagnósticos y gráficas bivariadas se muestran en intervalos agrupados. Los segmentos de K-means con **menos de 10 registros** no publican conteos exactos, promedios ni centroides; sus métricas se suprimen. En descriptiva se muestran percentiles centrales en lugar de extremos individuales. El umbral es una regla didáctica fija para este prototipo, no un estándar universal ni una garantía de anonimato.

La página 7 implementa autenticación OIDC con Google y autorización por lista de correos verificados, configurada exclusivamente en Streamlit Secrets. El acceso queda cerrado hasta cargar una configuración válida. La carga acepta solo CSV con las columnas `temporada`, `longitud_cm`, `peso_gramos`, `horas_asoleamiento` e `indice_actividad`; rechaza identificadores, coordenadas y columnas adicionales. Los archivos se procesan en la sesión, no se escriben a DuckDB ni al repositorio, y la página muestra únicamente promedios agrupados cuando cada grupo tiene al menos diez registros. No ofrece descarga de filas.

Para activar el acceso protegido, registra un cliente OIDC de Google con esta URI de retorno: `https://uma-iguanas-dashboard-8rxsqx6dubvyapp9rq9yclv.streamlit.app/oauth2callback`. En Streamlit Cloud, abre **Manage app → Settings → Secrets** y configura:

```toml
[auth]
redirect_uri = "https://uma-iguanas-dashboard-8rxsqx6dubvyapp9rq9yclv.streamlit.app/oauth2callback"
cookie_secret = "GENERAR_UN_SECRETO_ALEATORIO_LARGO"
client_id = "CLIENT_ID_DE_GOOGLE"
client_secret = "CLIENT_SECRET_DE_GOOGLE"
server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"

[access]
allowed_emails = ["profesional@institucion.mx"]
```

Reemplaza los marcadores por secretos reales, añade únicamente correos profesionales autorizados y guarda el contenido en Streamlit Secrets, nunca en GitHub. Esta separación es una demostración académica: antes de operar con información sensible de campo hay que validar políticas del alojamiento, ciclo de vida de las cargas, autorización institucional, respaldos, cifrado y el riesgo de reidentificación de los resultados.

El simulador es un escenario didáctico. Sus costos, porcentajes y supervivencias son supuestos editables, no estimaciones validadas para campo. Las recomendaciones se deben contrastar con bitácoras, personal veterinario y datos reales antes de usarse en una UMA.

## Cómo se construyeron los datos

DuckDB genera **240 registros sintéticos en memoria**, balanceados en tres perfiles latentes y dos temporadas. El diseño incluye valores faltantes y valores extremos intencionales para practicar imputación por mediana, capping de Tukey y estandarización z-score. No se cargan datos personales, coordenadas de fauna ni mediciones reales. La fuente del dataset es el generador incluido en `app.py`, no una descarga externa.

## Mapa de módulos

| Unidad | Qué muestra |
| --- | --- |
| U1 | Pregunta de decisión, diccionario de variables, fuente sintética, protocolo ético y divulgación estadística agregada |
| U2 | Media, mediana, desviación estándar, percentiles centrales, histogramas agrupados, cuartiles agregados y comparación estacional |
| U3 | Imputación, capping, z-score y comparación agregada antes/después sin filas crudas |
| U4 | Prueba t con IC del 95%, correlación de Pearson, regresión lineal y diagnósticos de residuos |
| U5 | K-means, selección de k por silueta, perfiles y acciones de manejo |
| U6 | Storytelling, recomendación y simulador interactivo de conservación |
| Área protegida | Google OIDC, lista de correos autorizados, CSV con esquema cerrado y resúmenes con umbral mínimo |

## Pruebas y ajustes del prototipo

La aplicación se revisó previamente en los seis módulos con `streamlit.testing.v1.AppTest` y no reportó excepciones. La interfaz usa un tema claro con contraste legible. Las interacciones principales son el filtro de temporada, la selección de variable, el selector de k y los controles del simulador. Esta actualización añade supresión de segmentos pequeños y reemplaza gráficos de registros individuales por agregados. La página protegida requiere configurar OIDC y correos permitidos en Streamlit Secrets antes de procesar archivos.

## Ejecutar localmente

Requiere Python 3.10 o posterior.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Archivos principales

- `app.py`: generación de datos, cálculos, gráficas e interacción.
- `requirements.txt`: dependencias de Python.
- `.streamlit/config.toml`: colores y tema de alto contraste.
