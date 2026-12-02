# UMA Iguanas | Análisis y exploración de datos

Dashboard académico en Streamlit para una UMA ficticia que maneja iguana verde e iguana negra. Sirve para explorar biometría y actividad, comparar temporadas y mostrar cómo un análisis puede apoyar decisiones de manejo. No sustituye datos de campo ni criterio veterinario.

## URL de entrega

[Abrir el dashboard publicado en Streamlit](https://uma-iguanas-dashboard-8rxsqx6dubvyapp9rq9yclv.streamlit.app/)

## Guía para la exposición de U5 y U6

### U5 · Segmentación con K-medias

El panel estandariza longitud y peso para que sus unidades distintas no dominen las distancias. Compara soluciones de **k=2 a k=6** con el coeficiente de silueta y usa como resultado principal el k con mayor silueta. La visualización ejecutiva muestra promedios por segmento publicable, no puntos individuales. Los segmentos con menos de diez registros se suprimen. Cuando el resultado forma tres grupos, los perfiles se nombran como juveniles, subadultos y adultos reproductores, con una acción de manejo diferente para cada uno. El control lateral permite observar una solución alternativa sin reemplazar la selección principal por silueta.

Para explicarlo: una silueta más alta indica que, en promedio, los registros están más cerca de su propio grupo que de los grupos vecinos. La elección depende de estos datos sintéticos y no demuestra que existan las mismas etapas en una población real. La rúbrica pide una sola técnica de exploración, así que el prototipo presenta K-medias como su técnica de U5.

### U6 · Dashboard, narrativa y recomendación

La navegación divide el análisis en seis módulos académicos: situación y ética; exploración; limpieza; inferencia; K-medias; y recomendaciones. En la barra lateral se pueden filtrar temporadas, escoger una variable y cambiar k para comparar. El último módulo presenta una secuencia de situación, hallazgos y plan priorizado, seguida de un simulador de presupuesto, costo por ejemplar y supervivencia esperada por segmento. La séptima página es una demostración ficticia de privacidad, separada del análisis principal.

## Privacidad estadística demostrativa

La interfaz pública evita publicar filas de ejemplares, identificadores y coordenadas precisas. Los histogramas, diagnósticos y gráficas bivariadas se muestran en intervalos agrupados. Los grupos de K-medias con **menos de 10 registros** no publican conteos exactos, promedios ni centros; sus métricas se suprimen. En descriptiva se muestran límites que abarcan el 90 % central en lugar de extremos individuales. El umbral es una regla didáctica fija para este prototipo, no un estándar universal ni una garantía de anonimato.

La página 7 simula dos vistas con registros sintéticos: una pública con agregados y otra profesional que muestra una pequeña muestra de filas ficticias tras ingresar el código de exposición `UMA-DEMO-2026`. **El acceso y código son ficticios y públicos; no protegen datos reales ni deben presentarse como autenticación efectiva.** Sirven para explicar el principio de mínimo acceso. Con información real se necesitarían autenticación OIDC, autorización institucional, almacenamiento privado y revisión del riesgo de reidentificación antes de publicar agregados.

El simulador es un escenario didáctico. Sus costos, porcentajes y supervivencias son supuestos editables, no estimaciones validadas para campo. Las recomendaciones se deben contrastar con bitácoras, personal veterinario y datos reales antes de usarse en una UMA.

## Cómo se construyeron los datos

DuckDB genera **240 registros sintéticos en memoria**, balanceados en tres perfiles latentes y dos temporadas. El diseño incluye valores faltantes y valores extremos intencionales para practicar imputación por mediana, recorte de Tukey y estandarización con puntuación z. No se cargan datos personales, coordenadas de fauna ni mediciones reales. La fuente del conjunto de datos es el generador incluido en `app.py`, no una descarga externa.

## Mapa de módulos

| Unidad | Qué muestra |
| --- | --- |
| U1 | Pregunta de decisión, diccionario de variables, fuente sintética, protocolo ético y divulgación estadística agregada |
| U2 | Media, mediana, desviación estándar, límites del 90 % central, histogramas agrupados, cuartiles agregados y comparación estacional |
| U3 | Imputación, recorte de Tukey, puntuación z y comparación agregada antes/después sin filas crudas |
| U4 | Prueba t con IC del 95%, correlación de Pearson, regresión lineal y diagnósticos de residuos |
| U5 | K-medias, selección de k por silueta, perfiles y acciones de manejo |
| U6 | Storytelling, recomendación y simulador interactivo de conservación |
| Privacidad (demo) | Comparación visual de vista pública agregada y vista profesional ficticia con muestra sintética |

## Pruebas y ajustes del prototipo

La aplicación se revisó previamente en los seis módulos con `streamlit.testing.v1.AppTest` y no reportó excepciones. La interfaz usa un tema claro con contraste legible. Las interacciones principales son el filtro de temporada, la selección de variable, el selector de k y los controles del simulador. Esta actualización añade supresión de segmentos pequeños y reemplaza gráficos de registros individuales por agregados. La página de privacidad muestra el contraste didáctico usando exclusivamente datos sintéticos.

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
