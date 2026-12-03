# League of Legends | Análisis de partidas

Panel académico en Streamlit para explorar indicadores de partidas y comparar dos grupos didácticos: rango bajo y rango alto.

## Pregunta de análisis

¿Qué indicadores de partida —súbditos eliminados por minuto, visión, muertes y participación en objetivos— ayudan a comparar los dos grupos y a proponer una rutina de práctica?

## Importante sobre los datos

El panel genera **240 partidas sintéticas** en DuckDB en memoria: 120 por grupo, repartidas entre cinco posiciones. No usa partidas, cuentas ni datos de jugadores reales. Las diferencias entre grupos se programaron para enseñar estadística y **no son evidencia sobre la comunidad de League of Legends**. Para un estudio real se necesitaría una fuente autorizada, muchas partidas comparables y controles por posición, campeón, duración y actualización del juego.

## Módulos

| Unidad | Qué presenta |
| --- | --- |
| U1 | Pregunta, diccionario de indicadores, fuente sintética y ética de datos de juego |
| U2 | Media, mediana, dispersión, límites centrales e histogramas agrupados |
| U3 | Datos faltantes, límites de Tukey, imputación y estandarización |
| U4 | Comparación de medias con prueba t de Welch, intervalo de confianza, correlación y regresión |
| U5 | Agrupamiento de partidas y comparación de perfiles con k-medias |
| U6 | Diferencias simuladas, errores por revisar y plan de práctica |
| U7 | Demostración ficticia de vista pública agregada y muestra profesional sintética |

## Indicadores

- **Súbditos eliminados por minuto:** aproximación al farmeo y al control de oleadas.
- **Puntaje de visión por minuto:** indicador de visión y control del mapa.
- **Muertes por partida:** indicador de supervivencia, que debe interpretarse según posición y contexto.
- **Participación en objetivos y combates:** proporción de participación simulada en esas acciones.
- **Diferencia de oro al minuto 15:** ventaja temprana simulada.

## Privacidad demostrativa

La aplicación no contiene nombres de usuario ni identificadores reales. La sección U7 usa el código público `LOL-DEMO-2026` para mostrar 12 filas ficticias. El código **no es una contraseña ni protege información real**; únicamente ilustra el concepto de mostrar distintos niveles de detalle. No cargues archivos de partidas reales en esta versión.

## Ejecutar localmente

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
