"""Dashboard educativo de monitoreo sintético de iguanas para una UMA."""

from __future__ import annotations

import math

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="UMA Iguanas | Analítica", page_icon="🌿", layout="wide")

VERDE = "#164E3B"
VERDE_MEDIO = "#2D7458"
AMBAR = "#D49432"
TIERRA = "#9B6243"
FONDO = "#F4F6F1"
PALETA = [VERDE_MEDIO, AMBAR, TIERRA]
PERFILES = {
    0: "Juveniles en Crecimiento",
    1: "Subadultos en Transición",
    2: "Adultos Reproductores (Pie de Cría)",
}
ACCIONES = {
    "Juveniles en Crecimiento": "Dieta enriquecida en calcio y proteína; recinto protegido contra depredadores.",
    "Subadultos en Transición": "Aclimatación, marcaje anonimizado y liberación controlada en zona de amortiguamiento.",
    "Adultos Reproductores (Pie de Cría)": "Resguardo prioritario en área de anidación y monitoreo veterinario reproductivo.",
}
VARIABLES = ["longitud_cm", "peso_gramos", "horas_asoleamiento", "indice_actividad"]
UNIDADES = {"longitud_cm": "cm LHC", "peso_gramos": "g", "horas_asoleamiento": "h/día", "indice_actividad": "puntos (0–100)"}
UMBRAL_PRIVACIDAD = 10
ESQUEMA_CSV_PRIVADO = {
    "temporada", "longitud_cm", "peso_gramos", "horas_asoleamiento", "indice_actividad",
}
ETIQUETAS = {
    "longitud_cm": "Longitud hocico-cloaca (cm)",
    "peso_gramos": "Peso corporal (g)",
    "horas_asoleamiento": "Asoleamiento (h/día)",
    "indice_actividad": "Índice de actividad",
}


@st.cache_data(show_spinner="Generando 240 registros sintéticos en DuckDB…")
def generar_datos() -> pd.DataFrame:
    """Genera tres perfiles balanceados con problemas de calidad intencionales."""
    con = duckdb.connect(database=":memory:")
    con.execute("SELECT setseed(0.42)")
    con.execute("""
        CREATE TABLE biometria AS
        WITH base AS (
            SELECT i,
                   CASE WHEN i < 80 THEN 0 WHEN i < 160 THEN 1 ELSE 2 END AS perfil,
                   random() AS r_long, random() AS r_peso,
                   random() AS r_temp, random() AS r_sol,
                   random() AS r_ruido, random() AS r_null_peso,
                   random() AS r_null_sol
            FROM range(240) AS t(i)
        ), valores AS (
            SELECT i, perfil,
                CASE perfil
                    WHEN 0 THEN 12 + 10*r_long
                    WHEN 1 THEN 28 + 10*r_long
                    ELSE 45 + 11*r_long
                END AS longitud_base,
                CASE perfil
                    WHEN 0 THEN 150 + 300*r_peso
                    WHEN 1 THEN 950 + 700*r_peso
                    ELSE 2500 + 1300*r_peso
                END AS peso_base,
                CASE WHEN r_temp < 0.5 THEN 'Secas' ELSE 'Lluvias' END AS temporada,
                LEAST(7.5, GREATEST(1.5,
                    2.8 + 3.2*r_sol + CASE WHEN r_temp < 0.5 THEN 0.45 ELSE 0 END)) AS sol_base,
                r_ruido, r_null_peso, r_null_sol
            FROM base
        )
        SELECT i, perfil,
            ROUND(CASE
                WHEN i IN (9, 51, 104, 187, 229) THEN 140
                ELSE longitud_base END, 2) AS longitud_cm,
            CASE
                WHEN i IN (23, 77, 132, 176, 214) THEN 12000
                WHEN r_null_peso < 0.06 THEN NULL
                ELSE ROUND(peso_base, 1)
            END AS peso_gramos,
            temporada,
            CASE WHEN r_null_sol < 0.06 THEN NULL ELSE ROUND(sol_base, 2) END AS horas_asoleamiento,
            LEAST(100, GREATEST(0, ROUND(10 + 10*sol_base + 18*r_ruido, 1))) AS indice_actividad
        FROM valores
    """)
    datos = con.execute("""
        SELECT printf('IGU-%03d', i + 1) AS ejemplar_id, temporada,
               longitud_cm, peso_gramos, horas_asoleamiento, indice_actividad
        FROM biometria ORDER BY i
    """).df()
    con.close()
    return datos


@st.cache_data(show_spinner="Preparando datos con reglas robustas…")
def limpiar_datos(datos: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Imputa con mediana, limita por Tukey y estandariza usando DuckDB + sklearn."""
    con = duckdb.connect(database=":memory:")
    con.register("datos_entrada", datos)
    trabajo = con.execute("SELECT * FROM datos_entrada").df()
    limites: dict[str, dict[str, float]] = {}
    for columna in ("longitud_cm", "peso_gramos", "horas_asoleamiento"):
        mediana, q1, q3 = con.execute(
            f"SELECT median({columna}), quantile_cont({columna}, 0.25), quantile_cont({columna}, 0.75) FROM datos_entrada"
        ).fetchone()
        iqr = q3 - q1
        limites[columna] = {"mediana": float(mediana), "inferior": float(q1 - 1.5 * iqr), "superior": float(q3 + 1.5 * iqr)}
        trabajo[columna] = trabajo[columna].fillna(mediana).clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    escalador = StandardScaler()
    trabajo[["longitud_z", "peso_z"]] = escalador.fit_transform(trabajo[["longitud_cm", "peso_gramos"]])
    con.close()
    return trabajo, limites


@st.cache_data(show_spinner="Calculando evaluación de clústeres…")
def evaluar_clusters(datos: pd.DataFrame) -> pd.DataFrame:
    """Compara k=2…6 con el coeficiente de silueta."""
    X = datos[["longitud_cm", "peso_gramos"]].to_numpy()
    scaler = StandardScaler().fit(X)
    Xz = scaler.transform(X)
    filas = []
    for k in range(2, 7):
        modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
        etiquetas = modelo.fit_predict(Xz)
        filas.append({"k": k, "silueta": silhouette_score(Xz, etiquetas)})
    return pd.DataFrame(filas)


def estilo(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="white", plot_bgcolor="white", font_color="#26352E",
        margin=dict(l=18, r=18, t=46, b=20), legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor="#DDE4DB")
    fig.update_yaxes(gridcolor="#E8EDE7", zerolinecolor="#DDE4DB")
    return fig


def resumir_por_grupo(datos: pd.DataFrame, grupo: str, valor: str) -> pd.DataFrame:
    """Publica promedios por intervalos con al menos el umbral de privacidad."""
    filas = []
    for nombre, bloque in datos.groupby(grupo, observed=True):
        n = len(bloque)
        if n < UMBRAL_PRIVACIDAD:
            continue
        q = max(1, n // UMBRAL_PRIVACIDAD)
        intervalos = pd.qcut(bloque[valor], q=q, duplicates="drop")
        agregado = bloque.assign(intervalo=intervalos).groupby("intervalo", observed=True)[valor].agg(
            promedio="mean", registros="size").reset_index()
        agregado = agregado[agregado.registros >= UMBRAL_PRIVACIDAD]
        agregado["intervalo"] = [f"Intervalo {i + 1}" for i in range(len(agregado))]
        agregado[grupo] = nombre
        filas.append(agregado)
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame(columns=["intervalo", "promedio", "registros", grupo])


def resumir_pares_privado(datos: pd.DataFrame, grupo: str, x: str, y: str) -> pd.DataFrame:
    """Agrupa pares numéricos por cuantiles y excluye celdas pequeñas."""
    filas = []
    for nombre, bloque in datos.groupby(grupo, observed=True):
        if len(bloque) < UMBRAL_PRIVACIDAD:
            continue
        q = max(1, len(bloque) // UMBRAL_PRIVACIDAD)
        intervalos = pd.qcut(bloque[x], q=q, duplicates="drop")
        agregado = bloque.assign(intervalo=intervalos).groupby("intervalo", observed=True).agg(
            x_promedio=(x, "mean"), y_promedio=(y, "mean"), registros=(y, "size")).reset_index()
        agregado = agregado[agregado.registros >= UMBRAL_PRIVACIDAD]
        agregado[grupo] = nombre
        filas.append(agregado)
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame(columns=["intervalo", "x_promedio", "y_promedio", "registros", grupo])


def tabla_descriptiva() -> pd.DataFrame:
    filas = [
        ("ejemplar_id", "Texto", "—", "Identificador anonimizado"),
        ("temporada", "Categórico", "—", "Factor ambiental"),
        ("longitud_cm", "Numérico continuo", "cm LHC", "Biometría / segmentación"),
        ("peso_gramos", "Numérico continuo", "g", "Biometría / segmentación"),
        ("horas_asoleamiento", "Numérico continuo", "h/día", "Exposición ambiental"),
        ("indice_actividad", "Numérico continuo", "0–100", "Respuesta conductual"),
    ]
    return pd.DataFrame(filas, columns=["Variable", "Tipo", "Unidad", "Rol analítico"])


datos = generar_datos()
datos_limpios, limites_tukey = limpiar_datos(datos)

st.markdown(f"""
<style>
.stApp {{ background: {FONDO}; }}
[data-testid="stSidebar"] {{ background: #E7EEE6; }}
h1, h2, h3 {{ color: {VERDE}; }}
.hero {{ background: linear-gradient(110deg, {VERDE}, #28644B); padding: 1.15rem 1.4rem;
border-radius: 14px; color: white; margin-bottom: 1rem; }}
.hero p {{ color: #E8F0E9; margin-bottom: 0; }}
.callout {{ background: #FFF8E9; border-left: 5px solid {AMBAR}; padding: 1rem 1.2rem;
border-radius: 8px; margin: .6rem 0 1rem 0; }}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='hero'><h1>🌿 UMA Iguanas | Decisiones basadas en datos</h1><p>Exploración biométrica y conductual para orientar cuidados, dietas y planes de liberación.</p></div>", unsafe_allow_html=True)

with st.sidebar:
    st.title("Navegación")
    seccion = st.radio("Módulos", [
        "1 · Situación, datos y ética", "2 · Estadística exploratoria", "3 · Preparación y limpieza",
        "4 · Análisis inferencial", "5 · Segmentación K-Means", "6 · Recomendaciones ejecutivas",
        "7 · Área profesional (protegida)",
    ])
    st.divider()
    st.subheader("Filtros interactivos")
    temporada_filtro = st.multiselect("Temporada", ["Secas", "Lluvias"], default=["Secas", "Lluvias"])
    variable = st.selectbox("Variable para explorar", VARIABLES, format_func=lambda x: ETIQUETAS[x])
    k_seleccionado = st.slider("k para comparar clústeres", 2, 6, 3)
    st.caption("Los datos se generan de forma sintética; no corresponden a ejemplares reales.")
    st.caption(f"Privacidad estadística demostrativa: se muestran resultados agrupados y se suprimen grupos con menos de {UMBRAL_PRIVACIDAD} registros. No es una certificación formal de anonimato.")

filtrados = datos[datos.temporada.isin(temporada_filtro)]


if seccion.startswith("1"):
    st.header("1. Situación, datos y ética")
    st.markdown("""
    **Situación.** Una Unidad de Manejo para la Conservación de la Vida Silvestre (UMA) protege y repuebla iguana verde e iguana negra. La toma de decisiones requiere entender el desarrollo corporal y la actividad cotidiana.

    **Pregunta de decisión.** ¿Cómo clasificar automáticamente a los ejemplares según su desarrollo biométrico y qué factores ambientales (temporada y horas de asoleamiento) influyen en su actividad diaria para asignar dietas, cuidados veterinarios y planes de liberación?
    """)
    a, b, c = st.columns(3)
    a.metric("Registros sintéticos", f"{len(datos):,}")
    b.metric("Perfiles latentes", "3 × 80")
    c.metric("Temporadas", "Secas y Lluvias")
    st.info(
        "**Fuente y alcance.** No se importó un archivo externo ni se usaron mediciones de campo: "
        "DuckDB genera 240 registros sintéticos en memoria. El diseño incluye valores faltantes y extremos "
        "intencionales para practicar limpieza; las conclusiones describen la simulación, no una población real."
    )
    st.subheader("Diccionario de datos")
    st.dataframe(tabla_descriptiva(), width="stretch", hide_index=True)
    st.subheader("Registros protegidos y estadísticas agregadas")
    st.info(
        "La vista pública no presenta filas de ejemplares ni identificadores. "
        "El análisis calcula estadísticas internamente y publica resúmenes agrupados. "
        f"Las celdas con menos de {UMBRAL_PRIVACIDAD} registros se ocultan."
    )
    st.markdown("""
    <div class="callout"><b>Protocolo ético y privacidad en fauna silvestre</b><br>
    Este ejercicio utiliza datos sintéticos y no incluye coordenadas GPS exactas de nidos ni zonas de liberación. En un registro real, esa omisión reduce riesgos de saqueo y tráfico ilegal de especies protegidas conforme al marco aplicable, incluida la NOM-059-SEMARNAT. Los identificadores se excluyen de las salidas; las estadísticas se agregan y los grupos pequeños se suprimen. En producción, el acceso a datos crudos debe restringirse a profesionales autorizados y cualquier anonimización requiere revisión del riesgo de reidentificación. Las variables seleccionadas responden directamente a la decisión: talla y peso aproximan desarrollo, mientras temporada, asoleamiento y actividad permiten explorar patrones de manejo.</div>
    """, unsafe_allow_html=True)

elif seccion.startswith("2"):
    st.header("2. Estadística descriptiva y exploratoria")
    if filtrados.empty:
        st.warning("Selecciona al menos una temporada en la barra lateral para ver el análisis.")
        st.stop()
    if len(filtrados) < UMBRAL_PRIVACIDAD:
        st.warning(f"Salida suprimida: el filtro deja menos de {UMBRAL_PRIVACIDAD} registros.")
        st.stop()
    st.caption(f"Exploración agregada de {len(filtrados)} registros. No se muestran filas individuales.")
    num = filtrados[VARIABLES]
    resumen = num.agg(["mean", "median", "std"]).T
    resumen["percentil_5"] = num.quantile(.05)
    resumen["percentil_95"] = num.quantile(.95)
    resumen["rango_central_90"] = resumen["percentil_95"] - resumen["percentil_5"]
    resumen.index = [ETIQUETAS[i] for i in resumen.index]
    st.subheader("Resumen numérico dinámico")
    st.dataframe(resumen.round(2), width="stretch")
    serie = filtrados[variable].dropna()
    media, mediana = serie.mean(), serie.median()
    desviacion = serie.std()
    p05, p95 = serie.quantile(.05), serie.quantile(.95)
    if media > mediana:
        forma = "La media supera a la mediana; algunos valores altos desplazan el promedio hacia arriba."
    elif media < mediana:
        forma = "La media queda por debajo de la mediana; algunos valores bajos desplazan el promedio hacia abajo."
    else:
        forma = "La media y la mediana son iguales en esta selección."
    st.subheader("¿Cómo se leen estas medidas?")
    st.write(
        f"Para **{ETIQUETAS[variable]}**, la media es **{media:.2f} {UNIDADES[variable]}** y "
        f"la mediana es **{mediana:.2f} {UNIDADES[variable]}**. {forma} "
        f"La desviación estándar es **{desviacion:.2f} {UNIDADES[variable]}** y resume cuánto suelen apartarse los registros del promedio. "
        f"El 90% central va de **{p05:.2f} a {p95:.2f} {UNIDADES[variable]}**; se omiten extremos individuales para reducir divulgación."
    )
    por_temporada = filtrados.groupby("temporada")[variable].median().sort_values(ascending=False)
    if len(por_temporada) > 1:
        temporada_alta, temporada_baja = por_temporada.index[0], por_temporada.index[-1]
        diferencia_mediana = por_temporada.iloc[0] - por_temporada.iloc[-1]
        st.write(
            f"En la comparación por temporada, la mediana de **{temporada_alta}** supera a la de **{temporada_baja}** "
            f"por **{diferencia_mediana:.2f} {UNIDADES[variable]}**. El histograma compara la forma y concentración "
            "de los valores por temporada; la gráfica resume mediana y rango intercuartílico sin puntos individuales."
        )
    else:
        st.write(
            "El histograma agrupado muestra dónde se concentran los registros por intervalos. "
            "La gráfica de cuartiles resume la mediana y dispersión central sin mostrar valores individuales."
        )
    izquierda, derecha = st.columns(2)
    with izquierda:
        hist = resumir_por_grupo(filtrados, "temporada", variable)
        if hist.empty:
            st.info("Histograma suprimido: no hay intervalos con suficientes registros.")
        else:
            fig = px.bar(hist, x="intervalo", y="registros", color="temporada", barmode="group",
                         color_discrete_sequence=[VERDE_MEDIO, AMBAR], title=f"Distribución agrupada: {ETIQUETAS[variable]}")
            fig.update_xaxes(title="Intervalos cuantílicos")
            st.plotly_chart(estilo(fig), width="stretch")
    with derecha:
        cuartiles = filtrados.groupby("temporada")[variable].agg(
            q1=lambda s: s.quantile(.25), mediana="median", q3=lambda s: s.quantile(.75), registros="count").reset_index()
        cuartiles = cuartiles[cuartiles.registros >= UMBRAL_PRIVACIDAD]
        if cuartiles.empty:
            st.info("Resumen de cuartiles suprimido: no hay temporadas con suficientes registros.")
        else:
            fig = go.Figure()
            for _, fila in cuartiles.iterrows():
                color = VERDE_MEDIO if fila.temporada == "Secas" else AMBAR
                fig.add_trace(go.Bar(name=fila.temporada, x=[fila.q3 - fila.q1], y=[fila.temporada],
                                     base=[fila.q1], orientation="h", marker_color=color))
                fig.add_trace(go.Scatter(x=[fila.mediana], y=[fila.temporada], mode="markers",
                                         name=f"Mediana · {fila.temporada}",
                                         marker=dict(color="#222222", size=11), showlegend=False,
                                         hovertemplate="Mediana agregada: %{x:.2f}<extra></extra>"))
            fig.update_layout(title="Mediana y rango intercuartílico por temporada", barmode="overlay")
            fig.update_xaxes(title=UNIDADES[variable])
            st.plotly_chart(estilo(fig), width="stretch")
    q1, q3 = serie.quantile(.25), serie.quantile(.75)
    iqr = q3 - q1
    atipicos = filtrados[(filtrados[variable] < q1 - 1.5*iqr) | (filtrados[variable] > q3 + 1.5*iqr)]
    st.subheader("Anomalías detectadas: regla de Tukey")
    if len(atipicos) < UMBRAL_PRIVACIDAD:
        st.write(f"Límites de Tukey calculados. El conteo de atípicos se suprime porque es menor que {UMBRAL_PRIVACIDAD}; no se publican IDs ni valores individuales.")
    else:
        st.write(f"Límites: **{q1-1.5*iqr:.2f}** a **{q3+1.5*iqr:.2f}** {UNIDADES[variable]} · **{len(atipicos)}** registros atípicos (conteo agregado).")
    st.caption("Los valores extremos simulados representan posibles errores de báscula o captura de campo; conviene verificar el registro con bitácora antes de tomar decisiones individuales.")
    st.subheader("Comparación Secas vs. Lluvias")
    comparacion = datos.groupby("temporada")[VARIABLES].agg(["mean", "median", "count"])
    comparacion = comparacion.loc[comparacion[VARIABLES[0]]["count"] >= UMBRAL_PRIVACIDAD]
    st.dataframe(comparacion.round(2), width="stretch")
    actividad_resumida = datos.groupby("temporada").indice_actividad.agg(
        media="mean", mediana="median", registros="count").reset_index()
    actividad_resumida = actividad_resumida[actividad_resumida.registros >= UMBRAL_PRIVACIDAD]
    fig = px.bar(actividad_resumida, x="temporada", y="mediana", color="temporada",
                 color_discrete_sequence=[VERDE_MEDIO, AMBAR], title="Mediana agregada de actividad por temporada")
    st.plotly_chart(estilo(fig), width="stretch")
    medias = datos.groupby("temporada").indice_actividad.mean()
    mayor = medias.idxmax()
    st.info(f"Acción sugerida: la actividad media simulada es mayor en **{mayor}** ({medias[mayor]:.1f}). Ajustar observaciones y horarios de alimentación a ese patrón estacional, validándolo con datos de campo.")

elif seccion.startswith("3"):
    st.header("3. Preparación y limpieza de datos")
    st.markdown("1. **Imputación por mediana:** resiste valores extremos y conserva registros con pesaje o sensor faltante.  2. **Capping Tukey:** limita extremos plausibles de error sin eliminar observaciones biológicas.  3. **Z-score:** pone cm y gramos en escalas comparables para distancias euclidianas.")
    filas = []
    for col in ["longitud_cm", "peso_gramos", "horas_asoleamiento"]:
        antes, despues = datos[col], datos_limpios[col]
        filas.append({"Variable": ETIQUETAS[col], "Nulos antes": int(antes.isna().sum()), "Nulos después": int(despues.isna().sum()),
                      "Media antes": antes.mean(), "Media después": despues.mean(), "DE antes": antes.std(), "DE después": despues.std(),
                      "P95 antes": antes.quantile(.95), "P95 después": despues.quantile(.95)})
    comparativa = pd.DataFrame(filas)
    st.subheader("Comparativa antes vs. después")
    st.dataframe(comparativa.round(2), width="stretch", hide_index=True)
    # Cada panel usa una estadística distinta; así se ven los cambios en media,
    # dispersión y máximo sin mezclar escalas entre cm, gramos y horas.
    fig = make_subplots(rows=1, cols=3, subplot_titles=["Media", "Desviación estándar", "Máximo"])
    stats_plot = [("Media", "mean"), ("Desviación estándar", "std"), ("Percentil 95", "p95")]
    cols_bio = ["longitud_cm", "peso_gramos", "horas_asoleamiento"]
    for col, color in zip(cols_bio, [VERDE_MEDIO, AMBAR, TIERRA]):
        for panel, (nombre, metrica) in enumerate(stats_plot, start=1):
            antes_val = datos[col].quantile(.95) if metrica == "p95" else getattr(datos[col], metrica)()
            despues_val = datos_limpios[col].quantile(.95) if metrica == "p95" else getattr(datos_limpios[col], metrica)()
            fig.add_trace(go.Bar(name=f"{ETIQUETAS[col]} · antes", x=["Antes"], y=[antes_val],
                                 marker_color=color, opacity=.48, showlegend=(panel == 1)), row=1, col=panel)
            fig.add_trace(go.Bar(name=f"{ETIQUETAS[col]} · después", x=["Después"], y=[despues_val],
                                 marker_color=color, showlegend=(panel == 1)), row=1, col=panel)
    fig.update_layout(barmode="group", title="Cambios tras imputación, capping y estandarización", height=430)
    st.plotly_chart(estilo(fig), width="stretch")
    st.write("Límites Tukey aplicados:", pd.DataFrame(limites_tukey).T.round(2))
    st.caption("`longitud_z` y `peso_z` en la tabla preparada son las variables estandarizadas; las columnas biométricas conservan unidades originales tras imputación y capping.")
    st.info("Los registros preparados no se exponen en la vista pública; aquí se presentan transformaciones y estadísticas agregadas.")

elif seccion.startswith("4"):
    st.header("4. Análisis inferencial")
    st.subheader("Prueba t de dos muestras independientes")
    actividad = [datos.loc[datos.temporada.eq(t), "indice_actividad"].dropna().to_numpy() for t in ("Secas", "Lluvias")]
    t_sec, t_lluv = actividad
    stat_sec = stats.shapiro(t_sec)
    stat_lluv = stats.shapiro(t_lluv)
    levene = stats.levene(t_sec, t_lluv, center="median")
    equal_var = bool(levene.pvalue >= .05)
    resultado = stats.ttest_ind(t_sec, t_lluv, equal_var=equal_var)
    diferencia = float(t_sec.mean() - t_lluv.mean())
    if equal_var:
        gl = len(t_sec) + len(t_lluv) - 2
        var_agrupada = ((len(t_sec)-1)*t_sec.var(ddof=1) + (len(t_lluv)-1)*t_lluv.var(ddof=1)) / gl
        se = math.sqrt(var_agrupada * (1/len(t_sec) + 1/len(t_lluv)))
    else:
        se = math.sqrt((t_sec.var(ddof=1)/len(t_sec) + t_lluv.var(ddof=1)/len(t_lluv)))
        gl = (t_sec.var(ddof=1)/len(t_sec) + t_lluv.var(ddof=1)/len(t_lluv))**2 / (
            (t_sec.var(ddof=1)/len(t_sec))**2/(len(t_sec)-1) + (t_lluv.var(ddof=1)/len(t_lluv))**2/(len(t_lluv)-1))
    crit = stats.t.ppf(.975, gl)
    ic = (diferencia - crit*se, diferencia + crit*se)
    st.markdown("**H₀:** la actividad media es igual en Secas y Lluvias.  \n**H₁:** las medias de actividad difieren entre temporadas.")
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Estadístico t", f"{resultado.statistic:.3f}")
    m2.metric("p-value", f"{resultado.pvalue:.4f}")
    m3.metric("IC 95% diferencia", f"[{ic[0]:.2f}, {ic[1]:.2f}]")
    m4.metric("Varianzas", "Welch" if not equal_var else "Iguales")
    st.write(f"Normalidad Shapiro–Wilk: Secas p={stat_sec.pvalue:.3f}, Lluvias p={stat_lluv.pvalue:.3f}. Levene p={levene.pvalue:.3f}; se usa `equal_var={equal_var}` según Levene. Diferencia reportada = media Secas − media Lluvias.")
    if stat_sec.pvalue < .05 or stat_lluv.pvalue < .05:
        st.caption("Shapiro–Wilk detecta evidencia contra normalidad en al menos un grupo (α=0.05); interpreta la prueba t con cautela y revisa también gráficos y tamaño muestral.")
    else:
        st.caption("Shapiro–Wilk no detecta evidencia contra normalidad en los grupos (α=0.05). Levene guía la selección automática entre t agrupada y Welch.")
    if resultado.pvalue < .05:
        st.info("Con α=0.05 se rechaza H₀: hay evidencia de diferencia en la actividad media por temporada.")
    else:
        st.info("Con α=0.05 no se rechaza H₀: la muestra no aporta evidencia suficiente de diferencia en actividad media.")
    st.subheader("Asoleamiento y actividad: correlación y regresión lineal")
    pares = datos.dropna(subset=["horas_asoleamiento", "indice_actividad"])
    x = pares[["horas_asoleamiento"]].to_numpy()
    y = pares["indice_actividad"].to_numpy()
    modelo = LinearRegression().fit(x, y)
    pearson = stats.pearsonr(x[:, 0], y)
    predichos = modelo.predict(x)
    residuos = y - predichos
    grados_libertad = len(y) - 2
    suma_cuadrados_x = float(np.sum((x[:, 0] - x[:, 0].mean()) ** 2))
    error_estandar_pendiente = math.sqrt(float(np.sum(residuos ** 2)) / grados_libertad / suma_cuadrados_x)
    critico_pendiente = stats.t.ppf(.975, grados_libertad)
    ic_pendiente = (
        float(modelo.coef_[0] - critico_pendiente * error_estandar_pendiente),
        float(modelo.coef_[0] + critico_pendiente * error_estandar_pendiente),
    )
    normalidad_residuos = stats.shapiro(residuos)
    m1,m2,m3 = st.columns(3)
    m1.metric("Pearson r", f"{pearson.statistic:.3f}")
    m2.metric("R²", f"{modelo.score(x,y):.3f}")
    m3.metric("p-value", f"{pearson.pvalue:.4g}")
    st.write(f"Recta estimada: **actividad = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} × horas de asoleamiento**")
    direccion = "positiva" if pearson.statistic > 0 else "negativa" if pearson.statistic < 0 else "nula"
    st.write(
        f"**Interpretación.** La asociación lineal es {direccion} (r={pearson.statistic:.3f}). "
        f"Una hora adicional de asoleamiento se asocia, en promedio, con **{modelo.coef_[0]:.2f} puntos** "
        f"de diferencia en actividad (IC 95% de la pendiente: [{ic_pendiente[0]:.2f}, {ic_pendiente[1]:.2f}]). "
        f"El modelo resume **{modelo.score(x, y):.1%}** de la variación observada (R²). "
        f"Con α=0.05, el valor p { 'aporta evidencia de asociación lineal' if pearson.pvalue < .05 else 'no aporta evidencia suficiente de asociación lineal' } en estos datos simulados."
    )
    pares_graficables = resumir_pares_privado(pares, "temporada", "horas_asoleamiento", "indice_actividad")
    fig = px.scatter(pares_graficables, x="x_promedio", y="y_promedio", color="temporada",
                     color_discrete_sequence=[VERDE_MEDIO, AMBAR], title="Relación agregada entre asoleamiento y actividad")
    fig.update_traces(marker=dict(size=11))
    xs = np.linspace(pares.horas_asoleamiento.min(), pares.horas_asoleamiento.max(), 100)
    fig.add_trace(go.Scatter(x=xs, y=modelo.predict(xs.reshape(-1, 1)), mode="lines", name="Tendencia lineal",
                             line=dict(color=TIERRA, width=3)))
    st.plotly_chart(estilo(fig), width="stretch")
    diagnosticos = make_subplots(rows=1, cols=2, subplot_titles=["Residuos frente a valores ajustados", "Distribución de residuos"])
    residuos_df = pd.DataFrame({"grupo": "Todos", "ajustado": predichos, "residuo": residuos})
    residuos_agregados = resumir_pares_privado(residuos_df, "grupo", "ajustado", "residuo")
    diagnosticos.add_trace(go.Scatter(x=residuos_agregados.x_promedio, y=residuos_agregados.y_promedio,
                                      mode="markers", name="Promedio por intervalo",
                                      marker=dict(color=VERDE_MEDIO, size=10)), row=1, col=1)
    diagnosticos.add_hline(y=0, line_dash="dash", line_color=TIERRA, row=1, col=1)
    residuos_intervalos = pd.qcut(residuos, q=max(1, len(residuos) // UMBRAL_PRIVACIDAD), duplicates="drop")
    hist_residuos = pd.Series(residuos_intervalos).value_counts(sort=False).rename_axis("intervalo").reset_index(name="registros")
    hist_residuos = hist_residuos[hist_residuos.registros >= UMBRAL_PRIVACIDAD]
    hist_residuos["etiqueta"] = [f"Intervalo {i + 1}" for i in range(len(hist_residuos))]
    diagnosticos.add_trace(go.Bar(x=hist_residuos.etiqueta, y=hist_residuos.registros,
                                  name="Residuos agrupados", marker_color=AMBAR), row=1, col=2)
    diagnosticos.update_layout(title="Diagnóstico visual de la regresión", showlegend=False, height=390)
    st.plotly_chart(estilo(diagnosticos), width="stretch")
    p_residuos = "<0.001" if normalidad_residuos.pvalue < .001 else f"{normalidad_residuos.pvalue:.3f}"
    if normalidad_residuos.pvalue < .05:
        lectura_normalidad = (
            "Shapiro–Wilk detecta evidencia contra la normalidad de los residuos (α=0.05); "
            "por ello, interpreta con cautela el IC y el valor p de la pendiente."
        )
    else:
        lectura_normalidad = "Shapiro–Wilk no detecta evidencia contra la normalidad de los residuos (α=0.05)."
    st.write(
        f"Shapiro–Wilk sobre residuos: p={p_residuos}. {lectura_normalidad} "
        "En el gráfico de residuos, busca una nube alrededor de cero sin curva ni cambio marcado de amplitud; "
        "el histograma ayuda a revisar si los residuos son aproximadamente simétricos. "
        "La independencia también depende del diseño y no queda demostrada por estas gráficas. "
        "Estas comprobaciones son diagnósticos, no demuestran que se cumplan los supuestos. "
        "La gráfica muestra promedios por intervalos con el umbral mínimo de privacidad; no puntos individuales."
    )
    st.markdown("<div class='callout'><b>Limitaciones:</b> correlación no implica causalidad. En un reptil ectotermo, humedad, disponibilidad de alimento, parásitos, estado reproductivo y manejo también pueden influir en la actividad. La simulación sirve para enseñar el método, no para prescribir acciones clínicas.</div>", unsafe_allow_html=True)

elif seccion.startswith("5"):
    st.header("5. Segmentación inteligente con K-Means")
    evaluacion = evaluar_clusters(datos_limpios)
    seleccionado = KMeans(n_clusters=k_seleccionado, random_state=42, n_init=20)
    X = datos_limpios[["longitud_cm", "peso_gramos"]].to_numpy()
    scaler = StandardScaler().fit(X)
    etiquetas = seleccionado.fit_predict(scaler.transform(X))
    sil_sel = silhouette_score(scaler.transform(X), etiquetas)
    kopt = int(evaluacion.loc[evaluacion.silueta.idxmax(), "k"])
    st.write(f"La evaluación solicita k={k_seleccionado}; silueta para esta alternativa: **{sil_sel:.3f}**. El valor óptimo entre 2 y 6 por silueta es **k={kopt}**.")
    if k_seleccionado != kopt:
        st.subheader(f"Vista comparativa de la alternativa k={k_seleccionado}")
        centros_alt = scaler.inverse_transform(seleccionado.cluster_centers_)
        orden_alt = np.argsort(centros_alt[:, 0])
        nombres_alt = [f"Alternativa {i + 1}" for i in range(k_seleccionado)]
        mapa_alt = {int(cluster): nombres_alt[pos] for pos, cluster in enumerate(orden_alt)}
        segmentos_alt = np.array([mapa_alt[int(cluster)] for cluster in etiquetas])
        perfil_alt = datos_limpios.assign(segmento=segmentos_alt).groupby("segmento").agg(
            ejemplares=("ejemplar_id", "count"), longitud_media_cm=("longitud_cm", "mean"),
            peso_medio_g=("peso_gramos", "mean"), actividad_media=("indice_actividad", "mean")).reset_index()
        perfil_alt["Acción de manejo"] = "Comparación exploratoria; validar antes de aplicar."
        perfil_alt_publico = perfil_alt.loc[perfil_alt.ejemplares >= UMBRAL_PRIVACIDAD].copy()
        if not perfil_alt_publico.empty:
            fig_alt = px.scatter(
                perfil_alt_publico, x="longitud_media_cm", y="peso_medio_g", color="segmento",
                size="ejemplares", text="segmento",
                color_discrete_sequence=PALETA + ["#668B75", "#B68A57", "#667B85"],
                title=f"Promedios biométricos con la alternativa k={k_seleccionado}",
            )
            fig_alt.update_traces(marker=dict(sizemin=14), textposition="top center")
            st.plotly_chart(estilo(fig_alt), width="stretch")
        else:
            st.info(f"Con k={k_seleccionado}, todos los grupos tienen menos de {UMBRAL_PRIVACIDAD} registros; se suprimen sus promedios.")
        ocultos_alt = int((perfil_alt.ejemplares < UMBRAL_PRIVACIDAD).sum())
        mascara_alt = perfil_alt.ejemplares < UMBRAL_PRIVACIDAD
        perfil_alt = perfil_alt.astype({
            "longitud_media_cm": "object", "peso_medio_g": "object",
            "actividad_media": "object", "ejemplares": "object",
        })
        perfil_alt.loc[mascara_alt, ["longitud_media_cm", "peso_medio_g", "actividad_media", "Acción de manejo"]] = "Suprimido (<10)"
        perfil_alt.loc[mascara_alt, "segmento"] = "Grupo suprimido"
        perfil_alt.loc[mascara_alt, "ejemplares"] = "<10 (suprimido)"
        st.dataframe(perfil_alt, width="stretch", hide_index=True)
        st.caption("La gráfica y la tabla muestran promedios agregados; nunca puntos ni filas individuales.")
        if ocultos_alt:
            st.caption(f"{ocultos_alt} grupo(s) de la alternativa se suprimen por tener menos de {UMBRAL_PRIVACIDAD} registros.")
    fig = px.line(evaluacion, x="k", y="silueta", markers=True, title="Coeficiente de silueta por número de clústeres", color_discrete_sequence=[VERDE_MEDIO])
    fig.add_trace(go.Scatter(x=[kopt], y=[evaluacion.loc[evaluacion.k.eq(kopt), "silueta"].iloc[0]], mode="markers", marker=dict(size=14, color=AMBAR), name="k óptimo"))
    if k_seleccionado != kopt:
        fig.add_trace(go.Scatter(
            x=[k_seleccionado],
            y=[evaluacion.loc[evaluacion.k.eq(k_seleccionado), "silueta"].iloc[0]],
            mode="markers", marker=dict(size=13, color=VERDE, symbol="diamond"),
            name="k seleccionado",
        ))
    st.plotly_chart(estilo(fig), width="stretch")
    st.caption("K-Means definitivo usa el k que maximiza silueta. Para este caso didáctico se espera recuperar tres perfiles latentes; revise la curva y el tamaño de cada segmento.")
    # Ajuste final a k óptimo y recuperación explícita de centroides en unidades reales.
    k_optimo = kopt
    modelo_final = KMeans(n_clusters=k_optimo, random_state=42, n_init=20).fit(scaler.transform(X))
    centros = scaler.inverse_transform(modelo_final.cluster_centers_)
    orden = np.argsort(centros[:, 0])
    nombres = [PERFILES[min(i, 2)] if k_optimo == 3 else f"Grupo {i+1}" for i in range(k_optimo)]
    mapa = {int(cluster): nombres[pos] for pos, cluster in enumerate(orden)}
    asignadas = np.array([mapa[int(cluster)] for cluster in modelo_final.labels_])
    if k_optimo == 3:
        perfil = datos_limpios.assign(segmento=asignadas).groupby("segmento").agg(
            ejemplares=("ejemplar_id", "count"), longitud_media_cm=("longitud_cm", "mean"),
            peso_medio_g=("peso_gramos", "mean"), actividad_media=("indice_actividad", "mean")).reset_index()
        perfil["Acción de manejo"] = perfil.segmento.map(ACCIONES)
    else:
        perfil = datos_limpios.assign(segmento=asignadas).groupby("segmento").agg(
            ejemplares=("ejemplar_id", "count"), longitud_media_cm=("longitud_cm", "mean"),
            peso_medio_g=("peso_gramos", "mean"), actividad_media=("indice_actividad", "mean")).reset_index()
        perfil["Acción de manejo"] = "Validar biometría y asignar protocolo veterinario según etapa de desarrollo."
    perfil = perfil.sort_values("longitud_media_cm").reset_index(drop=True)
    perfil_publico = perfil.loc[perfil.ejemplares >= UMBRAL_PRIVACIDAD].copy()
    if not perfil_publico.empty:
        fig = px.scatter(perfil_publico, x="longitud_media_cm", y="peso_medio_g", color="segmento",
                         size="ejemplares", text="segmento",
                         color_discrete_sequence=PALETA + ["#668B75", "#B68A57", "#667B85"],
                         title="Promedios biométricos por segmento publicable")
        fig.update_traces(marker=dict(sizemin=14), textposition="top center")
        st.plotly_chart(estilo(fig), width="stretch")
    st.caption(f"Se muestran promedios de segmento solo cuando n ≥ {UMBRAL_PRIVACIDAD}; no se grafican ejemplares individuales.")
    ocultos = int((perfil.ejemplares < UMBRAL_PRIVACIDAD).sum())
    mascara_oculta = perfil.ejemplares < UMBRAL_PRIVACIDAD
    # Las columnas numéricas deben aceptar etiquetas de supresión en pandas 3.x.
    perfil = perfil.astype({
        "longitud_media_cm": "object",
        "peso_medio_g": "object",
        "actividad_media": "object",
        "ejemplares": "object",
    })
    perfil.loc[mascara_oculta, ["longitud_media_cm", "peso_medio_g", "actividad_media", "Acción de manejo"]] = "Suprimido (<10)"
    perfil.loc[mascara_oculta, "segmento"] = "Grupo suprimido"
    perfil.loc[mascara_oculta, "ejemplares"] = "<10 (suprimido)"
    st.subheader("Perfilamiento y acción operativa")
    st.dataframe(perfil, width="stretch", hide_index=True)
    if ocultos:
        st.caption(f"{ocultos} segmento(s) suprimido(s) por tener menos de {UMBRAL_PRIVACIDAD} registros.")
    st.caption("La barra lateral permite comparar un k alternativo; el gráfico final y los perfiles ejecutivos mantienen el k elegido por el criterio de silueta.")

elif seccion.startswith("6"):
    st.header("6. Storytelling y recomendaciones ejecutivas")
    st.subheader("Situación → Hallazgos → Plan priorizado")
    medias = datos.groupby("temporada").indice_actividad.mean()
    k_eval = evaluar_clusters(datos_limpios)
    k_opt = int(k_eval.loc[k_eval.silueta.idxmax(), "k"])
    st.markdown(f"""
    **Situación.** La UMA necesita usar tiempo, alimento y supervisión veterinaria con criterio, sin exponer ubicaciones sensibles.

    **Hallazgos del ejercicio.** Se modelaron tres perfiles biométricos balanceados y ruido de campo intencional. La curva de silueta selecciona **k={k_opt}**; la actividad media simulada es {medias.idxmax().lower()} en **{medias.idxmax()}**. La relación entre asoleamiento y actividad se analiza como asociación, sujeta a factores ambientales no medidos.

    **Plan priorizado.** (1) Proteger y reforzar nutrición de juveniles; (2) programar aclimatación, marcaje seguro y liberación controlada de subadultos; (3) reservar capacidad veterinaria y refugio para adultos reproductores; (4) revisar anomalías contra bitácoras y capturar humedad, alimento y condición clínica para mejorar el análisis.
    """)
    st.subheader("Simulador interactivo de conservación")
    st.caption("Escenario didáctico anual. Asume que el presupuesto financia rehabilitación a un costo promedio por ejemplar; usa porcentajes de supervivencia para estimar resultados, no como pronóstico de campo.")
    presupuesto = st.slider("Presupuesto anual disponible (MXN)", 0, 500000, 120000, step=5000)
    costo = st.number_input("Costo promedio de rehabilitación por ejemplar (MXN)", min_value=100, max_value=50000, value=3000, step=100)
    segmentos = ["Juveniles en Crecimiento", "Subadultos en Transición", "Adultos Reproductores (Pie de Cría)"]
    asignaciones_presupuesto = st.columns(3)
    porcentajes = {}
    for col, segmento, p_default in zip(asignaciones_presupuesto, segmentos, [45, 35, 20]):
        with col:
            st.markdown(f"**{segmento}**")
            porcentajes[segmento] = st.slider(f"Presupuesto % · {segmento}", 0, 100, p_default, key=f"budget_{segmento}")
    total_pct = sum(porcentajes.values())
    if total_pct != 100:
        st.warning(f"La distribución suma {total_pct}%. Se normalizará proporcionalmente para calcular el escenario.")
    supervivencia = {}
    cols = st.columns(3)
    for col, segmento, pct in zip(cols, segmentos, [75, 65, 85]):
        with col:
            supervivencia[segmento] = st.slider(f"Supervivencia esperada · {segmento}", 0, 100, pct, key=f"survival_{segmento}")
    filas_sim = []
    for segmento in segmentos:
        proporcion = porcentajes[segmento] / total_pct if total_pct else 0
        financiados = int((presupuesto * proporcion) // costo)
        liberados = int(round(financiados * supervivencia[segmento] / 100))
        filas_sim.append({"Segmento": segmento, "Presupuesto estimado": presupuesto * proporcion,
                          "Ejemplares financiables": financiados, "Supervivencia": f"{supervivencia[segmento]}%",
                          "Rehabilitados/liberados estimados": liberados})
    simulacion = pd.DataFrame(filas_sim)
    total_liberados = int(simulacion["Rehabilitados/liberados estimados"].sum())
    prev = int((presupuesto // costo) * .65)
    st.metric("Ejemplares estimados rehabilitados o liberados al año", total_liberados, delta=f"{total_liberados-prev:+d} vs. referencia base")
    st.dataframe(simulacion.style.format({"Presupuesto estimado": "${:,.0f}"}), width="stretch", hide_index=True)
    st.caption("Referencia base: mismo presupuesto y costo por ejemplar, con 65% de supervivencia uniforme. Valores esperados redondeados.")

else:
    st.header("7. Área profesional para datos reales")
    st.warning(
        "Esta zona es distinta de la demostración pública. Solo deben entrar profesionales cuyos correos "
        "estén autorizados; los datos cargados aquí no se agregan a la simulación pública."
    )
    try:
        configuracion_auth = st.secrets.get("auth", {})
        configuracion_acceso = st.secrets.get("access", {})
    except StreamlitSecretNotFoundError:
        configuracion_auth = {}
        configuracion_acceso = {}
    campos_oidc = ("redirect_uri", "cookie_secret", "client_id", "client_secret", "server_metadata_url")
    correos_permitidos = configuracion_acceso.get("allowed_emails", [])
    oidc_configurado = (
        all(configuracion_auth.get(campo) for campo in campos_oidc)
        and isinstance(correos_permitidos, (list, tuple))
        and bool(correos_permitidos)
    )

    if not oidc_configurado:
        st.error(
            "El acceso está cerrado porque falta configurar Google OIDC y la lista de correos autorizados "
            "en Streamlit Secrets. No cargues datos reales hasta completar esa configuración."
        )
        st.markdown("""
        **Configuración requerida en Streamlit Cloud → app → Settings → Secrets:**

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

        Registra esa URL de retorno en el cliente OAuth de Google. No guardes estos valores en GitHub.
        """)
    elif not getattr(st.user, "is_logged_in", False):
        st.info("Inicia sesión con Google. Solo los correos de la lista autorizada podrán continuar.")
        st.button("Iniciar sesión con Google", on_click=st.login)
    else:
        correo_usuario = str(getattr(st.user, "email", "")).strip().casefold()
        correo_verificado = bool(getattr(st.user, "email_verified", False))
        lista_autorizada = {str(correo).strip().casefold() for correo in correos_permitidos}
        if not correo_verificado or correo_usuario not in lista_autorizada:
            st.error("Acceso denegado. Esta cuenta no está en la lista de profesionales autorizados.")
            st.button("Cerrar sesión", on_click=st.logout)
        else:
            st.success("Acceso autorizado. Los archivos se procesan en esta sesión y no se guardan en DuckDB ni en el repositorio.")
            st.button("Cerrar sesión", on_click=st.logout)
            archivo = st.file_uploader(
                "CSV biométrico autorizado",
                type=["csv"],
                help="Solo se aceptan temporada, longitud_cm, peso_gramos, horas_asoleamiento e indice_actividad. No incluyas IDs ni ubicaciones.",
            )
            if archivo is not None:
                try:
                    registros_privados = pd.read_csv(archivo)
                except (UnicodeDecodeError, pd.errors.ParserError, ValueError):
                    st.error("No se pudo leer el CSV. Verifica el formato sin compartir aquí los registros.")
                else:
                    if registros_privados.columns.has_duplicates or set(registros_privados.columns) != ESQUEMA_CSV_PRIVADO:
                        st.error(
                            "Archivo rechazado. Debe contener exactamente las cinco columnas indicadas, "
                            "sin identificadores, nombres, coordenadas ni campos adicionales."
                        )
                    else:
                        analisis_privado = registros_privados.copy()
                        analisis_privado["temporada"] = analisis_privado["temporada"].astype("string").str.strip()
                        columnas_numericas = ESQUEMA_CSV_PRIVADO - {"temporada"}
                        for columna in columnas_numericas:
                            analisis_privado[columna] = pd.to_numeric(analisis_privado[columna], errors="coerce")
                        analisis_privado = analisis_privado.dropna(subset=list(ESQUEMA_CSV_PRIVADO))
                        analisis_privado = analisis_privado[
                            analisis_privado.temporada.isin(["Secas", "Lluvias"])
                        ]
                        resumen_privado = analisis_privado.groupby("temporada").agg(
                            registros=("temporada", "size"),
                            longitud_media_cm=("longitud_cm", "mean"),
                            peso_medio_g=("peso_gramos", "mean"),
                            asoleamiento_medio_h=("horas_asoleamiento", "mean"),
                            actividad_media=("indice_actividad", "mean"),
                        ).reset_index()
                        resumen_visible = resumen_privado[
                            resumen_privado.registros >= UMBRAL_PRIVACIDAD
                        ].drop(columns="registros").round(2)
                        if resumen_visible.empty:
                            st.info(
                                f"No se muestra ningún resultado: cada grupo debe tener al menos "
                                f"{UMBRAL_PRIVACIDAD} registros válidos."
                            )
                        else:
                            st.subheader("Resumen agregado de la sesión protegida")
                            st.dataframe(resumen_visible, width="stretch", hide_index=True)
                            st.caption(
                                f"Se excluyen grupos con menos de {UMBRAL_PRIVACIDAD} registros. "
                                "No se muestran ni exportan filas individuales. Revisa estos resultados antes de compartirlos."
                            )

st.divider()
st.caption("UMA Iguanas · Datos sintéticos reproducibles con semilla fija · Material académico de Análisis y Exploración de Datos")
