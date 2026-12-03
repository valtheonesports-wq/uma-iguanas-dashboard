"""Panel educativo de análisis de partidas sintéticas de League of Legends."""

from __future__ import annotations

import math

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="League of Legends | Análisis de partidas", page_icon="🎮", layout="wide")

VERDE = "#164E3B"
VERDE_MEDIO = "#2D7458"
AMBAR = "#D49432"
TIERRA = "#9B6243"
PALETA = [VERDE_MEDIO, AMBAR, TIERRA]
UMBRAL_PRIVACIDAD = 10
CODIGO_DEMO = "LOL-DEMO-2026"
GRUPOS_RANGO = ["Rango bajo", "Rango alto"]
ROLES = ["Arriba", "Jungla", "Centro", "Tirador", "Soporte"]
METRICAS = [
    "subditos_por_minuto", "vision_por_minuto", "muertes",
    "participacion_objetivos_pct", "participacion_combate_pct", "diferencia_oro_min_15",
]
ETIQUETAS = {
    "subditos_por_minuto": "Súbditos eliminados por minuto",
    "vision_por_minuto": "Puntaje de visión por minuto",
    "muertes": "Muertes por partida",
    "participacion_objetivos_pct": "Participación en objetivos (%)",
    "participacion_combate_pct": "Participación en combates (%)",
    "diferencia_oro_min_15": "Diferencia de oro al minuto 15",
    "resultado": "Resultado de la partida",
    "grupo_rango": "Grupo de rango",
    "rol": "Posición",
}


@st.cache_data(show_spinner="Generando partidas sintéticas…")
def generar_datos() -> pd.DataFrame:
    """Crea un ejemplo reproducible; sus patrones no provienen de jugadores reales."""
    rng = np.random.default_rng(42)
    filas: list[dict[str, object]] = []
    ajustes_rol = {
        "Arriba": (0.35, 0.02, 0.0, -2.0, -1.0),
        "Jungla": (-0.75, 0.25, 0.4, 8.0, 6.0),
        "Centro": (0.25, 0.04, 0.0, 0.0, 1.0),
        "Tirador": (0.75, -0.12, -0.3, -1.0, -2.0),
        "Soporte": (-2.0, 0.62, 0.8, 7.0, 5.0),
    }
    for rango in GRUPOS_RANGO:
        alto = rango == "Rango alto"
        for rol in ROLES:
            aj_cs, aj_vision, aj_muertes, aj_objetivos, aj_combates = ajustes_rol[rol]
            for _ in range(24):
                cs = rng.normal(6.0 if alto else 4.35, 0.72) + aj_cs
                vision = rng.normal(1.38 if alto else 0.82, 0.24) + aj_vision
                muertes = rng.normal(4.8 if alto else 7.35, 1.45) + aj_muertes
                objetivos = rng.normal(63 if alto else 44, 10) + aj_objetivos
                combates = rng.normal(61 if alto else 50, 10) + aj_combates
                oro_15 = rng.normal(260 if alto else -220, 850) + (aj_objetivos * 18)
                prob_victoria = 1 / (1 + np.exp(-np.clip(
                    (objetivos - 52) / 14 + (oro_15 / 1300) - (muertes - 6) / 5, -8, 8
                )))
                filas.append({
                    "partida_demo": f"PARTIDA-{len(filas) + 1:03d}",
                    "grupo_rango": rango,
                    "rol": rol,
                    "subditos_por_minuto": float(np.clip(cs, 0.2, 12)),
                    "vision_por_minuto": float(np.clip(vision, 0.05, 4)),
                    "muertes": float(np.clip(muertes, 0, 25)),
                    "participacion_objetivos_pct": float(np.clip(objetivos, 0, 100)),
                    "participacion_combate_pct": float(np.clip(combates, 0, 100)),
                    "diferencia_oro_min_15": float(oro_15),
                    "resultado": "Victoria" if rng.random() < prob_victoria else "Derrota",
                })
    datos = pd.DataFrame(filas)
    datos.loc[[7, 34, 88, 133, 209], "vision_por_minuto"] = np.nan
    datos.loc[[19, 63, 172], "subditos_por_minuto"] = np.nan
    datos.loc[51, "muertes"] = 24
    datos.loc[190, "subditos_por_minuto"] = 0.25

    con = duckdb.connect(database=":memory:")
    con.register("partidas_generadas", datos)
    resultado = con.execute("SELECT * FROM partidas_generadas ORDER BY partida_demo").df()
    con.close()
    return resultado


def preparar_datos(datos: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    preparados = datos.copy()
    limites: dict[str, dict[str, float]] = {}
    for columna in METRICAS:
        mediana = float(preparados[columna].median())
        q1, q3 = preparados[columna].quantile([0.25, 0.75])
        amplitud = q3 - q1
        inferior = float(q1 - 1.5 * amplitud)
        superior = float(q3 + 1.5 * amplitud)
        limites[columna] = {"mediana": mediana, "inferior": inferior, "superior": superior}
        preparados[columna] = preparados[columna].fillna(mediana).clip(inferior, superior)
    return preparados, limites


def estilo(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="white", plot_bgcolor="white", font_color="#26352E",
        margin=dict(l=18, r=18, t=48, b=22), legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor="#DDE4DB")
    fig.update_yaxes(gridcolor="#E8EDE7", zerolinecolor="#DDE4DB")
    return fig


def crear_diccionario() -> pd.DataFrame:
    return pd.DataFrame([
        ("Grupo de rango", "Categórico", "Rango bajo / Rango alto", "Comparación didáctica"),
        ("Posición", "Categórico", "Cinco posiciones", "Factor de contexto"),
        (ETIQUETAS["subditos_por_minuto"], "Numérico continuo", "súbditos/minuto", "Control de oleadas y farmeo"),
        (ETIQUETAS["vision_por_minuto"], "Numérico continuo", "puntos/minuto", "Visión y control del mapa"),
        (ETIQUETAS["muertes"], "Numérico discreto", "muertes/partida", "Supervivencia"),
        (ETIQUETAS["participacion_objetivos_pct"], "Porcentaje", "%", "Participación en objetivos"),
        (ETIQUETAS["participacion_combate_pct"], "Porcentaje", "%", "Coordinación de equipo"),
        (ETIQUETAS["diferencia_oro_min_15"], "Numérico continuo", "oro", "Ventaja temprana"),
        (ETIQUETAS["resultado"], "Categórico", "Victoria / Derrota", "Resultado simulado"),
    ], columns=["Variable", "Tipo", "Unidad", "Uso en el análisis"])


datos = generar_datos()
datos_limpios, limites_tukey = preparar_datos(datos)

st.markdown(f"""
<style>
.stApp {{ background: #F4F6F1; }}
[data-testid="stSidebar"] {{ background: #E7EEE6; }}
h1, h2, h3 {{ color: {VERDE}; }}
.hero {{ background: linear-gradient(110deg, {VERDE}, #28644B); padding: 1.15rem 1.4rem;
border-radius: 14px; color: white; margin-bottom: 1rem; }}
.hero p {{ color: #E8F0E9; margin-bottom: 0; }}
.callout {{ background: #FFF8E9; border-left: 5px solid {AMBAR}; padding: 1rem 1.2rem;
border-radius: 8px; margin: .6rem 0 1rem 0; }}
</style>
""", unsafe_allow_html=True)
st.markdown(
    "<div class='hero'><h1>🎮 League of Legends | Análisis de partidas</h1>"
    "<p>Exploración de hábitos de juego, toma de decisiones y objetivos por grupo de rango.</p></div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Navegación")
    seccion = st.radio("Módulos", [
        "1 · Situación, datos y ética", "2 · Exploración de partidas", "3 · Limpieza de datos",
        "4 · Análisis estadístico", "5 · Estilos de juego", "6 · Recomendaciones",
        "7 · Privacidad (demostración)",
    ])
    st.divider()
    st.subheader("Filtros")
    rangos = st.multiselect("Grupo de rango", GRUPOS_RANGO, default=GRUPOS_RANGO)
    variable = st.selectbox("Indicador para explorar", METRICAS, format_func=lambda x: ETIQUETAS[x])
    k_seleccionado = st.slider("Cantidad de grupos para comparar (k)", 2, 6, 3)
    st.caption("Todos los datos de este panel son sintéticos; no representan partidas reales ni cuentas de jugadores.")
    st.caption("Las comparaciones públicas son agregadas. Los grupos con menos de 10 registros se ocultan.")

filtrados = datos_limpios[datos_limpios.grupo_rango.isin(rangos)].copy()

if seccion.startswith("1"):
    st.header("1. Situación, datos y ética")
    st.markdown("""
    **Situación.** Quien juega partidas clasificatorias suele preguntarse qué hábitos puede mejorar y qué cambia entre distintos niveles de juego.

    **Pregunta de decisión.** ¿Qué indicadores de una partida —farmeo, visión, muertes y participación en objetivos— ayudan a comparar grupos de rango y a proponer una rutina de práctica?
    """)
    a, b, c = st.columns(3)
    a.metric("Partidas de ejemplo", f"{len(datos):,}")
    b.metric("Grupos comparados", "2")
    c.metric("Posiciones incluidas", "5")
    st.info(
        "**Fuente y alcance.** Este panel genera 240 partidas ficticias en memoria con DuckDB. "
        "Los valores se diseñaron para enseñar limpieza, estadística y segmentación; no se descargaron "
        "de Riot Games ni de jugadores reales. Por eso, sus diferencias no prueban que todas las personas "
        "de rango bajo o alto jueguen de una manera determinada."
    )
    st.subheader("Diccionario de datos")
    st.dataframe(crear_diccionario(), width="stretch", hide_index=True)
    st.subheader("Decisión y cuidado de datos")
    st.markdown("""
    El ejemplo no contiene nombres de usuario, identificadores de cuenta, chats ni datos de contacto. La vista pública presenta resúmenes; la sección 7 simula el acceso a una muestra sintética. Para estudiar partidas reales habría que usar una fuente autorizada, quitar identificadores y revisar las condiciones de uso antes de publicar.
    """)

elif seccion.startswith("2"):
    st.header("2. Exploración de partidas")
    if not rangos or len(filtrados) < UMBRAL_PRIVACIDAD:
        st.warning(f"Selecciona al menos un grupo con {UMBRAL_PRIVACIDAD} partidas o más.")
        st.stop()
    st.caption(f"Se exploran {len(filtrados)} partidas sintéticas; no se muestran cuentas individuales.")
    filas = []
    for grupo, bloque in filtrados.groupby("grupo_rango"):
        serie = bloque[variable].dropna()
        filas.append({
            "Grupo de rango": grupo,
            "Media": serie.mean(),
            "Mediana": serie.median(),
            "Desviación estándar": serie.std(),
            "Límite inferior (5 %)": serie.quantile(.05),
            "Límite superior (95 %)": serie.quantile(.95),
            "Partidas": len(serie),
        })
    resumen = pd.DataFrame(filas).round(2)
    resumen = resumen[resumen.Partidas >= UMBRAL_PRIVACIDAD]
    st.subheader(f"Resumen: {ETIQUETAS[variable]}")
    st.dataframe(resumen, width="stretch", hide_index=True)
    izquierda, derecha = st.columns(2)
    with izquierda:
        fig = px.histogram(
            filtrados, x=variable, color="grupo_rango", barmode="overlay", opacity=.72,
            nbins=12, color_discrete_sequence=[VERDE_MEDIO, AMBAR],
            title=f"Distribución agrupada: {ETIQUETAS[variable]}",
            labels={variable: ETIQUETAS[variable], "grupo_rango": "Grupo de rango"},
        )
        st.plotly_chart(estilo(fig), width="stretch")
    with derecha:
        mediana_grupo = filtrados.groupby("grupo_rango")[variable].median().reset_index()
        fig = px.bar(
            mediana_grupo, x="grupo_rango", y=variable, color="grupo_rango",
            color_discrete_sequence=[VERDE_MEDIO, AMBAR],
            title=f"Mediana por grupo: {ETIQUETAS[variable]}",
            labels={variable: ETIQUETAS[variable], "grupo_rango": "Grupo de rango"},
        )
        st.plotly_chart(estilo(fig), width="stretch")
    st.caption("La media resume el promedio; la mediana ayuda cuando hay valores extremos. Los límites muestran el 90 % central aproximado.")

elif seccion.startswith("3"):
    st.header("3. Limpieza y preparación")
    st.markdown(
        "Se introdujeron de forma intencional algunos datos faltantes y extremos. "
        "Los faltantes se sustituyen por la mediana y los extremos se recortan con la regla de Tukey. "
        "Para comparar indicadores en escalas distintas se usa la puntuación z."
    )
    filas = []
    for columna in METRICAS:
        antes = datos[columna]
        despues = datos_limpios[columna]
        filas.append({
            "Indicador": ETIQUETAS[columna],
            "Datos faltantes antes": int(antes.isna().sum()),
            "Datos faltantes después": int(despues.isna().sum()),
            "Media antes": antes.mean(),
            "Media después": despues.mean(),
            "Desviación estándar antes": antes.std(),
            "Desviación estándar después": despues.std(),
        })
    st.dataframe(pd.DataFrame(filas).round(2), width="stretch", hide_index=True)
    st.subheader("Límites usados para revisar valores extremos")
    tabla_limites = pd.DataFrame(limites_tukey).T.rename(columns={
        "mediana": "Mediana para faltantes", "inferior": "Límite inferior", "superior": "Límite superior",
    })
    tabla_limites.index = [ETIQUETAS[col] for col in tabla_limites.index]
    tabla_limites.index.name = "Indicador"
    st.dataframe(tabla_limites.round(2), width="stretch")
    st.info("La pantalla publica estadísticas de limpieza, no las filas de cada partida.")

elif seccion.startswith("4"):
    st.header("4. Análisis estadístico")
    bajo = filtrados.loc[filtrados.grupo_rango.eq("Rango bajo"), "participacion_objetivos_pct"].dropna()
    alto = filtrados.loc[filtrados.grupo_rango.eq("Rango alto"), "participacion_objetivos_pct"].dropna()
    if len(bajo) < 2 or len(alto) < 2:
        st.warning("Selecciona ambos grupos de rango para comparar sus partidas.")
        st.stop()
    resultado_t = stats.ttest_ind(alto, bajo, equal_var=False)
    diferencia = float(alto.mean() - bajo.mean())
    var_alto, var_bajo = alto.var(ddof=1) / len(alto), bajo.var(ddof=1) / len(bajo)
    error = math.sqrt(var_alto + var_bajo)
    grados = (var_alto + var_bajo) ** 2 / (var_alto**2 / (len(alto) - 1) + var_bajo**2 / (len(bajo) - 1))
    critico = stats.t.ppf(.975, grados)
    intervalo = (diferencia - critico * error, diferencia + critico * error)
    st.subheader("Participación en objetivos: rango alto frente a rango bajo")
    st.markdown("**Hipótesis inicial:** ambos grupos tienen la misma participación promedio. **Hipótesis alternativa:** sus promedios son diferentes.")
    a, b, c = st.columns(3)
    a.metric("Estadístico t", f"{resultado_t.statistic:.3f}")
    b.metric("Valor p", f"{resultado_t.pvalue:.4f}")
    c.metric("Intervalo de confianza (95 %)", f"[{intervalo[0]:.1f}, {intervalo[1]:.1f}] puntos")
    st.caption("Se usa la prueba t de Welch, que permite varianzas distintas. Un valor p pequeño es evidencia contra la igualdad de promedios en este ejemplo; no demuestra causalidad ni describe partidas reales.")
    pares = filtrados[["vision_por_minuto", "participacion_objetivos_pct", "grupo_rango"]].dropna()
    if len(pares) >= 3:
        correlacion = stats.pearsonr(pares.vision_por_minuto, pares.participacion_objetivos_pct)
        modelo = LinearRegression().fit(pares[["vision_por_minuto"]], pares["participacion_objetivos_pct"])
        x_rango = np.linspace(pares.vision_por_minuto.min(), pares.vision_por_minuto.max(), 80)
        puntos = pares.groupby("grupo_rango").agg(
            vision_promedio=("vision_por_minuto", "mean"),
            objetivos_promedio=("participacion_objetivos_pct", "mean"),
        ).reset_index()
        fig = px.scatter(
            puntos, x="vision_promedio", y="objetivos_promedio", color="grupo_rango",
            text="grupo_rango", color_discrete_sequence=[VERDE_MEDIO, AMBAR],
            title="Visión y participación promedio en objetivos",
            labels={"vision_promedio": "Puntaje de visión por minuto", "objetivos_promedio": "Participación en objetivos (%)", "grupo_rango": "Grupo de rango"},
        )
        fig.add_trace(go.Scatter(
            x=x_rango, y=modelo.predict(x_rango.reshape(-1, 1)), mode="lines",
            name="Tendencia lineal", line=dict(color=TIERRA, width=3),
        ))
        st.plotly_chart(estilo(fig), width="stretch")
        a, b, c = st.columns(3)
        a.metric("Correlación de Pearson (r)", f"{correlacion.statistic:.3f}")
        b.metric("Porcentaje de variación resumida (R²)", f"{modelo.score(pares[["vision_por_minuto"]], pares.participacion_objetivos_pct):.3f}")
        c.metric("Valor p de la correlación", f"{correlacion.pvalue:.4g}")
        st.caption("La correlación muestra asociación lineal; una mayor visión no significa por sí sola que cause más participación en objetivos.")

elif seccion.startswith("5"):
    st.header("5. Agrupamiento de estilos de juego")
    columnas_modelo = [
        "subditos_por_minuto", "vision_por_minuto", "muertes", "participacion_objetivos_pct",
    ]
    if len(filtrados) <= k_seleccionado:
        st.warning("Selecciona más partidas para comparar esa cantidad de grupos.")
        st.stop()
    matriz = filtrados[columnas_modelo].to_numpy()
    escalador = StandardScaler().fit(matriz)
    matriz_z = escalador.transform(matriz)
    maximo_k = min(6, len(filtrados) - 1)
    evaluacion = []
    for k in range(2, maximo_k + 1):
        modelo = KMeans(n_clusters=k, random_state=42, n_init=20)
        etiquetas = modelo.fit_predict(matriz_z)
        evaluacion.append({"Cantidad de grupos (k)": k, "Silueta": silhouette_score(matriz_z, etiquetas)})
    evaluacion_df = pd.DataFrame(evaluacion)
    k_optimo = int(evaluacion_df.loc[evaluacion_df.Silueta.idxmax(), "Cantidad de grupos (k)"])
    k_actual = min(k_seleccionado, maximo_k)
    modelo = KMeans(n_clusters=k_actual, random_state=42, n_init=20).fit(matriz_z)
    st.write(f"La gráfica compara la cantidad de grupos (k). La silueta más alta aparece en **k={k_optimo}**; el control lateral está en **k={k_actual}**.")
    fig = px.line(evaluacion_df, x="Cantidad de grupos (k)", y="Silueta", markers=True, title="Calidad de separación según la cantidad de grupos")
    fig.add_trace(go.Scatter(
        x=[k_optimo], y=[evaluacion_df.loc[evaluacion_df["Cantidad de grupos (k)"].eq(k_optimo), "Silueta"].iloc[0]],
        mode="markers", marker=dict(size=14, color=AMBAR), name="Mejor silueta",
    ))
    st.plotly_chart(estilo(fig), width="stretch")
    perfil = filtrados.copy()
    perfil["Grupo encontrado"] = [f"Grupo {etiqueta + 1}" for etiqueta in modelo.labels_]
    resumen_grupos = perfil.groupby("Grupo encontrado").agg(
        partidas=("partida_demo", "count"),
        subditos=("subditos_por_minuto", "mean"),
        vision=("vision_por_minuto", "mean"),
        muertes=("muertes", "mean"),
        objetivos=("participacion_objetivos_pct", "mean"),
    ).reset_index()
    resumen_grupos = resumen_grupos.rename(columns={
        "partidas": "Partidas", "subditos": ETIQUETAS["subditos_por_minuto"],
        "vision": ETIQUETAS["vision_por_minuto"], "muertes": ETIQUETAS["muertes"],
        "objetivos": ETIQUETAS["participacion_objetivos_pct"],
    })
    for indice, fila in resumen_grupos.iterrows():
        if fila["Partidas"] < UMBRAL_PRIVACIDAD:
            for columna in resumen_grupos.columns[1:]:
                resumen_grupos.loc[indice, columna] = "Suprimido (<10)"
    st.subheader("Indicadores promedio de los grupos encontrados")
    st.dataframe(resumen_grupos.round(2), width="stretch", hide_index=True)
    st.caption("El agrupamiento encuentra perfiles estadísticos; no asigna una etiqueta de habilidad ni explica por sí solo por qué alguien gana.")

elif seccion.startswith("6"):
    st.header("6. Hallazgos y plan de práctica")
    medias = datos_limpios.groupby("grupo_rango")[METRICAS].mean()
    bajo, alto = medias.loc["Rango bajo"], medias.loc["Rango alto"]
    st.warning("Los siguientes contrastes fueron programados en los datos sintéticos. No son una medición de la comunidad real.")
    a, b, c, d = st.columns(4)
    a.metric("Súbditos/minuto, alto frente a bajo", f"{alto.subditos_por_minuto:.1f}", delta=f"{alto.subditos_por_minuto-bajo.subditos_por_minuto:+.1f}")
    b.metric("Visión/minuto, alto frente a bajo", f"{alto.vision_por_minuto:.2f}", delta=f"{alto.vision_por_minuto-bajo.vision_por_minuto:+.2f}")
    c.metric("Muertes promedio menos en rango alto", f"{alto.muertes:.1f}", delta=f"{bajo.muertes-alto.muertes:+.1f}")
    d.metric("Participación en objetivos, alto frente a bajo", f"{alto.participacion_objetivos_pct:.1f} %", delta=f"{alto.participacion_objetivos_pct-bajo.participacion_objetivos_pct:+.1f} puntos")
    st.subheader("Errores que conviene revisar en partidas de rango bajo")
    st.markdown("""
    - **Perder súbditos sin obtener algo a cambio:** revisar las oleadas y el último golpe.
    - **Morir antes de objetivos importantes:** mirar el minimapa y retirarse cuando falte información del rival.
    - **Colocar poca visión o no usarla:** poner guardianes cerca de objetivos y revisar el mapa.
    - **Llegar tarde a objetivos:** empujar la oleada y regresar a base antes de que aparezcan.
    - **Pelear sin ventaja numérica o sin recursos:** comprobar vida, habilidades y posición del equipo.
    """)
    st.subheader("Rutina breve para mejorar")
    st.markdown("1. Escoge una posición y un campeón para practicar.  2. Revisa en tres partidas cuántos súbditos pierdes y por qué mueres.  3. Antes de cada objetivo, revisa oleadas, visión y regreso a base.  4. Cambia una sola conducta y compárala en las siguientes partidas.")
    st.caption("Los indicadores dependen de la posición, el campeón, la duración y la actualización del juego. Por eso conviene comparar partidas equivalentes y no juzgar a una persona con una sola cifra.")

else:
    st.header("7. Privacidad de datos (demostración)")
    st.warning("Esta página usa partidas ficticias. El código de acceso es público y no protege datos reales.")
    st.subheader("Vista pública: resultados agrupados")
    resumen_publico = datos_limpios.groupby("grupo_rango")[METRICAS].mean().round(2).reset_index()
    resumen_publico = resumen_publico.rename(columns={"grupo_rango": "Grupo de rango", **{col: ETIQUETAS[col] for col in METRICAS}})
    st.dataframe(resumen_publico, width="stretch", hide_index=True)
    st.divider()
    st.subheader("Vista profesional: código de demostración")
    st.caption("Ingresa el código ficticio para mostrar una muestra de partidas sintéticas.")
    st.info(f"Código de demostración: `{CODIGO_DEMO}`. Solo sirve para esta exposición.")
    with st.form("formulario_acceso_lol"):
        codigo = st.text_input("Código de demostración", type="password")
        enviar = st.form_submit_button("Entrar a la vista de demostración")
    if enviar:
        normalizado = codigo.strip().upper().replace("–", "-").replace("—", "-").replace("−", "-")
        st.session_state["acceso_lol_demo"] = normalizado == CODIGO_DEMO
    if st.session_state.get("acceso_lol_demo", False):
        st.success("Vista de demostración activada.")
        muestra = datos.head(12).rename(columns={
            "partida_demo": "Partida ficticia", "grupo_rango": "Grupo de rango", "rol": "Posición",
            **{col: ETIQUETAS[col] for col in METRICAS}, "resultado": "Resultado de la partida",
        })
        st.dataframe(muestra, width="stretch", hide_index=True)
        if st.button("Cerrar la vista de demostración"):
            st.session_state["acceso_lol_demo"] = False
            st.rerun()
    elif enviar:
        st.error(f"Código incorrecto. Escribe {CODIGO_DEMO}.")

st.divider()
st.caption("League of Legends · Panel académico · Datos sintéticos para practicar análisis estadístico")
