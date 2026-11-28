import streamlit as st
import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Configuración y título de la campaña ("Yucatán Oculto")
st.set_page_config(page_title="Yucatán Oculto", page_icon="🌿")
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F3E8D2;
        color: #231F1E;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Yucatán Oculto: Descubre tu Viaje Ideal")
st.caption("“Descubre Yucatán auténtico, explora pueblos y sabores con calma.”")
st.write(
    "Responde esta breve pruba para encontrar la experiencia perfecta para ti."
)

# --- SIMULACIÓN DE GRAN VOLUMEN DE DATOS ---
num_muestras = 5000
np.random.seed(42)
edades_sim = np.random.randint(18, 75, size=num_muestras)
presupuestos_sim = np.random.randint(300, 3000, size=num_muestras)
dias_sim = np.random.randint(1, 15, size=num_muestras)

X_simulado = np.column_stack((edades_sim, presupuestos_sim, dias_sim))

# Generamos etiquetas simuladas equilibradas entre los 3 segmentos
y_perfil_sim = []
y_interes_sim = []
y_campana_sim = []

for edad, pres, dias in X_simulado:
    if edad <= 35 and pres <= 1450:
        y_perfil_sim.append("Exploradores Culturales y de Naturaleza")
        y_campana_sim.append("Campaña_Aventura")
        y_interes_sim.append(np.clip(7.5 + (dias / 6) + (pres / 2000), 1, 10))
    elif edad >= 40 and pres >= 1450 and dias >= 3:
        y_perfil_sim.append("Buscadores de Descanso y Bienestar")
        y_campana_sim.append("Campaña_Relax")
        y_interes_sim.append(np.clip(7.5 + (pres / 1500) + (dias / 10), 1, 10))
    else:
        y_perfil_sim.append("Amantes de la Gastronomía")
        y_campana_sim.append("Campaña_Gastro")
        y_interes_sim.append(np.clip(7.0 + (pres / 1200) + (dias / 8), 1, 10))

y_perfil_sim = np.array(y_perfil_sim)
y_interes_sim = np.array(y_interes_sim)
y_campana_sim = np.array(y_campana_sim)

X_entreno = X_simulado
y_perfil = y_perfil_sim
y_interes = y_interes_sim
y_campana = y_campana_sim

# Entrenamos los modelos con escalado en la regresión logística para mejor ajuste
clf_perfil = DecisionTreeClassifier(max_depth=6, random_state=42).fit(X_entreno, y_perfil)
reg_interes = GradientBoostingRegressor(
    n_estimators=120, learning_rate=0.08, max_depth=3, random_state=42
).fit(X_entreno, y_interes)
log_campana = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42, max_iter=2000)
).fit(X_entreno, y_campana)

# Métricas de evaluación para la Regresión Logística 
y_pred_entreno = log_campana.predict(X_entreno)
accuracy = accuracy_score(y_campana, y_pred_entreno)
precision = precision_score(y_campana, y_pred_entreno, average="weighted", zero_division=0)
recall = recall_score(y_campana, y_pred_entreno, average="weighted", zero_division=0)
f1 = f1_score(y_campana, y_pred_entreno, average="weighted", zero_division=0)

# Nombre del archivo de tu red multimodal
RUTA_RED_TREN = "RUTA_RED_TREN.jpeg"

# --- INTERFAZ DEL QUIZ ---
edad = st.slider("¿Cuántos años tienes?", 18, 80, 28)
presupuesto = st.number_input(
    "Presupuesto estimado para el viaje (en MXN):", min_value=100, max_value=20000, value=1000, step=100
)
dias = st.slider("¿Cuántos días durará tu estancia?", 1, 15, 4)

# Botón para procesar
if st.button("¡Descubrir mi destino en Yucatán!"):
    nuevo_turista = np.array([[edad, presupuesto, dias]])

    perfil_predicho = clf_perfil.predict(nuevo_turista)[0]
    interes_predicho = reg_interes.predict(nuevo_turista)[0]

    # Perfil arriba, luego la imagen de campaña correspondiente y después afinidad + destinos
    st.subheader(f"Tu perfil es: {perfil_predicho}")

    if perfil_predicho == "Exploradores Culturales y de Naturaleza":
        st.image("banner_aventura.png", use_container_width=True)
        st.write(f"**Nivel de afinidad detectado:** {interes_predicho:.1f}/10")
        st.markdown(
            "**Destinos y rutas sugeridas:** Ek Balam, Izamal, Mayapán, Aké, "
            "Ruta Puuc (Kabah, Sayil, Labná, Xlapak y Grutas de Loltún), "
            "Dzibilchaltún (Cenote Xlacah), Xcambó y cenotes subterráneos de Tecoh.\n\n"
            "**Conexión Tren Maya:** Estaciones Teya / Maxcanú, Izamal, Chichén Itzá y Valladolid."
        )
    elif perfil_predicho == "Amantes de la Gastronomía":
        st.image("banner_gastro.png", use_container_width=True)
        st.write(f"**Nivel de afinidad detectado:** {interes_predicho:.1f}/10")
        st.markdown(
            "**Sabores y espacios sugeridos:** Cochinita pibil, sopa de lima, huevos motuleños, "
            "poc chuc, puk' mool y recado rojo en Kinich El Sabor de Izamal, Zamná, "
            "Hacienda Sotuta de Peón, El Henequén, Comedor El Príncipe Tutul Xiu "
            "(Maní y Ticul) y Eladio's Bar o Crabster Seafood & Grill (Progreso).\n\n"
            "**Conexión Tren Maya:** Enlace desde estaciones Teya / Maxcanú, Izamal y Valladolid hacia tus rutas culinarias."
        )
    else:
        st.image("banner_relax.png", use_container_width=True)
        st.write(f"**Nivel de afinidad detectado:** {interes_predicho:.1f}/10")
        st.markdown(
            "**Refugios y calma sugeridos:** Chocholá (Chablé Yucatán), Tecoh "
            "(Cenotes Resort at Hacienda Sotuta de Peón), Izamal, Valladolid "
            "(La Perfumería - Coqui Coqui Valladolid) y costa de Progreso.\n\n"
            "**Conexión Tren Maya:** Acceso vía estaciones Teya / Maxcanú, Izamal y Valladolid para llegar a haciendas y espacios de calma."
        )

    # Imagen de la red multimodal en seguida después de la información del Tren Maya
    st.image(RUTA_RED_TREN, use_container_width=True)
    st.caption(
        "Red multimodal de referencia para conectar estaciones del Tren Maya con rutas emergentes y descongestionar polos saturados."
    )