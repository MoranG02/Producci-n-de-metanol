import urllib.parse
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
    HuberRegressor,
    BayesianRidge,
)
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS UI/UX
# ==============================================================================
st.set_page_config(
    page_title="QSPR Solubilidad Acuosa | RDKit & Regresión",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(28, 131, 225, 0.06);
        border: 1px solid rgba(28, 131, 225, 0.22);
        padding: 0.85rem 1rem;
        border-radius: 0.65rem;
    }
    .mol-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 0.75rem;
        padding: 1rem;
        display: flex;
        justify-content: center;
        align-items: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Descriptores fundamentales abordados en la sección 4.2 del cuaderno
CORE_DESCRIPTORS = [
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "HeavyAtomCount",
    "RingCount",
    "FractionCSP3",
]

ESOL_URL = (
    "https://raw.githubusercontent.com/deepchem/deepchem/master/"
    "datasets/delaney-processed.csv"
)


# ==============================================================================
# FUNCIONES DE DATOS, QUIMIOINFORMÁTICA (RDKIT + PUBCHEM) Y MODELADO
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_esol_dataset() -> pd.DataFrame:
    """Descarga y valida el dataset experimental ESOL/Delaney."""
    df = pd.read_csv(ESOL_URL)
    df = df.dropna(subset=["smiles", "measured log solubility in mols per litre"]).copy()
    df["mol_valid"] = df["smiles"].apply(lambda s: Chem.MolFromSmiles(str(s)) is not None)
    df = df[df["mol_valid"]].drop(columns=["mol_valid"]).reset_index(drop=True)
    return df


def compute_single_molecule_descriptors(mol: Chem.Mol) -> dict:
    """Calcula la totalidad de descriptores moleculares disponibles en RDKit (~217)."""
    results = {}
    for name, func in Descriptors._descList:
        try:
            val = float(func(mol))
            if np.isnan(val) or np.isinf(val):
                val = np.nan
        except Exception:
            val = np.nan
        results[name] = val
    return results


@st.cache_data(show_spinner=False)
def compute_dataset_descriptors(smiles_series: pd.Series) -> pd.DataFrame:
    """Genera la matriz completa de descriptores RDKit para todo el dataset."""
    rows = []
    for smi in smiles_series:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            rows.append(compute_single_molecule_descriptors(mol))
        else:
            rows.append({name: np.nan for name, _ in Descriptors._descList})
    return pd.DataFrame(rows)


def render_molecule_svg(mol: Chem.Mol, width: int = 380, height: int = 270) -> str:
    """Renderiza la estructura 2D en formato SVG vectorial."""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


@st.cache_data(show_spinner=False, ttl=86400)
def resolve_chemical_identifiers(query: str, mode: str = "smiles") -> dict:
    """
    Consulta PubChem PUG REST para recuperar Nombre IUPAC, Canonical SMILES,
    Isomeric SMILES y Fórmula Molecular. Incluye respaldo local con RDKit.
    """
    info = {
        "iupac_name": "No disponible en PubChem (estructura personalizada)",
        "canonical_smiles": "",
        "isomeric_smiles": "",
        "formula": "",
        "cid": None,
        "source": "RDKit Local",
    }

    mol = None
    if mode == "smiles":
        mol = Chem.MolFromSmiles(query.strip())
        if mol is not None:
            info["canonical_smiles"] = Chem.MolToSmiles(mol, isomericSmiles=False)
            info["isomeric_smiles"] = Chem.MolToSmiles(mol, isomericSmiles=True)
            info["formula"] = rdMolDescriptors.CalcMolFormula(mol)

    encoded = urllib.parse.quote(query.strip(), safe="")
    namespace = "smiles" if mode == "smiles" else "name"
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/{namespace}/"
        f"{encoded}/property/IUPACName,CanonicalSMILES,IsomericSMILES,MolecularFormula/JSON"
    )

    try:
        resp = requests.get(url, timeout=6)
        if resp.status_code == 200:
            props = resp.json()["PropertyTable"]["Properties"][0]
            info["cid"] = props.get("CID")
            info["iupac_name"] = props.get("IUPACName", info["iupac_name"])
            info["canonical_smiles"] = props.get(
                "CanonicalSMILES", info["canonical_smiles"]
            )
            info["isomeric_smiles"] = props.get(
                "IsomericSMILES", info["isomeric_smiles"]
            )
            info["formula"] = props.get("MolecularFormula", info["formula"])
            info["source"] = "PubChem + RDKit"
    except Exception:
        pass

    return info


def classify_solubility(log_s: float) -> tuple[str, str]:
    """Clasificación fisicoquímica orientativa de solubilidad acuosa (log S)."""
    if log_s >= 0:
        return "Altamente soluble", "normal"
    elif log_s >= -2:
        return "Soluble", "normal"
    elif log_s >= -4:
        return "Moderadamente soluble", "off"
    elif log_s >= -6:
        return "Poco soluble", "inverse"
    else:
        return "Prácticamente insoluble", "inverse"


# ==============================================================================
# ENCABEZADO PRINCIPAL
# ==============================================================================
st.title("🧪 Predicción QSPR de Solubilidad Acuosa ($\\log S$)")
st.caption(
    "Flujo interactivo de Quimioinformática y Machine Learning Supervisado "
    "(Dataset ESOL/Delaney · RDKit · Regresión Lineal Regularizada y Bayesiana)"
)

with st.spinner("Cargando dataset experimental ESOL/Delaney..."):
    df_esol = load_esol_dataset()

with st.spinner("Calculando matriz de descriptores moleculares con RDKit..."):
    df_desc_all = compute_dataset_descriptors(df_esol["smiles"])

total_rdkit_desc = df_desc_all.shape[1]

# ==============================================================================
# BARRA LATERAL: CONTROLES DE PARTICIÓN E HIPERPARÁMETROS DE REGRESIÓN
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Configuración del Modelo QSPR")

    st.subheader("1. Variables Predictoras (X)")
    feature_mode = st.radio(
        "Conjunto de descriptores RDKit:",
        options=[
            f"Todos los descriptores RDKit ({total_rdkit_desc})",
            "9 Descriptores clave del cuaderno",
        ],
        index=0,
        help=(
            "Compara el desempeño entre los 9 descriptores fisicoquímicos básicos "
            "y el espacio completo calculado por RDKit."
        ),
    )

    test_size = st.slider(
        "Proporción de prueba (test_size):",
        min_value=0.10,
        max_value=0.40,
        value=0.20,
        step=0.05,
        help="Fracción de moléculas reservadas para evaluar generalización (Punto 12-19).",
    )

    st.divider()
    st.subheader("2. Hiperparámetros de Regresión")

    ridge_alpha = st.select_slider(
        "Ridge (L2) — alpha:",
        options=[0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0],
        value=1.0,
        help="Controla la penalización L2 sobre la magnitud de los coeficientes.",
    )

    lasso_alpha = st.select_slider(
        "Lasso (L1) — alpha:",
        options=[0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
        value=0.01,
        help="Penalización L1; valores mayores llevan coeficientes irrelevantes a cero.",
    )

    col_en1, col_en2 = st.columns(2)
    with col_en1:
        enet_alpha = st.select_slider(
            "ElasticNet alpha:",
            options=[0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0],
            value=0.01,
        )
    with col_en2:
        enet_l1 = st.slider(
            "l1_ratio:",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
        )

    col_hb1, col_hb2 = st.columns(2)
    with col_hb1:
        huber_alpha = st.select_slider(
            "Huber alpha:",
            options=[0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
            value=0.0001,
        )
    with col_hb2:
        huber_iter = st.number_input(
            "Huber max_iter:",
            min_value=200,
            max_value=5000,
            value=1000,
            step=200,
        )

    st.divider()
    if st.button("🔄 Restablecer parámetros por defecto", use_container_width=True):
        st.rerun()

# ==============================================================================
# ENTRENAMIENTO EN TIEMPO REAL DE LOS 6 MODELOS DE REGRESIÓN
# ==============================================================================
if "Todos" in feature_mode:
    X_raw = df_desc_all.copy()
else:
    X_raw = df_desc_all[CORE_DESCRIPTORS].copy()

# Limpieza de valores extremos para estabilidad numérica en escalado lineal
X_raw = X_raw.clip(lower=-1e12, upper=1e12)
y = df_esol["measured log solubility in mols per litre"].values

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=test_size, random_state=42
)

models_config = {
    "Regresión Lineal (OLS)": LinearRegression(),
    "Ridge (L2)": Ridge(alpha=ridge_alpha, random_state=42),
    "Lasso (L1)": Lasso(alpha=lasso_alpha, max_iter=10000, random_state=42),
    "Elastic Net": ElasticNet(
        alpha=enet_alpha, l1_ratio=enet_l1, max_iter=10000, random_state=42
    ),
    "Huber (Robusto a outliers)": HuberRegressor(
        alpha=huber_alpha, max_iter=int(huber_iter)
    ),
    "Bayesian Ridge": BayesianRidge(max_iter=300),
}

trained_pipelines = {}
metrics_rows = []
predictions_test = {}

for model_name, estimator in models_config.items():
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("var_thresh", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )
    pipe.fit(X_train, y_train)
    trained_pipelines[model_name] = pipe

    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)
    predictions_test[model_name] = y_pred_test

    r2_tr = r2_score(y_train, y_pred_train)
    r2_te = r2_score(y_test, y_pred_test)
    mae_te = mean_absolute_error(y_test, y_pred_test)
    rmse_te = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))

    metrics_rows.append(
        {
            "Modelo": model_name,
            "R² (Train)": round(r2_tr, 4),
            "R² (Test)": round(r2_te, 4),
            "Brecha Overfitting (ΔR²)": round(r2_tr - r2_te, 4),
            "MAE (Test)": round(mae_te, 4),
            "RMSE (Test)": round(rmse_te, 4),
        }
    )

df_metrics = pd.DataFrame(metrics_rows).sort_values(
    by="R² (Test)", ascending=False
).reset_index(drop=True)

# ==============================================================================
# PESTAÑAS PRINCIPALES DE NAVEGACIÓN (UI/UX)
# ==============================================================================
tab_mol, tab_reg, tab_data = st.tabs(
    [
        "🔬 1. Inspector Molecular (IUPAC, SMILES y 217 Descriptores)",
        "📈 2. Análisis de Regresión Lineal (Puntos 12–19)",
        "🗂️ 3. Exploración del Dataset ESOL / Delaney",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: INSPECTOR MOLECULAR, NOMBRE IUPAC, SMILES Y 217 DESCRIPTORES RDKIT
# ------------------------------------------------------------------------------
with tab_mol:
    st.subheader("Identificación Estructural y Cálculo de Descriptores RDKit")

    input_source = st.radio(
        "Modo de selección de molécula:",
        options=[
            "Seleccionar compuesto del dataset ESOL",
            "Ingresar código SMILES personalizado",
            "Buscar por nombre químico (PubChem)",
        ],
        horizontal=True,
    )

    active_smiles = "CCO"
    exp_log_s = None
    compound_label = "Etanol"

    if input_source == "Seleccionar compuesto del dataset ESOL":
        col_sel1, col_sel2 = st.columns([2, 1])
        with col_sel1:
            selected_idx = st.selectbox(
                "Compuesto del dataset Delaney/ESOL:",
                options=df_esol.index,
                format_func=lambda i: (
                    f"{df_esol.loc[i, 'Compound ID']}  |  "
                    f"SMILES: {df_esol.loc[i, 'smiles']}  |  "
                    f"log S exp: {df_esol.loc[i, 'measured log solubility in mols per litre']:.2f}"
                ),
            )
        active_smiles = str(df_esol.loc[selected_idx, "smiles"])
        compound_label = str(df_esol.loc[selected_idx, "Compound ID"])
        exp_log_s = float(
            df_esol.loc[selected_idx, "measured log solubility in mols per litre"]
        )
        with col_sel2:
            st.metric(
                "Solubilidad Experimental (log S)",
                f"{exp_log_s:.3f} log(mol/L)",
                delta=f"S = {10**exp_log_s:.2e} mol/L",
            )

    elif input_source == "Ingresar código SMILES personalizado":
        col_smi1, col_smi2 = st.columns([3, 1])
        with col_smi1:
            active_smiles = st.text_input(
                "Escribe una cadena SMILES válida:",
                value="CC(=O)Oc1ccccc1C(=O)O",
                placeholder="Ejemplo: CCO, c1ccccc1, CC(=O)O, CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
            )
        with col_smi2:
            preset = st.selectbox(
                "Ejemplos rápidos:",
                options=[
                    ("Ácido acetilsalicílico", "CC(=O)Oc1ccccc1C(=O)O"),
                    ("Cafeína", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"),
                    ("Etanol", "CCO"),
                    ("Benceno", "c1ccccc1"),
                    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
                ],
                format_func=lambda x: x[0],
            )
            if st.button("Cargar ejemplo", use_container_width=True):
                active_smiles = preset[1]
        compound_label = "Compuesto Personalizado"

    else:
        chem_name_query = st.text_input(
            "Nombre del compuesto en inglés o IUPAC (ej. ibuprofen, caffeine, acetone):",
            value="ibuprofen",
        )
        if chem_name_query.strip():
            resolved = resolve_chemical_identifiers(chem_name_query, mode="name")
            if resolved["canonical_smiles"]:
                active_smiles = resolved["canonical_smiles"]
                compound_label = chem_name_query.strip()
            else:
                st.warning(
                    "No se encontró el nombre en PubChem. Verifica la ortografía en inglés o ingresa el SMILES directamente."
                )
                active_smiles = ""

    mol_obj = Chem.MolFromSmiles(active_smiles) if active_smiles else None

    if mol_obj is None:
        st.error(
            "❌ El código SMILES ingresado no es químicamente válido según las reglas de valencia de RDKit."
        )
    else:
        chem_info = resolve_chemical_identifiers(active_smiles, mode="smiles")
        mol_descriptors = compute_single_molecule_descriptors(mol_obj)

        col_struct, col_meta = st.columns([1.1, 1.9], gap="large")

        with col_struct:
            st.markdown("**Estructura Molecular 2D (RDKit)**")
            svg_code = render_molecule_svg(mol_obj)
            st.markdown(f'<div class="mol-card">{svg_code}</div>', unsafe_allow_html=True)

        with col_meta:
            st.markdown("**Identificadores Químicos y Nomenclatura**")
            st.info(f"**Nombre IUPAC:** {chem_info['iupac_name']}")

            c_id1, c_id2 = st.columns(2)
            with c_id1:
                st.text_input(
                    "Canonical SMILES:",
                    value=chem_info["canonical_smiles"],
                    disabled=True,
                )
                st.text_input(
                    "Fórmula Molecular:",
                    value=chem_info["formula"],
                    disabled=True,
                )
            with c_id2:
                st.text_input(
                    "Isomeric SMILES:",
                    value=chem_info["isomeric_smiles"],
                    disabled=True,
                )
                st.text_input(
                    "Fuente de Resolución:",
                    value=(
                        f"{chem_info['source']}"
                        + (f" (CID: {chem_info['cid']})" if chem_info["cid"] else "")
                    ),
                    disabled=True,
                )

            # Predicción instantánea de log S con los modelos entrenados
            st.markdown("**Predicción Instantánea de Solubilidad Acuosa ($\log S$)**")
            single_df = pd.DataFrame([mol_descriptors])[X_raw.columns].clip(
                lower=-1e12, upper=1e12
            )

            pred_cols = st.columns(3)
            for idx_m, (m_name, pipe) in enumerate(trained_pipelines.items()):
                pred_val = float(pipe.predict(single_df)[0])
                sol_label, delta_color = classify_solubility(pred_val)
                with pred_cols[idx_m % 3]:
                    if exp_log_s is not None:
                        err = pred_val - exp_log_s
                        st.metric(
                            label=m_name,
                            value=f"{pred_val:.3f}",
                            delta=f"Error: {err:+.3f} ({sol_label})",
                            delta_color="off",
                        )
                    else:
                        st.metric(
                            label=m_name,
                            value=f"{pred_val:.3f} log(mol/L)",
                            delta=f"{sol_label} | S={10**pred_val:.2e} M",
                            delta_color=delta_color,
                        )

        st.divider()
        st.markdown(
            f"### 🧬 Descriptores Moleculares Calculados desde RDKit ({len(mol_descriptors)} descriptores)"
        )

        # Vista destacada de los 9 descriptores del cuaderno
        st.markdown("**Descriptores Fisicoquímicos Clave (Sección 4.2 del Cuaderno):**")
        core_cols = st.columns(5)
        for idx_c, desc_name in enumerate(CORE_DESCRIPTORS):
            with core_cols[idx_c % 5]:
                val = mol_descriptors.get(desc_name, np.nan)
                st.metric(desc_name, f"{val:.4f}" if pd.notna(val) else "NaN")

        # Buscador y tabla completa de los 217 descriptores RDKit
        df_single_desc = pd.DataFrame(
            {
                "Descriptor RDKit": list(mol_descriptors.keys()),
                "Valor Calculado": list(mol_descriptors.values()),
                "En Cuaderno Base": [
                    "Sí" if k in CORE_DESCRIPTORS else "No"
                    for k in mol_descriptors.keys()
                ],
            }
        )

        col_f1, col_f2, col_f3 = st.columns([2, 1, 1])
        with col_f1:
            search_desc = st.text_input(
                "Filtrar descriptor por nombre (ej. MolLogP, BalabanJ, PEOE, Kappa, Chi):",
                value="",
            )
        with col_f2:
            only_core = st.checkbox("Mostrar solo los 9 del cuaderno", value=False)
        with col_f3:
            csv_desc = df_single_desc.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Descargar 217 descriptores (CSV)",
                data=csv_desc,
                file_name=f"descriptores_rdkit_{chem_info['formula'] or 'molecula'}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        df_filtered_desc = df_single_desc.copy()
        if only_core:
            df_filtered_desc = df_filtered_desc[
                df_filtered_desc["En Cuaderno Base"] == "Sí"
            ]
        if search_desc.strip():
            df_filtered_desc = df_filtered_desc[
                df_filtered_desc["Descriptor RDKit"].str.contains(
                    search_desc.strip(), case=False, na=False
                )
            ]

        st.dataframe(
            df_filtered_desc,
            use_container_width=True,
            height=360,
            hide_index=True,
        )

# ------------------------------------------------------------------------------
# TAB 2: ANÁLISIS COMPARATIVO DE REGRESIÓN LINEAL Y PARÁMETROS ALPHA
# ------------------------------------------------------------------------------
with tab_reg:
    st.subheader("Comparación de Modelos de Regresión Supervisada (Conjunto de Prueba)")

    best_row = df_metrics.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Mejor Modelo (R² Test)", best_row["Modelo"])
    m2.metric("R² Máximo en Prueba", f"{best_row['R² (Test)']:.4f}")
    m3.metric("Menor RMSE en Prueba", f"{df_metrics['RMSE (Test)'].min():.4f}")
    m4.metric("Descriptores Activos", f"{X_raw.shape[1]} variables")

    st.dataframe(
        df_metrics.style.highlight_max(
            subset=["R² (Train)", "R² (Test)"], color="#d1fae5"
        ).highlight_min(subset=["MAE (Test)", "RMSE (Test)"], color="#d1fae5"),
        use_container_width=True,
        hide_index=True,
    )

    col_g1, col_g2 = st.columns(2, gap="large")

    with col_g1:
        selected_model_plot = st.selectbox(
            "Selecciona el modelo para diagnóstico visual:",
            options=list(models_config.keys()),
            index=1,  # Ridge por defecto
        )
        y_pred_sel = predictions_test[selected_model_plot]

        # Gráfico de Paridad: Experimental vs Predicho
        fig_parity = px.scatter(
            x=y_test,
            y=y_pred_sel,
            labels={
                "x": "log S Experimental (mol/L)",
                "y": "log S Predicho (mol/L)",
            },
            title=f"Gráfico de Paridad — {selected_model_plot}",
            opacity=0.72,
        )
        min_v = float(min(y_test.min(), y_pred_sel.min()))
        max_v = float(max(y_test.max(), y_pred_sel.max()))
        fig_parity.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal (y = x)",
                line=dict(color="crimson", dash="dash"),
            )
        )
        fig_parity.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_parity, use_container_width=True)

    with col_g2:
        # Comparativa gráfica de métricas R² y RMSE entre todos los modelos
        fig_bar = px.bar(
            df_metrics.melt(
                id_vars="Modelo",
                value_vars=["R² (Test)", "MAE (Test)", "RMSE (Test)"],
                var_name="Métrica",
                value_name="Valor",
            ),
            x="Modelo",
            y="Valor",
            color="Métrica",
            barmode="group",
            title="Comparación de Desempeño por Modelo",
        )
        fig_bar.update_layout(
            height=420,
            xaxis_tickangle=-20,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Análisis de Coeficientes Estandarizados e Interpretabilidad Química
    st.divider()
    st.markdown(
        f"### 🔍 Interpretabilidad: Coeficientes Estandarizados de **{selected_model_plot}**"
    )
    pipe_sel = trained_pipelines[selected_model_plot]
    active_cols = X_raw.columns[pipe_sel.named_steps["var_thresh"].get_support()]
    coefs = pipe_sel.named_steps["regressor"].coef_

    df_coefs = pd.DataFrame(
        {
            "Descriptor": active_cols,
            "Coeficiente (β)": coefs,
            "Magnitud Absoluta": np.abs(coefs),
        }
    ).sort_values(by="Magnitud Absoluta", ascending=False)

    zero_coefs = int((np.abs(coefs) < 1e-8).sum())
    col_c1, col_c2 = st.columns([2, 1])
    with col_c1:
        top_n = st.slider(
            "Número de descriptores principales a visualizar:",
            min_value=5,
            max_value=min(30, len(df_coefs)),
            value=min(12, len(df_coefs)),
        )
    with col_c2:
        st.metric(
            "Descriptores anulados (β = 0)",
            f"{zero_coefs} / {len(df_coefs)}",
            help="En Lasso y Elastic Net, el parámetro alpha fuerza selección de variables.",
        )

    fig_coef = px.bar(
        df_coefs.head(top_n).iloc[::-1],
        x="Coeficiente (β)",
        y="Descriptor",
        orientation="h",
        color="Coeficiente (β)",
        color_continuous_scale="RdBu",
        title=f"Top {top_n} Descriptores con Mayor Peso en {selected_model_plot}",
    )
    fig_coef.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_coef, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 3: EXPLORACIÓN DEL DATASET ESOL / DELANEY (PUNTOS 1–6)
# ------------------------------------------------------------------------------
with tab_data:
    st.subheader("Conjunto de Datos Experimental Delaney / ESOL")
    st.markdown(
        "Base de datos QSPR de compuestos orgánicos pequeños con valores experimentales "
        "de solubilidad acuosa expresados como $\\log S$ ($S$ en $\\text{mol/L}$)."
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Compuestos válidos", f"{len(df_esol):,}")
    d2.metric(
        "log S Mínimo",
        f"{df_esol['measured log solubility in mols per litre'].min():.2f}",
    )
    d3.metric(
        "log S Máximo",
        f"{df_esol['measured log solubility in mols per litre'].max():.2f}",
    )
    d4.metric("Descriptores RDKit", f"{total_rdkit_desc}")

    fig_hist = px.histogram(
        df_esol,
        x="measured log solubility in mols per litre",
        nbins=40,
        marginal="box",
        labels={"measured log solubility in mols per litre": "log S Experimental (mol/L)"},
        title="Distribución de la Solubilidad Acuosa Experimental en ESOL",
    )
    fig_hist.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_hist, use_container_width=True)

    search_compound = st.text_input(
        "Buscar compuesto en el dataset por nombre o SMILES:",
        value="",
    )
    df_view = df_esol.copy()
    if search_compound.strip():
        mask = df_view["Compound ID"].str.contains(
            search_compound.strip(), case=False, na=False
        ) | df_view["smiles"].str.contains(
            search_compound.strip(), case=False, na=False
        )
        df_view = df_view[mask]

    st.dataframe(df_view, use_container_width=True, height=380, hide_index=True)
