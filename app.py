import io
from typing import Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="CardioLab - Predicao Clinica",
    page_icon=":heart:",
    layout="wide",
)


@st.cache_data
def load_datasets() -> Dict[str, pd.DataFrame]:
    avc_df = pd.read_csv("healthcare-dataset-stroke-data.csv")
    dac_df = pd.read_csv("dac-framingham.csv")
    arr_df = pd.read_csv("arrythmia-dataset.csv")

    avc_df = avc_df.copy()
    avc_df["bmi"] = pd.to_numeric(avc_df["bmi"], errors="coerce")

    return {"avc": avc_df, "dac": dac_df, "arr": arr_df}


@st.cache_resource
def train_models():
    data = load_datasets()

    # AVC models
    avc_df = data["avc"].copy()
    X_avc = avc_df.drop(columns=["stroke", "id"])
    y_avc = avc_df["stroke"]

    avc_num = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
    avc_cat = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

    avc_pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                avc_num,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                avc_cat,
            ),
        ]
    )

    avc_models = {
        "LogReg": LogisticRegression(max_iter=4000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=220, max_depth=12, class_weight="balanced", random_state=42
        ),
    }

    avc_pipes = {}
    for name, model in avc_models.items():
        pipe = Pipeline(steps=[("pre", avc_pre), ("model", model)])
        pipe.fit(X_avc, y_avc)
        avc_pipes[name] = pipe

    # DAC models
    dac_df = data["dac"].copy()
    X_dac = dac_df.drop(columns=["TenYearCHD"])
    y_dac = dac_df["TenYearCHD"]

    dac_pre = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    dac_models = {
        "LogReg": LogisticRegression(max_iter=4000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=240, max_depth=12, class_weight="balanced", random_state=42
        ),
    }

    dac_pipes = {}
    for name, model in dac_models.items():
        pipe = Pipeline(steps=[("pre", dac_pre), ("model", model)])
        pipe.fit(X_dac, y_dac)
        dac_pipes[name] = pipe

    # Arritmia models
    arr_df = data["arr"].copy()
    arr_df["target"] = (arr_df["type"] != "N").astype(int)
    X_arr = arr_df.drop(columns=["record", "type", "target"])
    y_arr = arr_df["target"]

    arr_pre = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    arr_models = {
        "LogReg": LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=11, weights="distance"),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=160, max_depth=10, class_weight="balanced", random_state=42
        ),
    }

    arr_pipes = {}
    for name, model in arr_models.items():
        pipe = Pipeline(steps=[("pre", arr_pre), ("model", model)])
        pipe.fit(X_arr, y_arr)
        arr_pipes[name] = pipe

    return {
        "data": data,
        "avc": {"models": avc_pipes, "features": X_avc.columns.tolist()},
        "dac": {"models": dac_pipes, "features": X_dac.columns.tolist()},
        "arr": {
            "models": arr_pipes,
            "features": X_arr.columns.tolist(),
            "full_df": arr_df,
        },
    }


def predict_all_models(model_map: Dict[str, Pipeline], input_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for name, model in model_map.items():
        pred = int(model.predict(input_df)[0])
        if hasattr(model, "predict_proba"):
            proba = float(model.predict_proba(input_df)[0, 1])
        else:
            proba = float(pred)
        rows.append(
            {
                "Modelo": name,
                "Classe_prevista": "Positivo" if pred == 1 else "Negativo",
                "Probabilidade_positiva": proba,
            }
        )
    return pd.DataFrame(rows).sort_values("Probabilidade_positiva", ascending=False)


def inject_styles():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=IBM+Plex+Sans:wght@400;500;700&display=swap');

            :root {
                --bg1: #f2f7f6;
                --bg2: #fef7ef;
                --card: #ffffff;
                --ink: #16313a;
                --muted: #4b6670;
                --ok: #17726a;
                --warn: #b75a2a;
                --line: #d7e5e4;
            }

            .stApp {
                background: radial-gradient(circle at 15% 15%, #e8f3f2, transparent 35%),
                            radial-gradient(circle at 85% 5%, #ffefe0, transparent 32%),
                            linear-gradient(120deg, var(--bg1), var(--bg2));
                color: var(--ink);
                font-family: 'IBM Plex Sans', sans-serif;
            }

            h1, h2, h3, .hero-title {
                font-family: 'Space Grotesk', sans-serif;
                letter-spacing: -0.02em;
            }

            .hero {
                border: 1px solid var(--line);
                border-radius: 20px;
                padding: 1.2rem 1.2rem;
                background: linear-gradient(135deg, #ffffff 0%, #f7fffd 60%);
                box-shadow: 0 10px 25px rgba(18, 56, 60, 0.08);
            }

            .chip {
                display: inline-block;
                padding: 0.2rem 0.55rem;
                border-radius: 999px;
                font-size: 0.78rem;
                border: 1px solid var(--line);
                margin-right: 0.35rem;
                margin-bottom: 0.25rem;
                color: var(--muted);
                background: #fff;
            }

            .note {
                border-left: 4px solid var(--warn);
                background: #fff9f3;
                padding: 0.8rem;
                border-radius: 8px;
                color: #6f3c20;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state(data_pack):
    if "predictions" not in st.session_state:
        st.session_state.predictions = {}

    if "avc_defaults" not in st.session_state:
        df = data_pack["data"]["avc"]
        st.session_state.avc_defaults = {
            "gender": df["gender"].mode().iloc[0],
            "age": float(df["age"].median()),
            "hypertension": int(df["hypertension"].mode().iloc[0]),
            "heart_disease": int(df["heart_disease"].mode().iloc[0]),
            "ever_married": df["ever_married"].mode().iloc[0],
            "work_type": df["work_type"].mode().iloc[0],
            "Residence_type": df["Residence_type"].mode().iloc[0],
            "avg_glucose_level": float(df["avg_glucose_level"].median()),
            "bmi": float(df["bmi"].dropna().median()),
            "smoking_status": df["smoking_status"].mode().iloc[0],
        }

    if "dac_defaults" not in st.session_state:
        df = data_pack["data"]["dac"]
        med = df.median(numeric_only=True)
        st.session_state.dac_defaults = {col: float(med[col]) for col in df.columns if col != "TenYearCHD"}


def home_section():
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title" style="font-size:2rem; font-weight:700;">CardioLab - Plataforma de Predicao Cardiovascular</div>
            <p style="margin-top:0.5rem; color:#355764;">
            Aplicacao web baseada nos notebooks do diretorio para comparar modelos de AVC, DAC e Arritmia.
            </p>
            <span class="chip">AVC</span>
            <span class="chip">DAC</span>
            <span class="chip">Arritmia</span>
            <span class="chip">Painel comparativo</span>
            <span class="chip">Gerador de amostras</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Descricao do projeto")
    st.write(
        "Esta interface integra os tres estudos e transforma os notebooks em uma experiencia unica para "
        "teste de entradas, analise de probabilidade por modelo e comparacao rapida entre modulos clinicos."
    )

    st.markdown("### Aviso academico")
    st.markdown(
        "<div class='note'><b>Uso academico:</b> os resultados sao apenas para estudo e demonstracao. "
        "Nao utilizar como suporte diagnostico real, triagem clinica ou decisao medica.</div>",
        unsafe_allow_html=True,
    )


def avc_section(pack):
    st.subheader("Modulo AVC")
    d = st.session_state.avc_defaults

    with st.form("avc_form"):
        c1, c2 = st.columns(2)

        with c1:
            gender = st.selectbox("Gender", ["Female", "Male", "Other"], index=["Female", "Male", "Other"].index(d["gender"]) if d["gender"] in ["Female", "Male", "Other"] else 0)
            age = st.number_input("Age", 0.0, 120.0, float(d["age"]), 1.0)
            hypertension = st.selectbox("Hypertension", [0, 1], index=int(d["hypertension"]))
            heart_disease = st.selectbox("Heart disease", [0, 1], index=int(d["heart_disease"]))
            ever_married = st.selectbox("Ever married", ["No", "Yes"], index=["No", "Yes"].index(d["ever_married"]) if d["ever_married"] in ["No", "Yes"] else 0)

        with c2:
            work_options = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
            work_type = st.selectbox("Work type", work_options, index=work_options.index(d["work_type"]) if d["work_type"] in work_options else 0)
            res_options = ["Urban", "Rural"]
            residence_type = st.selectbox("Residence type", res_options, index=res_options.index(d["Residence_type"]) if d["Residence_type"] in res_options else 0)
            avg_glucose_level = st.number_input("Avg glucose level", 30.0, 350.0, float(d["avg_glucose_level"]), 0.1)
            bmi = st.number_input("BMI", 10.0, 80.0, float(d["bmi"]), 0.1)
            smoke_opts = ["never smoked", "formerly smoked", "smokes", "Unknown"]
            smoking_status = st.selectbox("Smoking status", smoke_opts, index=smoke_opts.index(d["smoking_status"]) if d["smoking_status"] in smoke_opts else 0)

        submit = st.form_submit_button("Prever AVC")

    if submit:
        row = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "age": age,
                    "hypertension": hypertension,
                    "heart_disease": heart_disease,
                    "ever_married": ever_married,
                    "work_type": work_type,
                    "Residence_type": residence_type,
                    "avg_glucose_level": avg_glucose_level,
                    "bmi": bmi,
                    "smoking_status": smoking_status,
                }
            ]
        )

        st.session_state.avc_defaults = row.iloc[0].to_dict()
        pred_df = predict_all_models(pack["avc"]["models"], row)
        st.session_state.predictions["AVC"] = pred_df.copy()

        top = pred_df.iloc[0]
        st.success(
            f"Resultado: maior probabilidade pelo modelo {top['Modelo']} = {top['Probabilidade_positiva']:.2%}"
        )
        st.dataframe(pred_df, use_container_width=True)


def dac_section(pack):
    st.subheader("Modulo DAC")
    d = st.session_state.dac_defaults

    with st.form("dac_form"):
        c1, c2 = st.columns(2)
        with c1:
            male = st.selectbox("Male", [0, 1], index=int(round(d["male"])))
            age = st.number_input("Age", 20, 110, int(round(d["age"])), 1)
            education = st.selectbox("Education", [1, 2, 3, 4], index=min(max(int(round(d["education"])) - 1, 0), 3))
            current_smoker = st.selectbox("Current smoker", [0, 1], index=int(round(d["currentSmoker"])))
            cigs_per_day = st.number_input("Cigs per day", 0.0, 70.0, float(d["cigsPerDay"]), 1.0)
            bp_meds = st.selectbox("BPMeds", [0, 1], index=int(round(d["BPMeds"])))
            prevalent_stroke = st.selectbox("PrevalentStroke", [0, 1], index=int(round(d["prevalentStroke"])))

        with c2:
            prevalent_hyp = st.selectbox("PrevalentHyp", [0, 1], index=int(round(d["prevalentHyp"])))
            diabetes = st.selectbox("Diabetes", [0, 1], index=int(round(d["diabetes"])))
            tot_chol = st.number_input("Total cholesterol", 100.0, 700.0, float(d["totChol"]), 1.0)
            sys_bp = st.number_input("Systolic BP", 70.0, 300.0, float(d["sysBP"]), 0.5)
            dia_bp = st.number_input("Diastolic BP", 40.0, 200.0, float(d["diaBP"]), 0.5)
            bmi = st.number_input("BMI", 10.0, 70.0, float(d["BMI"]), 0.1)
            heart_rate = st.number_input("Heart rate", 30.0, 220.0, float(d["heartRate"]), 1.0)
            glucose = st.number_input("Glucose", 30.0, 450.0, float(d["glucose"]), 1.0)

        submit = st.form_submit_button("Prever DAC")

    if submit:
        row = pd.DataFrame(
            [
                {
                    "male": male,
                    "age": age,
                    "education": education,
                    "currentSmoker": current_smoker,
                    "cigsPerDay": cigs_per_day,
                    "BPMeds": bp_meds,
                    "prevalentStroke": prevalent_stroke,
                    "prevalentHyp": prevalent_hyp,
                    "diabetes": diabetes,
                    "totChol": tot_chol,
                    "sysBP": sys_bp,
                    "diaBP": dia_bp,
                    "BMI": bmi,
                    "heartRate": heart_rate,
                    "glucose": glucose,
                }
            ]
        )

        st.session_state.dac_defaults = row.iloc[0].to_dict()
        pred_df = predict_all_models(pack["dac"]["models"], row)
        st.session_state.predictions["DAC"] = pred_df.copy()

        top = pred_df.iloc[0]
        st.success(
            f"Resultado: maior probabilidade pelo modelo {top['Modelo']} = {top['Probabilidade_positiva']:.2%}"
        )
        st.dataframe(pred_df, use_container_width=True)


def arrhythmia_section(pack):
    st.subheader("Modulo Arritmia")

    df = pack["arr"]["full_df"]
    feature_cols = pack["arr"]["features"]

    unique_types = ["Todos"] + sorted(df["type"].unique().tolist())
    chosen_type = st.selectbox("Filtrar por tipo de batimento", unique_types)

    view = df.copy() if chosen_type == "Todos" else df[df["type"] == chosen_type].copy()
    view = view.reset_index(drop=False).rename(columns={"index": "sample_index"})

    selected_id = st.selectbox(
        "Selecionar amostra de exemplo",
        view["sample_index"].tolist(),
        format_func=lambda idx: f"Amostra {idx} | record={df.loc[idx, 'record']} | type={df.loc[idx, 'type']}",
    )

    if st.button("Prever Arritmia para amostra selecionada"):
        row = df.loc[[selected_id], feature_cols]
        pred_df = predict_all_models(pack["arr"]["models"], row)
        st.session_state.predictions["Arritmia"] = pred_df.copy()

        label_real = df.loc[selected_id, "type"]
        st.info(f"Tipo real da amostra selecionada: {label_real}")
        top = pred_df.iloc[0]
        st.success(
            f"Resultado: maior probabilidade pelo modelo {top['Modelo']} = {top['Probabilidade_positiva']:.2%}"
        )
        st.dataframe(pred_df, use_container_width=True)


def comparative_panel():
    st.subheader("Painel Comparativo")

    if not st.session_state.predictions:
        st.warning("Sem previsoes ainda. Execute ao menos um modulo para popular o painel.")
        return

    all_rows = []
    best_rows = []

    for module_name, pred_df in st.session_state.predictions.items():
        temp = pred_df.copy()
        temp["Modulo"] = module_name
        all_rows.append(temp)

        best = temp.sort_values("Probabilidade_positiva", ascending=False).iloc[0]
        best_rows.append(
            {
                "Modulo": module_name,
                "Modelo": best["Modelo"],
                "Probabilidade_positiva": best["Probabilidade_positiva"],
            }
        )

    table_df = pd.concat(all_rows, ignore_index=True)
    table_df = table_df[["Modulo", "Modelo", "Classe_prevista", "Probabilidade_positiva"]]
    table_df = table_df.sort_values(["Modulo", "Probabilidade_positiva"], ascending=[True, False])

    st.write("Tabela de saida dos modelos")
    st.dataframe(table_df, use_container_width=True)

    st.write("Grafico de barras com probabilidades (melhor modelo por modulo)")
    best_df = pd.DataFrame(best_rows)

    fig = px.bar(
        best_df,
        x="Modulo",
        y="Probabilidade_positiva",
        color="Modelo",
        text=best_df["Probabilidade_positiva"].map(lambda x: f"{x:.1%}"),
        title="Probabilidade positiva por modulo",
    )
    fig.update_layout(yaxis_tickformat=".0%", legend_title_text="Modelo")
    fig.update_traces(textposition="outside")
    st.plotly_chart(fig, use_container_width=True)


def sample_generator(pack):
    st.subheader("Gerador de dados sample")
    st.write("Gere amostras sinteticas simples por bootstrap para testar os modelos rapidamente.")

    module = st.selectbox("Escolha o modulo para gerar samples", ["AVC", "DAC", "Arritmia"])
    n = st.slider("Quantidade de amostras", 1, 50, 5)

    if st.button("Gerar samples"):
        if module == "AVC":
            src = pack["data"]["avc"].drop(columns=["id"])
            gen = src.sample(n=n, replace=True, random_state=42).reset_index(drop=True)
        elif module == "DAC":
            src = pack["data"]["dac"]
            gen = src.sample(n=n, replace=True, random_state=42).reset_index(drop=True)
        else:
            src = pack["data"]["arr"]
            gen = src.sample(n=n, replace=True, random_state=42).reset_index(drop=True)

        st.session_state.generated_df = gen
        st.session_state.generated_module = module

    if "generated_df" in st.session_state:
        gen = st.session_state.generated_df
        module = st.session_state.generated_module

        st.dataframe(gen, use_container_width=True)

        buffer = io.StringIO()
        gen.to_csv(buffer, index=False)
        st.download_button(
            label=f"Baixar CSV de samples ({module})",
            data=buffer.getvalue(),
            file_name=f"samples_{module.lower()}.csv",
            mime="text/csv",
        )

        if module == "AVC":
            if st.button("Usar primeira amostra em AVC"):
                row = gen.iloc[0].to_dict()
                row.pop("stroke", None)
                st.session_state.avc_defaults = row
                st.success("Primeira amostra aplicada no formulario AVC.")

        if module == "DAC":
            if st.button("Usar primeira amostra em DAC"):
                row = gen.iloc[0].to_dict()
                row.pop("TenYearCHD", None)
                st.session_state.dac_defaults = row
                st.success("Primeira amostra aplicada no formulario DAC.")


def main():
    inject_styles()

    pack = train_models()
    init_state(pack)

    st.title("Projeto Cardio - Aplicacao Web")

    tabs = st.tabs(
        [
            "Pagina principal",
            "Modulo AVC",
            "Modulo DAC",
            "Modulo Arritmia",
            "Painel comparativo",
            "Gerador sample",
        ]
    )

    with tabs[0]:
        home_section()

    with tabs[1]:
        avc_section(pack)

    with tabs[2]:
        dac_section(pack)

    with tabs[3]:
        arrhythmia_section(pack)

    with tabs[4]:
        comparative_panel()

    with tabs[5]:
        sample_generator(pack)


if __name__ == "__main__":
    main()
