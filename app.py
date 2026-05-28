import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go



st.set_page_config(
    page_title="CCPP Predictor",
    page_icon=":bar_chart:",
    layout="wide"
)

@st.cache_resource
def load_model():
    model = joblib.load("regresi_robust_berganda.pkl")
    feature = joblib.load("predictors_berganda.pkl")
    return model, feature

model, feature = load_model()

final_est = model.steps[-1][1] if hasattr(model, "steps") else model

FEATURE_LIMITS = {
    "AT": (1.80, 37.11),
    "V": (25.36, 81.56),
    "AP": (992.89, 1033.30),
    "RH": (25.56, 100.16),
}

FEATURE_DEFAULTS = {
    "AT": 15.0,
    "V": 50.0,
    "AP": 1013.0,
    "RH": 60.0,
}


def build_surface_figure(x_feature, y_feature, fixed_values, title, user_point=None):
    x_min, x_max = FEATURE_LIMITS[x_feature]
    y_min, y_max = FEATURE_LIMITS[y_feature]

    x_vals = np.linspace(x_min, x_max, 28)
    y_vals = np.linspace(y_min, y_max, 28)
    x_grid, y_grid = np.meshgrid(x_vals, y_vals)

    surface_data = pd.DataFrame(
        {
            name: np.full(x_grid.size, fixed_values[name])
            for name in feature
        }
    )
    surface_data[x_feature] = x_grid.ravel()
    surface_data[y_feature] = y_grid.ravel()

    z_grid = model.predict(surface_data).reshape(x_grid.shape)

    figure = go.Figure(
        data=[
            go.Surface(
                x=x_grid,
                y=y_grid,
                z=z_grid,
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="EP"),
            )
        ]
    )
    # add user input marker if provided
    if user_point is not None:
        ux = float(user_point[x_feature])
        uy = float(user_point[y_feature])
        uz = float(model.predict(pd.DataFrame([[user_point[f] for f in feature]], columns=feature))[0])
        figure.add_trace(
            go.Scatter3d(
                x=[ux], y=[uy], z=[uz],
                mode='markers',
                marker=dict(size=6, color='crimson', symbol='circle'),
                name='User input'
            )
        )
    figure.update_layout(
        title=title,
        template="plotly_dark",
        height=650,
        margin=dict(l=0, r=0, t=60, b=0),
        scene=dict(
            xaxis_title=x_feature,
            yaxis_title=y_feature,
            zaxis_title="Predicted EP",
        ),
    )
    return figure

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-main: #07111f;
        --bg-panel: rgba(255, 255, 255, 0.05);
        --bg-panel-strong: rgba(255, 255, 255, 0.08);
        --text-main: #edf2f7;
        --text-soft: rgba(237, 242, 247, 0.72);
        --accent: #6ee7b7;
        --accent-strong: #34d399;
        --border: rgba(255, 255, 255, 0.08);
    }

    html, body, [class*='css'] {
        font-family: 'Manrope', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(52, 211, 153, 0.18), transparent 24%),
            radial-gradient(circle at top right, rgba(96, 165, 250, 0.14), transparent 20%),
            linear-gradient(180deg, #0b1220 0%, #07111f 46%, #050b14 100%);
        color: var(--text-main);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3, h4, h5, h6 {
        letter-spacing: -0.03em;
    }

    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 1.2rem;
        background: linear-gradient(135deg, rgba(255,255,255,0.08), rgba(255,255,255,0.03));
        border: 1px solid var(--border);
        margin-bottom: 1rem;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.18);
        backdrop-filter: blur(14px);
    }
    .hero-badge {
        display: inline-block;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-size: 0.8rem;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.08);
        color: var(--text-main);
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .summary-card {
        padding: 1rem 1.1rem;
        border-radius: 1rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.07), rgba(255,255,255,0.04));
        border: 1px solid var(--border);
        min-height: 110px;
        box-shadow: 0 14px 40px rgba(0, 0, 0, 0.16);
        backdrop-filter: blur(10px);
    }
    .summary-card h4 {
        margin: 0 0 0.35rem 0;
        font-size: 0.95rem;
        opacity: 0.72;
        color: var(--text-soft);
    }
    .summary-card p {
        margin: 0;
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--text-main);
    }
    .summary-card span {
        display: inline-block;
        margin-top: 0.35rem;
        color: var(--text-soft);
        font-size: 0.86rem;
    }
    .result-box {
        padding: 1.05rem 1.2rem;
        border-radius: 1rem;
        background: linear-gradient(135deg, rgba(52, 211, 153, 0.18), rgba(16, 185, 129, 0.08));
        border: 1px solid rgba(110, 231, 183, 0.22);
        margin-top: 0.5rem;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.16);
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
        color: var(--text-main);
    }
    .stSidebar {
        background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02));
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid='stSidebar'] > div {
        padding-top: 1.5rem;
    }
    section[data-testid='stSidebar'] .stButton > button {
        background: linear-gradient(135deg, #34d399, #10b981);
        color: #04110b;
        border: none;
        font-weight: 800;
        border-radius: 0.8rem;
        padding-top: 0.75rem;
        padding-bottom: 0.75rem;
        box-shadow: 0 14px 30px rgba(16, 185, 129, 0.22);
    }
    section[data-testid='stSidebar'] .stButton > button:hover {
        filter: brightness(1.03);
        transform: translateY(-1px);
    }
    .stNumberInput input {
        border-radius: 0.7rem !important;
    }
    div[data-testid='stDataFrame'] {
        border-radius: 0.9rem;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
        background: rgba(255,255,255,0.03);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="hero-badge">Linear Regression</div>
        <div class="hero-badge">Pipeline</div>
        <div class="hero-badge">Log Transform</div>
        <div class="hero-badge">Robust Scaler</div>
        <h1 style="margin:0.45rem 0 0.3rem 0;">Combined Cycle Power Plant Predictor</h1>
        <p style="margin:0; max-width: 900px; color: rgba(237,242,247,0.78); line-height: 1.6;">
            Prediksi net hourly electrical energy output (EP) dari data ambient variables:
            Temperature, Vacuum, Ambient Pressure, dan Relative Humidity.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_a, col_b, col_c = st.columns(3)
col_a.markdown(
    f"<div class='summary-card'><h4>Dataset</h4><p>9,568 rows</p><span>CCPP 2006-2011</span></div>",
    unsafe_allow_html=True,
)
col_b.markdown(
    f"<div class='summary-card'><h4>Features</h4><p>{len(feature)} input vars</p><span>AT, V, AP, RH</span></div>",
    unsafe_allow_html=True,
)
col_c.markdown(
    f"<div class='summary-card'><h4>Model</h4><p>{type(final_est).__name__}</p><span>Final estimator in pipeline</span></div>",
    unsafe_allow_html=True,
)

st.divider()

# input sidebar
st.sidebar.header("Input Features")
st.sidebar.caption("Masukkan nilai sesuai fitur data CCPP, lalu klik Predict.")
input_user = {}

for i in feature:
    input_user[i] = st.sidebar.number_input(
        label=f"Enter {i}",
        value=0.0,
        step=0.1,
        format="%.2f"
    )

with st.sidebar.expander("3D Surface Controls", expanded=True):
    st.caption("Nilai ini menjadi konstan saat surface 3D digambar.")
    fixed_values = {}
    for name in feature:
        min_val, max_val = FEATURE_LIMITS[name]
        fixed_values[name] = st.slider(
            label=f"Fixed {name}",
            min_value=float(min_val),
            max_value=float(max_val),
            value=float(FEATURE_DEFAULTS[name]),
            step=0.1,
            format="%.2f",
        )

if st.sidebar.button('Predict', type='primary', use_container_width=True):
    try:
        value = pd.DataFrame([[input_user[f] for f in feature]], columns=feature)
        prediction = model.predict(value)[0]

        main_col, side_col = st.columns([1.4, 1])

        with main_col:
            st.markdown(
                f"""
                <div class="result-box">
                    <div class="section-title">Hasil Prediksi</div>
                    <div style="font-size: 2rem; font-weight: 800; line-height: 1.1;">{prediction:.2f} MW</div>
                    <div style="opacity: 0.85; margin-top: 0.25rem;">Estimasi output listrik dari input yang Anda masukkan.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.subheader("Input Features")
            st.dataframe(pd.DataFrame([input_user]), use_container_width=True, hide_index=True)

        with side_col:
            st.subheader("Pipeline Details")
            if hasattr(model, "steps"):
                step_df = pd.DataFrame({
                    "Step": [name for name, _ in model.steps],
                    "Type": [type(est).__name__ for _, est in model.steps],
                })
                st.dataframe(step_df, use_container_width=True, hide_index=True)
            else:
                st.info("Model yang dimuat bukan pipeline.")

            st.subheader("Model Coefficients")
            if hasattr(final_est, "coef_"):
                df_coefficients = pd.DataFrame({
                    "Feature": feature,
                    "Coefficient": final_est.coef_.round(4)
                })
                st.dataframe(df_coefficients, use_container_width=True, hide_index=True)
            else:
                st.info("Koefisien tidak tersedia: estimator akhir tidak memiliki atribut `coef_`.")

            if hasattr(final_est, "intercept_"):
                st.caption(f"Intercept (β₀): {final_est.intercept_.round(4)}")

        with st.expander("Dataset & Model Notes", expanded=False):
            st.markdown(
                """
                - Dataset CCPP memiliki 9,568 data point dari periode 2006-2011.
                - Fitur input: Temperature (AT), Vacuum (V), Ambient Pressure (AP), Relative Humidity (RH).
                - Target: net hourly electrical energy output (EP).
                - Pipeline yang dipakai: `log_transform` -> `robust_scaler` -> `LinearRegression`.
                """
            )

        st.divider()
        # explanatory panels for 3D surface
        st.markdown(
            """
            <div class='summary-card'>
                <h4>Why 3D Surface?</h4>
                <p>Visualisasi hubungan dua fitur sekaligus</p>
                <span>
                    Grafik ini membantu audiens melihat bagaimana perubahan dua variabel input
                    dapat memengaruhi prediksi output daya (EP). Dua fitur lainnya dibuat tetap
                    agar permukaan prediksi lebih mudah dipahami.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class='summary-card' style='margin-top: 0.75rem;'>
                <h4>How to read it</h4>
                <p>X = fitur 1, Y = fitur 2, Z = prediksi EP</p>
                <span>
                    Permukaan menunjukkan nilai prediksi model ketika dua fitur dipilih sebagai sumbu.
                    Area yang lebih tinggi menunjukkan kombinasi fitur yang menghasilkan prediksi EP lebih besar.
                    Gunakan slider di sidebar untuk mengunci dua fitur lain pada nilai tertentu.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("3D Surface Explorer")
        st.caption("Tiga permukaan di bawah ini memakai dua fitur sebagai sumbu, sementara dua fitur lain dijaga tetap dari slider sidebar.")

        tab1, tab2, tab3 = st.tabs(["AT vs AP", "AT vs V", "AP vs RH"])

        with tab1:
            st.plotly_chart(
                build_surface_figure(
                    "AT",
                    "AP",
                    fixed_values,
                    "3D Surface: AT vs AP (fixed V & RH)",
                    user_point=input_user,
                ),
                use_container_width=True,
            )
            st.caption(f"Fixed V = {fixed_values['V']:.2f}, Fixed RH = {fixed_values['RH']:.2f}")
            # show formula and coefficients
            try:
                scaler = model.named_steps.get('robust_scaler', None)
                log_tf = model.named_steps.get('log_transform', None)
                coefs = final_est.coef_.round(4)
                intercept = final_est.intercept_.round(4)
                coef_rows = "".join([f"<tr><td>{f}</td><td>{c}</td></tr>" for f, c in zip(feature, coefs)])
                st.markdown(f"<div class='summary-card'><h4>Model formula (transformed)</h4>"
                            f"<div>y = {intercept} + "+
                            " + ".join([f"{c}·s(log1p({f}))" for f, c in zip(feature, coefs)])+
                            "</div>"
                            f"<table style='margin-top:0.6rem;'><tbody>{coef_rows}</tbody></table></div>", unsafe_allow_html=True)
            except Exception:
                pass

        with tab2:
            st.plotly_chart(
                build_surface_figure(
                    "AT",
                    "V",
                    fixed_values,
                    "3D Surface: AT vs V (fixed AP & RH)",
                    user_point=input_user,
                ),
                use_container_width=True,
            )
            st.caption(f"Fixed AP = {fixed_values['AP']:.2f}, Fixed RH = {fixed_values['RH']:.2f}")
            try:
                coefs = final_est.coef_.round(4)
                intercept = final_est.intercept_.round(4)
                st.markdown(f"<div class='summary-card'><h4>Model formula (transformed)</h4>"
                            f"<div>y = {intercept} + "+" + ".join([f"{c}·s(log1p({f}))" for f, c in zip(feature, coefs)])+
                            "</div></div>", unsafe_allow_html=True)
            except Exception:
                pass

        with tab3:
            st.plotly_chart(
                build_surface_figure(
                    "AP",
                    "RH",
                    fixed_values,
                    "3D Surface: AP vs RH (fixed AT & V)",
                    user_point=input_user,
                ),
                use_container_width=True,
            )
            st.caption(f"Fixed AT = {fixed_values['AT']:.2f}, Fixed V = {fixed_values['V']:.2f}")
            try:
                coefs = final_est.coef_.round(4)
                intercept = final_est.intercept_.round(4)
                st.markdown(f"<div class='summary-card'><h4>Model formula (transformed)</h4>"
                            f"<div>y = {intercept} + "+" + ".join([f"{c}·s(log1p({f}))" for f, c in zip(feature, coefs)])+
                            "</div></div>", unsafe_allow_html=True)
            except Exception:
                pass

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")
else:
    left, right = st.columns([1, 1])
    with left:
        st.info("Isi nilai fitur di sidebar, lalu klik Predict untuk melihat hasil prediksi.")
    with right:
        st.markdown(
            """
            <div class="summary-card">
                <h4>What this app does</h4>
                <p>Fast prediction</p>
                <span>Input langsung diproses oleh pipeline.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

# footer
st.divider()
st.caption("Created by DLG for educational purposes and portofolio. - Powered by Streamlit and Scikit-learn")