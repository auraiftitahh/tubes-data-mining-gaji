import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Prediksi Gaji Rata-rata", layout="wide")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d6a9f 100%);
        border-radius: 12px; padding: 1.2rem 1.5rem;
        color: white; margin-bottom: 0.5rem;
    }
    .metric-card h4 { margin: 0 0 0.3rem 0; font-size: 0.85rem; opacity: 0.8; }
    .metric-card h2 { margin: 0; font-size: 1.6rem; }
    section[data-testid="stSidebar"] { background-color: #0f2744; }
    section[data-testid="stSidebar"] * { color: #d0e4f7 !important; }
    h1 { color: #1e3a5f; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; padding: 8px 20px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load('/content/drive/MyDrive/Tubes Datmin_2/model_rf_tuned.pkl')

@st.cache_data
def load_dataset():
    df_raw = pd.read_csv('/content/drive/MyDrive/Tubes Datmin_2/Indonesian Salary by Year.csv')
    if 'REGION' in df_raw.columns:
        df_raw['REGION'] = df_raw['REGION'].str.strip().str.lower()
        df_raw['REGION'] = df_raw['REGION'].str.replace(r'\s+', ' ', regex=True)
        df_raw['REGION'] = df_raw['REGION'].replace({
            'sumatra utara': 'sumatera utara',
            'sumatra barat': 'sumatera barat',
            'sumatra selatan': 'sumatera selatan'
        })
    return df_raw[df_raw['REGION'] != 'indonesia'].copy()

@st.cache_data
def get_regions_and_years(_model):
    kolom_region = [col for col in _model.feature_names_in_ if col.startswith('REGION_')]

    replace_map = {
        'sumatra utara': 'sumatera utara',
        'sumatra barat': 'sumatera barat',
        'sumatra selatan': 'sumatera selatan'
    }

    daftar_region = []
    seen = set()
    for col in kolom_region:
        nama = col.replace('REGION_', '').strip().lower()
        nama = replace_map.get(nama, nama)
        if nama != 'indonesia' and nama not in seen:
            seen.add(nama)
            daftar_region.append(nama)

    return kolom_region, sorted(daftar_region)

@st.cache_resource
def fit_linear_models(_df_hist):
    tren = {}
    for region in _df_hist['REGION'].unique():
        df_r = _df_hist[_df_hist['REGION'] == region]
        if len(df_r) >= 2:
            lr = LinearRegression().fit(df_r[['YEAR']].values, df_r['SALARY'].values)
            tren[region.strip().lower()] = lr
    return tren

def predict_salary(model, kolom_region, year, region, latest_year=None, tren=None):
    if latest_year is not None and tren is not None and year > latest_year:
        key = region.strip().lower()
        if key in tren:
            lr = tren[key]

            # Nilai LR di latest_year (titik referensi)
            lr_base = float(lr.predict([[latest_year]])[0])
            lr_target = float(lr.predict([[year]])[0])

            # Nilai RF di latest_year (titik aktual terakhir)
            input_data = {'YEAR': [latest_year]}
            for col in kolom_region:
                input_data[col] = [col == f"REGION_{region}"]
            df_input = pd.DataFrame(input_data)[model.feature_names_in_]
            rf_base = float(model.predict(df_input)[0])

            # Geser proyeksi LR agar mulai dari titik RF
            selisih = rf_base - lr_base
            return lr_target + selisih
        return 0.0

    # Historis → RF biasa
    input_data = {'YEAR': [year]}
    for col in kolom_region:
        input_data[col] = [col == f"REGION_{region}"]
    df_input = pd.DataFrame(input_data)[model.feature_names_in_]
    return float(model.predict(df_input)[0])

try:
    model    = load_model()
    df_hist  = load_dataset()
    kolom_region, daftar_region = get_regions_and_years(model)
    tren     = fit_linear_models(df_hist)
    latest_year = int(df_hist['YEAR'].max())

    # Sidebar
    with st.sidebar:
        st.markdown("## 💼 Prediksi Gaji")
        st.markdown("---")
        st.markdown("### Parameter Input")
        year_input = st.number_input("Tahun Prediksi", min_value=1990, max_value=2030, value=2026, step=1)
        region_input = st.selectbox("Wilayah", options=daftar_region)
        predict_btn = st.button("Prediksi", use_container_width=True, type="primary")

    st.title("📊 Sistem Prediksi Gaji Rata-rata")
    st.markdown("Eksplorasi tren historis riil dan proyeksi gaji berdasarkan wilayah")

    tab_overview, tab_predict = st.tabs(["📈 Overview", "🔮 Prediksi"])

    # TAB 1: OVERVIEW
    with tab_overview:
        st.subheader("Eksplorasi Data Real & Tren Gaji")

        df_latest = df_hist[df_hist['YEAR'] == latest_year]
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><h4>Tahun Data Terbaru</h4><h2>{latest_year}</h2></div>', unsafe_allow_html=True)
        with col2:
            top_region = df_latest.loc[df_latest['SALARY'].idxmax(), 'REGION'].title()
            st.markdown(f'<div class="metric-card"><h4>Gaji Tertinggi ({latest_year})</h4><h2>{top_region[:18]}</h2></div>', unsafe_allow_html=True)
        with col3:
            avg_sal = df_latest['SALARY'].mean()
            st.markdown(f'<div class="metric-card"><h4>Rata-rata Gaji ({latest_year})</h4><h2>Rp {avg_sal/1e6:.1f} Juta</h2></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><h4>Jumlah Wilayah</h4><h2>{len(daftar_region)}</h2></div>', unsafe_allow_html=True)

        st.markdown("---")

        # Grafik 1: Tren historis
        st.markdown(f"#### Tren Gaji Rata-rata Semua Wilayah (Hingga {latest_year})")
        df_avg_trend = df_hist.groupby('YEAR')['SALARY'].mean().reset_index()
        df_avg_trend.columns = ['YEAR', 'AVG_SALARY']
        fig_trend = px.area(df_avg_trend, x='YEAR', y='AVG_SALARY',
            labels={'YEAR': 'Tahun', 'AVG_SALARY': 'Rata-rata Gaji (Rp)'},
            color_discrete_sequence=['#2d6a9f'], template='plotly_white')
        fig_trend.update_traces(fill='tozeroy', fillcolor='rgba(45,106,159,0.15)', line=dict(width=2.5))
        fig_trend.update_layout(yaxis_tickformat=',.0f', height=320, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_trend, use_container_width=True)

        # Grafik 2: Top 10
        st.markdown(f"#### Top 10 Gaji Tertinggi Tahun {latest_year}")
        df_top10 = df_latest.nlargest(10, 'SALARY').sort_values('SALARY').copy()
        df_top10['REGION'] = df_top10['REGION'].str.title()
        fig_bar = px.bar(df_top10, x='SALARY', y='REGION', orientation='h',
            labels={'SALARY': 'Gaji (Rp)', 'REGION': 'Wilayah'},
            color='SALARY', color_continuous_scale='Blues', template='plotly_white')
        fig_bar.update_layout(xaxis_tickformat=',.0f', height=360, coloraxis_showscale=False, margin=dict(l=0,r=0,t=10,b=0))
        st.plotly_chart(fig_bar, use_container_width=True)

    # TAB 2: PREDIKSI
    with tab_predict:
        st.subheader("Prediksi Gaji untuk Wilayah & Tahun Tertentu")
        st.info(f"Wilayah: **{region_input.title()}** | Tahun: **{year_input}** — Atur parameter di sidebar, lalu tekan **Prediksi**.")

        if predict_btn:
            result = predict_salary(model, kolom_region, year_input, region_input, latest_year, tren)

            st.markdown("### 🎯 Hasil Estimasi")
            st.metric(
                label=f"{region_input.title()} — {year_input}",
                value=f"Rp {result:,.0f}"
            )
            metode = "Linear Regression" if year_input > latest_year else "Random Forest"
            st.caption(f"Metode: {metode}")

            # Ranking
            st.markdown(f"#### Perbandingan Semua Wilayah — Tahun {year_input}")
            all_sal = [
                {'REGION': reg.title(), 'SALARY': predict_salary(model, kolom_region, year_input, reg, latest_year, tren),
                 'STATUS': '✅ Dipilih' if reg == region_input else 'Lainnya'}
                for reg in daftar_region
            ]
            df_comp = pd.DataFrame(all_sal).sort_values('SALARY', ascending=False).reset_index(drop=True)
            rank_pos = df_comp[df_comp['REGION'] == region_input.title()].index[0] + 1

            col1, col2, col3 = st.columns(3)
            col1.metric("Peringkat", f"#{rank_pos} dari {len(daftar_region)}")
            col2.metric("Estimasi Tertinggi", f"Rp {df_comp['SALARY'].max():,.0f}")
            col3.metric("Estimasi Terendah", f"Rp {df_comp['SALARY'].min():,.0f}")

            fig_comp = px.bar(df_comp, x='REGION', y='SALARY', color='STATUS',
                color_discrete_map={'✅ Dipilih': '#e85d04', 'Lainnya': '#2d6a9f'},
                labels={'REGION': 'Wilayah', 'SALARY': 'Estimasi Gaji (Rp)'},
                template='plotly_white')
            fig_comp.update_layout(xaxis_tickangle=-45, yaxis_tickformat=',.0f',
                height=380, legend_title_text='', margin=dict(l=0,r=0,t=10,b=80))
            st.plotly_chart(fig_comp, use_container_width=True)

        else:
            st.markdown("""
            <div style='text-align:center; padding:3rem; color:#888;'>
                <h3>⬅️ Atur parameter di sidebar</h3>
                <p>Pilih wilayah dan tahun, lalu tekan <strong>Prediksi</strong>.</p>
            </div>""", unsafe_allow_html=True)

except FileNotFoundError:
    st.error("❌ File dataset atau model `.pkl` tidak ditemukan.")
    st.info("Pastikan path Google Drive sudah benar.")
except Exception as e:
    st.error(f"❌ Gagal memuat aplikasi. Error: {e}")
