import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
COLORS = {"Adelie": "#C25A00", "Chinstrap": "#7B3FA0", "Gentoo": "#0B6B70"}
ABOUT = {
    "Adelie": "Paruh relatif pendek dan dalam. Di dataset ini tercatat di ketiga pulau.",
    "Chinstrap": "Paruh panjang dan dalam, dengan garis hitam tipis di bawah dagu. Di dataset ini hanya tercatat di pulau Dream.",
    "Gentoo": "Sirip paling panjang dan badan paling berat, paruh relatif dangkal. Di dataset ini hanya tercatat di pulau Biscoe.",
}
SLIDERS = {
    "bill_length_mm": ("Panjang paruh (mm)", 0.1),
    "bill_depth_mm": ("Kedalaman paruh (mm)", 0.1),
    "flipper_length_mm": ("Panjang sirip (mm)", 1.0),
    "body_mass_g": ("Berat badan (g)", 50.0),
}

st.set_page_config(page_title="Palmer Penguins Classifier", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    model = joblib.load(ROOT / "best_penguin_model.joblib")
    info = json.loads((ROOT / "model_info.json").read_text(encoding="utf-8"))
    table = pd.read_csv(ROOT / "model_comparison.csv")
    data = pd.read_csv(ROOT / "penguins.csv")
    return model, info, table, data


try:
    model, info, table, data = load_artifacts()
except Exception as error:
    st.error(f"Model atau data gagal dimuat: {error}. Jalankan `python train_model.py`, lalu muat ulang halaman.")
    st.stop()


def show_table():
    styled = table.style.format({"Accuracy": "{:.2%}", "F1-Score": "{:.4f}"}).apply(
        lambda r: ["font-weight:700;background-color:#DCEBEC" if r["Status"].startswith("Best") else ""] * len(r),
        axis=1)
    st.dataframe(styled, hide_index=True)


with st.sidebar:
    st.header("Catatan pengukuran")
    values = {"island": st.selectbox("Pulau (island)", ["Biscoe", "Dream", "Torgersen"])}
    values["sex"] = st.radio("Jenis kelamin (sex)", ["Male", "Female"], horizontal=True,
                             format_func={"Male": "Jantan", "Female": "Betina"}.get)
    for col, (label, step) in SLIDERS.items():
        low, high, mid = (float(data[col].min()), float(data[col].max()), float(data[col].median()))
        values[col] = st.slider(label, low, high, mid, step, format="%.1f" if step < 1 else "%.0f")
    if st.button("Prediksi Spesies Penguin", type="primary"):
        st.session_state.record = dict(values)
    st.divider()
    st.caption(
        f"`best_penguin_model.joblib` berhasil dimuat.\n\n"
        f"Model terbaik: {info['name']}, akurasi uji {info['accuracy']:.2%}.\n\n"
        "Pipeline: SimpleImputer → OneHotEncoder (kategorikal) / StandardScaler (numerik) → Classifier")

st.title("Palmer Penguins Classifier")
st.write("Mini Project End-to-End Machine Learning dengan siklus CRISP-DM, dari pemahaman masalah sampai deployment.")
predict_tab, compare_tab, about_tab = st.tabs(
    ["Prediksi Spesies", "Komparasi Model & Evaluasi", "Dataset & CRISP-DM"])

with predict_tab:
    record = st.session_state.get("record")
    if record is None:
        st.info("Belum ada prediksi. Isi catatan pengukuran di panel samping, lalu tekan **Prediksi Spesies Penguin**.")
    else:
        if record != values:
            st.warning("Input sudah berubah. Hasil di bawah masih memakai input sebelumnya; tekan tombol prediksi lagi.")
        frame = pd.DataFrame([record])
        probs = pd.Series(model.predict_proba(frame)[0], index=model.classes_).sort_values(ascending=False)
        # SVC predict() bisa berbeda dari predict_proba(); tampilan mengikuti probabilitas.
        species = probs.index[0]
        a, b, c = st.columns([2, 1, 1])
        a.metric("Spesies terprediksi", f"{species.upper()} PENGUIN", border=True)
        b.metric("Probabilitas tertinggi", f"{probs.iloc[0]:.1%}", border=True)
        c.metric("Mean F1 macro (5-fold CV)", f"{info['cv_f1']:.1%}", border=True)
        st.subheader("Probabilitas tiap spesies")
        for name, p in probs.items():
            st.markdown(
                f"<div style='display:flex;gap:.75rem;align-items:center;margin:.35rem 0'>"
                f"<span style='width:6rem'>{name}</span>"
                f"<span style='flex:1;border:1px solid #6B7A86;height:1rem'>"
                f"<span style='display:block;height:100%;width:{p:.2%};background:{COLORS[name]}'></span></span>"
                f"<strong style='width:4rem;text-align:right'>{p:.1%}</strong></div>",
                unsafe_allow_html=True)
        st.subheader(f"Ciri {species}")
        st.write(ABOUT[species])
        st.subheader("Data input")
        st.dataframe(frame.rename(columns={k: v[0] for k, v in SLIDERS.items()}
                                  | {"island": "Pulau", "sex": "Jenis kelamin"}), hide_index=True)
    st.subheader("Komparasi 3 algoritma")
    show_table()


def figure(name, caption):
    path = ROOT / "figures" / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"{name} belum ada. Jalankan `python train_model.py`.")


with compare_tab:
    show_table()
    st.caption(f"Accuracy dan F1-Score (macro) dihitung pada {info['n_test']} data uji. "
               "Model terbaik dipilih dari CV Score (F1 macro) pada data latih. "
               "Dengan data sekecil ini, selisih tipis antar-model belum tentu bermakna.")
    figure("perbandingan.png", "Performa pada data uji")
    figure("confusion_matrix.png", "Confusion matrix pada data uji")
    figure("feature_importance.png", f"Permutation importance, {info['name']}")

with about_tab:
    st.subheader("Dataset")
    st.write("Palmer Penguins dikumpulkan oleh Dr. Kristen Gorman bersama Palmer Station LTER, Antarktika, "
             f"dan dipaketkan oleh Allison Horst dkk. Berisi {len(data)} penguin dari 3 spesies. "
             "Fitur: pulau, jenis kelamin, panjang paruh, kedalaman paruh, panjang sirip, dan berat badan.")
    figure("distribusi.png", "Distribusi fitur numerik per spesies")
    figure("korelasi.png", "Korelasi antar fitur numerik")
    figure("pairplot.png", "Hubungan antar fitur per spesies")
    st.subheader("Tahapan CRISP-DM")
    st.markdown("""
1. **Business Understanding:** mengenali spesies penguin dari pengukuran lapangan.
2. **Data Understanding:** cek ukuran, tipe, missing values, distribusi kelas, dan korelasi.
3. **Data Preparation:** imputasi, standardisasi, one-hot encoding, split 80:20 terstratifikasi.
4. **Modeling:** Logistic Regression, Random Forest, dan SVC dengan GridSearchCV 5-fold.
5. **Evaluation:** accuracy, F1, classification report, confusion matrix, permutation importance.
6. **Deployment:** pipeline disimpan dengan joblib dan dijalankan di Streamlit.
""")
