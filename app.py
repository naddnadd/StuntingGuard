import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from rag_engine import StuntingGuardRAG

st.set_page_config(page_title="StuntingGuard Dashboard", layout="wide")
st.title("🛡️ StuntingGuard — Integrated Decision-Support Dashboard")
st.caption("⚠️ Status: Hasil eksperimen pada data simulasi; bukan kondisi aktual.")

@st.cache_data
def muat_lms():
    t = pd.read_csv("dataset/who_lhfa_lms.csv")
    t = t[~((t["bulan"] == 24) & (t["ukuran"] != "tinggi"))].sort_values(["jk", "bulan"])
    return {
        jk: (g["bulan"].to_numpy(float), g["M"].to_numpy(float), g["S"].to_numpy(float))
        for jk, g in t.groupby("jk")
    }

def cek_stunting_who(umur, jk, tb):
    lms = muat_lms()
    bln, M, S = lms[jk]
    z = (tb / np.interp(umur, bln, M) - 1) / np.interp(umur, bln, S)
    if z < -3: status = "Severely Stunted"
    elif z < -2: status = "Stunted"
    elif z <= 3: status = "Normal"
    else: status = "Tinggi"
    return round(float(z), 2), status

@st.cache_data
def muat_data_wilayah():
    csv_path = Path("output_stuntingguard/prioritas_spasial.csv")
    return pd.read_csv(csv_path) if csv_path.exists() else None

@st.cache_resource
def muat_rag():
    try:
        return StuntingGuardRAG(), None
    except Exception as e:
        return None, str(e)

df_wilayah = muat_data_wilayah()

tab1, tab2, tab3, tab4 = st.tabs([
    "👶 Skrining Balita (WHO)",
    "🗺️ Prioritas Kab/Kota",
    "📊 Peta & Analisis SHAP",
    "🤖 Asisten Hybrid RAG"
])

with tab1:
    st.subheader("Skrining Antropometri TB/U (Standar WHO 0–60 Bulan)")
    c1, c2, c3 = st.columns(3)
    with c1:
        umur = st.number_input("Umur (bulan)", min_value=0.0, max_value=60.0, value=24.0, step=1.0)
    with c2:
        jk = st.selectbox("Jenis Kelamin", ["laki-laki", "perempuan"])
    with c3:
        tb = st.number_input("Tinggi/Panjang Badan (cm)", min_value=35.0, max_value=130.0, value=80.0, step=0.1)

    if st.button("Hitung Status Gizi"):
        z_skor, status = cek_stunting_who(umur, jk, tb)
        st.metric("Z-Score TB/U (HAZ)", f"{z_skor} SD", delta=status)
        if abs(z_skor) > 6:
            st.warning("Peringatan: Nilai |Z-score| > 6 (periksa ulang pengukuran).")

with tab2:
    st.subheader("Pemeringkatan Prioritas Intervensi Kabupaten/Kota (AHP)")
    if df_wilayah is None:
        st.error("File `output_stuntingguard/prioritas_spasial.csv` belum ditemukan.")
    else:
        prov_list = ["Semua Provinsi"] + sorted(df_wilayah["provinsi"].dropna().unique())
        prov_pilihan = st.selectbox("Filter Provinsi", prov_list)
        df_tampil = df_wilayah if prov_pilihan == "Semua Provinsi" else df_wilayah[df_wilayah["provinsi"] == prov_pilihan]
        kolom_tampil = [c for c in ["peringkat", "kabkota", "provinsi", "skor_prioritas", "kategori", "pred_stunting", "faktor_1", "rekomendasi"] if c in df_tampil.columns]
        st.dataframe(df_tampil.sort_values("peringkat")[kolom_tampil], use_container_width=True)

with tab3:
    st.subheader("Visualisasi Peta Prioritas, Hotspot LISA & Faktor SHAP")
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        if Path("output_stuntingguard/peta_prioritas.png").exists():
            st.image("output_stuntingguard/peta_prioritas.png", caption="Peta Prioritas Intervensi Kab/Kota")
        if Path("output_stuntingguard/shap_global.png").exists():
            st.image("output_stuntingguard/shap_global.png", caption="Faktor Dominan Stunting (SHAP Global)")
    with col_img2:
        if Path("output_stuntingguard/peta_lisa.png").exists():
            st.image("output_stuntingguard/peta_lisa.png", caption="Klaster Spasial Hotspot LISA")
        if Path("output_stuntingguard/peta_proyeksi_stunting.png").exists():
            st.image("output_stuntingguard/peta_proyeksi_stunting.png", caption="Proyeksi Prevalensi Stunting 2025")

with tab4:
    st.subheader("Tanya Jawab Risiko Wilayah & Pedoman Stunting")
    rag_engine, rag_error = muat_rag()
    if rag_error:
        st.error(f"Mesin RAG belum siap: {rag_error}")
        st.info("Atur `GEMINI_API_KEY` di terminal sebelum menjalankan `streamlit run app.py`.")
    else:
        pertanyaan = st.text_input(
            "Masukkan pertanyaan:",
            placeholder="Contoh: Apa rekomendasi tata laksana stunting menurut PNPK dan bagaimana profil risiko wilayah prioritas tertinggi?"
        )
        if st.button("Tanyakan"):
            if not pertanyaan.strip():
                st.warning("Silakan ketik pertanyaan terlebih dahulu.")
            else:
                with st.spinner("Menganalisis data wilayah dan dokumen pedoman PDF..."):
                    hasil = rag_engine.tanya(pertanyaan)
                    st.markdown("### Jawaban Analisis")
                    st.markdown(hasil["jawaban"])
                    with st.expander("Lihat Data Wilayah & Referensi PDF yang Digunakan"):
                        st.dataframe(hasil["data_wilayah"], use_container_width=True)
                        if hasil["sumber_dokumen"]:
                            st.write("**Dokumen dirujuk:**", ", ".join(set(hasil["sumber_dokumen"])))
