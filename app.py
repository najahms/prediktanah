
import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load model dan scaler
model = joblib.load('model_harga_tanah_enhanced_fixed.pkl')
scaler = joblib.load('scaler_enhanced_fixed.pkl')

st.set_page_config(page_title="Prediksi Harga Tanah Surakarta", layout="centered")
st.title("🏠 Prediksi Harga Tanah Kota Surakarta")
st.markdown("Menggunakan **Regresi Linier Berganda** (9 fitur)")

st.markdown("---")
st.subheader("📋 Masukkan Parameter Tanah")

col1, col2 = st.columns(2)

with col1:
    luas_tanah = st.number_input("Luas Tanah (m²)", min_value=10.0, max_value=2000.0, value=100.0, step=10.0)
    lebar_jalan = st.number_input("Lebar Jalan (meter)", min_value=1.0, max_value=30.0, value=5.0, step=0.5)
    luas_bangunan = st.number_input("Luas Bangunan (m²)", min_value=0.0, max_value=2000.0, value=100.0, step=10.0)

with col2:
    jumlah_lantai = st.number_input("Jumlah Lantai", min_value=1, max_value=10, value=1, step=1)
    jarak_ke_pusat = st.number_input("Jarak ke Pusat Kota (meter)", min_value=0.0, max_value=6000.0, value=2500.0, step=100.0)
    
    # Pilihan kelas jalan
    kelas_jalan = st.selectbox("Kelas Jalan", 
                               options=['Arteri', 'Kolektor', 'Lokal', 'Setapak'],
                               index=2)  # default Lokal

# One-hot encoding untuk kelas jalan
kelas_arteri = 1 if kelas_jalan == 'Arteri' else 0
kelas_kolektor = 1 if kelas_jalan == 'Kolektor' else 0
kelas_lokal = 1 if kelas_jalan == 'Lokal' else 0
kelas_setapak = 1 if kelas_jalan == 'Setapak' else 0

if st.button("🔍 Prediksi Harga Tanah", type="primary"):
    # Urutan fitur harus sama dengan saat training: 
    # ['Luas tanah (m2)', 'Lebar Jalan', 'jarak_ke_pusat', 'Luas Bangunan', 'Jumlah Lantai', 
    #  'Kelas_Arteri', 'Kelas_Kolektor', 'Kelas_Lokal', 'Kelas_Setapak']
    features = np.array([[luas_tanah, lebar_jalan, jarak_ke_pusat, luas_bangunan, 
                          jumlah_lantai, kelas_arteri, kelas_kolektor, kelas_lokal, kelas_setapak]])
    features_scaled = scaler.transform(features)
    prediksi = model.predict(features_scaled)[0]
    
    st.markdown("---")
    st.success(f"💰 **Estimasi Harga Tanah: Rp {prediksi:,.2f}**")
    st.caption("Model ini dilatih dengan data tanah Kota Surakarta tahun 2021-2024.")
    st.caption("R² model: 0.6303 | RMSE: Rp 672,843,676")
