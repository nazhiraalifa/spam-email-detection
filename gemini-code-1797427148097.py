import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from collections import Counter

st.set_page_config(page_title="Deteksi Email Spam", page_icon="📧", layout="wide")

# Load model & aset
@st.cache_resource
def load_assets():
    model = joblib.load('best_spam_model.pkl')
    features = joblib.load('feature_names.pkl')
    comparison = pd.read_csv('model_comparison.csv')
    return model, features, comparison

model, feature_names, comparison_df = load_assets()

# Fungsi mengubah teks email mentah menjadi vektor frekuensi 3.000 kata
def text_to_vector(text, features):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    word_counts = Counter(words)
    vector = [word_counts.get(word, 0) for word in features]
    return np.array(vector).reshape(1, -1), word_counts

st.title("📧 Sistem Deteksi Email Spam")
st.write("Final Project Data Mining dan Visualisasi — Klasifikasi Email Spam berbasis Machine Learning.")

tab1, tab2, tab3 = st.tabs(["🔍 Deteksi Email", "📊 Evaluasi Model", "📈 Eksplorasi Data (EDA)"])

# TAB 1: SIMULASI DETEKSI SPAM
with tab1:
    st.subheader("Cek Isi Email")
    email_input = st.text_area(
        "Ketik atau tempel (paste) isi email dalam bahasa Inggris di bawah ini:",
        height=200,
        placeholder="Contoh: Congratulations! You have won a free lottery prize. Click here to claim your cash now..."
    )
    
    if st.button("Prediksi Email", type="primary"):
        if email_input.strip() == "":
            st.warning("Silakan masukkan teks email terlebih dahulu.")
        else:
            X_input, word_counts = text_to_vector(email_input, feature_names)
            prediction = model.predict(X_input)[0]
            
            # Cek apakah ada kata yang cocok dengan kamus 3.000 fitur
            matched_words = {w: c for w, c in word_counts.items() if w in feature_names}
            
            if prediction == 1:
                st.error("🚨 **Hasil Prediksi: SPAM**")
            else:
                st.success("✅ **Hasil Prediksi: BUKAN SPAM (HAM)**")
            
            with st.expander("Lihat kata yang dikenali oleh model"):
                if matched_words:
                    st.write(matched_words)
                else:
                    st.info("Tidak ada kata yang cocok dengan 3.000 fitur dataset (pastikan email berbahasa Inggris).")

# TAB 2: PERBANDINGAN MODEL
with tab2:
    st.subheader("Perbandingan Performa Algoritma")
    st.dataframe(comparison_df, use_container_width=True)
    st.bar_chart(comparison_df.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1-Score']])

# TAB 3: VISUALISASI EDA
with tab3:
    st.subheader("Visualisasi Dataset")
    col1, col2 = st.columns(2)
    with col1:
        st.image('distribusi_kelas.png', caption='Distribusi Kelas Target')
    with col2:
        st.image('top_kata_spam.png', caption='Top 15 Kata di Email Spam')