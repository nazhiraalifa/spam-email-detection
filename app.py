import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from collections import Counter

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="SpamGuard AI | Email Security Scanner",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (BIAR TIDAK FLAT) ---
st.markdown("""
<style>
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px -5px rgba(37, 99, 235, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.05rem;
        color: #cbd5e1;
    }

    /* Metric Card */
    .kpi-card {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        opacity: 0.75;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
    }

    /* Result Box */
    .result-spam {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.14), rgba(153, 27, 27, 0.08));
        border-left: 6px solid #ef4444;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .result-ham {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(5, 150, 105, 0.08));
        border-left: 6px solid #10b981;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Keyword Pill Badges */
    .word-pill {
        display: inline-block;
        background-color: rgba(37, 99, 235, 0.15);
        border: 1px solid rgba(37, 99, 235, 0.35);
        color: inherit;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.85rem;
        margin: 0.2rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# --- LOAD MODEL & ASET ---
@st.cache_resource
def load_assets():
    model = joblib.load('best_spam_model.pkl')
    features = joblib.load('feature_names.pkl')
    comparison = pd.read_csv('model_comparison.csv')
    return model, features, comparison

model, feature_names, comparison_df = load_assets()
best_row = comparison_df.iloc[0]

# --- FUNGSI BANTU ---
def text_to_vector(text, features):
    words = re.findall(r'\b[a-z]+\b', text.lower())
    word_counts = Counter(words)
    vector = [word_counts.get(word, 0) for word in features]
    return np.array(vector).reshape(1, -1), word_counts

def get_spam_score(model, X_input):
    if hasattr(model, "predict_proba"):
        return float(model.predict_proba(X_input)[0][1])
    elif hasattr(model, "decision_function"):
        raw_score = float(model.decision_function(X_input)[0])
        return float(1 / (1 + np.exp(-raw_score)))
    else:
        return float(model.predict(X_input)[0])

# --- CONTOH EMAIL UNTUK DEMO ---
SAMPLES = {
    "Spam Farmasi": (
        "Subject: Cheap prescription drugs and online pharmacy discount\n\n"
        "Best online pharmacy! Buy cheap viagra, cialis, and pain relief pills without prescription. "
        "Save up to 80% off retail price with free shipping worldwide. FDA approved medication, fast delivery, "
        "and 100% money back guarantee. Click here to order your pills today. Reply unsubscribe to remove."
    ),
    "Spam Software OEM": (
        "Subject: Cheap OEM Software - Microsoft Windows & Adobe\n\n"
        "Special offer for cheap OEM software! Download Microsoft Windows XP, Office, Adobe Photoshop, "
        "and Norton Antivirus at lowest discount prices. Full version software with instant download and license key. "
        "Visit our website and click order now while stock lasts."
    ),
    "Email Normal (Ham)": (
        "Subject: Meeting schedule and project report update\n\n"
        "Hi team, please find attached the weekly energy trading report and gas pipeline schedule for tomorrow morning. "
        "Let me know if you have any questions before our meeting at 10 AM in the conference room. Thanks, John."
    )
}

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("## 🛡️ SpamGuard AI")
    st.caption("Final Project Data Mining & Visualisasi")
    st.divider()
    
    st.markdown("### ⚡ Uji Cepat (Demo)")
    st.caption("Klik tombol di bawah untuk mengisi kotak email secara otomatis:")
    for label, text in SAMPLES.items():
        if st.button(f"📩 {label}", use_container_width=True):
            st.session_state['email_text'] = text
            
    st.divider()
    st.markdown("### ℹ️ Info Model Aktif")
    st.info(
        f"**Model Terbaik:** {best_row['Model']}\n\n"
        f"**Dataset:** Enron Email Spam (3.000 fitur kata)\n\n"
        f"**Pipeline:** TF-IDF + Chi-Square Selection"
    )

# --- HERO BANNER ---
st.markdown("""
<div class="hero-banner">
    <h1>🛡️ SpamGuard AI — Email Security Scanner</h1>
    <p>Sistem deteksi otomatis email spam berbasis Machine Learning menggunakan representasi TF-IDF & Seleksi Fitur Chi-Square.</p>
</div>
""", unsafe_allow_html=True)

# --- BARIS KPI ---
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🏆 Model Terbaik</div>
        <div class="kpi-value">{best_row['Model']}</div>
    </div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">🎯 Accuracy</div>
        <div class="kpi-value">{best_row['Accuracy']*100:.2f}%</div>
    </div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">⚖️ F1-Score</div>
        <div class="kpi-value">{best_row['F1-Score']*100:.2f}%</div>
    </div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">📚 Kamus Fitur</div>
        <div class="kpi-value">{len(feature_names):,} Kata</div>
    </div>""", unsafe_allow_html=True)

st.write("")

# --- TABS UTAMA ---
tab1, tab2, tab3 = st.tabs(["🔍 Pemindai Email", "📊 Perbandingan Model", "📈 Eksplorasi Data (EDA)"])

# === TAB 1: PEMINDAI EMAIL ===
with tab1:
    col_in, col_out = st.columns([1.25, 1], gap="large")
    
    with col_in:
        st.subheader("✉️ Masukkan Konten Email")
        email_input = st.text_area(
            "Tempel (paste) subjek atau isi email berbahasa Inggris di sini:",
            value=st.session_state.get('email_text', ''),
            height=240,
            placeholder="Contoh: Congratulations! You have won a free cash prize. Click here to claim..."
        )
        
        btn_col1, btn_col2 = st.columns([2, 1])
        with btn_col1:
            scan_clicked = st.button("🔍 Pindai Email Sekarang", type="primary", use_container_width=True)
        with btn_col2:
            if st.button("🗑️ Bersihkan", use_container_width=True):
                st.session_state['email_text'] = ''
                st.rerun()

    with col_out:
        st.subheader("📋 Hasil Analisis Keamanan")
        if scan_clicked:
            if email_input.strip() == "":
                st.warning("⚠️ Silakan masukkan teks email terlebih dahulu.")
            else:
                X_input, word_counts = text_to_vector(email_input, feature_names)
                prediction = model.predict(X_input)[0]
                risk_score = get_spam_score(model, X_input)
                matched_words = {w: c for w, c in word_counts.items() if w in feature_names}
                
                if prediction == 1:
                    st.markdown("""
                    <div class="result-spam">
                        <h3 style="margin:0; color:#ef4444;">🚨 TERDETEKSI SPAM</h3>
                        <p style="margin:0.4rem 0 0 0;">Email ini memiliki pola kata yang kuat mengarah pada indikasi spam/promosi mencurigakan.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="result-ham">
                        <h3 style="margin:0; color:#10b981;">✅ AMAN (BUKAN SPAM / HAM)</h3>
                        <p style="margin:0.4rem 0 0 0;">Email ini teridentifikasi sebagai pesan normal dan aman untuk kotak masuk Anda.</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.write(f"**Indeks Risiko Spam:** `{risk_score * 100:.1f}%`")
                st.progress(min(max(risk_score, 0.0), 1.0))
                
                if len(matched_words) < 3:
                    st.warning(f"Hanya {len(matched_words)} kata yang cocok dengan kamus model. Pastikan email berbahasa Inggris.")
                
                with st.expander(f"🔎 Kata Kunci Terdeteksi ({len(matched_words)} kata)", expanded=True):
                    if matched_words:
                        sorted_words = sorted(matched_words.items(), key=lambda x: x[1], reverse=True)
                        pills_html = "".join([f'<span class="word-pill">{w} ({c}x)</span>' for w, c in sorted_words[:25]])
                        st.markdown(pills_html, unsafe_allow_html=True)
                    else:
                        st.caption("Tidak ada kata yang cocok dengan 3.000 fitur dataset.")
        else:
            st.info("👈 Masukkan teks email di sebelah kiri atau pilih **Uji Cepat** di sidebar, lalu klik **Pindai Email Sekarang**.")

# === TAB 2: PERBANDINGAN MODEL ===
with tab2:
    st.subheader("🏆 Evaluasi & Perbandingan Algoritma")
    st.caption("Perbandingan performa klasifikasi menggunakan skema split 80:20, bobot TF-IDF, dan seleksi fitur Chi-Square.")
    
    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Model": st.column_config.TextColumn("Algoritma"),
            "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="%.4f"),
            "Precision": st.column_config.ProgressColumn("Precision", min_value=0, max_value=1, format="%.4f"),
            "Recall": st.column_config.ProgressColumn("Recall", min_value=0, max_value=1, format="%.4f"),
            "F1-Score": st.column_config.ProgressColumn("F1-Score", min_value=0, max_value=1, format="%.4f"),
        }
    )
    
    st.write("")
    st.markdown("#### Visualisasi Metrik Evaluasi")
    st.bar_chart(
        comparison_df.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1-Score']],
        height=350
    )

# === TAB 3: VISUALISASI EDA ===
with tab3:
    st.subheader("📈 Eksplorasi Data (Exploratory Data Analysis)")
    c1, c2 = st.columns(2, gap="medium")
    
    with c1:
        with st.container(border=True):
            st.markdown("##### Distribusi Kelas Target (Ham vs Spam)")
            st.image('distribusi_kelas.png', use_container_width=True)
            st.caption("Proporsi data menunjukkan kelas Non-Spam (Ham) lebih dominan dibanding Spam, sehingga metrik F1-Score menjadi acuan penting selain Accuracy.")
            
    with c2:
        with st.container(border=True):
            st.markdown("##### Top 15 Kata Dominan pada Email Spam")
            st.image('top_kata_spam.png', use_container_width=True)
            st.caption("Kata-kata dengan frekuensi tinggi pada kelas spam membantu mengidentifikasi pola umum pesan promosi maupun phishing.")
