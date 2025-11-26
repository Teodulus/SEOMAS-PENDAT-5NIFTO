import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Menggunakan Gaussian Mixture Model (GMM)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Sistem Clustering Siswa (GMM)", layout="wide")

# --- JUDUL ---
st.title("🎓 Sistem Analisis Profil Siswa (GMM)")
st.write("Sistem ini menggunakan algoritma **Gaussian Mixture Model** untuk menentukan posisi profil belajar siswa dan **menyimpan hasilnya sebagai gambar** untuk laporan HTML.")

# --- 1. LOAD DATA ---
@st.cache_data
def load_data():
    try:
        # Pastikan file csv ini ada di folder yang sama
        df = pd.read_csv("student_education_dataset.csv")
        return df
    except FileNotFoundError:
        return None

df = load_data()

if df is None:
    st.error("⚠️ File 'student_education_dataset.csv' tidak ditemukan! Pastikan file ada di folder yang sama.")
    st.stop()

# --- 2. SIDEBAR (INPUT USER) ---
st.sidebar.header("📝 Input Data Siswa")

academic_score = st.sidebar.slider("Nilai Akademik (0-100)", 0, 100, 85)
course_participation = st.sidebar.number_input("Partisipasi Kursus", min_value=0, value=20)
attendance_rate = st.sidebar.slider("Tingkat Kehadiran (0.0 - 1.0)", 0.0, 1.0, 0.95)
physical_activity = st.sidebar.number_input("Aktivitas Fisik (Menit/Minggu)", min_value=0, value=300)
emotion_engagement = st.sidebar.slider("Keterlibatan Emosional", 0.0, 1.0, 0.8)
learning_style = st.sidebar.selectbox("Gaya Belajar", ["Visual", "Auditory", "Kinesthetic"])
device_usage = st.sidebar.number_input("Penggunaan Perangkat (Jam)", min_value=0, value=5)
feedback_score = st.sidebar.slider("Skor Umpan Balik", 0.0, 5.0, 4.0)

# Tambahan setting GMM di sidebar
n_components = st.sidebar.slider("Jumlah Cluster (Kelompok)", 2, 5, 3)

# Tombol Eksekusi
if st.sidebar.button("🔍 Analisis & Simpan Gambar"):
    
    st.write("---")
    
    # Layout Kolom
    col1, col2 = st.columns([1, 2])

    # --- PROSES DATA ---
    siswa_baru = {
        'AcademicScore': academic_score,
        'CourseParticipation': course_participation, 
        'AttendanceRate': attendance_rate,
        'PhysicalActivity': physical_activity,
        'EmotionEngagement': emotion_engagement,
        'LearningStyle': learning_style,
        'DeviceUsage': device_usage,
        'FeedbackScore': feedback_score
    }
    
    with col1:
        st.subheader("Data Input")
        st.json(siswa_baru)
    
    # Gabung Data
    features_col = [
        'AcademicScore', 'CourseParticipation', 'AttendanceRate', 
        'PhysicalActivity', 'EmotionEngagement', 'LearningStyle', 
        'DeviceUsage', 'FeedbackScore'
    ]
    
    df_working = df.copy()
    if 'StudentPerformance' in df_working.columns:
        df_working = df_working.drop(columns=['StudentPerformance'])
    df_working = df_working[features_col]
    
    # Encoding & Scaling
    le = LabelEncoder()
    # Fit pada data lama
    df_working['LearningStyle'] = le.fit_transform(df_working['LearningStyle'].astype(str))
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_working)

    # --- MODELING GMM ---
    gmm = GaussianMixture(n_components=n_components, random_state=42)
    gmm.fit(X_scaled)
    labels = gmm.predict(X_scaled) # Label untuk semua data lama
    
    # --- PROSES SISWA BARU ---
    siswa_baru_vals = list(siswa_baru.values())
    # Transform LearningStyle manual
    try:
        siswa_baru_vals[5] = le.transform([siswa_baru['LearningStyle']])[0]
    except:
        siswa_baru_vals[5] = 0 # Fallback jika error
        
    X_baru = scaler.transform([siswa_baru_vals])
    prediksi_cluster = gmm.predict(X_baru)[0]

    # --- VISUALISASI & SIMPAN GAMBAR ---
    with col2:
        st.subheader("📊 Hasil Visualisasi")
        
        # PCA Projection (ke 2 Dimensi)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        X_baru_pca = pca.transform(X_baru) 

        # Plotting
        fig, ax = plt.subplots(figsize=(10, 6))
        
        plot_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'])
        plot_df['Cluster'] = labels
        
        # Scatter Plot Data Lama
        sns.scatterplot(data=plot_df, x='PC1', y='PC2', hue='Cluster', palette='viridis', alpha=0.6, s=40, ax=ax)
        
        # Scatter Plot Posisi Kamu (Bintang Merah)
        ax.scatter(X_baru_pca[0,0], X_baru_pca[0,1], color='red', marker='*', s=500, edgecolor='black', linewidth=2, label='POSISI KAMU', zorder=10)
        
        ax.set_title(f"Peta Posisi Siswa (GMM - Cluster {prediksi_cluster})")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        
        # --- BAGIAN PENTING: MENYIMPAN GAMBAR ---
        nama_gambar = "posisi_kamu.png"
        plt.savefig(nama_gambar, bbox_inches='tight', dpi=100)
        st.success(f"✅ Gambar berhasil disimpan sebagai '{nama_gambar}'.")
        
        # Tampilkan di Layar Streamlit
        st.pyplot(fig)
        
        st.info("Sekarang buka file HTML Anda, gambar di atas akan muncul di sana.")