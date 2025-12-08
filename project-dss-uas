import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from datetime import datetime
import io

# =======================================================================================
# 1. KONFIGURASI HALAMAN & CSS TEMA SOFT PASTEL GREEN & ORANGE
# =======================================================================================
st.set_page_config(
    page_title="MARKET SYNC: Sistem Pendukung Keputusan Optimasi Saluran Pemasaran",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS dengan Tema Soft Pastel Green & Orange
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-header {
        font-size: 2.5rem; 
        font-weight: 700; 
        color: #2d5016;
        text-align: center; 
        margin-bottom: 1rem; 
        padding: 1.5rem;
        background: linear-gradient(135deg, #e8f5e9 0%, #fff3e0 100%);
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .subtitle {
        text-align: center;
        color: #ef6c00;
        font-size: 1.1rem;
        margin-top: -0.5rem;
        margin-bottom: 2rem;
        font-weight: 500;
    }
    
    .description-box {
        background: linear-gradient(135deg, #f1f8e9 0%, #ffe0b2 100%);
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #66bb6a;
        margin-bottom: 2rem;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }
    
    .description-box h3 {
        color: #2d5016;
        margin-top: 0;
    }
    
    .description-box p {
        color: #424242;
        line-height: 1.6;
    }
    
    .step-header {
        font-size: 1.5rem; 
        font-weight: 700; 
        color: #2d5016;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding: 12px 20px;
        background: linear-gradient(90deg, #c8e6c9 0%, #ffccbc 100%);
        border-radius: 10px;
        border-left: 6px solid #66bb6a;
    }
    
    .info-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        margin-bottom: 20px;
        border-top: 4px solid #81c784;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #fff3e0 100%);
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .metric-card h3 {
        color: #ef6c00;
        margin: 0;
        font-size: 2rem;
    }
    
    .metric-card p {
        color: #2d5016;
        margin: 5px 0 0 0;
        font-weight: 600;
    }
    
    .cluster-card {
        background: linear-gradient(135deg, #ffffff 0%, #f1f8e9 100%);
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        border-top: 5px solid #66bb6a;
        margin-bottom: 20px;
        transition: transform 0.2s;
    }
    
    .cluster-card:hover {
        transform: translateY(-5px);
    }
    
    .recommendation-card {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border: 2px solid #81c784;
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: #2d5016;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .warning-card {
        background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%);
        border: 2px solid #ffb74d;
        padding: 25px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: #e65100;
    }
    
    .dataset-info {
        background: linear-gradient(135deg, #ffffff 0%, #f1f8e9 100%);
        padding: 20px;
        border-radius: 12px;
        border: 2px solid #aed581;
        margin-bottom: 20px;
    }
    
    .dataset-info a {
        color: #ef6c00;
        text-decoration: none;
        font-weight: 600;
    }
    
    .dataset-info a:hover {
        color: #d84315;
        text-decoration: underline;
    }
    
    .footer {
        text-align: center;
        color: #757575;
        margin-top: 3rem;
        padding: 20px;
        border-top: 2px solid #e0e0e0;
        background: linear-gradient(135deg, #f5f5f5 0%, #fafafa 100%);
        border-radius: 10px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #f1f8e9;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        color: #2d5016;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #66bb6a 0%, #ffb74d 100%);
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# =======================================================================================
# 2. FUNGSI UTAMA
# =======================================================================================

def load_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file, sep="\t")
        if df.shape[1] < 2:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, sep=",")
        return df
    except Exception as e:
        st.error(f"❌ Error: {e}")
        return None

def check_required_columns(df):
    required_cols = [
        'Year_Birth', 'Income', 'Dt_Customer', 
        'NumStorePurchases', 'NumWebPurchases', 'NumCatalogPurchases',
        'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds'
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        st.error(f"❌ Missing columns: {', '.join(missing_cols)}")
        return False
    return True

def process_data_step_by_step(df):
    logs = []
    df_clean = df.copy()

    # STEP 1: CLEANING
    missing_before = df_clean['Income'].isnull().sum()
    median_inc = df_clean['Income'].median()
    df_clean['Income'] = df_clean['Income'].fillna(median_inc)
    df_clean = df_clean.dropna()
    
    log_1 = {
        "step": "1. Data Cleaning & Imputation",
        "desc": f"Mengisi {missing_before} missing values pada Income dengan Median (${median_inc:,.0f})",
        "code": "df['Income'].fillna(df['Income'].median())\ndf.dropna()",
        "data": df_clean.head(10)
    }

    # STEP 2: FEATURE ENGINEERING
    current_year = datetime.now().year
    df_clean['Age'] = current_year - df_clean['Year_Birth']
    
    mnt_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    df_clean['Total_Volume'] = df_clean[mnt_cols].sum(axis=1)
    
    try:
        df_clean['Dt_Customer'] = pd.to_datetime(df_clean['Dt_Customer'], dayfirst=True)
    except:
        df_clean['Dt_Customer'] = pd.to_datetime(df_clean['Dt_Customer'], errors='coerce')
    
    df_clean['Tenure_Months'] = ((pd.to_datetime(f"{current_year}-12-31") - df_clean['Dt_Customer']).dt.days) / 30

    log_2 = {
        "step": "2. Feature Engineering",
        "desc": f"Membuat variabel baru (Base Year: {current_year})",
        "features": [
            ("Age", "Umur Pelanggan", "current_year - Year_Birth"),
            ("Total_Volume", "Total Spending", "Sum(All Products)"),
            ("Tenure_Months", "Lama Langganan", "(Current - Dt_Customer) / 30")
        ],
        "data": df_clean[['Age', 'Total_Volume', 'Tenure_Months', 'Income']].head(10)
    }

    # STEP 3: OUTLIER REMOVAL
    rows_before = len(df_clean)
    df_clean = df_clean[(df_clean['Age'] < 90) & (df_clean['Income'] < 600000) & (df_clean['Income'] > 0)]
    
    cols_to_check = ['Income', 'Total_Volume', 'Age']
    z_scores = np.abs(stats.zscore(df_clean[cols_to_check]))
    df_clean = df_clean[(z_scores < 3).all(axis=1)]
    
    rows_after = len(df_clean)
    
    log_3 = {
        "step": "3. Outlier Removal (Z-Score)",
        "desc": "Menghapus data dengan Z-Score > 3",
        "stats": {
            "Baris Awal": rows_before,
            "Outliers Dihapus": rows_before - rows_after,
            "Baris Akhir": rows_after,
            "Persentase": f"{((rows_before-rows_after)/rows_before)*100:.2f}%"
        },
        "data": df_clean[cols_to_check].describe()
    }

    # STEP 4: TRANSFORMATION
    df_clean['Log_Income'] = np.log1p(df_clean['Income'])
    df_clean['Log_Volume'] = np.log1p(df_clean['Total_Volume'])
    
    features = ['Age', 'Tenure_Months', 'Log_Income', 'Log_Volume']
    
    scaler = StandardScaler()
    X_std = scaler.fit_transform(df_clean[features])
    
    log_4 = {
        "step": "4. Transformation & Standardization",
        "desc": "Log Transformation + StandardScaler (Mean=0, Std=1)",
        "formula": "z = (x - μ) / σ",
        "data": pd.DataFrame(X_std[:10], columns=features)
    }

    # STEP 5: PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_std)
    
    df_clean['PC1'] = X_pca[:, 0]
    df_clean['PC2'] = X_pca[:, 1]
    
    explained_variance = pca.explained_variance_ratio_ * 100
    
    log_5 = {
        "step": "5. Principal Component Analysis (PCA)",
        "desc": "Reduksi dimensi dari 4 ke 2 komponen",
        "variance": {
            "PC1": f"{explained_variance[0]:.2f}%",
            "PC2": f"{explained_variance[1]:.2f}%",
            "Total": f"{explained_variance.sum():.2f}%"
        },
        "data": pd.DataFrame(X_pca[:10], columns=['PC1', 'PC2']),
        "components": pd.DataFrame(pca.components_, columns=features, index=['PC1', 'PC2'])
    }

    return df_clean, X_pca, X_std, [log_1, log_2, log_3, log_4, log_5], scaler, pca

def get_dominant_product(df_subset):
    products = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
    prod_names = {
        'MntWines': 'Wines 🍷', 'MntFruits': 'Fruits 🍎', 'MntMeatProducts': 'Meat 🥩',
        'MntFishProducts': 'Fish 🐟', 'MntSweetProducts': 'Sweets 🍬', 'MntGoldProds': 'Gold 🪙'
    }
    
    if df_subset.empty: return "No Data", 0
    avg_buys = df_subset[products].mean()
    if avg_buys.isnull().all(): return "No Data", 0
    top_prod = avg_buys.idxmax()
    if pd.isna(top_prod) or top_prod not in prod_names: return "Unknown", 0
    return prod_names[top_prod], avg_buys[top_prod]

def calculate_balanced_weights(df_matrix):
    scaler = MinMaxScaler()
    normalized_data = scaler.fit_transform(df_matrix)
    normalized_df = pd.DataFrame(normalized_data, columns=df_matrix.columns)
    
    std_devs = normalized_df.std()
    std_devs = std_devs.replace(0, 0.001)
    
    total_std = std_devs.sum()
    weights = std_devs / total_std
    
    return weights.values, std_devs

DATASET_COLUMNS = {
    'ID': 'Unique identifier pelanggan',
    'Year_Birth': 'Tahun kelahiran pelanggan',
    'Education': 'Tingkat pendidikan pelanggan',
    'Marital_Status': 'Status pernikahan pelanggan',
    'Income': 'Pendapatan tahunan rumah tangga',
    'Kidhome': 'Jumlah anak kecil di rumah',
    'Teenhome': 'Jumlah remaja di rumah',
    'Dt_Customer': 'Tanggal pendaftaran dengan perusahaan',
    'Recency': 'Jumlah hari sejak pembelian terakhir',
    'MntWines': 'Spending untuk wine (2 tahun)',
    'MntFruits': 'Spending untuk buah (2 tahun)',
    'MntMeatProducts': 'Spending untuk daging (2 tahun)',
    'MntFishProducts': 'Spending untuk ikan (2 tahun)',
    'MntSweetProducts': 'Spending untuk permen (2 tahun)',
    'MntGoldProds': 'Spending untuk emas (2 tahun)',
    'NumDealsPurchases': 'Jumlah pembelian dengan diskon',
    'NumWebPurchases': 'Jumlah pembelian via website',
    'NumCatalogPurchases': 'Jumlah pembelian via katalog',
    'NumStorePurchases': 'Jumlah pembelian di toko',
    'NumWebVisitsMonth': 'Kunjungan website per bulan',
}

# =======================================================================================
# 3. LAYOUT UTAMA
# =======================================================================================

st.markdown('<div class="main-header">🎯 MARKET SYNC: Sistem Pendukung Keputusan Optimasi Saluran Pemasaran</div>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Integrasi Data Mining & Decision Support System untuk Segmentasi Pelanggan</p>', unsafe_allow_html=True)

st.markdown("""
<div class="description-box">
    <h3>📋 Tentang Aplikasi</h3>
    <p>Aplikasi ini mengintegrasikan teknik <strong>Data Mining</strong> dan <strong>Decision Support System (DSS)</strong> 
    untuk mengoptimalkan strategi kampanye pemasaran melalui segmentasi pelanggan yang akurat.</p>
    <p><strong>Metode yang Digunakan:</strong></p>
    <ul>
        <li><strong>PCA (Principal Component Analysis)</strong> - Reduksi dimensi untuk visualisasi data multidimensi</li>
        <li><strong>K-Means Clustering</strong> - Segmentasi pelanggan berdasarkan perilaku dan karakteristik</li>
        <li><strong>SAW (Simple Additive Weighting)</strong> - Evaluasi dan perangkingan saluran pemasaran optimal</li>
    </ul>
    <p><strong>Output:</strong> Rekomendasi strategis untuk alokasi budget marketing berdasarkan analisis data-driven.</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## 📂 Input Data")
uploaded_file = st.sidebar.file_uploader("Upload file CSV Marketing Campaign", type=["csv", "txt"])

with st.sidebar.expander("ℹ️ Informasi Dataset", expanded=False):
    st.markdown("""
    **Dataset:** Customer Personality Analysis
    
    **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis)
    
    Dataset berisi informasi demografis pelanggan, riwayat pembelian, dan respons kampanye marketing.
    """)

df_raw = None

if uploaded_file is not None:
    df_raw = load_data(uploaded_file)
    if df_raw is not None:
        if not check_required_columns(df_raw):
            df_raw = None
        else:
            st.sidebar.success(f"✅ Data berhasil dimuat!")
            st.sidebar.metric("Total Records", f"{len(df_raw):,}")
            st.sidebar.metric("Total Columns", f"{df_raw.shape[1]}")
else:
    st.markdown("""
    <div class="info-card" style="text-align: center; padding: 40px;">
        <h2 style="color: #66bb6a;">👋 Selamat Datang!</h2>
        <p style="font-size: 1.1rem; color: #757575;">
            Silakan upload file CSV <code>marketing_campaign.csv</code> melalui sidebar untuk memulai analisis.
        </p>
        <p style="margin-top: 20px;">
            <a href="https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis" 
               target="_blank" style="color: #ef6c00; font-weight: 600;">
                📥 Download Sample Dataset dari Kaggle
            </a>
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

if df_raw is not None:
    with st.expander("📊 Informasi Dataset & Preview", expanded=True):
        st.markdown("""
        <div class="dataset-info">
            <h4 style="color: #2d5016; margin-top: 0;">Dataset Source</h4>
            <p><strong>Customer Personality Analysis</strong><br>
            <a href="https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis" target="_blank">
                🔗 https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis
            </a></p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f'<div class="metric-card"><h3>📊</h3><p>Total Baris</p><h3>{len(df_raw):,}</h3></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><h3>📋</h3><p>Total Kolom</p><h3>{df_raw.shape[1]}</h3></div>', unsafe_allow_html=True)
        with col3:
            memory = df_raw.memory_usage(deep=True).sum() / 1024**2
            st.markdown(f'<div class="metric-card"><h3>💾</h3><p>Memory Usage</p><h3>{memory:.2f} MB</h3></div>', unsafe_allow_html=True)
        
        st.markdown("#### 📋 Deskripsi Kolom Dataset")
        cols_df = pd.DataFrame(list(DATASET_COLUMNS.items()), columns=['Kolom', 'Deskripsi'])
        st.dataframe(cols_df, use_container_width=True, height=300)
        
        st.markdown("#### 👀 Preview Data (5 Baris Teratas)")
        st.dataframe(df_raw.head(), use_container_width=True)
    
    df_clean, X_processed, X_std, logs, scaler, pca = process_data_step_by_step(df_raw)
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "1️⃣ Data Preprocessing", 
        "2️⃣ Clustering Analysis", 
        "3️⃣ DSS - SAW Method",
        "4️⃣ Business Decision"
    ])

    # ===================================================================================
    # TAB 1: PREPROCESSING
    # ===================================================================================
    with tab1:
        st.markdown('<div class="step-header">🔄 Tahapan Preprocessing Data</div>', unsafe_allow_html=True)
        
        for i, log in enumerate(logs):
            with st.expander(f"✅ {log['step']}", expanded=(i==0)):
                st.markdown(f"**Deskripsi:** {log['desc']}")
                
                if 'code' in log:
                    st.code(log['code'], language='python')
                
                if 'features' in log:
                    st.markdown("**Variabel yang Dibuat:**")
                    for feat, desc, formula in log['features']:
                        st.markdown(f"- **{feat}**: {desc} (`{formula}`)")
                
                if 'stats' in log:
                    st.markdown("**Statistik:**")
                    stats_df = pd.DataFrame([log['stats']])
                    st.dataframe(stats_df, use_container_width=True)
                
                if 'variance' in log:
                    st.markdown("**Explained Variance:**")
                    var_df = pd.DataFrame([log['variance']])
                    st.dataframe(var_df, use_container_width=True)
                    
                    st.markdown("**Komponen PCA:**")
                    st.dataframe(log['components'].style.format("{:.4f}").background_gradient(cmap='RdYlGn', axis=1), use_container_width=True)
                
                if 'formula' in log:
                    st.latex(log['formula'])
                
                if 'data' in log:
                    st.markdown("**Preview Hasil:**")
                    st.dataframe(log['data'], use_container_width=True)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "📥 Download Clean Data", 
                df_clean.to_csv(index=False).encode('utf-8'), 
                'data_cleaned.csv', 
                'text/csv',
                use_container_width=True
            )
        with col2:
            st.download_button(
                "📥 Download PCA Results", 
                df_clean[['PC1', 'PC2']].to_csv(index=False).encode('utf-8'), 
                'pca_results.csv', 
                'text/csv',
                use_container_width=True
            )

    # ===================================================================================
    # TAB 2: CLUSTERING
    # ===================================================================================
    with tab2:
        st.markdown('<div class="step-header">🎯 K-Means Clustering Analysis</div>', unsafe_allow_html=True)
        
        with st.expander("📊 Elbow Method", expanded=True):
            inertias = []
            K_range = range(1, 10)
            x_points = list(K_range)
            
            for k in K_range:
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                km.fit(X_processed)
                inertias.append(km.inertia_)
            
            p1 = np.array([x_points[0], inertias[0]])
            p2 = np.array([x_points[-1], inertias[-1]])
            distances = []
            for i in range(len(x_points)):
                p0 = np.array([x_points[i], inertias[i]])
                dist = np.abs(np.cross(p2-p1, p1-p0)) / np.linalg.norm(p2-p1)
                distances.append(dist)
            
            best_k_idx = np.argmax(distances)
            best_k = x_points[best_k_idx]
            
            fig_elbow = make_subplots(specs=[[{"secondary_y": True}]])
            fig_elbow.add_trace(
                go.Scatter(x=x_points, y=inertias, mode='lines+markers', name='Inertia', 
                          line=dict(color='#66bb6a', width=3)),
                secondary_y=False
            )
            fig_elbow.add_vline(x=best_k, line_dash="dash", line_color="red", 
                               annotation_text=f"Optimal K={best_k}")
            fig_elbow.update_xaxes(title_text="Number of Clusters (K)")
            fig_elbow.update_yaxes(title_text="Inertia", secondary_y=False)
            fig_elbow.update_yaxes(title_text="Silhouette Score", secondary_y=True)
            fig_elbow.update_layout(height=400)
            st.plotly_chart(fig_elbow, use_container_width=True)
            
            st.success(f"✅ **Rekomendasi K:** {best_k}")

        st.markdown("---")
        
        col_k1, col_k2 = st.columns([1, 2])
        with col_k1:
            k_clusters = st.number_input("Jumlah Cluster (K)", 2, 8, int(best_k))
        with col_k2:
            st.info(f"💡 K-Means pada PC1 & PC2 dengan K={k_clusters}")
        
        kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_processed)
        df_clean['Cluster'] = clusters
        
        st.markdown("#### 📊 Cluster Quality Metrics")
        silhouette = silhouette_score(X_processed, clusters)
        davies_bouldin = davies_bouldin_score(X_processed, clusters)
        calinski = calinski_harabasz_score(X_processed, clusters)
        
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f'<div class="metric-card"><p>Silhouette Score</p><h3>{silhouette:.3f}</h3><small>Higher is better</small></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><p>Davies-Bouldin</p><h3>{davies_bouldin:.3f}</h3><small>Lower is better</small></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><p>Calinski-Harabasz</p><h3>{calinski:.1f}</h3><small>Higher is better</small></div>', unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("#### 📈 Visualisasi Clustering")
        
        viz_tab1, viz_tab2, viz_tab3 = st.tabs(["🎯 PCA Scatter", "📊 Distribution", "🔍 Comparison"])
        
        with viz_tab1:
            fig_pca = px.scatter(
                df_clean, x='PC1', y='PC2', 
                color=df_clean['Cluster'].astype(str),
                hover_data=['Age', 'Income', 'Total_Volume'],
                title="PCA Clustering Visualization",
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig_pca.update_traces(marker=dict(size=8))
            fig_pca.update_layout(height=500)
            st.plotly_chart(fig_pca, use_container_width=True)
        
        with viz_tab2:
            cluster_counts = df_clean['Cluster'].value_counts().sort_index()
            
            col_pie, col_bar = st.columns(2)
            
            with col_pie:
                fig_pie = px.pie(
                    values=cluster_counts.values, 
                    names=[f'Cluster {i}' for i in cluster_counts.index],
                    title="Distribusi Cluster",
                    color_discrete_sequence=px.colors.qualitative.Set2
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col_bar:
                fig_bar_dist = px.bar(
                    x=[f'Cluster {i}' for i in cluster_counts.index],
                    y=cluster_counts.values,
                    title="Jumlah Customer per Cluster",
                    color=cluster_counts.values,
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig_bar_dist, use_container_width=True)
        
        with viz_tab3:
            cluster_means = df_clean.groupby('Cluster')[['Age', 'Total_Volume', 'Tenure_Months', 'Income']].mean()
            
            fig_comparison = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Age', 'Total Volume', 'Tenure', 'Income')
            )
            
            features = [('Age', 1, 1), ('Total_Volume', 1, 2), ('Tenure_Months', 2, 1), ('Income', 2, 2)]
            
            for feature, row, col in features:
                fig_comparison.add_trace(
                    go.Bar(x=[f'C{i}' for i in cluster_means.index], 
                           y=cluster_means[feature],
                           marker_color=px.colors.qualitative.Set2,
                           showlegend=False),
                    row=row, col=col
                )
            
            fig_comparison.update_layout(height=600)
            st.plotly_chart(fig_comparison, use_container_width=True)
        
        st.markdown("---")
        st.markdown("#### 👥 Profil Cluster")
        
        cluster_means = df_clean.groupby('Cluster')[['Age', 'Total_Volume', 'Tenure_Months', 'Income']].mean()
        cluster_means['Count'] = df_clean['Cluster'].value_counts()
        
        display_df = cluster_means.copy()
        display_df = display_df.round(2)
        st.dataframe(display_df.style.background_gradient(cmap='Greens'), use_container_width=True)
        
        cols = st.columns(min(k_clusters, 4))
        for i in range(k_clusters):
            col_idx = i % 4
            stats_c = cluster_means.loc[i]
            with cols[col_idx]:
                st.markdown(f"""
                <div class="cluster-card">
                    <h3 style="color:#2d5016; margin:0;">Cluster {i}</h3>
                    <b>👤 Age:</b> {stats_c['Age']:.0f} years<br>
                    <b>💰 Spending:</b> ${stats_c['Total_Volume']:,.0f}<br>
                    <b>⏱️ Tenure:</b> {stats_c['Tenure_Months']:.0f} months<br>
                    <b>💵 Income:</b> ${stats_c['Income']:,.0f}<br>
                    <b>👥 Size:</b> {int(stats_c['Count'])} customers
                </div>
                """, unsafe_allow_html=True)
        
        st.session_state['df_clustered'] = df_clean
        st.session_state['cluster_means'] = cluster_means
        
        st.download_button(
            "📥 Download Clustering Results", 
            df_clean.to_csv(index=False).encode('utf-8'), 
            'clustering_results.csv', 
            'text/csv',
            use_container_width=True
        )

    # ===================================================================================
    # TAB 3: SAW
    # ===================================================================================
    with tab3:
        st.markdown('<div class="step-header">🎯 DSS - SAW Method</div>', unsafe_allow_html=True)
        
        if 'df_clustered' in st.session_state:
            df_final = st.session_state['df_clustered']
            means = st.session_state['cluster_means']
            
            st.markdown("""
            <div class="info-card">
                <h4 style="color:#2d5016; margin-top:0;">📚 Simple Additive Weighting (SAW)</h4>
                <p>Metode MCDM untuk evaluasi alternatif berdasarkan kriteria terbobot.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.latex(r'V_i = \sum_{j=1}^{n} w_j \times r_{ij}')
            
            col_sel1, col_sel2 = st.columns([1, 2])
            with col_sel1:
                target_c = st.selectbox("🎯 Pilih Cluster:", means.index)
            with col_sel2:
                cluster_info = means.loc[target_c]
                st.info(f"📊 Cluster {target_c}: {int(cluster_info['Count'])} customers")
            
            df_target = df_final[df_final['Cluster'] == target_c]
            
            st.markdown("#### 1️⃣ Matriks Keputusan")
            
            channels = {
                'L1 - Store': 'NumStorePurchases', 
                'L2 - Web': 'NumWebPurchases', 
                'L3 - Catalog': 'NumCatalogPurchases'
            }
            
            matrix_data = []
            for lbl, col in channels.items():
                vol = df_target[col].sum()
                if vol > 0:
                    k1 = (df_target['Age'] * df_target[col]).sum() / vol
                    k2 = (df_target['Total_Volume'] * df_target[col]).sum() / vol
                    k3 = (df_target['Tenure_Months'] * df_target[col]).sum() / vol
                else:
                    k1, k2, k3 = 0, 0, 0
                
                matrix_data.append({
                    'Channel': lbl,
                    'K1_Age': k1,
                    'K2_Volume': k2,
                    'K3_Loyalty': k3,
                    'K4_Intensity': vol
                })
            
            X = pd.DataFrame(matrix_data).set_index('Channel')
            
            st.markdown("**Kriteria:** K1 (Age Match), K2 (Volume Potential), K3 (Loyalty), K4 (Intensity)")
            st.dataframe(X.style.format("{:.2f}").background_gradient(cmap='Greens'), use_container_width=True)
            
            if st.button("🚀 Hitung SAW", use_container_width=True, type="primary"):
                
                st.markdown("#### 2️⃣ Perhitungan Bobot")
                
                st.markdown("""
                <div class="info-card">
                    <p><strong>Metode:</strong> Pure Standard Deviation (SDM) - Bobot berdasarkan variasi data</p>
                </div>
                """, unsafe_allow_html=True)
                
                calculated_weights, std_devs = calculate_balanced_weights(X)
                ws = calculated_weights
                
                weight_df = pd.DataFrame({
                    'Kriteria': X.columns,
                    'Std Dev': std_devs.values,
                    'Bobot': ws,
                    'Persentase': ws * 100
                })
                
                col_w1, col_w2 = st.columns([1, 1])
                
                with col_w1:
                    st.dataframe(
                        weight_df.style.format({'Std Dev': '{:.4f}', 'Bobot': '{:.4f}', 'Persentase': '{:.2f}%'})
                        .background_gradient(cmap='Greens', subset=['Bobot']),
                        use_container_width=True
                    )
                    st.caption(f"✅ Total: {ws.sum():.4f}")
                
                with col_w2:
                    fig_weight = px.bar(
                        weight_df, x='Kriteria', y='Persentase',
                        title="Distribusi Bobot",
                        color='Persentase',
                        color_continuous_scale='Greens'
                    )
                    st.plotly_chart(fig_weight, use_container_width=True)
                
                st.markdown("#### 3️⃣ Normalisasi")
                
                R = X.copy()
                for c in X.columns:
                    mx = X[c].max()
                    R[c] = X[c] / mx if mx > 0 else 0
                
                st.dataframe(R.style.format("{:.4f}").background_gradient(cmap='YlGn'), use_container_width=True)
                
                st.markdown("#### 4️⃣ Perangkingan SAW")
                
                scores = []
                for idx, row in R.iterrows():
                    val = sum(row[i] * ws[i] for i in range(len(ws)))
                    scores.append(val)
                
                res = X.copy()
                res['SAW_Score'] = scores
                res['Rank'] = res['SAW_Score'].rank(ascending=False).astype(int)
                res = res.sort_values('Rank')
                
                st.session_state['saw_res'] = res
                st.session_state['target_id'] = target_c
                
                st.success("✅ Perhitungan Selesai!")
                
                st.dataframe(
                    res.style.highlight_max(subset=['SAW_Score'], color='#c8e6c9')
                    .format({'SAW_Score': '{:.4f}'}),
                    use_container_width=True
                )
                
                fig_ranking = px.bar(
                    res.reset_index(), x='Channel', y='SAW_Score',
                    title="Channel Ranking",
                    color='SAW_Score',
                    color_continuous_scale='Greens'
                )
                st.plotly_chart(fig_ranking, use_container_width=True)
                
                st.download_button(
                    "📥 Download SAW Results", 
                    res.to_csv().encode('utf-8'), 
                    f"saw_cluster_{target_c}.csv", 
                    "text/csv",
                    use_container_width=True
                )
        else:
            st.markdown("""
            <div class="warning-card">
                <h4>⚠️ Data Tidak Tersedia</h4>
                <p>Jalankan Clustering di Tab 2 terlebih dahulu.</p>
            </div>
            """, unsafe_allow_html=True)

    # ===================================================================================
    # TAB 4: BUSINESS DECISION
    # ===================================================================================
    with tab4:
        st.markdown('<div class="step-header">📊 Business Insights</div>', unsafe_allow_html=True)
        
        if 'saw_res' in st.session_state:
            res = st.session_state['saw_res']
            cid = st.session_state['target_id']
            df_tgt = df_final[df_final['Cluster'] == cid]
            
            winner_channel = res.index[0]
            winner_score = res.iloc[0]['SAW_Score']
            top_prod, top_val = get_dominant_product(df_tgt)
            
            avg_age = df_tgt['Age'].mean()
            avg_spend = df_tgt['Total_Volume'].mean()
            population = len(df_tgt)
            
            if avg_spend > df_final['Total_Volume'].quantile(0.75):
                profil_text = "Premium 💎"
            elif avg_spend > df_final['Total_Volume'].median():
                profil_text = "Mid-tier 📊"
            else:
                profil_text = "Value 🎯"
            
            st.markdown(f"""
            <div style="padding: 25px; background: linear-gradient(135deg, #e8f5e9 0%, #fff3e0 100%); 
                        border-left: 6px solid #66bb6a; border-radius: 12px; margin-bottom: 25px;">
                <h3 style="color:#2d5016; margin:0;">📋 Executive Summary - Cluster {cid}</h3>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 15px;">
                    <div style="background: white; padding: 15px; border-radius: 8px;">
                        <p style="color: #757575; margin: 0;">Profile</p>
                        <h4 style="color: #ef6c00; margin: 5px 0;">{profil_text}</h4>
                    </div>
                    <div style="background: white; padding: 15px; border-radius: 8px;">
                        <p style="color: #757575; margin: 0;">Population</p>
                        <h4 style="color: #2d5016; margin: 5px 0;">{population:,}</h4>
                    </div>
                    <div style="background: white; padding: 15px; border-radius: 8px;">
                        <p style="color: #757575; margin: 0;">Avg Age</p>
                        <h4 style="color: #2d5016; margin: 5px 0;">{avg_age:.0f} yrs</h4>
                    </div>
                    <div style="background: white; padding: 15px; border-radius: 8px;">
                        <p style="color: #757575; margin: 0;">Avg Spending</p>
                        <h4 style="color: #2d5016; margin: 5px 0;">${avg_spend:,.0f}</h4>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 🎯 Strategic Recommendations")
            
            col_rec1, col_rec2 = st.columns(2)
            
            with col_rec1:
                st.markdown(f"""
                <div class="recommendation-card">
                    <h4 style="margin-top:0;">📢 Best Channel</h4>
                    <h2 style="margin:15px 0; color:#2d5016;">{winner_channel.split('-')[-1].strip()} ✨</h2>
                    <p><strong>SAW Score:</strong> {winner_score:.4f}</p>
                    <div style="background: rgba(255,255,255,0.6); padding: 12px; border-radius: 8px; margin-top: 15px;">
                        <strong>💡 Action:</strong><br>
                        • Alokasi 50-60% budget ke channel ini<br>
                        • A/B testing untuk optimasi<br>
                        • Monitor conversion rate
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            with col_rec2:
                st.markdown(f"""
                <div class="recommendation-card" style="background: linear-gradient(135deg, #fff3e0 0%, #ffe0b2 100%); border-color: #ffb74d;">
                    <h4 style="margin-top:0; color:#e65100;">🛍️ Hero Product</h4>
                    <h2 style="margin:15px 0; color:#d84315;">{top_prod.split(' ')[0]} 🏆</h2>
                    <p style="color:#e65100;"><strong>Avg:</strong> ${top_val:,.0f}</p>
                    <div style="background: rgba(255,255,255,0.6); padding: 12px; border-radius: 8px; margin-top: 15px; color:#4e342e;">
                        <strong>💡 Action:</strong><br>
                        • Bundle dengan produk lain<br>
                        • Program loyalty khusus<br>
                        • Cross-sell opportunities
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("### 📊 Detailed Analytics")
            
            viz_tab1, viz_tab2, viz_tab3 = st.tabs(["🛍️ Products", "📈 Channels", "🎯 Behavior"])
            
            with viz_tab1:
                prod_cols = ['MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts', 'MntSweetProducts', 'MntGoldProds']
                prod_data = df_tgt[prod_cols].mean().sort_values(ascending=False)
                prod_names = [p.replace('Mnt', '') for p in prod_data.index]
                
                col_p1, col_p2 = st.columns(2)
                
                with col_p1:
                    fig_bar = px.bar(
                        x=prod_data.values, y=prod_names, orientation='h', 
                        title='Spending by Product',
                        color=prod_data.values, 
                        color_continuous_scale='Greens'
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)
                
                with col_p2:
                    fig_pie = px.pie(
                        values=prod_data.values,
                        names=prod_names,
                        title='Product Distribution'
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)
            
            with viz_tab2:
                channel_cols = ['NumStorePurchases', 'NumWebPurchases', 'NumCatalogPurchases']
                channel_names = ['Store', 'Web', 'Catalog']
                channel_data = df_tgt[channel_cols].sum()
                
                fig_ch = px.bar(
                    x=channel_names,
                    y=channel_data.values,
                    title='Purchases by Channel',
                    color=channel_data.values,
                    color_continuous_scale='Oranges'
                )
                st.plotly_chart(fig_ch, use_container_width=True)
                
                channel_table = pd.DataFrame({
                    'Channel': channel_names,
                    'Total': channel_data.values,
                    'Avg per Customer': [df_tgt[col].mean() for col in channel_cols]
                })
                st.dataframe(channel_table, use_container_width=True)
            
            with viz_tab3:
                col_d1, col_d2 = st.columns(2)
                
                with col_d1:
                    fig_age = px.histogram(df_tgt, x='Age', title='Age Distribution', nbins=20)
                    st.plotly_chart(fig_age, use_container_width=True)
                    
                    fig_income = px.histogram(df_tgt, x='Income', title='Income Distribution', nbins=20)
                    st.plotly_chart(fig_income, use_container_width=True)
                
                with col_d2:
                    fig_vol = px.histogram(df_tgt, x='Total_Volume', title='Spending Distribution', nbins=20)
                    st.plotly_chart(fig_vol, use_container_width=True)
                    
                    fig_tenure = px.histogram(df_tgt, x='Tenure_Months', title='Tenure Distribution', nbins=20)
                    st.plotly_chart(fig_tenure, use_container_width=True)
            
            st.markdown("### 🔄 Cluster Comparison")
            
            all_clusters = []
            for cluster_id in df_final['Cluster'].unique():
                cluster_df = df_final[df_final['Cluster'] == cluster_id]
                all_clusters.append({
                    'Cluster': f'Cluster {cluster_id}',
                    'Size': len(cluster_df),
                    'Avg Age': cluster_df['Age'].mean(),
                    'Avg Spending': cluster_df['Total_Volume'].mean()
                })
            
            comparison_df = pd.DataFrame(all_clusters)
            
            def highlight_current(row):
                if row['Cluster'] == f'Cluster {cid}':
                    return ['background-color: #c8e6c9'] * len(row)
                return [''] * len(row)
            
            st.dataframe(
                comparison_df.style.apply(highlight_current, axis=1)
                .format({'Avg Age': '{:.1f}', 'Avg Spending': '${:,.0f}'}),
                use_container_width=True
            )
            
            st.markdown("### 📝 Action Items")
            
            st.markdown(f"""
            <div class="info-card">
                <h4 style="color:#2d5016; margin-top:0;">✅ Recommended Actions</h4>
                <ol style="line-height: 2;">
                    <li><strong>Primary Focus:</strong> Channel <strong>{winner_channel.split('-')[-1].strip()}</strong> (50-60% budget)</li>
                    <li><strong>Product:</strong> Push <strong>{top_prod.split(' ')[0]}</strong> dengan bundling</li>
                    <li><strong>Engagement:</strong> Personalized campaign untuk {profil_text}</li>
                    <li><strong>Tracking:</strong> Monitor KPI (conversion, CAC, ROMI, CLV)</li>
                    <li><strong>Testing:</strong> A/B test messaging & offers</li>
                </ol>
            </div>
            """, unsafe_allow_html=True)
            
        else:
            st.markdown("""
            <div class="warning-card">
                <h4>⚠️ Data Tidak Tersedia</h4>
                <p>Jalankan proses SAW di Tab 3 terlebih dahulu.</p>
            </div>
            """, unsafe_allow_html=True)

# FOOTER
st.markdown("""
<div class="footer">
    <p style="font-size: 1.1rem; font-weight: 600; color: #2d5016; margin-bottom: 10px;">
        🎯 MARKET SYNC: Sistem Pendukung Keputusan Optimasi Saluran Pemasaran
    </p>
    <p style="margin: 5px 0; color: #666;">
        <strong>Developed by:</strong> Clarisya Adeline | Nazwa Nashatasya | Ammara Azwadiena Alfiantie
    </p>
    <p style="margin: 5px 0; color: #666;">
        <strong>Project:</strong> UAS Decision Support System
    </p>
    <p style="margin: 15px 0 5px 0; font-size: 0.9rem; color: #999;">
        Integrasi Data Mining (PCA + K-Means) & DSS (SAW Method) untuk Optimalisasi Strategi Kampanye Pemasaran
    </p>
    <p style="margin-top: 15px; font-size: 0.85rem; color: #aaa;">
        © 2025 | Built with Streamlit, Scikit-learn & Plotly
    </p>
</div>
""", unsafe_allow_html=True)
