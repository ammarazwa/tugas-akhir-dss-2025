# 🎯 MARKET SYNC  
**Decision Support System for Marketing Channel Optimization**

MARKET SYNC adalah aplikasi berbasis web (Streamlit) yang mengintegrasikan **Data Mining** dan **Decision Support System (DSS)** untuk membantu perusahaan mengoptimalkan saluran pemasaran berdasarkan segmentasi pelanggan.

Proyek ini dikembangkan sebagai tugas akhir **UAS Decision Support System**.

## 🌐 Live Demo

> 🔗 **MARKET SYNC – Live Demo**  
> https://marketsync-dss.streamlit.app/

## 👩‍💻 Team Members

- **Clarisya Adeline** (140810230017)  
- **Nazwa Nashatasya** (140810230019)  
- **Ammara Azwadiena Alfiantie** (140810230073)  

This project is developed for academic purposes as part of the **Decision Support System** course.


---


## 🚀 Fitur Utama

1. **Upload & Explorasi Dataset**
   - Upload file `marketing_campaign.csv` dari Kaggle.
   - Menampilkan informasi dasar dataset (jumlah baris/kolom, memory usage, deskripsi kolom, dan preview data).

2. **Data Preprocessing Terstruktur**
   - Imputasi missing value pada `Income` (median).
   - Pembuangan baris dengan nilai kosong lain.
   - Feature engineering:
     - `Age` (umur pelanggan)
     - `Total_Volume` (total spending semua produk)
     - `Tenure_Months` (lama menjadi pelanggan)
   - Outlier removal menggunakan **Z-Score**.
   - Transformasi log (`Log_Income`, `Log_Volume`) dan **StandardScaler**.
   - **PCA (Principal Component Analysis)** untuk reduksi dimensi ke 2 komponen utama (`PC1`, `PC2`).

3. **K-Means Clustering Analysis**
   - Penentuan **K optimal** menggunakan **Improved Elbow Method** (jarak maksimum ke garis 1–Kmax).
   - Clustering pada ruang PCA (`PC1`, `PC2`).
   - Perhitungan metrik kualitas cluster:
     - Silhouette Score
     - Davies-Bouldin Index
     - Calinski-Harabasz Index
   - Visualisasi:
     - Scatter plot PCA berwarna per cluster.
     - Pie & bar chart distribusi cluster.
     - Perbandingan rata-rata Age, Volume, Tenure, Income per cluster.
   - Tabel profil cluster + download hasil clustering (`clustering_results.csv`).

4. **DSS – Simple Additive Weighting (SAW)**
   - Pemilihan cluster target.
   - Penyusunan matriks keputusan untuk 3 saluran:
     - Store (`NumStorePurchases`)
     - Web (`NumWebPurchases`)
     - Catalog (`NumCatalogPurchases`)
   - Kriteria:
     - K1_Age        → kesesuaian usia
     - K2_Volume     → potensi spending
     - K3_Loyalty    → loyalitas (tenure)
     - K4_Intensity  → intensitas pembelian
   - Penentuan bobot otomatis menggunakan **Standard Deviation Method (SDM)** pada data yang telah dinormalisasi (MinMaxScaler).
   - Normalisasi matriks keputusan dan perhitungan skor SAW:
     \[
     V_i = \sum_{j=1}^{n} w_j \times r_{ij}
     \]
   - Ranking saluran pemasaran + visualisasi bar chart.
   - Download hasil SAW per cluster (`saw_cluster_k.csv`).

5. **Business Insights & Recommendation**
   - Executive summary per cluster:
     - Profil segmen (Premium / Mid-tier / Value) berdasarkan `Total_Volume`.
     - Populasi pelanggan, rata-rata usia, rata-rata spending.
   - Penentuan:
     - **Best Channel** (saluran pemasaran terbaik dari SAW).
     - **Hero Product** (produk dominan: Wines, Fruits, Meat, Fish, Sweets, Gold).
   - Insight visual:
     - Distribusi spending per produk.
     - Distribusi pembelian per channel.
     - Distribusi umur, income, spending, dan tenure.
   - Tabel perbandingan antar cluster (size, avg age, avg spending) dengan highlight cluster terpilih.
   - List **action items** yang bisa langsung diterjemahkan menjadi strategi kampanye.

---

## 📊 Dataset

- **Nama:** Customer Personality Analysis  
- **Sumber:** Kaggle  
  > https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis  

Dataset berisi informasi:
- Demografis pelanggan (Year_Birth, Education, Marital_Status, Income, dll.)
- Riwayat pembelian per kategori produk (Wines, Fruits, Meat, Fish, Sweets, Gold)
- Kanal pembelian (Store, Web, Catalog)
- Perilaku kunjungan web & respons kampanye marketing.

Aplikasi mengecek beberapa kolom wajib, di antaranya:
`Year_Birth`, `Income`, `Dt_Customer`, `NumStorePurchases`, `NumWebPurchases`,
`NumCatalogPurchases`, `MntWines`, `MntFruits`, `MntMeatProducts`,
`MntFishProducts`, `MntSweetProducts`, `MntGoldProds`.

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **Streamlit** – UI web & layout dashboard
- **Pandas, NumPy** – pengolahan data
- **scikit-learn** – StandardScaler, KMeans, PCA, clustering metrics
- **SciPy** – Z-Score (outlier detection)
- **Plotly** – visualisasi interaktif (scatter, bar, pie, histogram)
- **Datetime** – perhitungan umur & tenure pelanggan

---

## 📦 Instalasi & Menjalankan Aplikasi

1. **Clone repository**
   ```bash
   git clone https://github.com/username/market-sync.git
   cd market-sync
