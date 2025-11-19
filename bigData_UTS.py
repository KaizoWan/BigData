import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# BAGIAN 1: LOAD DATA & PENYESUAIAN KOLOM
# ==========================================

# Memuat dataset (Pastikan file csv berada satu folder dengan script ini)
# Nama file default dari Kaggle biasanya "E-commerce Customer Behavior - Sheet1.csv"
df = pd.read_csv('E-commerce Customer Behavior - Sheet1.csv')

# Menampilkan nama kolom asli untuk pengecekan
print("Nama kolom asli:", df.columns.tolist())

# MENGUBAH NAMA KOLOM agar sesuai dengan instruksi di PDF (Page 5)
# Dataset Kaggle menggunakan spasi, soal meminta snake_case (huruf kecil dengan _)
df.columns = [
    'customer_id', 'gender', 'age', 'city', 'membership_type', 
    'total_spend', 'items_purchased', 'average_rating', 
    'discount_applied', 'days_since_last_purchase', 'satisfaction_level'
]

print("\nNama kolom setelah disesuaikan:", df.columns.tolist())
print("-" * 50)

# ==========================================
# BAGIAN 2: PREPROCESSING (Page 6)
# ==========================================
print("HASIL PREPROCESSING:\n")

# 1. Periksa Missing Values
missing_values = df.isnull().sum()
print("Jumlah Data Hilang per Kolom:")
print(missing_values)

# 2. Menangani Missing Values
# Jika ada data kosong, kita bisa mengisinya (imputasi) atau menghapusnya.
# Di sini kita mengisi nilai numerik dengan median dan kategorikal dengan modus.
if missing_values.sum() > 0:
    print("\nPenanganan Missing Values dilakukan...")
    for col in df.columns:
        if df[col].dtype == 'object':
            # Isi dengan modus untuk data teks
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            # Isi dengan median untuk data angka
            df[col] = df[col].fillna(df[col].median())
else:
    print("\nTidak ditemukan missing values, tidak perlu penanganan khusus.")

# 3. Hapus Duplikasi berdasarkan customer_id
initial_rows = len(df)
df = df.drop_duplicates(subset='customer_id')
final_rows = len(df)
print(f"\nDuplikasi dihapus: {initial_rows - final_rows} baris.")

# 4. Buat Kolom Baru 'price'
# price = total_spend / items_purchased
df['price'] = df['total_spend'] / df['items_purchased']
print("\nKolom 'price' berhasil dibuat. 5 baris teratas:")
print(df[['total_spend', 'items_purchased', 'price']].head())
print("-" * 50)

# ==========================================
# BAGIAN 3: EKSPLORASI DATA (Page 7)
# ==========================================
print("HASIL EKSPLORASI DATA:\n")

# 1. Total Penjualan (total_spend) untuk setiap satisfaction_level
total_spend_satisfaction = df.groupby('satisfaction_level')['total_spend'].sum().sort_values(ascending=False)
print("1. Total Penjualan per Tingkat Kepuasan:")
print(total_spend_satisfaction)
print("\n")

# 2. Kota dengan Jumlah Pembelian Tertinggi
# 'Jumlah pembelian' bisa diartikan sebagai jumlah transaksi (row count) 
# atau total barang (items_purchased). Kita gunakan jumlah transaksi.
top_city_transaction = df['city'].value_counts().idxmax()
top_city_items = df.groupby('city')['items_purchased'].sum().idxmax()

print(f"2. Kota dengan frekuensi transaksi tertinggi: {top_city_transaction}")
print(f"   Kota dengan total barang terbeli terbanyak: {top_city_items}")
print("\n")

# 3. Rata-rata Skor Ulasan (average_rating) di setiap kota untuk setiap membership_type
avg_rating_city_member = df.groupby(['city', 'membership_type'])['average_rating'].mean().unstack()
print("3. Rata-rata Rating (Kota vs Membership):")
print(avg_rating_city_member)
print("-" * 50)

# ==========================================
# BAGIAN 4: VISUALISASI (Page 7)
# ==========================================

# Visualisasi 1: Satisfaction Level per Kota (Bar Chart)
plt.figure(figsize=(10, 6))
sns.countplot(data=df, x='city', hue='satisfaction_level', palette='viridis')
plt.title('Tingkat Kepuasan Pelanggan per Kota')
plt.xlabel('Kota')
plt.ylabel('Jumlah Pelanggan')
plt.legend(title='Satisfaction Level')
plt.tight_layout()
plt.show() 
# 
# Visualisasi 2: Heatmap Korelasi (Gender, Items Purchased, Average Rating)
# Karena Gender adalah kategorikal, kita harus mengubahnya menjadi angka dulu untuk korelasi
df_corr = df.copy()
df_corr['gender_numeric'] = df_corr['gender'].map({'Male': 0, 'Female': 1})

# Memilih kolom yang diminta
correlation_matrix = df_corr[['gender_numeric', 'items_purchased', 'average_rating']].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Heatmap Korelasi: Gender, Items Purchased, Rating')
plt.show()
# 
# ==========================================
# BAGIAN 5: JAWABAN ANALISIS (Page 8)
# ==========================================
# Bagian ini mencetak data yang dibutuhkan untuk menjawab soal analisis kualitatif.

print("DATA UNTUK ANALISIS (Page 8):\n")

# Soal: Gender apa yang memberikan kontribusi penjualan terbesar?
gender_sales = df.groupby('gender')['total_spend'].sum()
print("A. Total Penjualan per Gender:")
print(gender_sales)
print(f"-> Gender kontribusi terbesar: {gender_sales.idxmax()}")

# Soal: Kota mana yang harus jadi prioritas? (Berdasarkan Total Spend) 
city_sales = df.groupby('city')['total_spend'].sum().sort_values(ascending=False)
print("\nB. Total Penjualan per Kota (Prioritas Pasar):")
print(city_sales)
print(f"-> Kota Prioritas: {city_sales.idxmax()}")

# Soal: Membership type apa yang perlu ditingkatkan pelayanannya?
# Dilihat dari average rating terendah
member_rating = df.groupby('membership_type')['average_rating'].mean().sort_values()
print("\nC. Rata-rata Rating per Membership Type:")
print(member_rating)
print(f"-> Membership yang perlu ditingkatkan (Rating terendah): {member_rating.idxmin()}")