import numpy as np
import pandas as pd
import sys

# --- 1. Fungsi Aktivasi ---
def sigmoid(x):
    """Fungsi aktivasi sigmoid."""
    return 1 / (1 + np.exp(-x))

# --- 2. Memuat Data dari CSV (Data yang sama untuk prediksi) ---
try:
    data = pd.read_csv('datafraud.csv')
except FileNotFoundError:
    print("Error: File 'transactions.csv' tidak ditemukan.")
    sys.exit()

# Gunakan random_state yang sama agar urutan data SAMA PERSIS
# dengan saat training, untuk perbandingan yang valid.
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = data[['amount', 'asal_transaksi', 'jumlah_transaksi']].values
y = data[['is_fraud']].values

print("--- 1. DATA DIMUAT (untuk Prediksi/Feedforward) ---")
print(f"Bentuk X (input): {X.shape}, Bentuk y (target): {y.shape}")

# --- 3. Memuat Bobot (Weights) yang Sudah Dilatih ---
try:
    weights_data = np.load('trained_weights.npz')
    W_ih = weights_data['W_ih']
    W_ho = weights_data['W_ho']
except FileNotFoundError:
    print("\nError: File 'trained_weights.npz' tidak ditemukan.")
    print("Pastikan Anda sudah menjalankan script backpropagation (training) dahulu.")
    sys.exit()

print("\n--- 2. BOBOT (TRAINED) BERHASIL DIMUAT ---")
print(f"W_ih (Bentuk: {W_ih.shape})")
print(W_ih)
print(f"\nW_ho (Bentuk: {W_ho.shape})")
print(W_ho)

print("\n" + "="*60)
print(" MEMULAI FEEDFORWARD PROPAGATION (DETAIL LENGKAP)")
print(" (Menggunakan bobot yang sudah dilatih)")
print("="*60 + "\n")

# --- 4. Proses Feedforward ---
print("--- FASE 1: FEEDFORWARD ---")

# 1a. Tambahkan kolom bias (x0 = 1) ke input X
X_with_bias = np.hstack((np.ones((X.shape[0], 1)), X))
print(f"1a. X dengan bias x0 (Bentuk: {X_with_bias.shape}). 5 baris pertama:")
print(X_with_bias[:5])
        
# 1b. Input ke Hidden
hidden_layer_input = np.dot(X_with_bias, W_ih)
print(f"\n1b. Input Hidden (dot(X_with_bias, W_ih)). 5 baris pertama:")
print(hidden_layer_input[:5])

# 1c. Aktivasi Hidden
hidden_layer_output = sigmoid(hidden_layer_input)
print(f"\n1c. Output Hidden (setelah sigmoid). 5 baris pertama:")
print(hidden_layer_output[:5])
    
# 1d. Tambahkan kolom bias (h0 = 1) ke hidden output
hidden_with_bias = np.hstack((np.ones((hidden_layer_output.shape[0], 1)), 
                              hidden_layer_output))
print(f"\n1d. Output Hidden dengan bias h0 (Bentuk: {hidden_with_bias.shape})")
    
# 1e. Hidden ke Output
output_layer_input = np.dot(hidden_with_bias, W_ho)
print(f"\n1e. Input Output (dot(hidden_with_bias, W_ho)). 5 baris pertama:")
print(output_layer_input[:5])

# 1f. Aktivasi Output (Prediksi)
predicted_output = sigmoid(output_layer_input)
print(f"\n1f. Prediksi Final (setelah sigmoid). 5 baris pertama:")
print(predicted_output[:5])

# --- 5. Kalkulasi Error ---
# Fase ini secara teknis tidak diperlukan untuk *inferensi*,
# tapi kita lakukan untuk memverifikasi hasil training.
print("\n--- FASE 2: HITUNG ERROR (Verifikasi) ---")

error = y - predicted_output
mse = np.mean(error**2)

print(f"2a. Error (y_target - prediksi). 5 baris pertama:")
print(error[:5])
print(f"\n2b. Mean Squared Error (MSE) Final: {mse:.8f}")
print("(MSE ini seharusnya sama dengan MSE terakhir dari script training)")

# --- 6. Tampilkan Hasil Akhir ---
print("\n" + "="*50)
print(" FEEDFORWARD SELESAI")
print("="*50)
print("\n--- PERBANDINGAN PREDIKSI (FINAL) ---")
print(" Target | Prediksi (Bulat)")
print("---------------------------")
perbandingan_rounded = np.hstack((y, np.round(predicted_output, 3)))
for row in perbandingan_rounded:
    print(f"   {row[0]}    | {row[1]}")
