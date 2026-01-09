import numpy as np
import pandas as pd  # Import pandas untuk membaca CSV

# --- 1. Fungsi Aktivasi Sigmoid ---
def sigmoid(x):
    """Fungsi aktivasi sigmoid."""
    return 1 / (1 + np.exp(-x))

# --- 2. Memuat dan Mempersiapkan Data dari CSV ---
try:
    data = pd.read_csv('datafraud.csv')
except FileNotFoundError:
    print("Error: File 'transactions.csv' tidak ditemukan.")
    print("Pastikan file tersebut ada di folder yang sama dengan script ini.")
    exit()

# Mengacak data (best practice)
data = data.sample(frac=1).reset_index(drop=True)

# Memisahkan Fitur (X) dan Target (y)
# .values mengubah DataFrame pandas menjadi array numpy
X = data[['amount', 'asal_transaksi', 'jumlah_transaksi']].values
y = data[['is_fraud']].values

print("--- DATA INPUT (X) [Amount, Asal, Jumlah] (Dimuat dari CSV) ---")
print(X)
print("\n--- DATA TARGET (y) [0=Non-Fraud, 1=Fraud] (Dimuat dari CSV) ---")
print(y)

# --- 3. Inisialisasi Arsitektur Jaringan (3-3-1) ---
input_neurons = 3
hidden_neurons = 3
output_neurons = 1

# Inisialisasi Bobot (Weights) dan Bias secara acak
np.random.seed(42) # Agar hasil acak bobotnya selalu sama
W_ih = np.random.uniform(size=(input_neurons, hidden_neurons))
b_h = np.random.uniform(size=(1, hidden_neurons))
W_ho = np.random.uniform(size=(hidden_neurons, output_neurons))
b_o = np.random.uniform(size=(1, output_neurons))

print("\n" + "="*50)
print(" MEMULAI FEEDFORWARD PROPAGATION (SATU KALI)")
print("="*50 + "\n")

# --- 4. Proses Feedforward ---

# Langkah 1: Kalkulasi dari Input ke Hidden Layer
hidden_layer_input = np.dot(X, W_ih) + b_h
hidden_layer_output = sigmoid(hidden_layer_input)

# Langkah 2: Kalkulasi dari Hidden Layer ke Output
output_layer_input = np.dot(hidden_layer_output, W_ho) + b_o
predicted_output = sigmoid(output_layer_input)

# --- 5. Kalkulasi Error ---
error = y - predicted_output
mse = np.mean(error**2)

# --- 6. Tampilkan Hasil Detail ---
print(f"--- Iterasi 1 (Selesai) ---")
print("\n--- Bobot (Weights) Input-ke-Hidden (W_ih) [Acak] ---")
print(W_ih)
print("\n--- Bobot (Weights) Hidden-ke-Output (W_ho) [Acak] ---")
print(W_ho)
print("\n--- Output Hidden Layer (hidden_layer_output) ---")
print(hidden_layer_output)
print("\n--- Hasil Prediksi (predicted_output) ---")
print(predicted_output)
print("\n--- Error (y_target - predicted_output) ---")
print(error)
print("\n--- MSE (Mean Squared Error) ---")
print(f"MSE: {mse:.8f}")
print("\nCatatan: MSE masih tinggi karena jaringan belum dilatih.")
