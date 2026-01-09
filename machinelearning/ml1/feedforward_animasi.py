import numpy as np
import pandas as pd
import os  # Diperlukan untuk membersihkan layar
import time # Diperlukan untuk memberi jeda animasi

# --- 1. Fungsi Aktivasi & Turunannya ---
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# --- 2. Memuat dan Mempersiapkan Data dari CSV ---
try:
    data = pd.read_csv('datafraud.csv')
except FileNotFoundError:
    print("Error: File 'transactions.csv' tidak ditemukan.")
    exit()

# Mengacak data sangat penting untuk training
# Gunakan random_state agar hasil acaknya selalu sama saat testing
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = data[['amount', 'asal_transaksi', 'jumlah_transaksi']].values
y = data[['is_fraud']].values

# --- 3. Inisialisasi Arsitektur Jaringan (3-3-1) ---
np.random.seed(42)
input_neurons = 3
hidden_neurons = 3
output_neurons = 1

W_ih = np.random.uniform(size=(input_neurons, hidden_neurons))
b_h = np.random.uniform(size=(1, hidden_neurons))
W_ho = np.random.uniform(size=(hidden_neurons, output_neurons))
b_o = np.random.uniform(size=(1, output_neurons))

# --- 4. Hyperparameters untuk Training ---
epochs = 1050
learning_rate = 0.89
target_mse = 0.00001

print("MEMULAI TRAINING... (Jalankan di terminal untuk melihat animasi)")
time.sleep(3) # Jeda 3 detik untuk membaca pesan

# --- 5. Proses Training (Loop) ---
for epoch in range(epochs):
    
    # ===================================
    # Fase 1: FEEDFORWARD
    # ===================================
    hidden_layer_input = np.dot(X, W_ih) + b_h
    hidden_layer_output = sigmoid(hidden_layer_input)
    
    output_layer_input = np.dot(hidden_layer_output, W_ho) + b_o
    predicted_output = sigmoid(output_layer_input)
    
    # ===================================
    # Fase 2: Hitung Error
    # ===================================
    error = y - predicted_output
    mse = np.mean(error**2)
    
    # ===================================
    # Fase 3: "ANIMASI" FEEDFORWARD
    # ===================================
    
    # 1. Bersihkan layar terminal
    # 'nt' adalah untuk Windows (cls), sisanya (Linux/Mac) pakai 'clear'
    os.system('cls' if os.name == 'nt' else 'clear')
    
    print("="*40)
    print(f"      ANIMASI TRAINING NEURAL NETWORK")
    print("="*40)
    print(f"\n--- Epoch {epoch + 1}/{epochs} ---")
    print(f"MSE (Error Rata-rata): {mse:.8f}")
    
    print("\n--- TAMPILAN HASIL FEEDFORWARD (5 Data Pertama) ---")
    print(" Target | Prediksi (Output Jaringan)")
    print("--------------------------------------")
    
    # 2. Tampilkan hasil feedforward (prediksi) untuk 5 data pertama
    for i in range(20):
        # [0] digunakan untuk mengambil nilai skalar dari array (e.g., [0.95] -> 0.95)
        target_val = y[i][0]
        pred_val = predicted_output[i][0]
        print(f"   {target_val}    | {pred_val:.6f}")
        
    print("\nBobot W_ho (sample):", W_ho.flatten()) # Menampilkan perubahan 1 bobot
    print("Bobot W_ih (sample):", W_ih.flatten()) # Menampilkan perubahan 1 bobot

    # 3. Jeda singkat
    if epoch > 1000:
        time.sleep(1.5) # Jeda 0.1 detik per epoch
    else:
        time.sleep(0.1)
    
    # Cek kondisi berhenti
    if mse < target_mse:
        print(f"\nTraining Berhenti: Target MSE ({target_mse}) tercapai!")
        break
        
    # ===================================
    # Fase 4: BACKPROPAGATION
    # ===================================
    d_predicted_output = error * sigmoid_derivative(predicted_output)
    error_hidden_layer = d_predicted_output.dot(W_ho.T)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)
    
    # ===================================
    # Fase 5: UPDATE BOBOT
    # ===================================
    W_ho += hidden_layer_output.T.dot(d_predicted_output) * learning_rate
    b_o += np.sum(d_predicted_output, axis=0, keepdims=True) * learning_rate
    W_ih += X.T.dot(d_hidden_layer) * learning_rate
    b_h += np.sum(d_hidden_layer, axis=0, keepdims=True) * learning_rate
    
# --- 6. Hasil Akhir (setelah loop selesai) ---
# Kita cetak sekali lagi hasil akhirnya tanpa membersihkan layar
os.system('cls' if os.name == 'nt' else 'clear')
print("="*40)
print(" TRAINING SELESAI")
print("="*40)
print(f"Epoch terakhir: {epoch + 1}")
print(f"MSE akhir: {mse:.8f}")

print("\n--- PERBANDINGAN PREDIKSI (FINAL) ---")
print(" Target | Prediksi (Bulat)")
print("---------------------------")
perbandingan_rounded = np.hstack((y, np.round(predicted_output, 3)))
for row in perbandingan_rounded:
    print(f"   {row[0]}    | {row[1]}")
