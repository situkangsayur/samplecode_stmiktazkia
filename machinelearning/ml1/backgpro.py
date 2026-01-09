import numpy as np
import pandas as pd
import sys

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
    sys.exit()

# Acak data (random_state agar hasilnya konsisten untuk debugging)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = data[['amount', 'asal_transaksi', 'jumlah_transaksi']].values
y = data[['is_fraud']].values

print("--- 1. DATA DIMUAT (untuk Training) ---")
print(f"Bentuk X (input): {X.shape}, Bentuk y (target): {y.shape}")

# --- 3. Inisialisasi Arsitektur Jaringan (3-3-1) ---
input_neurons = 3 
hidden_neurons = 3
output_neurons = 1

np.random.seed(42) # Kunci seed agar hasil random konsisten

# Bobot W_ih (Input-ke-Hidden), bentuk (4, 3) karena 3 input + 1 bias
W_ih = np.random.uniform(size=(input_neurons + 1, hidden_neurons))

# Bobot W_ho (Hidden-ke-Output), bentuk (4, 1) karena 3 hidden + 1 bias
W_ho = np.random.uniform(size=(hidden_neurons + 1, output_neurons))

print("\n--- 2. INISIALISASI BOBOT (RANDOM) ---")
print(f"W_ih (Input-ke-Hidden) (Bentuk: {W_ih.shape})")
print(W_ih)
print(f"\nW_ho (Hidden-ke-Output) (Bentuk: {W_ho.shape})")
print(W_ho)

# --- 4. Hyperparameters untuk Training ---
epochs = 50
learning_rate = 0.1
target_mse = 0.01

print("\n" + "="*60)
print(f" MEMULAI TRAINING: {epochs} Epoch, Target MSE: {target_mse}")
print(" Output detail penuh akan ditampilkan HANYA untuk EPOCH 1")
print("="*60)

# --- 5. Proses Training (Loop) ---
for epoch in range(epochs):
    
    is_first_epoch = (epoch == 0)

    if is_first_epoch:
        print(f"\n{'='*20} MEMULAI EPOCH {epoch + 1} (DETAIL) {'='*20}\n")
    else:
        print(f"--- Epoch {epoch + 1}/{epochs} ---")

    # ===================================
    # Fase 1: FEEDFORWARD
    # ===================================
    if is_first_epoch: print("--- FASE 1: FEEDFORWARD ---")

    X_with_bias = np.hstack((np.ones((X.shape[0], 1)), X))
    if is_first_epoch:
        print(f"1a. X dengan bias x0 (Bentuk: {X_with_bias.shape}). 5 baris pertama:")
        print(X_with_bias[:5])
        
    hidden_layer_input = np.dot(X_with_bias, W_ih)
    if is_first_epoch:
        print(f"\n1b. Input Hidden (dot(X_with_bias, W_ih)). 5 baris pertama:")
        print(hidden_layer_input[:5])

    hidden_layer_output = sigmoid(hidden_layer_input)
    if is_first_epoch:
        print(f"\n1c. Output Hidden (setelah sigmoid). 5 baris pertama:")
        print(hidden_layer_output[:5])
        
    hidden_with_bias = np.hstack((np.ones((hidden_layer_output.shape[0], 1)), 
                                  hidden_layer_output))
    if is_first_epoch:
        print(f"\n1d. Output Hidden dengan bias h0 (Bentuk: {hidden_with_bias.shape})")
        
    output_layer_input = np.dot(hidden_with_bias, W_ho)
    if is_first_epoch:
        print(f"\n1e. Input Output (dot(hidden_with_bias, W_ho)). 5 baris pertama:")
        print(output_layer_input[:5])

    predicted_output = sigmoid(output_layer_input)
    if is_first_epoch:
        print(f"\n1f. Prediksi Final (setelah sigmoid). 5 baris pertama:")
        print(predicted_output[:5])

    # ===================================
    # Fase 2: Hitung Error
    # ===================================
    if is_first_epoch: print("\n--- FASE 2: HITUNG ERROR ---")
    
    error = y - predicted_output
    mse = np.mean(error**2)
    
    if is_first_epoch:
        print(f"2a. Error (y_target - prediksi). 5 baris pertama:")
        print(error[:5])
        
    print(f"MSE: {mse:.8f}")

    if mse < target_mse:
        print(f"\nTraining Berhenti: Target MSE ({target_mse}) tercapai!")
        break
        
    # ===================================
    # Fase 4: BACKPROPAGATION
    # ===================================
    if is_first_epoch: print("\n--- FASE 4: BACKPROPAGATION ---")
    
    d_predicted_output = error * sigmoid_derivative(predicted_output)
    if is_first_epoch:
        print(f"4a. Delta Output (error * turunan_sigmoid). 5 baris pertama:")
        print(d_predicted_output[:5])

    error_hidden_with_bias = d_predicted_output.dot(W_ho.T)
    if is_first_epoch:
        print(f"\n4b. Propagasi Error ke Hidden (termasuk bias h0). 5 baris pertama:")
        print(error_hidden_with_bias[:5])

    error_hidden_layer = error_hidden_with_bias[:, 1:]
    if is_first_epoch:
        print(f"\n4c. Error Hidden (tanpa bias h0). 5 baris pertama:")
        print(error_hidden_layer[:5])

    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output)
    if is_first_epoch:
        print(f"\n4d. Delta Hidden (error_hidden * turunan_sigmoid). 5 baris pertama:")
        print(d_hidden_layer[:5])
        
    # ===================================
    # Fase 5: UPDATE BOBOT
    # ===================================
    if is_first_epoch: print("\n--- FASE 5: UPDATE BOBOT ---")
    
    update_W_ho = hidden_with_bias.T.dot(d_predicted_output) * learning_rate
    update_W_ih = X_with_bias.T.dot(d_hidden_layer) * learning_rate
    
    if is_first_epoch:
        print(f"5a. Nilai Update untuk W_ho (Bentuk: {update_W_ho.shape}):")
        print(update_W_ho)
        print(f"\n5b. Nilai Update untuk W_ih (Bentuk: {update_W_ih.shape}):")
        print(update_W_ih)
        
    W_ho += update_W_ho
    W_ih += update_W_ih
    
    if is_first_epoch:
        print("\n5c. Bobot W_ho SETELAH di-update:")
        print(W_ho)
        print("\n5d. Bobot W_ih SETELAH di-update:")
        print(W_ih)
        print(f"\n{'='*20} SELESAI EPOCH {epoch + 1} {'='*20}\n")
    
    print("-" * 50) # Pemisah antar epoch

# --- 6. Hasil Akhir Training & Simpan Bobot ---
print("\n" + "="*50)
print(" TRAINING SELESAI")
print("="*50)
print(f"Epoch terakhir: {epoch + 1}")
print(f"MSE akhir: {mse:.8f}")

print("\n--- Bobot (Weights) FINAL Input-ke-Hidden (W_ih) ---")
print(W_ih)
print("\n--- Bobot (Weights) FINAL Hidden-ke-Output (W_ho) ---")
print(W_ho)

# --- 7. MENYIMPAN BOBOT KE FILE ---
try:
    np.savez('trained_weights.npz', W_ih=W_ih, W_ho=W_ho)
    print("\n--- STATUS ---")
    print("Bobot yang sudah dilatih berhasil disimpan ke 'trained_weights.npz'")
except Exception as e:
    print(f"\nError: Gagal menyimpan bobot. {e}")
