import numpy as np
import pandas as pd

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

data = data.sample(frac=1, random_state=42).reset_index(drop=True)

X = data[['amount', 'asal_transaksi', 'jumlah_transaksi']].values
y = data[['is_fraud']].values

print("--- DATA INPUT (X) (Bentuk asli: 20 data, 3 fitur) ---")
print(X[:5])
print("...\n")

# --- 3. Inisialisasi Arsitektur Jaringan (3-3-1) ---
# Dimensi input asli adalah 3
input_neurons = 3 
hidden_neurons = 3
output_neurons = 1

np.random.seed(42)

# --- PERUBAHAN BIAS ---
# Bobot W_ih sekarang (3+1, 3) = (4, 3)
# Baris ke-0 adalah BIAS untuk hidden layer
W_ih = np.random.uniform(size=(input_neurons + 1, hidden_neurons))

# Bobot W_ho sekarang (3+1, 1) = (4, 1)
# Baris ke-0 adalah BIAS untuk output layer
W_ho = np.random.uniform(size=(hidden_neurons + 1, output_neurons))

# Kita TIDAK LAGI menggunakan b_h dan b_o
# b_h = np.random.uniform(size=(1, hidden_neurons)) # <--- Dihapus
# b_o = np.random.uniform(size=(1, output_neurons)) # <--- Dihapus

# --- 4. Hyperparameters untuk Training ---
epochs = 50
learning_rate = 0.1
target_mse = 0.01

print("\n" + "="*50)
print(f" MEMULAI TRAINING (Metode Bias x0)")
print("="*50 + "\n")

# --- 5. Proses Training (Loop) ---
for epoch in range(epochs):
    
    # ===================================
    # Fase 1: FEEDFORWARD (Metode x0)
    # ===================================
    
    # 1a. Tambahkan kolom bias (x0 = 1) ke input X
    # np.ones((X.shape[0], 1)) membuat array (20, 1) berisi angka 1
    # np.hstack menggabungkannya secara horizontal
    X_with_bias = np.hstack((np.ones((X.shape[0], 1)), X)) # Bentuk: (20, 4)
    
    # 1b. Input ke Hidden (Rumus lebih simpel)
    hidden_layer_input = np.dot(X_with_bias, W_ih) # Bentuk: (20, 3)
    hidden_layer_output = sigmoid(hidden_layer_input)
    
    # 1c. Tambahkan kolom bias (h0 = 1) ke hidden output
    hidden_with_bias = np.hstack((np.ones((hidden_layer_output.shape[0], 1)), 
                                  hidden_layer_output)) # Bentuk: (20, 4)

    # 1d. Hidden ke Output (Rumus lebih simpel)
    output_layer_input = np.dot(hidden_with_bias, W_ho) # Bentuk: (20, 1)
    predicted_output = sigmoid(output_layer_input)
    
    # ===================================
    # Fase 2: Hitung Error
    # ===================================
    error = y - predicted_output
    mse = np.mean(error**2)
    
    # ===================================
    # Fase 3: TAMPILKAN DETAIL ITERASI
    # ===================================
    print(f"--- Epoch {epoch + 1}/{epochs} ---")
    print(f"MSE: {mse:.8f}")
    
    # Cek kondisi berhenti
    if mse < target_mse:
        print(f"\nTraining Berhenti: Target MSE ({target_mse}) tercapai!")
        break
        
    # ===================================
    # Fase 4: BACKPROPAGATION
    # ===================================
    
    # Delta untuk Output Layer (Sama seperti sebelumnya)
    d_predicted_output = error * sigmoid_derivative(predicted_output) # Bentuk: (20, 1)
    
    # Propagasi error ke Hidden Layer (Sedikit berbeda)
    # Kita perlu membuang error yang terkait dengan bias (W_ho[0])
    # W_ho.T bentuknya (1, 4). d_predicted_output (20, 1).
    # .dot() menghasilkan (20, 4)
    error_hidden_with_bias = d_predicted_output.dot(W_ho.T)
    
    # Kita buang kolom pertama (error dari bias h0), 
    # karena itu tidak dipropagasi ke layer sebelumnya
    error_hidden_layer = error_hidden_with_bias[:, 1:] # Bentuk: (20, 3)
    
    # Delta untuk Hidden Layer (Sama seperti sebelumnya)
    d_hidden_layer = error_hidden_layer * sigmoid_derivative(hidden_layer_output) # Bentuk: (20, 3)
    
    # ===================================
    # Fase 5: UPDATE BOBOT (Metode x0)
    # ===================================
    
    # Update W_ho (termasuk biasnya di W_ho[0])
    # (4, 20) dot (20, 1) -> (4, 1)
    W_ho += hidden_with_bias.T.dot(d_predicted_output) * learning_rate
    
    # Update W_ih (termasuk biasnya di W_ih[0])
    # (4, 20) dot (20, 3) -> (4, 3)
    W_ih += X_with_bias.T.dot(d_hidden_layer) * learning_rate
    
    # Tidak ada lagi update b_h dan b_o
    # b_o += ... # <--- Dihapus
    # b_h += ... # <--- Dihapus
    
    print("-" * 50) # Pemisah antar epoch

# --- 6. Hasil Akhir Training ---
print("\n" + "="*50)
print(" TRAINING (Metode x0) SELESAI")
print("="*50)
print(f"Epoch terakhir: {epoch + 1}")
print(f"MSE akhir: {mse:.8f}")

print("\n--- Bobot (Weights) Input-ke-Hidden (W_ih) (Bentuk 4x3) ---")
print(W_ih)
print(f"\n   -> Baris pertama W_ih[0,:] adalah bias untuk Hidden Layer:")
print(f"   {W_ih[0,:]}")

print("\n--- Bobot (Weights) Hidden-ke-Output (W_ho) (Bentuk 4x1) ---")
print(W_ho)
print(f"\n   -> Baris pertama W_ho[0,0] adalah bias untuk Output Layer:")
print(f"   {W_ho[0,0]}")

print("\n--- PERBANDINGAN PREDIKSI (FINAL) ---")
print(" Target | Prediksi (Bulat)")
print("---------------------------")
per
