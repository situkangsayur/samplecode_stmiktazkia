import math

# --- 1. Fungsi Aktivasi Sigmoid (Pure Python) ---
def sigmoid(x):
    """Fungsi aktivasi sigmoid untuk satu angka."""
    # Menghindari OverflowError untuk nilai x negatif yang sangat besar
    if x < -700:
        return 0.0
    # Menghindari OverflowError untuk nilai x positif yang sangat besar
    elif x > 700:
        return 1.0
    
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        # Fallback jika terjadi overflow (seharusnya sudah ditangani di atas)
        return 0.0 if x < 0 else 1.0

# --- 2. Helper Function untuk Menampilkan List/Matrix ---
def print_matrix(matrix, title, precision=8):
    """Fungsi bantuan untuk mencetak list of lists dengan rapi."""
    print(f"\n--- {title} ---")
    if not matrix or not isinstance(matrix[0], list):
        print(f"  {matrix}")
        return
        
    for i, row in enumerate(matrix):
        # Format setiap angka di dalam list
        formatted_row = [f"{val: .{precision}f}" for val in row]
        print(f"  Baris {i:2}: [{', '.join(formatted_row)}]")

# --- 3. Memuat dan Mempersiapkan Data (Hardcoded dari CSV) ---
# Data ini diambil langsung dari file datafraud.csv 
# Format: [amount, asal_transaksi, jumlah_transaksi]
X_data = [
    [0.12, 0.21, 0.05], [0.25, 0.11, 0.30], [0.08, 0.32, 0.15],
    [0.33, 0.20, 0.22], [0.15, 0.09, 0.28], [0.22, 0.18, 0.12],
    [0.19, 0.25, 0.31], [0.05, 0.15, 0.23], [0.30, 0.30, 0.10],
    [0.28, 0.13, 0.19], [0.85, 0.91, 0.75], [0.91, 0.82, 0.95],
    [0.77, 0.88, 0.81], [0.65, 0.70, 0.90], [0.95, 0.99, 0.83],
    [0.81, 0.76, 0.79], [0.72, 0.93, 0.88], [0.88, 0.68, 0.92],
    [0.93, 0.85, 0.70], [0.79, 0.90, 0.86]
]

# Format: [is_fraud]
y_data = [
    [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
    [1], [1], [1], [1], [1], [1], [1], [1], [1], [1]
]

print("--- DATA INPUT (X) [Amount, Asal, Jumlah] (Hardcoded) ---")
for row in X_data:
    print(f"  {row}")
print("\n--- DATA TARGET (y) [0=Non-Fraud, 1=Fraud] (Hardcoded) ---")
for row in y_data:
    print(f"  {row}")

# --- 4. Inisialisasi Arsitektur Jaringan (3-3-1) ---
input_neurons = 3
hidden_neurons = 3
output_neurons = 1

# Inisialisasi Bobot (Weights) dan Bias
# Nilai-nilai ini di-hardcode agar sesuai dengan hasil dari
# np.random.seed(42) dan np.random.uniform() pada skrip asli.
W_ih = [
    [0.37454012, 0.95071431, 0.73199394],
    [0.59865848, 0.15601864, 0.15599452],
    [0.05808361, 0.86617615, 0.60111501]
]
b_h = [0.70807258, 0.02058449, 0.96990985] # 1x3 vector

W_ho = [
    [0.83244264],
    [0.21233911],
    [0.18182497]
]
b_o = [0.18340451] # 1x1 vector

print("\n" + "="*50)
print(" MEMULAI FEEDFORWARD PROPAGATION (SATU KALI)")
print("="*50 + "\n")

# --- 5. Proses Feedforward (Pure Python Loops) ---

# List untuk menyimpan hasil dari setiap baris data
hidden_layer_output_list = []
predicted_output_list = []
error_list = []
squared_errors = []


# max_epoch = 1 juta
# for i in range(max_epoch):
# Iterasi melalui setiap baris data (setiap transaksi)
for i in range(len(X_data)):
    x_row = X_data[i]       # Input untuk satu baris, e.g., [0.12, 0.21, 0.05]
    y_target = y_data[i][0] # Target untuk satu baris, e.g., 0

    # --- Langkah 1: Kalkulasi dari Input ke Hidden Layer ---
    # Ini menggantikan: hidden_layer_input = np.dot(X, W_ih) + b_h
    # [0.0, 0.0, 0.0] 
    hidden_layer_input = [0.0] * hidden_neurons # Hasilnya [0.0, 0.0, 0.0]
    
    for j in range(hidden_neurons): # Loop untuk setiap neuron hidden (kolom 0, 1, 2 di W_ih)
        sum_h = 0.0
        for k in range(input_neurons): # Loop untuk setiap fitur input (baris 0, 1, 2 di W_ih)
            # (x_row[0] * W_ih[0][j]) + (x_row[1] * W_ih[1][j]) + (x_row[2] * W_ih[2][j])
            sum_h += x_row[k] * W_ih[k][j]
        
        sum_h += b_h[j] # Tambahkan bias untuk neuron hidden j
        hidden_layer_input[j] = sum_h
    
    # Terapkan sigmoid ke setiap output input hidden layer
    # Ini menggantikan: hidden_layer_output = sigmoid(hidden_layer_input)
    hidden_layer_output = [sigmoid(val) for val in hidden_layer_input]
    hidden_layer_output_list.append(hidden_layer_output) # Simpan hasil

    # --- Langkah 2: Kalkulasi dari Hidden Layer ke Output ---
    # Ini menggantikan: output_layer_input = np.dot(hidden_layer_output, W_ho) + b_o
    
    output_layer_input = [0.0] * output_neurons # Hasilnya [0.0]
    
    for j in range(output_neurons): # Loop untuk setiap neuron output (kolom 0 di W_ho)
        sum_o = 0.0
        for k in range(hidden_neurons): # Loop untuk setiap neuron hidden (baris 0, 1, 2 di W_ho)
            sum_o += hidden_layer_output[k] * W_ho[k][j]
        
        sum_o += b_o[j] # Tambahkan bias untuk neuron output j
        output_layer_input[j] = sum_o
    
    # Terapkan sigmoid ke output
    # Ini menggantikan: predicted_output = sigmoid(output_layer_input)
    # Karena output_neurons=1, kita ambil saja elemen pertama
    predicted_val = sigmoid(output_layer_input[0])
    predicted_output_list.append([predicted_val]) # Simpan sebagai list [val]

    # --- 6. Kalkulasi Error ---
    error = y_target - predicted_val
    error_list.append([error])
    squared_errors.append(error**2)

# --- 7. Kalkulasi MSE (Mean Squared Error) ---
mse = sum(squared_errors) / len(squared_errors)

# --- 8. Tampilkan Hasil Detail ---
print(f"--- Iterasi 1 (Selesai) ---")
print("\n--- Bobot (Weights) Input-ke-Hidden (W_ih) [Hardcoded] ---")
for row in W_ih:
    print(f"  {row}")
    
print("\n--- Bobot (Weights) Hidden-ke-Output (W_ho) [Hardcoded] ---")
for row in W_ho:
    print(f"  {row}")

print_matrix(hidden_layer_output_list, "Output Hidden Layer (hidden_layer_output_list)")
print_matrix(predicted_output_list, "Hasil Prediksi (predicted_output_list)")
print_matrix(error_list, "Error (y_target - predicted_output)")

print("\n--- MSE (Mean Squared Error) ---")
print(f"MSE: {mse:.8f}")
print("\nCatatan: MSE masih tinggi karena jaringan belum dilatih.")
