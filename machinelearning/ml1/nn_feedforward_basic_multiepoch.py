import math
import copy

# --- 1. Fungsi Aktivasi dan Turunannya (Pure Python) ---
def sigmoid(x):
    """Fungsi aktivasi sigmoid untuk satu angka."""
    if x < -700: return 0.0
    if x > 700: return 1.0
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def sigmoid_derivative(sigmoid_output):
    """
    Turunan dari fungsi sigmoid.
    Inputnya adalah output yang SUDAH melewati sigmoid (bukan x mentah).
    """
    return sigmoid_output * (1.0 - sigmoid_output)

# --- 2. Helper Function untuk Menampilkan List/Matrix ---
def print_matrix(matrix, title, precision=8):
    """Fungsi bantuan untuk mencetak list of lists dengan rapi."""
    print(f"\n--- {title} ---")
    if not matrix or (isinstance(matrix[0], (int, float))):
        print(f"  {matrix}")
        return
        
    for i, row in enumerate(matrix):
        formatted_row = [f"{val: .{precision}f}" for val in row]
        print(f"  Baris {i:2}: [{', '.join(formatted_row)}]")

# --- 3. Data (Hardcoded dari CSV) ---
X_data = [
    [0.12, 0.21, 0.05], [0.25, 0.11, 0.30], [0.08, 0.32, 0.15],
    [0.33, 0.20, 0.22], [0.15, 0.09, 0.28], [0.22, 0.18, 0.12],
    [0.19, 0.25, 0.31], [0.05, 0.15, 0.23], [0.30, 0.30, 0.10],
    [0.28, 0.13, 0.19], [0.85, 0.91, 0.75], [0.91, 0.82, 0.95],
    [0.77, 0.88, 0.81], [0.65, 0.70, 0.90], [0.95, 0.99, 0.83],
    [0.81, 0.76, 0.79], [0.72, 0.93, 0.88], [0.88, 0.68, 0.92],
    [0.93, 0.85, 0.70], [0.79, 0.90, 0.86]
]
y_data = [
    [0], [0], [0], [0], [0], [0], [0], [0], [0], [0],
    [1], [1], [1], [1], [1], [1], [1], [1], [1], [1]
]

# --- 4. Inisialisasi Arsitektur, Variabel, Bobot, dan Bias ---

# == VARIABEL YANG DIMINTA ==
epochs = 5
learning_rate = 0.5
# ===========================

input_neurons = 3
hidden_neurons = 3
output_neurons = 1

# Bobot awal (di-hardcode agar konsisten dengan seed(42))
W_ih = [
    [0.37454012, 0.95071431, 0.73199394],
    [0.59865848, 0.15601864, 0.15599452],
    [0.05808361, 0.86617615, 0.60111501]
]
b_h = [0.70807258, 0.02058449, 0.96990985] # 1x3

W_ho = [
    [0.83244264],
    [0.21233911],
    [0.18182497]
]
b_o = [0.18340451] # 1x1

print("="*50)
print(f" MEMULAI TRAINING (FEEDFORWARD + BACKPROPAGATION)")
print(f" Epochs = {epochs}, Learning Rate = {learning_rate}")
print("="*50 + "\n")
print_matrix(W_ih, "Bobot Awal Input-Hidden (W_ih)")
print_matrix(W_ho, "Bobot Awal Hidden-Output (W_ho)")

# --- 5. Proses Training (Loop Epoch) ---

for epoch in range(epochs):
    
    squared_errors = [] # Reset error di setiap epoch
    
    # List untuk menyimpan hasil akhir dari epoch ini
    final_hidden_outputs = []
    final_predicted_outputs = []
    final_errors = []

    # Iterasi melalui setiap baris data (setiap transaksi)
    for i in range(len(X_data)):
        x_row = X_data[i]       # e.g., [0.12, 0.21, 0.05]
        y_target = y_data[i][0] # e.g., 0

        # === TAHAP 1: FEEDFORWARD ===

        # 1a. Input -> Hidden
        hidden_layer_input = [0.0] * hidden_neurons
        for j in range(hidden_neurons):
            sum_h = 0.0
            for k in range(input_neurons):
                sum_h += x_row[k] * W_ih[k][j]
            sum_h += b_h[j]
            hidden_layer_input[j] = sum_h
        
        hidden_layer_output = [sigmoid(val) for val in hidden_layer_input]

        # 1b. Hidden -> Output
        output_layer_input = [0.0] * output_neurons
        for j in range(output_neurons):
            sum_o = 0.0
            for k in range(hidden_neurons):
                sum_o += hidden_layer_output[k] * W_ho[k][j]
            sum_o += b_o[j]
            output_layer_input[j] = sum_o
        
        predicted_val = sigmoid(output_layer_input[0])

        # 1c. Hitung Error
        error = y_target - predicted_val
        squared_errors.append(error**2)

        # Simpan hasil HANYA jika ini adalah epoch terakhir
        if epoch == epochs - 1:
            final_hidden_outputs.append(hidden_layer_output)
            final_predicted_outputs.append([predicted_val])
            final_errors.append([error])

        # === TAHAP 2: BACKPROPAGATION ===

        # 2a. Hitung Gradien Output Layer (Delta Output)
        # Turunan Error thd Output * Turunan Sigmoid Output
        output_delta = error * sigmoid_derivative(predicted_val)

        # 2b. Hitung Gradien Hidden Layer (Delta Hidden)
        # (Delta Output . Bobot_ho) * Turunan Sigmoid Hidden
        error_hidden = [0.0] * hidden_neurons
        for k in range(hidden_neurons):
            # Propagasi error ke hidden layer
            error_hidden[k] = output_delta * W_ho[k][0] 

        hidden_delta = [0.0] * hidden_neurons
        for k in range(hidden_neurons):
            # Kalikan dengan turunan sigmoid hidden
            hidden_delta[k] = error_hidden[k] * sigmoid_derivative(hidden_layer_output[k])

        # === TAHAP 3: UPDATE BOBOT & BIAS ===

        # 3a. Update Bobot Hidden -> Output (W_ho) dan Bias Output (b_o)
        for k in range(hidden_neurons):
            # Perubahan = (Output Hidden Layer) * (Delta Output) * LR
            W_ho[k][0] += hidden_layer_output[k] * output_delta * learning_rate
        
        # Perubahan = (Delta Output) * LR
        b_o[0] += output_delta * learning_rate

        # 3b. Update Bobot Input -> Hidden (W_ih) dan Bias Hidden (b_h)
        for j in range(hidden_neurons): # Untuk setiap neuron hidden
            for k in range(input_neurons): # Untuk setiap koneksi input
                # Perubahan = (Input) * (Delta Hidden) * LR
                W_ih[k][j] += x_row[k] * hidden_delta[j] * learning_rate
            
            # Perubahan = (Delta Hidden) * LR
            b_h[j] += hidden_delta[j] * learning_rate

    # --- Akhir dari satu epoch ---
    mse = sum(squared_errors) / len(squared_errors)
    print(f"Epoch {epoch+1}/{epochs} Selesai, MSE: {mse:.8f}")


# --- 6. Tampilkan Hasil Akhir (Setelah Epoch Terakhir) ---
print("\n" + "="*50)
print(f" TRAINING SELESAI SETELAH {epochs} EPOCH")
print("="*50 + "\n")

print_matrix(W_ih, "Bobot AKHIR Input-Hidden (W_ih) [Terlatih]")
print_matrix(W_ho, "Bobot AKHIR Hidden-Output (W_ho) [Terlatih]")

print_matrix(final_hidden_outputs, "Output Hidden Layer (Epoch Terakhir)")
print_matrix(final_predicted_outputs, "Hasil Prediksi (Epoch Terakhir)")
print_matrix(final_errors, "Error (Epoch Terakhir)")

print(f"\nFinal MSE (Epoch {epochs}): {mse:.8f}")
