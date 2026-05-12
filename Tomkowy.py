import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from math import log2

# ==========================================
# Wczytywanie danych
# ==========================================

raw_file = "jitter_raw_2GB.bin"
corrected_file = "jitter_corrected_2GB.bin"

raw_data = np.fromfile(raw_file, dtype=np.uint64)
corrected_data = np.fromfile(corrected_file, dtype=np.uint64)

print("RAW samples:", len(raw_data))
print("CORRECTED samples:", len(corrected_data))

# Analiza na 16 najmłodszych bitach
raw_small = raw_data & 0xFFFF
corrected_small = corrected_data & 0xFFFF

# ==========================================
# Entropia Shannona
# ==========================================

def shannon_entropy(data):
    counts = Counter(data)
    total = len(data)

    entropy = 0.0

    for count in counts.values():
        p = count / total
        entropy -= p * log2(p)

    return entropy

raw_entropy = shannon_entropy(raw_small)
corr_entropy = shannon_entropy(corrected_small)

print("\n=== ENTROPIA ===")
print(f"RAW       : {raw_entropy:.6f} bits")
print(f"CORRECTED : {corr_entropy:.6f} bits")
print("MAX       : 16.000000 bits")

# ==========================================
# Histogram wartości
# ==========================================

plt.figure(figsize=(14,6))

plt.hist(raw_small, bins=256, alpha=0.5,
         label=f'RAW entropy={raw_entropy:.4f}')

plt.hist(corrected_small, bins=256, alpha=0.5,
         label=f'CORRECTED entropy={corr_entropy:.4f}')

plt.title("Histogram wartości")
plt.xlabel("Wartość")
plt.ylabel("Liczba wystąpień")
plt.legend()
plt.grid(True)

plt.show()

# ==========================================
# Balans bitów
# ==========================================

def bit_balance(data):
    ones = 0
    total = 0

    for value in data:
        ones += bin(value).count("1")
        total += 64

    zeros = total - ones

    return zeros, ones

raw_zeros, raw_ones = bit_balance(raw_data)
corr_zeros, corr_ones = bit_balance(corrected_data)

plt.figure(figsize=(8,5))

labels = ['0', '1']
x = np.arange(2)

plt.bar(x - 0.15, [raw_zeros, raw_ones],
        width=0.3, label='RAW')

plt.bar(x + 0.15, [corr_zeros, corr_ones],
        width=0.3, label='CORRECTED')

plt.xticks(x, labels)

plt.title("Balans bitów")
plt.ylabel("Liczba bitów")
plt.legend()

plt.show()

# ==========================================
# Scatter kolejnych wartości
# ==========================================

N = 5000

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.scatter(raw_small[:N], raw_small[1:N+1], s=2)
plt.title("RAW")

plt.subplot(1,2,2)
plt.scatter(corrected_small[:N],
            corrected_small[1:N+1], s=2)

plt.title("CORRECTED")

plt.suptitle("Scatter kolejnych wartości")

plt.show()

# ==========================================
# Autokorelacja
# ==========================================

def autocorr(x, lag):
    return np.corrcoef(x[:-lag], x[lag:])[0,1]

lags = range(1,100)

raw_ac = [autocorr(raw_small, l) for l in lags]
corr_ac = [autocorr(corrected_small, l) for l in lags]

plt.figure(figsize=(12,5))

plt.plot(lags, raw_ac, label='RAW')
plt.plot(lags, corr_ac, label='CORRECTED')

plt.axhline(0, linestyle='--')

plt.title("Autokorelacja")
plt.xlabel("Lag")
plt.ylabel("Korelacja")

plt.grid(True)
plt.legend()

plt.show()

# ==========================================
# FFT / Widmo częstotliwości
# ==========================================

fft_size = min(65536, len(raw_small))

fft_raw = np.abs(np.fft.fft(raw_small[:fft_size]))
fft_corr = np.abs(np.fft.fft(corrected_small[:fft_size]))

plt.figure(figsize=(12,5))

plt.semilogy(fft_raw[:2000], label='RAW')
plt.semilogy(fft_corr[:2000], label='CORRECTED')

plt.title("FFT / Widmo częstotliwości")
plt.xlabel("Częstotliwość")
plt.ylabel("Amplituda")

plt.grid(True)
plt.legend()

plt.show()

# ==========================================
# Średnia krocząca
# ==========================================

window = 1000

raw_mean = np.convolve(
    raw_small,
    np.ones(window)/window,
    mode='valid'
)

corr_mean = np.convolve(
    corrected_small,
    np.ones(window)/window,
    mode='valid'
)

plt.figure(figsize=(12,5))

plt.plot(raw_mean, label='RAW')
plt.plot(corr_mean, label='CORRECTED')

plt.title("Średnia krocząca")
plt.xlabel("Próbka")
plt.ylabel("Średnia")

plt.grid(True)
plt.legend()

plt.show()

# ==========================================
# Bitmapa bitów
# ==========================================

def data_to_bits(data, bits_per_value=64):
    bits = np.unpackbits(
        data.view(np.uint8)
    )
    return bits

raw_bits = data_to_bits(raw_data[:4096])
corr_bits = data_to_bits(corrected_data[:4096])

# obraz 512x512
raw_img = raw_bits[:512*512].reshape(512,512)
corr_img = corr_bits[:512*512].reshape(512,512)

plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
plt.imshow(raw_img, cmap='gray', aspect='auto')
plt.title("RAW bitmap")

plt.subplot(1,2,2)
plt.imshow(corr_img, cmap='gray', aspect='auto')
plt.title("CORRECTED bitmap")

plt.suptitle("Bitmapa bitów")

plt.show()

# ==========================================
# Heatmap przejść bajtów 256x256
# ==========================================

def byte_transition_matrix(data):

    bytes_data = data.view(np.uint8)

    matrix = np.zeros((256,256), dtype=np.uint32)

    for i in range(len(bytes_data)-1):
        a = bytes_data[i]
        b = bytes_data[i+1]
        matrix[a,b] += 1

    return matrix

raw_matrix = byte_transition_matrix(raw_data[:10000])
corr_matrix = byte_transition_matrix(corrected_data[:10000])

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.imshow(np.log1p(raw_matrix), aspect='auto')
plt.title("RAW")

plt.subplot(1,2,2)
plt.imshow(np.log1p(corr_matrix), aspect='auto')
plt.title("CORRECTED")

plt.suptitle("Macierz przejść bajtów")

plt.show()

# ==========================================
# Lokalna entropia
# ==========================================

def local_entropy(data, window=1000):

    ent = []

    for i in range(0, len(data)-window, window):

        chunk = data[i:i+window]
        ent.append(shannon_entropy(chunk))

    return np.array(ent)

raw_local = local_entropy(raw_small)
corr_local = local_entropy(corrected_small)

plt.figure(figsize=(12,5))

plt.plot(raw_local, label='RAW')
plt.plot(corr_local, label='CORRECTED')

plt.title("Lokalna entropia")
plt.xlabel("Okno")
plt.ylabel("Entropia")

plt.grid(True)
plt.legend()

plt.show()
