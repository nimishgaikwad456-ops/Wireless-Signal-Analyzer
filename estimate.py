"""Step 6: estimate SNR and bandwidth from the received signal."""
import numpy as np
from scipy.signal import welch
from signal_generator import generate

def estimate(x):
    f, p = welch(x, fs=1.0, nperseg=256, return_onesided=False)
    f, p = np.fft.fftshift(f), np.fft.fftshift(p)
    noise = np.median(p)                       # noise floor: most bins are noise only
    signal = np.where(p > 2 * noise, p - noise, 0)   # ignore noise-only bins
    snr_db = 10 * np.log10(max(np.mean(p) - noise, 1e-12) / noise)
    c = np.cumsum(signal) / np.sum(signal)     # 99% occupied bandwidth
    bw = f[np.searchsorted(c, 0.995)] - f[np.searchsorted(c, 0.005)]
    return snr_db, bw

if __name__ == "__main__":
    print("True SNR | Estimated SNR | Bandwidth")
    for true_snr in [0, 5, 10, 15, 20]:
        x = generate("QPSK", snr_db=true_snr, rolloff=0.35, seed=1)
        snr, bw = estimate(x)
        print(f"{true_snr:5d} dB | {snr:8.1f} dB   | {bw:.3f}")